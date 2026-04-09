# Informe Técnico Detallado: Proyecto DIANA-TGDM
## Reconocimiento de Acciones Esqueléticas Basado en CTR-GCN para la Evaluación del Desarrollo Motor Infantil

---

## 1. Resumen Ejecutivo

Este informe documenta en detalle la implementación completa del sistema de reconocimiento de acciones esqueléticas desarrollado para el **Proyecto DIANA-TGDM** (Tecnología de Grafos para Desarrollo Motor). El sistema utiliza el modelo **CTR-GCN** (Channel-wise Topology Refinement Graph Convolutional Network) para clasificar automáticamente acciones motoras de infantes a partir de datos de coordenadas esqueléticas extraídas mediante el sistema OpenPose en formato Body-25.

### Objetivos del Sistema
1. **Evaluación Clínica Automatizada**: Clasificar secuencias de movimiento infantil en 3 categorías de desarrollo motor
2. **Procesamiento de Esqueletos**: Convertir datos JSON de OpenPose al formato tensor requerido por redes neuronales de grafos
3. **Entrenamiento Reproducible**: Implementar un pipeline completo con seguimiento de experimentos via Weights & Biases

### Resultados Clave del Experimento
| Métrica | Valor |
|---------|-------|
| **Mejor Accuracy (Validación)** | 81.11% |
| **Época del Mejor Modelo** | 10 |
| **Total de Parámetros** | 1,431,873 |
| **Tiempo Total de Entrenamiento** | ~71 minutos (4,258s) |
| **GPU Utilizada** | NVIDIA GeForce RTX 3060 |

---

## 2. Estructura del Proyecto

El repositorio `22ActionRecognitionTool` está organizado de la siguiente manera:

```
22ActionRecognitionTool/
├── config/                    # Configuraciones YAML por edad/acción
│   └── action_evaluation/
│       ├── A/1/train_ctrgcn.yaml
│       ├── A/2/, A/3/, A/4/
│       ├── B/1/, B/2/, B/3/, B/4/
│       └── C/1/, C/2/, C/3/, C/4/
├── data/                      # Datos procesados (.npy, .pkl)
│   └── evaluation/A/1/
│       ├── train_data_joint.npy
│       ├── train_label.pkl
│       ├── valid_data_joint.npy
│       └── valid_label.pkl
├── data_gen/                  # Scripts de generación de datos
│   └── evaluation_gendata.py
├── feeders/                   # DataLoaders PyTorch
│   ├── feeder.py
│   └── tools.py
├── graph/                     # Topologías de grafo esquelético
│   ├── body25.py              # OpenPose Body-25
│   └── tools.py
├── model/                     # Arquitecturas de modelos
│   └── ctrgcn.py              # CTR-GCN implementación
├── utils/                     # Utilidades de preprocesamiento
│   ├── train_test_split.py
│   ├── make_label.py
│   ├── download_wandb.py
│   └── plot_wandb_metrics.py
├── work_dir/                  # Checkpoints y logs
├── wandb_downloads/           # Resultados descargados de W&B
└── main.py                    # Script principal de entrenamiento
```

---

## 3. Pipeline de Datos Detallado

El preprocesamiento de datos sigue un flujo de tres etapas claramente definidas:

### 3.1 Etapa 1: División Train/Test/Valid (`utils/train_test_split.py`)

Este script implementa la **estratificación por sujeto** para evitar data leakage entre conjuntos. La división se realiza a nivel de identificador de niño, no a nivel de muestra individual.

#### Configuración de División
```python
random.seed(100)  # Semilla fija para reproducibilidad

def split(x):
    '''
    Split train/valid/test by 8:1:1
    '''
    total = len(x)
    train_cnt = round(total * 0.8)  # 80% entrenamiento
    test_cnt = train_cnt + round((total - train_cnt) / 2)  # 10% test
    # valid_list = remaining 10%
```

#### Estratificación por Clase en Modo Evaluación
Para el modo `evaluation`, el script agrupa sujetos por su etiqueta de clase (A, B, C, D correspondientes a `label_index` 0, 1, 2, 3) y aplica la división 8:1:1 **dentro de cada clase**, garantizando balance en todos los conjuntos:

```python
for X in [A, B, C, D]:  # Por cada clase
    train, test, valid = split(X)
    # Mover archivos a carpetas correspondientes
```

#### Estructura de Salida
```
data/eval_raw/
├── A/
│   └── 1/
│       ├── train/      # 80% de sujetos
│       ├── test/       # 10% de sujetos
│       └── valid/      # 10% de sujetos
```

### 3.2 Etapa 2: Generación de Etiquetas (`utils/make_label.py`)

Este script extrae las etiquetas de cada archivo JSON y las consolida en archivos de índice:

```python
def make_label_evaluation(path):
    for age in ['A', 'B', 'C']:
        for act in range(1, 5):
            for use in ['train', 'test', 'valid']:
                file_list = glob.glob(f'{path}/{age}/{act}/{use}/*.json')
                label = {}
                for file in tqdm(file_list):
                    with open(file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    tmp = os.path.splitext(os.path.basename(file))[0]
                    label[tmp] = {
                        'has_skeleton': True,
                        'label': data['label'],
                        'label_index': data['label_index']
                    }
                # Guardar como JSON
                with open(f'{path}/{age}/{act}/{use}_label.json', 'wt') as f:
                    json.dump(label, f, ensure_ascii=False)
```

#### Formato de Archivo de Etiquetas
```json
{
    "subject123_GMS_1_view1": {
        "has_skeleton": true,
        "label": "normal",
        "label_index": 0
    },
    "subject456_GMS_1_view2": {
        "has_skeleton": true,
        "label": "atypical",
        "label_index": 1
    }
}
```

### 3.3 Etapa 3: Generación de Tensores (`data_gen/evaluation_gendata.py`)

Esta es la etapa más crítica donde los datos JSON de OpenPose se convierten al formato tensor requerido por CTR-GCN.

#### Configuración de Dimensiones
```python
num_joint = 25       # Body-25 OpenPose
max_frame = 300      # Máximo de frames por secuencia
num_person_out = 1   # Un solo infante por muestra
num_person_in = 3    # Considerar hasta 3 personas detectadas (seleccionar mejor)
```

#### Clase Feeder_kinetics
Esta clase implementa el `Dataset` de PyTorch para cargar datos JSON:

```python
class Feeder_kinetics(Dataset):
    # Joint index mapping (OpenPose Body-25):
    # 0: Nose, 1: Neck, 2: RShoulder, 3: RElbow, 4: RWrist,
    # 5: LShoulder, 6: LElbow, 7: LWrist, 8: RHip, 9: RKnee,
    # 10: RAnkle, 11: LHip, 12: LKnee, 13: LAnkle, 14: REye,
    # 15: LEye, 16: REar, 17: LEar
```

#### Proceso de Extracción de Features
```python
def __getitem__(self, index):
    # Shape de salida: (C=3, T=max_frame, V=25, M=num_person_in)
    data_numpy = np.zeros((self.C, self.T, self.V, self.num_person_in))
    
    for frame_info in video_info['data']:
        frame_index = frame_info['frame_index']
        if frame_index >= self.T:
            break
        for m, skeleton_info in enumerate(frame_info["skeleton"]):
            if m >= self.num_person_in:
                break
            pose = skeleton_info['pose']
            score = skeleton_info['score']
            
            # Normalización espacial respecto al hombro derecho (joint 2)
            data_numpy[0, frame_index, :, m] = (np.array(pose[0::2]) / 1920) - pose[2]
            data_numpy[1, frame_index, :, m] = (np.array(pose[1::2]) / 1080) - pose[3]
            data_numpy[2, frame_index, :, m] = score  # Confidence scores
    
    # Zeroing de coordenadas con score 0
    data_numpy[0][data_numpy[2] == 0] = 0
    data_numpy[1][data_numpy[2] == 0] = 0
    
    # Ordenar personas por score total (seleccionar la mejor)
    sort_index = (-data_numpy[2, :, :, :].sum(axis=1)).argsort(axis=1)
    # ... aplicar ordenamiento ...
    
    return data_numpy[:, :, :, 0:self.num_person_out], label
```

#### Generación Final de Archivos .npy y .pkl
```python
def gendata(data_path, label_path, data_out_path, label_out_path, ...):
    feeder = Feeder_kinetics(...)
    
    # Tensor final: (N, C=3, T=300, V=25, M=1)
    fp = np.zeros((len(sample_name), 3, max_frame, num_joint, num_person_out), 
                  dtype=np.float32)
    
    for i, s in enumerate(tqdm(sample_name)):
        data, label = feeder[i]
        fp[i, :, 0:data.shape[1], :, :] = data
        sample_label.append(label)
    
    # Guardar labels como pickle
    with open(label_out_path, 'wb') as f:
        pickle.dump((sample_name, list(sample_label)), f)
    
    # Guardar datos como numpy array
    np.save(data_out_path, fp)
```

#### Archivos de Salida Generados
| Archivo | Descripción | Shape |
|---------|-------------|-------|
| `train_data_joint.npy` | Datos de entrenamiento | `(N_train, 3, 300, 25, 1)` |
| `train_label.pkl` | Etiquetas de entrenamiento | `(sample_names, labels)` |
| `valid_data_joint.npy` | Datos de validación | `(N_valid, 3, 300, 25, 1)` |
| `valid_label.pkl` | Etiquetas de validación | `(sample_names, labels)` |

---

## 4. Topología del Grafo Esquelético (`graph/body25.py`)

El grafo esquelético define las conexiones anatómicas entre los 25 joints de OpenPose Body-25, esencial para la convolución de grafos.

### 4.1 Mapeo de Joints Body-25
```
     0: Nose               8: MidHip (Center)    16: REye
     1: Neck               9: RHip               17: LEar
     2: RShoulder         10: RKnee              18: REar
     3: RElbow            11: RAnkle             19: LBigToe
     4: RWrist            12: LHip               20: LSmallToe
     5: LShoulder         13: LKnee              21: LHeel
     6: LElbow            14: LAnkle             22: RBigToe
     7: LWrist            15: LEye               23: RSmallToe
                                                 24: RHeel
```

### 4.2 Definición de Conexiones (Edges)
Las conexiones se definen siguiendo la jerarquía anatómica desde las extremidades hacia el centro (MidHip=8):

```python
# Inward edges: child -> parent (hacia el centro)
inward = [
    # Cabeza/Cara -> Cuello
    (0, 1),    # Nose -> Neck
    (15, 0),   # LEye -> Nose
    (16, 0),   # REye -> Nose
    (17, 15),  # LEar -> LEye
    (18, 16),  # REar -> REye
    
    # Brazo Derecho
    (4, 3),    # RWrist -> RElbow
    (3, 2),    # RElbow -> RShoulder
    (2, 1),    # RShoulder -> Neck
    
    # Brazo Izquierdo
    (7, 6),    # LWrist -> LElbow
    (6, 5),    # LElbow -> LShoulder
    (5, 1),    # LShoulder -> Neck
    
    # Tronco
    (1, 8),    # Neck -> MidHip
    
    # Pierna Derecha
    (11, 10),  # RAnkle -> RKnee
    (10, 9),   # RKnee -> RHip
    (9, 8),    # RHip -> MidHip
    
    # Pierna Izquierda
    (14, 13),  # LAnkle -> LKnee
    (13, 12),  # LKnee -> LHip
    (12, 8),   # LHip -> MidHip
    
    # Pie Derecho
    (22, 11),  # RBigToe -> RAnkle
    (23, 22),  # RSmallToe -> RBigToe
    (24, 11),  # RHeel -> RAnkle
    
    # Pie Izquierdo
    (19, 14),  # LBigToe -> LAnkle
    (20, 19),  # LSmallToe -> LBigToe
    (21, 14),  # LHeel -> LAnkle
]

# Outward edges: parent -> child (inverso de inward)
outward = [(j, i) for (i, j) in inward]
```

### 4.3 Matriz de Adyacencia Particionada
CTR-GCN requiere una partición espacial de 3 subgrafos:

```python
class Graph:
    def get_adjacency_matrix(self, labeling_mode='spatial'):
        # Retorna A de shape (3, 25, 25):
        # A[0]: Matriz identidad (auto-conexiones)
        # A[1]: Adyacencia inward normalizada
        # A[2]: Adyacencia outward normalizada
        A = tools.get_spatial_graph(num_node, self_link, inward, outward)
        return A
```

---

## 5. Arquitectura del Modelo CTR-GCN (`model/ctrgcn.py`)

### 5.1 Visión General de la Arquitectura

CTR-GCN es una red de grafos convolucionales que aprende **refinamiento de topología específico por canal** (Channel-wise Topology Refinement). Esto permite que diferentes canales de features adapten dinámicamente la estructura del grafo.

#### Especificaciones del Modelo
| Componente | Valor |
|------------|-------|
| **Arquitectura** | 10 capas TCN-GCN |
| **Canales Base** | 64 |
| **Expansión de Canales** | 64 → 128 → 256 |
| **Parámetros Totales** | 1,431,873 |
| **Dropout** | 0 (deshabilitado) |

### 5.2 Bloque CTRGC (Channel-wise Topology Refinement GC)

El corazón de CTR-GCN es el módulo CTRGC que implementa el refinamiento de topología:

```python
class CTRGC(nn.Module):
    def __init__(self, in_channels, out_channels, rel_reduction=8, mid_reduction=1):
        # Convoluciones para relaciones entre canales
        self.conv1 = nn.Conv2d(in_channels, rel_channels, kernel_size=1)
        self.conv2 = nn.Conv2d(in_channels, rel_channels, kernel_size=1)
        self.conv3 = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.conv4 = nn.Conv2d(rel_channels, out_channels, kernel_size=1)
        self.tanh = nn.Tanh()
    
    def forward(self, x, A=None, alpha=1):
        # x: (N, C, T, V)
        x1, x2, x3 = self.conv1(x).mean(-2), self.conv2(x).mean(-2), self.conv3(x)
        
        # Refinamiento de topología: posiciones relativas
        x1 = self.tanh(x1.unsqueeze(-1) - x2.unsqueeze(-2))
        
        # Combinar con adyacencia base
        x1 = self.conv4(x1) * alpha + A.unsqueeze(0).unsqueeze(0)
        
        # Convolución de grafo refinada via einsum
        x1 = torch.einsum('ncuv,nctv->nctu', x1, x3)
        return x1
```

### 5.3 Bloque Multi-Scale TCN

Cada capa TCN utiliza 6 ramas paralelas con diferentes dilaciones temporales:

```python
class MultiScale_TemporalConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, 
                 dilations=[1, 2, 3, 4], ...):
        # 4 convoluciones dilatadas + 1 max pooling + 1 conv 1x1
        self.num_branches = 6  # len(dilations) + 2
        branch_channels = out_channels // 6
        
        # Ramas con diferentes dilaciones
        self.branches = nn.ModuleList([
            TemporalConv(branch_channels, branch_channels, 
                        kernel_size=ks, dilation=dilation)
            for dilation in [1, 2, 3, 4]
        ])
        
        # Rama de max pooling
        self.branches.append(nn.MaxPool2d(kernel_size=(3, 1)))
        
        # Rama 1x1
        self.branches.append(nn.Conv2d(..., kernel_size=1))
```

### 5.4 Arquitectura Completa (10 Capas)

```python
class Model(nn.Module):
    def __init__(self, num_class, num_point=25, num_person=1, 
                 graph='graph.body25.Graph', ...):
        
        # Batch normalization de datos
        self.data_bn = nn.BatchNorm1d(num_person * in_channels * num_point)
        
        # Capas 1-4: 64 canales
        self.l1 = TCN_GCN_unit(3, 64, A, residual=False)
        self.l2 = TCN_GCN_unit(64, 64, A)
        self.l3 = TCN_GCN_unit(64, 64, A)
        self.l4 = TCN_GCN_unit(64, 64, A)
        
        # Capas 5-7: 128 canales (stride=2 en capa 5)
        self.l5 = TCN_GCN_unit(64, 128, A, stride=2)
        self.l6 = TCN_GCN_unit(128, 128, A)
        self.l7 = TCN_GCN_unit(128, 128, A)
        
        # Capas 8-10: 256 canales (stride=2 en capa 8)
        self.l8 = TCN_GCN_unit(128, 256, A, stride=2)
        self.l9 = TCN_GCN_unit(256, 256, A)
        self.l10 = TCN_GCN_unit(256, 256, A)
        
        # Cabeza de clasificación
        self.fc = nn.Linear(256, num_class)
    
    def forward(self, x):
        # Input: (N, C=3, T, V=25, M=1)
        N, C, T, V, M = x.size()
        
        # Batch normalization
        x = self.data_bn(x.view(N, M * V * C, T))
        x = x.view(N * M, C, T, V)
        
        # Forward por 10 capas
        x = self.l1(x); x = self.l2(x); ...
        
        # Global average pooling
        x = x.mean(3).mean(1)  # Pool sobre T*V, luego M
        
        return self.fc(x)  # (N, num_class)
```

---

## 6. Configuración de Entrenamiento

### 6.1 Archivo YAML de Configuración (`config/action_evaluation/A/1/train_ctrgcn.yaml`)

```yaml
# Directorio de trabajo
work_dir: ./work_dir/evaluation/A/1/ctrgcn_joint

# Configuración de Feeder
feeder: feeders.feeder.Feeder
train_feeder_args:
  data_path: ./data/evaluation/A/1/train_data_joint.npy
  label_path: ./data/evaluation/A/1/train_label.pkl
  debug: False

test_feeder_args:
  data_path: ./data/evaluation/A/1/valid_data_joint.npy
  label_path: ./data/evaluation/A/1/valid_label.pkl

# Configuración del Modelo
model: model.ctrgcn.Model
model_args:
  num_class: 3           # Clases clínicas (0, 1, 2)
  num_point: 25          # Body-25 (OpenPose)
  num_person: 1          # Un solo infante
  in_channels: 3         # x, y, confidence
  drop_out: 0            # Sin dropout
  adaptive: True         # Aprendizaje adaptivo de adyacencia
  graph: graph.body25.Graph
  graph_args:
    labeling_mode: spatial

# Optimizador
optimizer: SGD
nesterov: True
base_lr: 0.0002          # Learning rate bajo para convergencia clínica
weight_decay: 0.00005    # Regularización ligera

# Scheduler de Learning Rate
lr_scheduler: cosine     # CosineAnnealingLR
warmup_epochs: 5         # Warm-up lineal para estabilidad
step: [20, 40, 60]       # Fallback (ignorado con cosine)

# Configuración de Entrenamiento
num_epoch: 30
batch_size: 32
forward_batch_size: 32   # Sin acumulación de gradientes
test_batch_size: 16

# Hardware
device: [0]              # GPU única

# Logging
save_interval: 5
eval_interval: 1
eval_start: 1
print_log: True
```

### 6.2 Hiperparámetros Clave Justificados

| Hiperparámetro | Valor | Justificación |
|----------------|-------|---------------|
| `base_lr` | 0.0002 | LR bajo para datasets clínicos pequeños, evita overfitting |
| `warmup_epochs` | 5 | Estabiliza el entrenamiento inicial antes del decay coseno |
| `lr_scheduler` | cosine | Decay suave sin caídas abruptas (mejor para datasets pequeños) |
| `weight_decay` | 5e-05 | Regularización ligera, el dataset no es muy grande |
| `batch_size` | 32 | Balance entre estabilidad de gradientes y memoria GPU |
| `num_epoch` | 30 | Suficiente para convergencia sin sobreentrenar |
| `adaptive` | True | Permite que el modelo aprenda conexiones adicionales al grafo |

---

## 7. Script Principal de Entrenamiento (`main.py`)

### 7.1 Integración con Weights & Biases

El script incluye logging automático a W&B para seguimiento de experimentos:

```python
# Inicialización de W&B
if self.use_wandb:
    wandb.init(
        project=self.arg.wandb_project,  # 'DIANA-TGDM'
        entity=self.arg.wandb_entity,    # 'c-vasquezr'
        name=run_name,                   # Auto-generado
        config=hyperparams,
        dir=self.arg.work_dir,
        reinit=True
    )
```

### 7.2 Scheduler de Learning Rate con Warm-up

```python
def load_lr_scheduler(self):
    if scheduler_type == 'cosine':
        if warmup_epochs > 0:
            T_max = self.arg.num_epoch - warmup_epochs  # 25 epochs efectivos
        self.lr_scheduler = CosineAnnealingLR(self.optimizer, T_max=T_max, eta_min=0)
        self.warmup_epochs = warmup_epochs

def train(self, epoch, ...):
    # Aplicar warm-up lineal durante primeras 5 épocas
    if epoch < self.warmup_epochs:
        warmup_factor = (epoch + 1) / self.warmup_epochs
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.arg.base_lr * warmup_factor
```

### 7.3 Logging de Métricas

```python
# Durante entrenamiento
if self.use_wandb:
    wandb.log({
        'train/loss': mean_loss,
        'train/lr': current_lr,
        'epoch': epoch + 1,
    }, step=self.global_step)

# Durante evaluación
if self.use_wandb:
    wandb.log({
        'val/loss': loss,
        'val/accuracy': accuracy,
        'val/top1': accuracy,
        'best_accuracy': self.best_acc,
        'epoch': epoch + 1,
    }, step=self.global_step)
```

---

## 8. Resultados del Experimento

### 8.1 Configuración del Experimento Ejecutado

| Parámetro | Valor |
|-----------|-------|
| **Run ID (W&B)** | c3z6bsxy |
| **Nombre del Run** | Model_train_ctrgcn |
| **Proyecto W&B** | DIANA-TGDM |
| **Fecha de Ejecución** | 22 de Diciembre 2025 |
| **Duración Total** | 4,258 segundos (~71 min) |
| **GPU** | NVIDIA GeForce RTX 3060 |
| **Semilla Random** | 100 |

### 8.2 Métricas Finales

Extraídas de `wandb-summary.json`:

```json
{
    "train/loss": 0.5348518000708686,
    "val/accuracy": 0.8,
    "best_accuracy": 0.8111111111111111,
    "final/best_epoch": 10,
    "final/best_accuracy": 0.8111111111111111,
    "val/loss": 0.7808944955468178,
    "final/num_params": 1431873,
    "train/lr": 1.2369331995613643e-05,
    "epoch": 30
}
```

### 8.3 Evolución del Entrenamiento

#### Curva de Loss
| Época | Train Loss | Val Loss |
|-------|------------|----------|
| 1 | 5.404 | 4.229 |
| 5 | 0.805 | 1.102 |
| 10 | 0.637 | 0.777 |
| 15 | 0.578 | 0.803 |
| 20 | 0.558 | 0.732 |
| 25 | 0.545 | 0.771 |
| 30 | 0.535 | 0.781 |

#### Curva de Accuracy
| Época | Val Accuracy | Best Accuracy |
|-------|--------------|---------------|
| 1 | 62.78% | 62.78% |
| 5 | 77.78% | 77.78% |
| 7 | 80.56% | 80.56% |
| **10** | **81.11%** | **81.11%** |
| 15 | 77.78% | 81.11% |
| 20 | 80.00% | 81.11% |
| 30 | 80.00% | 81.11% |

### 8.4 Comportamiento del Learning Rate

El scheduler CosineAnnealing con 5 épocas de warm-up produjo la siguiente evolución:

| Fase | Épocas | Comportamiento |
|------|--------|----------------|
| **Warm-up** | 1-5 | LR aumenta linealmente de 4e-5 a 2e-4 |
| **Cosine Decay** | 6-30 | LR decae suavemente de 2e-4 a ~0 |

---

## 9. Herramientas de Análisis Desarrolladas

### 9.1 Descarga de Resultados W&B (`utils/download_wandb.py`)

Script para obtener métricas y archivos desde W&B:

```bash
# Listar runs disponibles
python utils/download_wandb.py --list

# Descargar un run específico
python utils/download_wandb.py --run-id c3z6bsxy
```

**Archivos Generados:**
- `metrics_history.csv`: Historia completa de métricas por step
- `config.json`: Hiperparámetros del experimento
- `files/`: Logs y archivos asociados

### 9.2 Generación de Plots (`utils/plot_wandb_metrics.py`)

Script con estilo IEEE/SciencePlots para gráficos de publicación:

```bash
python utils/plot_wandb_metrics.py "wandb_downloads/Model_train_ctrgcn/metrics_history.csv"
```

**Gráficos Generados:**
- `loss_curve_ieee.png`: Train/Val Loss combinados
- `accuracy_curve_ieee.png`: Val Accuracy + Best Accuracy
- `lr_schedule_ieee.png`: Evolución del Learning Rate

---

## 10. Conclusiones y Trabajo Futuro

### 10.1 Logros Principales

1. **Pipeline Completo**: Se implementó un flujo end-to-end desde JSON de OpenPose hasta clasificación con CTR-GCN
2. **Accuracy Competitivo**: 81.11% de accuracy en validación para clasificación de 3 clases
3. **Reproducibilidad**: Integración con W&B para seguimiento completo de experimentos
4. **Herramientas de Análisis**: Scripts para descarga y visualización de resultados

### 10.2 Limitaciones Identificadas

1. **Dataset Pequeño**: El accuracy podría mejorar con más datos de entrenamiento
2. **Sin Augmentation**: No se implementaron técnicas de data augmentation (random flip, scale, etc.)
3. **Training Accuracy No Logueado**: El script actual no registra accuracy de entrenamiento por batch

### 10.3 Mejoras Propuestas

1. **Implementar Data Augmentation** en `feeders/feeder.py`
2. **Agregar logging de train accuracy** en `main.py`
3. **Cross-validation** para evaluación más robusta
4. **Ensemble de modelos** con diferentes semillas

---

## 11. Referencias

1. Chen, Y., et al. "Channel-wise Topology Refinement Graph Convolution for Skeleton-Based Action Recognition." ICCV 2021.
2. Liu, Z., et al. "Disentangling and Unifying Graph Convolutions for Skeleton-Based Action Recognition." CVPR 2020.
3. Cao, Z., et al. "OpenPose: Realtime Multi-Person 2D Pose Estimation using Part Affinity Fields." TPAMI 2019.

---

*Informe generado automáticamente el 22 de Diciembre de 2025*
*Proyecto DIANA-TGDM - Laboratorio de Innovación*
