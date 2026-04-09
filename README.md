# DTW-DIANA

**Dynamic Time Warping - DIANA (Desarrollo Infantil Análisis y Evaluación)**

Sistema de evaluación de calidad de acciones basado en DTW (Dynamic Time Warping) aplicado a esqueletos Body-25 del dataset 22ActionRecognitionTool.

## Descripción

Este proyecto implementa el algoritmo **QAQA (Quick Action Quality Assessment)** para evaluar la calidad de movimientos motores infantiles comparándolos contra templates de referencia.

### Características Principales

- **Evaluación DTW estándar**: Comparación clásica de secuencias usando Dynamic Time Warping
- **Evaluación Anomaly-Aware (QAQA-style)**: Pipeline completo que separa calidad de tracking de calidad motora
- **Detección de anomalías con DBSCAN**: Identifica frames con problemas de tracking automáticamente
- **Coeficiente de umbral adaptativo (t)**: Ajusta la tolerancia según la calidad del tracking
- **Visualizaciones completas**: Score matrix, timeline de errores, comparación de métricas

## QAQA-like Pipeline

El sistema implementa el pipeline descrito en "Skeleton-Based Action Quality Assessment with Anomaly-Aware DTW Optimization":

```
┌─────────────────────────────────────────────────────────────────┐
│                    QAQA Pipeline Flow                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  1. Load Skeleton Data                                          │
│     └── JSON (Body-25) → Keypoints (T, 25, 2)                  │
│                                                                 │
│  2. Normalize                                                   │
│     └── Body-center + Scale normalization                       │
│                                                                 │
│  3. Anomaly Detection (NUEVO)                                   │
│     ├── Compute acceleration per joint                          │
│     ├── DBSCAN clustering on accelerations                      │
│     ├── Count outliers (template vs test)                       │
│     └── Compute threshold coefficient (t)                       │
│                                                                 │
│  4. Feature Extraction                                          │
│     └── 17 biomechanical features (angles + orientations)       │
│                                                                 │
│  5. DTW Alignment + Scoring                                     │
│     ├── FastDTW with tolerance adjusted by t                    │
│     ├── Frame weights based on outlier status                   │
│     └── Weighted average score                                  │
│                                                                 │
│  6. Error Analysis                                              │
│     ├── Motor errors (real execution issues)                    │
│     ├── Tracking errors (skeleton corruption)                   │
│     └── Mixed errors                                            │
│                                                                 │
│  Output:                                                        │
│     ├── quality_score (0-100, anomaly-aware)                    │
│     ├── tracking_quality_score (0-1)                            │
│     ├── status: "normal" | "low_confidence" | "poor_tracking"   │
│     └── error_segments with type classification                 │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### Ventajas del modo Anomaly-Aware

1. **Separa tracking quality de motor quality**: No penaliza buenas ejecuciones por skeleton corrupto
2. **Ajuste automático de tolerancia**: Más permisivo cuando hay diferencia en calidad de tracking
3. **Clasificación de errores**: Distingue entre errores motores reales y problemas de tracking
4. **Indicador de confianza**: Status que indica si el score es interpretable

## Estructura del Proyecto

```
DTW-DIANA/
├── core/                        # Módulos principales
│   ├── __init__.py
│   ├── data_loader.py          # Carga de datos Body-25
│   ├── feature_extractor.py    # Extracción de features biomecánicas
│   ├── dtw_scorer.py           # DTW + Anomaly-Aware scorer
│   ├── anomaly_detector.py     # Detección de anomalías (QAQA-style) ⭐ NUEVO
│   ├── kinematic_features.py   # Features cinemáticas avanzadas
│   └── graph.py                # Definición del grafo Body-25
├── utils/                       # Utilidades
│   ├── __init__.py
│   └── visualization.py        # Visualización (incluye anomalías) ⭐ ACTUALIZADO
├── templates/                   # Templates de referencia
├── scripts/                     # Scripts de ejemplo
│   └── evaluate_sample.py      # Demo QAQA pipeline ⭐ ACTUALIZADO
├── data/                        # Datos (22ActionRecognitionTool)
├── config.py                   # Configuración (ANOMALY_CONFIG) ⭐ ACTUALIZADO
├── main.py                     # Script principal ⭐ ACTUALIZADO
├── requirements.txt
└── README.md
```

## Instalación

```bash
pip install -r requirements.txt
```

### Dependencias principales
- numpy
- pandas
- scikit-learn (DBSCAN)
- matplotlib
- tqdm

## Uso Rápido

### 1. Evaluación Estándar (DTW)

```bash
python main.py evaluate --test data/test.json --template data/template.json
```

### 2. Evaluación Anomaly-Aware (QAQA-style) ⭐ Recomendado

```bash
python main.py evaluate --test data/test.json --template data/template.json --anomaly-aware
```

### 3. Evaluación con Visualizaciones

```bash
python main.py evaluate --test data/test.json --template data/template.json --anomaly-aware --visualize
```

### 4. Evaluación por Lotes

```bash
python main.py batch --test-dir data/eval_raw/A/1/test --template data/template.json --anomaly-aware --output results.csv
```

### 5. Crear Template

```bash
python main.py create-template --source data/reference.json --output templates/action1.json
```

## Uso desde Python

```python
from main import evaluate_single

# Evaluación estándar
score, analysis = evaluate_single(
    test_path="data/test.json",
    template_path="data/template.json",
    anomaly_aware=False
)
print(f"Score: {score:.2f}/100")

# Evaluación Anomaly-Aware (recomendado)
score, analysis = evaluate_single(
    test_path="data/test.json",
    template_path="data/template.json",
    anomaly_aware=True
)

print(f"Quality Score: {analysis['quality_score']:.2f}/100")
print(f"Tracking Quality: {analysis['tracking_quality_score']:.2%}")
print(f"Status: {analysis['status']}")
print(f"Threshold coefficient (t): {analysis['threshold_coefficient_t']:.3f}")
print(f"Motor errors: {analysis['num_motor_errors']}")
print(f"Tracking errors: {analysis['num_tracking_errors']}")
```

## API del Módulo de Anomalías

```python
from core.anomaly_detector import detect_anomalies, compute_acceleration

# Detectar anomalías entre template y test
results = detect_anomalies(
    keypoints_template,  # (T1, 25, 2)
    keypoints_test,      # (T2, 25, 2)
    verbose=True
)

# Resultados disponibles:
print(f"Threshold coefficient (t): {results['t']}")
print(f"Tracking quality: {results['tracking_quality_score']}")
print(f"Status: {results['status']}")
print(f"Outliers template: {results['outlier_count_template']}")
print(f"Outliers test: {results['outlier_count_test']}")
print(f"Epsilon (DBSCAN): {results['epsilon_used']}")
```

## Configuración

En `config.py` se pueden ajustar los parámetros:

```python
# Detección de anomalías
ANOMALY_CONFIG = {
    "acceleration_step": 2,     # Paso para calcular aceleración
    "fps": 30,                  # Frames por segundo
    "dbscan_k": 4,              # k para k-distance
    "dbscan_min_samples": 5,    # Mínimo de muestras DBSCAN
    "tracking_quality_threshold": 0.5,  # Umbral para "low_confidence"
    "outlier_frame_weight": 0.5,        # Peso de frames outlier
}

# DTW
DTW_CONFIG = {
    "radius": 2,        # Radio FastDTW
    "tolerance": 0.2,   # Tolerancia base
}
```

## Interpretación de Resultados

### Status
- **`normal`**: Tracking de buena calidad, score es confiable
- **`low_confidence`**: Tracking degradado, score podría no reflejar calidad motora real
- **`poor_tracking`**: Tracking muy malo, score NO debe interpretarse como calidad motora

### Tipos de Error
- **Motor error**: Desviación real en la ejecución del movimiento
- **Tracking error**: Problema de detección de skeleton (jitter, oclusión)
- **Mixed error**: Combinación de ambos

### Threshold Coefficient (t)
- `t = 1.0`: No hay ajuste (tracking similar entre template y test)
- `t > 1.0`: Se aumenta tolerancia porque hay diferencia en calidad de tracking
- Típicamente `1.0 ≤ t ≤ 3.0`

## Scripts de Ejemplo

### evaluate_sample.py

```bash
# Comparación completa (estándar vs anomaly-aware)
python scripts/evaluate_sample.py

# Solo anomaly-aware
python scripts/evaluate_sample.py --mode anomaly-aware

# Con archivos específicos
python scripts/evaluate_sample.py --test data/test.json --template data/template.json

# Sin visualizaciones
python scripts/evaluate_sample.py --no-visualize
```

## Formato de Datos

### Input: JSON (OpenPose Body-25)

```json
{
  "data": [
    {
      "frame_index": 0,
      "skeleton": [
        {
          "pose": [x0, y0, x1, y1, ..., x24, y24],
          "score": [s0, s1, ..., s24]
        }
      ]
    }
  ],
  "label": "action_name",
  "label_index": 0
}

## QAQA + 22ActionRecognitionTool (CLI reproducible)

Desde `DTW-DIANA/`:

```bash
python scripts/run_qaqa_dhlab22.py \
  --data_root ../22ActionRecognitionTool/data \
  --age all \
  --acts all \
  --r 10 \
  --min_len 16 \
  --alpha 1.0 \
  --template_strategy auto \
  --topk 3 \
  --lift3d auto \
  --lift3d_model videopose3d \
  --lift3d_cache_dir artifacts/kp3d \
  --compare_2d_3d true \
  --gt_mode raw \
  --out_dir results/qaqa_dhlab22
```

Salida principal:
- `results/qaqa_dhlab22/samples_2d.csv`
- `results/qaqa_dhlab22/metrics_2d.csv`
- `results/qaqa_dhlab22/samples_3d.csv` (si `--compare_2d_3d true`)
- `results/qaqa_dhlab22/metrics_3d.csv` (si `--compare_2d_3d true`)
- `results/qaqa_dhlab22/compare_2d_vs_3d.md`
- `results/compare_template_strategies.md`
- `results/qaqa_dhlab22/schema.json`
- `results/qaqa_dhlab22/run_config.json`
- `artifacts/templates/{age}/{act}/medoid_template.json`
- `artifacts/templates/{age}/{act}/medoid_template.npy`
- `artifacts/templates/{age}/{act}/dba_template.json`
- `artifacts/templates/{age}/{act}/dba_template.npy`

Notas:
- `--lift3d on|auto` intenta lifting 3D; si falla, registra motivo y hace fallback a 2D por muestra.
- Los templates se construyen solo con split `train`, usando subset de mejor calidad (`label_index` máximo o top-quantile).
- Se implementan y comparan estrategias `medoid` y `dba` en `valid`, y `auto` selecciona la mejor por Spearman/MAE.
- Métricas reportadas por `(age,act)` y global: Spearman, MAE, RMAE, MSE.

### Etapa 1 (2D): templates + auditoria S2/S3

Para trabajar primero solo con keypoints 2D en `data/eval_raw`, generar templates y auditorias:

```bash
python scripts/build_templates_2d_dhlab22.py \
  --data_root data \
  --age all \
  --acts all \
  --topk 3 \
  --quality_quantile 0.75 \
  --max_quality_subset 60 \
  --medoid_max_time_len 96 \
  --dba_len 96 \
  --dba_iter 5 \
  --m2_pairs_per_group 20 \
  --feature_audit_samples_per_label 20 \
  --out_dir results/template_build_2d \
  --templates_dir artifacts/templates
```

Salidas de esta etapa:
- `artifacts/templates/{A|B|C}/{1..4}/medoid_template.{json,npy}`
- `artifacts/templates/{A|B|C}/{1..4}/dba_template.{json,npy}`
- `artifacts/templates/{A|B|C}/{1..4}/medoid_topk_templates.npy`
- `artifacts/templates/{A|B|C}/{1..4}/dba_topk_templates.npy`
- `artifacts/templates/{A|B|C}/{1..4}/template_overview.png`
- `results/template_build_2d/template_catalog.md`
- `results/template_build_2d/m2_anomaly_samples.csv`
- `results/template_build_2d/m3_feature_audit.md`
- `results/template_build_2d/plots/kdist_*.png`
- `results/template_build_2d/plots/t_distribution.png`
- `results/template_build_2d/plots/feature_hist_27d.png`

### Diferencias 2D vs 3D en features
- `theta`: en 2D se calculan ángulos en plano `xy`; en 3D se usan vectores completos `xyz`.
- `beta`:
  - `beta1,beta2` (orientación) en 2D usan heurística de orden izquierda/derecha en `x`.
  - en 3D se mantiene la misma codificación discreta `0.5π/1.5π` con coordenadas 3D.
- `gamma`: en 2D usa pares contralaterales proyectados en `xy`; en 3D usa segmentos en `xyz`.

### Lifting 3D (input y limitaciones)
- Entrada: `keypoints (T,J,2)` + `conf (T,J)` opcional.
- Salida: `keypoints (T,J,3)` cacheados en `artifacts/kp3d/{sample_id}.npy`.
- Backend `videopose3d`: usa `videopose3d_wrapper.py` si está disponible en el entorno.
- Backend `other`: usa un estimador temporal determinístico (no supervisado) como fallback.
- Si hay incompatibilidad de joints/dependencias/shapes, el pipeline registra la razón y hace fallback automático a 2D.
```

### Output: Análisis Completo

```python
{
    "quality_score": 85.5,           # Score anomaly-aware
    "quality_score_raw": 78.2,       # Score DTW sin ajuste
    "tracking_quality_score": 0.92,  # Calidad de tracking (0-1)
    "status": "normal",              # Estado de confianza
    "threshold_coefficient_t": 1.15, # Coeficiente de ajuste
    "num_motor_errors": 2,           # Errores motores detectados
    "num_tracking_errors": 1,        # Errores de tracking
    "errors": [...],                 # Lista detallada de errores
    "warping_path": [...],           # Alineamiento DTW
    "frame_scores": [...],           # Puntuación por frame
}
```

## Referencias

- **QAQA**: Quick Action Quality Assessment con Anomaly-Aware DTW Optimization
- **22ActionRecognitionTool**: Multi-view child motor development dataset
- **Body-25**: OpenPose skeleton format (25 keypoints)
- **FastDTW**: Linear time approximation of DTW
- **DBSCAN**: Density-Based Spatial Clustering for anomaly detection

## Licencia

MIT License

## Autores

Proyecto DIANA - Instituto Nacional de Salud del Niño San Borja
