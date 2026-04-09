# DTW-DIANA: Estado Completo del Proyecto

**Fecha de generación:** 2026-02-27
**Proyecto:** DIANA - Desarrollo Infantil Análisis y Evaluación
**Institución:** Instituto Nacional de Salud del Niño San Borja (INSNSB)

---

## 1. Descripción General

Sistema de evaluación de calidad de acciones motoras infantiles basado en **QAQA** (Quick Action Quality Assessment) con DTW Anomaly-Aware, adaptado al dataset **22ActionRecognitionTool** (DHLab, Yonsei University).

**Paper de referencia:** Fu et al., "Skeleton-Based Action Quality Assessment with Anomaly-Aware DTW Optimization for Intelligent Sports Education", *Sensors* 2025, 25, 7160.

---

## 2. Estructura de Archivos

```
DTW-DIANA/
├── config.py                           # Configuración central (DTW, scoring, DBSCAN, Body-25)
├── main.py                             # Entry point CLI (evaluate, batch, create-template)
├── requirements.txt                    # Dependencias: numpy, pandas, scipy, numba, matplotlib, tqdm, scikit-learn
├── README.md                           # Documentación principal del proyecto
├── PROJECT_STATUS.md                   # (este archivo)
│
├── qaqa_core/                          # Pipeline QAQA fiel al paper (27 features)
│   ├── __init__.py
│   ├── geometry.py                     # Primitivas geométricas (vec, angle, midpoint, safe_get)
│   ├── preprocess.py                   # Interpolación, suavizado, normalización root+scale
│   ├── features.py                     # 27 features del paper (theta, P, alpha, beta, gamma)
│   ├── anomaly.py                      # Detección de anomalías (aceleración, DBSCAN, coeficiente t)
│   ├── scoring.py                      # Scoring anomaly-aware del paper (Eq 12-14)
│   ├── dtw.py                          # DTW simple, ACDTW, QAQA multi-resolución (Alg 2-3)
│   ├── lifting.py                      # Lifting 2D→3D (VideoPose3D hook + heurístico)
│   └── template_builder.py             # Selección de templates: Medoid, DBA, Top-K
│
├── core/                               # Pipeline original (17 features, implementación alternativa)
│   ├── __init__.py
│   ├── data_loader.py                  # Carga JSONs Body-25, normalización centrada en Neck
│   ├── feature_extractor.py            # 17 features biomecánicas (ángulos + orientaciones)
│   ├── dtw_scorer.py                   # FastDTW + AnomalyAwareDTWScorer
│   ├── anomaly_detector.py             # Detección de anomalías (aceleración + DBSCAN)
│   ├── kinematic_features.py           # Features cinemáticas avanzadas con proxy torácico
│   └── graph.py                        # Topología Body-25 (matriz adyacencia 3-partita)
│
├── dhlab22/                            # Adapter del dataset 22ActionRecognitionTool
│   └── adapter.py                      # Carga datos (JSON raw o NPY splits), detección de schema
│
├── scripts/                            # Scripts de ejecución
│   ├── run_qaqa_dhlab22.py             # Pipeline QAQA completo: eval 2D/3D, métricas, ablation grid
│   ├── build_templates_2d_dhlab22.py   # Construcción de templates 2D + auditorías S2/S3
│   ├── evaluate_sample.py              # Demo evaluación individual
│   ├── visualize_combined.py           # Visualización combinada
│   ├── visualize_kinematic_features.py # Visualización de features cinemáticas
│   ├── visualize_keypoint_indices.py   # Visualización de índices de keypoints
│   └── visualize_colored_action.py     # Visualización de acción coloreada
│
├── utils/                              # Utilidades
│   ├── __init__.py
│   └── visualization.py                # Visualizaciones: heatmaps, warping paths, anomalías, gauges
│
├── Documentation/
│   └── IMPLEMENTACION_QAQA_2D_DETALLADA.md   # Documentación técnica profunda de la implementación
│
├── docs/
│   └── PROCESO_REPORTE_QAQA_DHLAB22.md       # Plan de reporte técnico alineado al paper
│
├── data/                               # Dataset 22ActionRecognitionTool
│   ├── README.md                       # README original del dataset (DHLab, Yonsei)
│   ├── INFORME_TECNICO_DIANA_TGDM.md  # Informe técnico del proyecto DIANA-TGDM (CTR-GCN)
│   ├── eval_raw/                       # Datos crudos por edad/acción/split
│   │   ├── {A,B,C}/
│   │   │   ├── {1,2,3,4}/
│   │   │   │   ├── train/*.json        # Samples de entrenamiento (Body-25 JSON)
│   │   │   │   ├── test/*.json         # Samples de test
│   │   │   │   ├── valid/*.json        # Samples de validación
│   │   │   │   ├── train_label.json    # Labels de train
│   │   │   │   ├── test_label.json     # Labels de test
│   │   │   │   └── valid_label.json    # Labels de validación
│   └── data_gen/                       # Scripts de generación de datos (del repo original)
│       ├── recognition_gendata.py
│       ├── recognition_gendata_multi.py
│       ├── multi_gendata_action.py
│       ├── evaluation_gendata.py
│       └── evaluation_gendata_multi.py
│
├── artifacts/                          # Artefactos generados
│   ├── templates/                      # Templates 2D generados (todas las edades/acciones)
│   │   ├── {A,B,C}/
│   │   │   └── {1,2,3,4}/
│   │   │       ├── medoid_template.json
│   │   │       ├── dba_template.json
│   │   │       ├── medoid_template.npy  (si generados)
│   │   │       ├── dba_template.npy     (si generados)
│   │   │       └── template_overview.png
│   └── templates_smoke/                # Templates de smoke test (A/1 solamente)
│       └── A/1/
│
├── results/                            # Resultados de experimentos
│   ├── compare_template_strategies.md  # Comparación Medoid vs DBA
│   ├── paper_extract_sensors_25_07160.txt  # Extracto del paper de referencia
│   ├── template_build_2d/              # Build completo de templates 2D
│   │   ├── schema.json
│   │   ├── template_catalog.csv
│   │   ├── template_catalog.md
│   │   ├── m2_anomaly_samples.csv
│   │   ├── m3_feature_audit.md
│   │   └── plots/                      # Gráficas k-dist por edad/acción
│   ├── qaqa_dhlab22_smoke/             # Smoke test QAQA (A/1 solamente)
│   │   ├── run_config.json
│   │   ├── schema.json
│   │   ├── samples_2d.csv
│   │   ├── metrics_2d.csv
│   │   └── compare_template_strategies.md
│   ├── template_build_2d_smoke/        # Smoke test de build de templates
│   │   ├── schema.json
│   │   ├── template_catalog.csv
│   │   ├── template_catalog.md
│   │   ├── m2_anomaly_samples.csv
│   │   └── m3_feature_audit.md
│   └── smoke_template_compare/
│       └── schema.json
│
└── .claude/
    └── settings.local.json
```

---

## 3. Módulos Implementados

### 3.1 `qaqa_core/` — Pipeline Principal (Fiel al Paper)

| Módulo | Descripción | Ecuaciones del Paper |
|--------|-------------|---------------------|
| `geometry.py` | Operaciones vectoriales: `vec`, `angle`, `norm`, `unit`, `midpoint`, `safe_get` | Base |
| `preprocess.py` | Interpolación de gaps (max 8 frames), suavizado (movavg/Savitzky-Golay), normalización root+scale con rotación de hombros | Sec 3.1 |
| `features.py` | **27 features** por frame: 11 `theta` (ángulos articulares), 4 `P` (distancias block-center), 4 `alpha` (ángulos limb-vs-spine), 4 `beta` (orientación discreta), 4 `gamma` (ángulos contralaterales) | Eq (6)-(8) |
| `anomaly.py` | Aceleración frame i/i+2, k-distance, epsilon por max-slope, DBSCAN outliers, coeficiente `t` discreto (bins: 1.0, 0.2, 0.15, 0.1) | Eq (1)-(5), Alg 1 |
| `scoring.py` | Score anomaly-aware: penalización por frame basada en `t` y diferencia relativa `q` | Eq (12)-(14) |
| `dtw.py` | DTW simple, ACDTW (penalización `C = 2*max(a,b)/(a+b)`), QAQA recursivo (coarsen + expand_windows) | Eq (9)-(11), Alg 2-3 |
| `lifting.py` | Lifting 2D→3D: cache en disco, hook VideoPose3D, fallback heurístico (profundidad temporal) | Extensión |
| `template_builder.py` | Selección de quality subset, medoid por DTW pairwise, DBA (Barycenter Averaging, Petitjean 2011), Top-K clustering | Extensión |

### 3.2 `core/` — Pipeline Alternativo

| Módulo | Descripción |
|--------|-------------|
| `data_loader.py` | Carga Body-25 JSON, extrae 15 joints esenciales, normalización centrada en Neck |
| `feature_extractor.py` | 17 features: 11 ángulos articulares + 4 ángulos de extremidades + 2 orientaciones |
| `dtw_scorer.py` | FastDTW multi-resolución con scoring de tolerancia. Incluye `AnomalyAwareDTWScorer` |
| `anomaly_detector.py` | Detección con aceleración central + DBSCAN + epsilon por k-distance elbow + coeficiente `t` continuo (1.0-3.0) |
| `kinematic_features.py` | Proxy torácico, body-center normalize, scale normalize, 11 ángulos con Thorax, limb-block centers, limb-vs-spine |
| `graph.py` | Topología Body-25: 25 nodos, matriz adyacencia 3-partita normalizada |

### 3.3 `dhlab22/` — Adapter del Dataset

| Módulo | Descripción |
|--------|-------------|
| `adapter.py` | Carga `eval_raw` JSON o tensors NPY. `detect_schema()` identifica formato. `load_samples()` unifica ambos formatos en `{id, keypoints, conf, label_index, label, meta}` |

---

## 4. Data Presente

### 4.1 Dataset `eval_raw/`

La data **SÍ está presente** en `data/eval_raw/` con la estructura completa:

- **3 grupos etarios:** A, B, C
- **4 acciones por grupo:** 1, 2, 3, 4
- **3 splits:** train, test, valid
- **Formato:** JSON Body-25 (OpenPose, 25 keypoints, 2D)
- **Labels:** `train_label.json`, `test_label.json`, `valid_label.json` por grupo

### 4.2 Acciones por grupo

| Grupo | Act | Descripción |
|-------|-----|------------|
| **A** | 1 | Subir escaleras una por una sin agarrarse |
| **A** | 2 | Bajar escaleras una por una sin agarrarse |
| **A** | 3 | Levantar brazos y lanzar pelota sobre la cabeza |
| **A** | 4 | Pararse en un pie por un segundo sin apoyo |
| **B** | 1 | Pararse en un pie por más de tres segundos |
| **B** | 2 | Saltar 2-3 pasos en un pie |
| **B** | 3 | Juntar pies y hacer un gran salto |
| **B** | 4 | Recibir una pelota grande con ambos brazos y pecho |
| **C** | 1 | Detener una pelota rodando con los pies |
| **C** | 2 | Rebotar una pelota en el piso una vez |
| **C** | 3 | Saltar sobre una cuerda atada debajo de las rodillas |
| **C** | 4 | Saltar la cuerda una vez |

### 4.3 Volumen de datos (train)

| Grupo | Act 1 | Act 2 | Act 3 | Act 4 |
|-------|-------|-------|-------|-------|
| **A** | 1,413 | 1,393 | 1,462 | 1,451 |
| **B** | 926 | 882 | 867 | 1,014 |
| **C** | 1,624 | 1,546 | 1,593 | 1,358 |

---

## 5. Artefactos Generados

### 5.1 Templates 2D (completos, 12 grupos)

Generados por `scripts/build_templates_2d_dhlab22.py` para las 12 combinaciones edad/acción.

Cada grupo tiene:
- `medoid_template.json` / `.npy` — Template por medoid (muestra más central del quality subset)
- `dba_template.json` / `.npy` — Template por DBA (DTW Barycenter Averaging)
- `medoid_topk_templates.npy` — Top-K medoid templates
- `dba_topk_templates.npy` — Top-K DBA templates
- `template_overview.png` — Visualización comparativa medoid vs DBA

### 5.2 Auditorías

**S2 - Anomaly Audit:**
- `results/template_build_2d/m2_anomaly_samples.csv` — Estadísticas de outliers por par template-sample
- Gráficas k-distance por grupo (`results/template_build_2d/plots/kdist_*.png`)

**S3 - Feature Audit:**
- `results/template_build_2d/m3_feature_audit.md` — 33,065 frames auditados, 27 features, 0 NaN, 0 Inf
- Histograma de 27 dimensiones

### 5.3 Resultados de Evaluación

**Smoke test QAQA (A/1 solamente):**
- Config: `r=5`, `min_len=12`, `alpha=1.0`, `template_strategy=medoid`, `topk=1`, `lift3d=off`
- Resultado: Spearman = 0.0088, MAE = 1.356, n = 201 samples
- Comparación estrategias: **DBA seleccionado** como default (Spearman: 0.413 vs 0.184 para medoid)

---

## 6. Resultados Preliminares

### 6.1 Comparación Medoid vs DBA (A/1, validación)

| Métrica | Medoid | DBA |
|---------|--------|-----|
| Spearman | 0.1845 | **0.4133** |
| MAE | 1.4944 | **1.4920** |
| RMAE | 0.7472 | **0.7460** |
| MSE | 2.9189 | **2.9089** |

**Decisión:** DBA es la estrategia por defecto.

### 6.2 Feature Audit Summary (27D, 2D)

- **33,065 frames** auditados en total
- **0 NaN, 0 Inf** — Features numéricamente estables
- `theta` (ángulos): rango esperado [0, π], distribuciones coherentes
- `P` (distancias): alta varianza (algunos outliers >100), indica frames con tracking pobre
- `beta` (orientación): valores discretos (π/2 o 3π/2), constante `beta_1=4.71` en todos los frames

---

## 7. Documentación Existente

| Archivo | Contenido |
|---------|-----------|
| `README.md` | Documentación principal del proyecto, pipeline, uso, API |
| `Documentation/IMPLEMENTACION_QAQA_2D_DETALLADA.md` | Explicación técnica profunda de toda la implementación |
| `docs/PROCESO_REPORTE_QAQA_DHLAB22.md` | Plan de reporte técnico alineado al paper (S1-S4, capítulos A-E) |
| `data/INFORME_TECNICO_DIANA_TGDM.md` | Informe técnico del proyecto DIANA-TGDM (CTR-GCN, accuracy 81.11%) |
| `data/README.md` | README original del dataset 22ActionRecognitionTool |
| `results/paper_extract_sensors_25_07160.txt` | Extracto del paper Sensors 2025, 25, 7160 |

---

## 8. Qué Falta por Ejecutar

### 8.1 Evaluación completa QAQA (todas las edades/acciones)

```bash
python scripts/run_qaqa_dhlab22.py \
  --data_root data \
  --age all --acts all \
  --r 10 --min_len 16 --alpha 1.0 \
  --template_mode medoid --topk 3 \
  --gt_mode raw \
  --out_dir results/qaqa_dhlab22_full
```

Solo se ejecutó el **smoke test** (A/1). Falta correr para las 12 combinaciones.

### 8.2 Comparación 2D vs 3D

```bash
python scripts/run_qaqa_dhlab22.py \
  --data_root data \
  --age all --acts all \
  --lift3d auto --lift3d_model videopose3d \
  --compare_2d_3d true \
  --out_dir results/qaqa_dhlab22_2d_vs_3d
```

No se ha ejecutado. Requiere `videopose3d_wrapper.py` para lifting real; sin él, usa fallback heurístico.

### 8.3 Ablation grid (radius y anomaly)

Se ejecutaría automáticamente con `run_qaqa_dhlab22.py` al final. Prueba `r` en {5, 10, 20} y `anomaly_on` en {true, false}.

### 8.4 Reporte final alineado al paper

Según `docs/PROCESO_REPORTE_QAQA_DHLAB22.md`, el reporte completo necesita:
- Capítulo B: Replicación S1-S4
- Capítulo C: Adaptación al dataset (GT mapping, template strategy)
- Capítulo D: Experimentos (métricas, baselines, ablation radius, sensibilidad bins t, case study)
- Capítulo E: 2D vs 3D

---

## 9. Dependencias

```
numpy>=1.21.0
pandas>=1.3.0
scipy>=1.7.0
numba>=0.54.0
matplotlib>=3.4.0
tqdm>=4.62.0
scikit-learn>=1.0.0
```

---

## 10. CLI de Referencia Rápida

```bash
# Instalar dependencias
pip install -r requirements.txt

# Build de templates 2D (todas las edades/acciones)
python scripts/build_templates_2d_dhlab22.py --data_root data --age all --acts all

# Evaluación QAQA completa
python scripts/run_qaqa_dhlab22.py --data_root data --age all --acts all --r 10

# Evaluación individual (legacy)
python main.py evaluate --test data/eval_raw/A/1/test/sample.json --template template.json --anomaly-aware

# Evaluación batch (legacy)
python main.py batch --test-dir data/eval_raw/A/1/test --template template.json --anomaly-aware --output results.csv
```
