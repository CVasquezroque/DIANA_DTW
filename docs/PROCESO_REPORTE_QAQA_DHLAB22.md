# Plan de Reporte Tecnico (Alineado al Paper Sensors 2025, 25, 7160)

Este documento reemplaza el plan anterior con un enfoque estricto de fidelidad al articulo:

- Fu et al., "Skeleton-Based Action Quality Assessment with Anomaly-Aware DTW Optimization...", Sensors 2025.
- Flujo del paper: S1 -> S2 -> S3 -> S4.
- Algoritmos clave: Algorithm 1, 2, 3.
- Ecuaciones clave: (1) a (19), especialmente (1)-(5), (6)-(14), (15)-(18), (19).

## 1. Enfoque correcto de planificacion

La planificacion debe separar tres capas:

1. Replicacion del metodo QAQA del paper (core).
2. Adaptacion al dataset 22ActionRecognitionTool (domain shift).
3. Extensiones de tu proyecto (templates medoid/DBA, 2D vs 3D, top-K).

Si no separas estas capas, el reporte mezcla decisiones propias con resultados del paper y pierde validez metodologica.

## 2. Matriz de fidelidad Paper -> Implementacion

| Bloque | Referencia paper | Pregunta de fidelidad | Evidencia obligatoria |
|---|---|---|---|
| S1 Data extraction | Sec 3.1 | El input representa 17 keypoints 3D equivalentes? Si no, como se adapta? | `schema.json`, tabla de mapeo joints, nota de desviaciones |
| S2 Anomaly | Sec 3.2, Eq (1)-(5), Alg 1 | Se implemento aceleracion i/i+2, DBSCAN con epsilon por k-dist y bins de t discretos? | `m2_anomaly_samples.csv`, curvas k-dist, distribucion de `t` |
| S3 Features | Sec 3.3, Eq (6)-(8), F=27D | Se construyen las 27 features con la semantica del paper? | `m3_feature_audit.md`, histogramas, NaN check |
| S4 QAQA | Sec 3.4, Alg 2-3, Eq (9)-(14) | Coarsen/projection/refinement + ExpandWindows + score final anomaly-aware? | `m4_qaqa_trace.md`, paths, tiempos |
| Metricas | Sec 4.1, Eq (15)-(18) | Se reportan SpCorr, MAE, RMAE, MSE con formulas compatibles? | `metrics_*.csv`, calculo reproducible |
| Complejidad | Sec 4.2, Eq (19) | Se verifica tendencia O(n) vs ACDTW/DTW en tiempo? | `m6_time_scaling.csv`, grafica longitud vs tiempo |

## 3. Estructura de reporte recomendada

## Capitulo A. Protocolo experimental

Debe fijar:

- Split exacto usado (`train/valid/test`).
- Semilla y configuracion (`run_config.json`).
- Definicion de gt_score (`raw` o `norm`).
- Regla de seleccion de templates.
- Parametros QAQA (`r`, `min_len`, `alpha`).
- Politica 2D/3D (`lift3d` y fallback).

Sin este capitulo, cualquier comparacion queda no reproducible.

## Capitulo B. Replicacion del metodo del paper (S1-S4)

Este capitulo no habla aun de medoid/DBA ni de decisiones de producto. Solo fidelidad al paper.

### B1. S1 Data extraction and processing (Sec 3.1)

Que mostrar:

- Como pasas de 22ActionRecognitionTool a secuencias temporales.
- Detectar C=2 o C=3 y explicar pipeline 2D->3D.
- Diferencia con paper: paper usa MMPose+VideoPose3D con 17 keypoints; tu dataset puede tener Body25.

Artifacts:

- `results/.../schema.json`
- `reports/mapping_body25_to_paper17.md`
- `artifacts/debug/sample_kp_before_after.npy`

Graficos:

- Longitud de secuencia por `age/act/split`.
- Proporcion de frames invalidos por muestra.

### B2. S2 Anomaly detection (Sec 3.2, Eq (1)-(5), Algorithm 1)

Que mostrar:

- Eq (1): aceleracion con frame `i` e `i+2`.
- Seleccion de 14 keypoints (o equivalencia justificada).
- Eq (2)-(3): k-distance y epsilon por max slope.
- Eq (4): conteo de outliers DBSCAN.
- Eq (5): bins discretos de `t`.

Artifacts:

- `results/.../m2_anomaly_per_sample.csv` con `eps_t, eps_s, outliers_t, outliers_s, ratio, t`.
- `reports/m2_anomaly_validation.md` con chequeos de bins.

Graficos:

- Curva k-dist con punto epsilon (3 ejemplos: bueno, medio, malo).
- Histograma de `t`.
- Outliers por accion.

### B3. S3 Action feature construction (Sec 3.3, Eq (6)-(8))

Que mostrar:

- 11 angulos `theta`.
- Bloques `P1..P4`.
- `alpha1..alpha4`.
- `beta1..beta4`.
- `gamma1..gamma4`.
- Confirmacion de `F` de 27 dimensiones.

Artifacts:

- `reports/m3_feature_definition.md` con tabla feature->formula->joints.
- `results/.../m3_feature_qc.csv` (NaN, min, max, std por feature).

Graficos:

- Heatmap temporal de `F(t)` por muestra.
- Distribucion por feature.

### B4. S4 QAQA scoring (Sec 3.4, Eq (9)-(14), Algorithm 2-3)

Que mostrar:

- Coarsening (Eq 9), recursion QAQA (Alg 2), ExpandWindows (Alg 3).
- ACDTW con penalizacion (Eq 10-11).
- Score final con `q`, `t` y reglas de Eq (12)-(14).

Artifacts:

- `reports/m4_qaqa_trace.md` con ejemplo frame a frame.
- `results/.../samples_*.csv` incluyendo `dtw_dist`, `n_path`, `t`.

Graficos:

- Visualizacion de path y banda de ventana.
- Matriz de similitud local (caso ejemplo).

## Capitulo C. Adaptacion al dataset 22ActionRecognitionTool

Aqui se reporta lo que NO esta en el paper original.

### C1. Ground truth mapping

- Definicion explicita: `gt_score = label_index` o normalizado.
- Justificacion de escala y efecto en MAE/RMAE.

### C2. Template strategy (extension propia)

Paper compara contra accion estandar, pero no define medoid/DBA para este dataset.
Por eso esta seccion debe marcarse como extension metodologica.

Estrategias:

- Template-MEDOID.
- Template-DBA.
- Top-K templates.

Decision:

- Seleccion por `valid` usando Spearman y MAE.
- Reporte: `results/compare_template_strategies.md`.

Artifacts:

- `artifacts/templates/{age}/{act}/medoid_template.{json,npy}`
- `artifacts/templates/{age}/{act}/dba_template.{json,npy}`

## Capitulo D. Experimentos (alineados a Sec 4 del paper)

## D1. Metricas (Eq 15-18)

Reportar por:

- Global.
- Por `age/act`.
- 95% CI opcional para Spearman (si lo implementas).

## D2. Baselines comparables

Minimo:

- DTW.
- ACDTW.
- QAQA sin anomaly.
- QAQA con anomaly.

## D3. Ablation radius (inspirado en Tables 4 y 5)

- Probar `r` en rejilla.
- Reportar precision y tiempo.
- Mostrar trade-off precision/latencia.

## D4. Sensibilidad de bins de `t` (inspirado en Table 6)

- Config original paper.
- Variante bins mas anchos.
- Variante bins mas estrechos.
- (Opcional) continuo `t = 1-ratio`.

Esto es clave porque el paper lo analiza explicitamente.

## D5. Case study (inspirado en Fig 7)

- Mostrar al menos 3 casos con clusters de aceleracion.
- Comparar score con y sin anomaly-aware.

## Capitulo E. 2D vs 3D (adaptacion obligatoria en tu proyecto)

Como el paper asume 3D robusto, debes dejar transparente:

- Cuando usaste 3D real vs lifting estimado.
- Tasa de fallback por muestra.
- Impacto en metricas.

Decision de default:

- 3D solo si mejora Spearman y MAE global, sin degradar mayoria de acciones.
- Si no, default 2D.

Reporte:

- `results/compare_2d_vs_3d.md`

## 4. Cronograma de avances (para presentaciones)

## Hito 1 (metodologia)

- Completar matriz de fidelidad S1-S4.
- Salida: `reports/fidelity_matrix.md`.

## Hito 2 (anomaly + QAQA core)

- Validar Eq (1)-(14) en casos controlados.
- Salida: `reports/core_validation.md`.

## Hito 3 (templates + validacion estrategia)

- MEDOID vs DBA en `valid`.
- Salida: `compare_template_strategies.md`.

## Hito 4 (evaluacion final + ablations)

- Baselines, radius, bins t, 2D vs 3D.
- Salida: paquete final de `results/` + figuras.

## 5. Lista de figuras obligatorias para un buen reporte

1. Diagrama del pipeline S1-S4 adaptado a tu dataset.
2. Curvas k-distance y seleccion de epsilon.
3. Distribucion de `t` y outliers por accion.
4. Ejemplo de `F(t)` (27D) en heatmap.
5. Path QAQA y ventana ExpandWindows.
6. Barras de Spearman/MAE por accion (baseline vs QAQA).
7. Ablation de `r`: precision vs tiempo.
8. Sensibilidad de bins de `t`.
9. MEDOID vs DBA en validacion.
10. 2D vs 3D (mejora/degradacion por accion).

## 6. Errores comunes que debes evitar en el reporte

1. Mezclar resultados de extension propia con "replicacion paper" sin marcar diferencia.
2. Reportar solo promedio global sin desglose por accion.
3. No documentar fallback de lifting 3D.
4. No fijar split/hyperparams identicos en comparaciones.
5. No incluir evidencia de que `t` cumple bins discretos del paper.
6. No incluir tiempos de ejecucion (el paper enfatiza complejidad/eficiencia).

## 7. Checklist final antes de cerrar el informe

1. Existe trazabilidad Paper -> Codigo -> Resultado.
2. Cada ecuacion/algoritmo relevante tiene evidencia de implementacion.
3. Hay comparacion con y sin anomaly-aware.
4. Hay ablation de radius y sensibilidad de `t`.
5. Hay comparacion MEDOID vs DBA en valid.
6. Hay comparacion 2D vs 3D con decision de modo default.
7. Todo se reproduce por CLI con config guardada.

---

Este plan esta centrado en la logica metodologica del paper y en como defender tecnicamente la adaptacion al dataset 22ActionRecognitionTool sin perder rigor.

