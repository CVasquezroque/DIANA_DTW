# CHANGELOG

Todos los cambios relevantes de este repositorio se documentan aqui.

Nota importante:
- El control de versiones formal con Git comienza el 2026-04-08.
- Todo lo anterior a esa fecha es una reconstruccion aproximada hecha a partir de `PROJECT_STATUS.md`, documentacion existente, artefactos presentes y fechas de modificacion de archivos.
- La fecha declarada dentro de `PROJECT_STATUS.md` es `2026-02-27`, aunque el archivo actual fue modificado el `2026-03-02`.
- Cuando una entrada dice `Confirmado`, el dato aparece explicitamente en documentos o artefactos. Cuando dice `Aproximado`, se infiere sobre todo por timestamps y contenido observado.
- Para una narrativa mucho mas detallada del proyecto, ver `Documentation/HISTORIA_TECNICA_DEL_PROYECTO.md`.

## 2026-04-08

- `Confirmado.` Se inicializa Git localmente en esta carpeta con rama `main`.
- `Confirmado.` Se crea este `CHANGELOG.md` para conservar una linea de tiempo pre-Git y abrir el registro formal de cambios a partir de hoy.
- `Observado.` El estado actual del repositorio ya excede lo reportado en `PROJECT_STATUS.md`: existen workflows restringidos por etapas en `results/action_quality_workflow_A`, `results/action_quality_workflow_B` y `results/action_quality_workflow_C`; tambien existen paquetes de presentacion en `results/clinician_demo`, `results/clinician_demo_technical` y `results/clinician_demo_smoke_A`.
- `Observado.` El script `clinician_demo/build_clinician_package.py` aparece actualizado este mismo dia, lo que sugiere trabajo reciente sobre el empaquetado de demos clinicas.

## 2026-04-06

- `Aproximado.` Se agregan utilidades para el workflow por etapas: `scripts/run_action_quality_stages.py`, `scripts/plot_test_screening.py` y `scripts/generate_workflow_template_videos.py`.
- `Observado.` Estas piezas soportan screening rapido de test, seleccion de casos representativos, alineamiento DTW por etapas y generacion de videos de templates dentro de los workflows `action_quality_workflow_*`.

## 2026-03-23

- `Aproximado.` Se modulariza un pipeline restringido por etapas en `qaqa_core` con `pipeline_utils.py`, `action_feature_spec.py`, `stage1_review.py`, `stage2_anomaly_stage.py` y `stage4_alignment.py`.
- `Observado.` Los resultados actuales muestran ejecuciones para los grupos etarios `A`, `B` y `C`, con seleccion deterministica de cinco casos por workflow y salidas de depuracion en Stage 1-4.

## 2026-03-19

- `Aproximado.` Se crea la carpeta `clinician_demo/` con utilidades compartidas, wrappers `bat/sh`, generacion HTML y documentacion para demos clinicas y tecnicas.
- `Aproximado.` Se genera `results.zip`, probablemente como empaquetado de resultados para intercambio o respaldo.

## 2026-03-15 a 2026-03-17

- `Aproximado.` Se incorporan herramientas de corrida larga para medoid: `scripts/medoid_job.py`, `scripts/medoid_parts.py` y `Documentation/MEDOID_RUNBOOK.md`.
- `Aproximado.` Se generan corridas `medoid_full` para las 12 combinaciones `(A|B|C) x (1..4)`, con logs como `results/medoid_full_A1_maxlabel.log` hasta `results/medoid_full_C4_maxlabel.log`.
- `Aproximado.` Se agregan analisis de costo temporal y longitud con `scripts/analyze_medoid_time_len.py` y `scripts/analyze_medoid_time_len_batch.py`.
- `Observado.` Hoy existen artefactos persistidos en `artifacts/medoid_full/` para `A1` a `C4`, incluyendo una carpeta `A1_maxlabel_recovered`, lo que sugiere recuperacion de una corrida previa.

## 2026-03-11 a 2026-03-13

- `Aproximado.` Se documenta y monitorea el progreso parcial de la corrida medoid de `A1` con `results/medoid_A1_partial_progress.json` y `results/medoid_A1_partial_progress.md`.
- `Aproximado.` Se agrega `scripts/generate_progress_videos.py` para material audiovisual de avance.
- `Aproximado.` `requirements.txt` se actualiza el `2026-03-11`.

## 2026-03-02 a 2026-03-03

- `Confirmado.` Se consolida la adaptacion QAQA 2D al dataset DHLab22 con nueva documentacion central: `README.md`, `Documentation/IMPLEMENTACION_QAQA_2D_DETALLADA.md`, `docs/PROCESO_REPORTE_QAQA_DHLAB22.md` y `PROJECT_STATUS.md`.
- `Aproximado.` Se agregan `scripts/run_qaqa_dhlab22.py`, `qaqa_core/template_builder.py` y `scripts/build_templates_2d_dhlab22.py`.
- `Confirmado.` Se registran resultados y comparativas en `results/compare_template_strategies.md`, `results/qaqa_dhlab22_smoke/` y `results/template_build_2d*`.
- `Confirmado por PROJECT_STATUS.md.` Para la fecha de generacion `2026-02-27`, el proyecto ya reportaba:
- templates 2D completos para las 12 combinaciones edad/accion,
- auditorias S2 y S3,
- smoke test QAQA para `A/1`,
- decision de usar `DBA` como estrategia por defecto frente a `medoid`.
- `Observado.` El estado actual no contiene `artifacts/templates/` como lo describe `PROJECT_STATUS.md`; en su lugar existen `artifacts/templates_0203/` y `artifacts/templates_smoke/`. Esto sugiere reubicacion o versionado manual de artefactos fuera de Git.

## 2026-02-26 a 2026-02-27

- `Aproximado.` Se crea `dhlab22/adapter.py` y nace `qaqa_core/` con `geometry.py`, `preprocess.py`, `features.py`, `dtw.py`, `scoring.py`, `lifting.py`, `anomaly.py` y `__init__.py`.
- `Confirmado.` Esta capa corresponde a la adaptacion mas fiel al paper QAQA descrita luego en `PROJECT_STATUS.md`.

## 2026-02-23

- `Aproximado.` Se agregan los paquetes `data/A_skel.zip`, `data/B_skel.zip` y `data/C_skel.zip`, probablemente como respaldo o importacion del dataset esqueletico.

## 2026-02-04

- `Aproximado.` Se integran piezas del pipeline legacy anomaly-aware en `config.py`, `core/anomaly_detector.py`, `core/dtw_scorer.py`, `main.py`, `scripts/evaluate_sample.py` y `utils/visualization.py`.
- `Observado.` Esta fecha parece marcar la consolidacion de una CLI mas utilizable para evaluacion individual, batch y visualizacion.

## 2026-01-27

- `Aproximado.` Se construye la base del proyecto con `core/`, `utils/`, visualizadores y ejemplos multimedia.
- `Aproximado.` Aparecen `core/data_loader.py`, `core/feature_extractor.py`, `core/graph.py`, `core/kinematic_features.py` y scripts de visualizacion de keypoints, features y acciones coloreadas.
- `Observado.` Los archivos de video bajo `scripts/` y `action_clip.gif` sugieren una etapa temprana centrada en exploracion visual y validacion de features biomecanicas.

## 2025-12-22

- `Aproximado.` Se incorporan documentos base del dataset y del contexto tecnico del proyecto: `data/README.md` y `data/INFORME_TECNICO_DIANA_TGDM.md`.

## Estado base reconstruido al iniciar Git

- El repositorio contiene codigo fuente para dos lineas principales: un pipeline legacy en `core/` y una implementacion QAQA mas fiel al paper en `qaqa_core/`.
- Existen datos y artefactos suficientes para reproducir templates, smoke tests, corridas medoid largas, workflows restringidos de cuatro etapas y demos clinicas.
- No existe historial Git previo a este archivo; cualquier cronologia anterior debe leerse como referencia operacional y no como verdad forense exacta.
