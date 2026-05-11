# Historia Tecnica del Proyecto DTW-DIANA

## 0. Proposito de este documento

Este documento reconstruye con mucho mas detalle que `CHANGELOG.md`:

- que problema cientifico intenta resolver el proyecto,
- como se relaciona con el articulo de referencia,
- que partes del metodo del paper ya se implementaron,
- que extensiones propias del proyecto se agregaron para el dataset DIANA / 22ActionRecognitionTool,
- que decisiones tecnicas se tomaron,
- que intentos no cerraron del todo,
- y en que etapa real se encuentra hoy el workspace.

No intenta ser un changelog corto. Su objetivo es dejar una memoria tecnica util para:

- tesis o defensa,
- continuidad de desarrollo,
- auditoria metodologica,
- y separacion entre replica del paper, adaptaciones al dominio y material de demo.

## 0.1 Fuentes usadas para esta reconstruccion

La reconstruccion se apoya en la evidencia presente hoy en el workspace:

- `paper.pdf`
- `results/paper_extract_sensors_25_07160.txt`
- `README.md`
- `PROJECT_STATUS.md`
- `Documentation/IMPLEMENTACION_QAQA_2D_DETALLADA.md`
- `docs/PROCESO_REPORTE_QAQA_DHLAB22.md`
- `core/`
- `qaqa_core/`
- `dhlab22/`
- `scripts/`
- `clinician_demo/`
- `results/`
- `artifacts/`

Nota metodologica:

- En este entorno no habia una utilidad lista para extraer texto directamente desde `paper.pdf`.
- Para contextualizar el articulo se uso el extracto ya guardado en `results/paper_extract_sensors_25_07160.txt`, que corresponde al mismo paper y esta presente en el workspace.

---

## 1. Que problema resuelve el articulo y por que este repo existe

El paper de referencia es:

- Fu et al., "Skeleton-Based Action Quality Assessment with Anomaly-Aware DTW Optimization for Intelligent Sports Education", Sensors 2025, 25, 7160.

La tesis central del articulo es que los metodos clasicos de AQA tienen dos problemas fuertes:

- los metodos supervisados dependen demasiado de etiquetas finas y de datasets muy curados,
- los metodos basados en DTW sufren por ruido, outliers y costo computacional en secuencias largas.

El paper propone una solucion no supervisada basada en esqueletos:

- detectar anomalias de tracking con aceleraciones y DBSCAN,
- transformar la accion en una secuencia de 27 features biomecanicas,
- comparar template y muestra con una variante rapida de DTW,
- y ajustar el score final usando un coeficiente `t` derivado de la diferencia de outliers.

En el articulo, la narrativa metodologica esta organizada como un pipeline de cuatro etapas:

1. `S1` Data extraction and processing.
2. `S2` Anomaly detection.
3. `S3` Action feature construction.
4. `S4` Final score computation via QAQA.

Los elementos clave del paper que este repo intenta reproducir o adaptar son:

- entrada basada en skeletons,
- keypoints 3D estandarizados,
- aceleracion usando frame `i` e `i+2`,
- DBSCAN con `epsilon` estimado por k-distance,
- coeficiente discreto `t`,
- vector de features `F` de 27 dimensiones,
- ACDTW + QAQA con `coarsening`, `projection` y `refinement`,
- metricas de evaluacion como Spearman, MAE, RMAE y MSE,
- y una narrativa de eficiencia que apunta a complejidad temporal lineal para QAQA.

Este repo existe porque ese metodo no podia aplicarse "tal cual" al problema DIANA:

- el paper usa un dataset propio de Qigong,
- el repo trabaja sobre `22ActionRecognitionTool`,
- el paper parte de keypoints 3D de 17 joints,
- el repo dispone principalmente de Body-25 2D en JSON,
- y la semantica motora del dataset infantil no es la misma que la de Qigong.

En otras palabras, DTW-DIANA no es solo una implementacion del paper. Es una replica adaptada, luego extendida, y finalmente reorientada hacia interpretabilidad clinica y defensa tecnica.

---

## 2. El domain shift real: lo que cambia al pasar del paper a DIANA

La principal tension tecnica del proyecto aparece desde el primer dia:

- el paper asume `17 keypoints 3D` obtenidos con una cadena tipo MMPose + VideoPose3D,
- este repo consume sobre todo `25 keypoints 2D` tipo Body-25 desde `data/eval_raw`,
- y la escala de etiquetas aqui es clinica / observacional, no una escala continua creada para Qigong.

Esto obliga a tomar varias decisiones de adaptacion.

### 2.1 Cambio de representacion corporal

El paper trabaja con 17 joints 3D estandarizados.

El repo trabaja con:

- `Body-25`,
- coordenadas 2D,
- y confianza por keypoint.

Por eso aparecen componentes como:

- `dhlab22/adapter.py`
- `qaqa_core.preprocess`
- `qaqa_core.lifting`

Su funcion no es menor: son la capa que traduce entre "lo que el paper necesita" y "lo que el dataset realmente entrega".

### 2.2 Cambio de dominio motor

El paper evalua subacciones de Qigong.

El repo evalua acciones infantiles agrupadas por edad:

- grupos `A`, `B`, `C`,
- cuatro acciones por grupo,
- con etiquetas de calidad discretas por muestra.

Esto fuerza dos tipos de extension:

- seleccion y construccion de templates por `age/action`,
- y, mas adelante, features mas especificas por accion para ganar interpretabilidad y estabilidad.

### 2.3 Cambio de estrategia de evaluacion

El paper discute scoring indirecto y metricas globales.

El repo necesitaba ademas:

- scripts reproducibles,
- artefactos visibles,
- reportes markdown,
- auditar errores de tracking,
- comparar estrategias de template,
- correr trabajos largos de medoid,
- y producir demos clinicas y tecnicas presentables.

Por eso el repo hoy tiene varias capas superpuestas, no una unica implementacion monolitica.

---

## 3. Vista general de la evolucion del proyecto

La historia tecnica real del repo puede leerse en seis fases.

## 3.1 Fase 0: incorporacion del contexto de datos y del problema

Evidencia principal:

- `data/README.md`
- `data/INFORME_TECNICO_DIANA_TGDM.md`

En esta fase se incorpora el contexto del dataset y del problema DIANA. Todavia no hay una replica paper-faithful fuerte, pero ya existe la base conceptual para trabajar con movimiento infantil, reconocimiento / evaluacion y esqueletos.

Esta fase es importante porque define dos condiciones que luego marcan todo el proyecto:

- se parte de un dataset ajeno al paper,
- y la solucion final debe ser interpretable para contexto clinico / academico, no solo numericamente valida.

## 3.2 Fase 1: baseline operativo legado con DTW y deteccion de anomalias

Evidencia principal:

- `core/data_loader.py`
- `core/feature_extractor.py`
- `core/dtw_scorer.py`
- `core/anomaly_detector.py`
- `core/kinematic_features.py`
- `utils/visualization.py`
- `main.py`
- `scripts/evaluate_sample.py`

Esta es la primera gran implementacion funcional del repo.

Lo que se construyo en esta fase:

- carga de secuencias Body-25 desde JSON,
- normalizacion centrada y por escala corporal,
- extraccion de features biomecanicas propias,
- alineamiento con DTW y FastDTW,
- una rama anomaly-aware anterior a la replica estricta del paper,
- visualizaciones de matrices de costo, path y segmentos problematicos,
- y una CLI usable para evaluar muestras individuales o lotes.

Esta capa no es aun la replica estricta del paper. Es mas bien un baseline ingenieril que resuelve:

- "como cargar los datos",
- "como comparar template vs test",
- "como visualizar donde falla la ejecucion",
- y "como separar algo de tracking quality vs motor quality".

Su importancia historica es enorme:

- dio una primera solucion usable,
- produjo utilidades de visualizacion muy valiosas,
- y preparo al repo para una replica metodologica mas fiel.

## 3.3 Fase 2: replica mas fiel del paper en `qaqa_core`

Evidencia principal:

- `qaqa_core/geometry.py`
- `qaqa_core/preprocess.py`
- `qaqa_core/features.py`
- `qaqa_core/anomaly.py`
- `qaqa_core/dtw.py`
- `qaqa_core/scoring.py`
- `qaqa_core/lifting.py`
- `dhlab22/adapter.py`

Aqui aparece la capa que intenta alinearse explicitamente con el paper.

Se implementa:

- un adapter del dataset,
- preprocesamiento 2D con interpolacion, suavizado y root/scale normalization,
- las 27 features del paper,
- la deteccion de anomalias por aceleracion y DBSCAN,
- ACDTW,
- la recursion QAQA con `coarse -> expand window -> refine`,
- y un modulo de scoring alineado con Eq. (12)-(14).

Esta etapa representa el paso de un baseline funcional a una replica metodologica.

Tambien deja abiertas dos tensiones que seguiran vivas despues:

- como adaptar una metodologia 3D a un dataset predominantemente 2D,
- y como interpretar correctamente la semantica del coeficiente `t`, que en el texto del paper presenta una logica dificil de reconciliar.

## 3.4 Fase 3: construccion sistematica de templates y auditorias

Evidencia principal:

- `scripts/build_templates_2d_dhlab22.py`
- `results/template_build_2d/template_catalog.md`
- `results/template_build_2d/m3_feature_audit.md`
- `results/compare_template_strategies.md`
- `PROJECT_STATUS.md`

En esta fase el proyecto deja de ser solo "codigo del metodo" y pasa a tener una base experimental reproducible.

Se construye:

- generacion de templates usando solo `train`,
- seleccion de subset de calidad,
- estrategia `medoid`,
- estrategia `DBA`,
- variantes `top-k`,
- auditoria de anomalias `S2`,
- auditoria de features `S3`,
- y resultados iniciales para comparar estrategias.

Datos concretos confirmados por los resultados actuales:

- se generaron templates 2D para las 12 combinaciones `A/B/C x 1..4`,
- el catalogo `results/template_build_2d/template_catalog.md` registra los `train_n`, `q_subset_n` y seeds usados,
- el audit de features cubre `33065` frames,
- la matriz de 27 features reporta `0 NaN` y `0 Inf`,
- y la comparacion `medoid vs DBA` en el smoke de `A/1` favorece a `DBA`.

La decision mas relevante de esta fase fue:

- usar `DBA` como estrategia por defecto de template, al menos en la evidencia de validacion disponible.

Sin embargo, esta misma fase muestra una senal de alerta:

- el smoke test QAQA sobre `A/1` da `Spearman = 0.0088`, `MAE = 1.356`, `n = 201`.

Eso sugiere que, aunque la infraestructura paper-like estaba ya armada, la adaptacion al dominio infantil no estaba cerrada en terminos de scoring global.

## 3.5 Fase 4: operacionalizacion de corridas medoid largas

Evidencia principal:

- `scripts/medoid_parts.py`
- `scripts/medoid_job.py`
- `Documentation/MEDOID_RUNBOOK.md`
- `scripts/analyze_medoid_time_len.py`
- `scripts/analyze_medoid_time_len_batch.py`
- `artifacts/medoid_full/`

Esta fase responde a una necesidad operativa real:

- el calculo de medoids por DTW pairwise sobre subsets grandes es caro,
- toma tiempo,
- y necesita un flujo resistente a interrupciones, reanudacion y analisis posterior.

Por eso se crean herramientas separadas para:

- `prepare`
- `run`
- `finalize`
- `status`

El resultado observable hoy es fuerte:

- existen 13 directorios en `artifacts/medoid_full/`,
- cubren `A1..C4`,
- y hay una carpeta `A1_maxlabel_recovered`, evidencia de recuperacion de corrida.

Esta fase no cambia mucho la teoria del metodo, pero cambia mucho la madurez del proyecto:

- pasa de prototipo a pipeline corrible en problemas grandes,
- deja logs y manifests,
- y habilita el reuso de artefactos en etapas posteriores.

## 3.6 Fase 5: workflow restringido por etapas, mas interpretable y mas auditable

Evidencia principal:

- `qaqa_core/action_feature_spec.py`
- `qaqa_core/pipeline_utils.py`
- `qaqa_core/stage1_review.py`
- `qaqa_core/stage2_anomaly_stage.py`
- `qaqa_core/stage4_alignment.py`
- `scripts/run_action_quality_stages.py`
- `scripts/plot_test_screening.py`
- `scripts/generate_workflow_template_videos.py`
- `results/action_quality_workflow_A/`
- `results/action_quality_workflow_B/`
- `results/action_quality_workflow_C/`

Esta es la fase mas importante para entender el estado actual del repo.

No reemplaza por completo la replica del paper. Pero si marca una reorientacion:

- de una replica general paper-like,
- hacia un workflow mas interpretable, auditable y presentable por accion.

### 3.6.1 Por que nace esta nueva rama

Los reviews de Stage 1 muestran el problema con bastante claridad.

Por ejemplo, en `results/action_quality_workflow_A/stage1/A1/review.md`:

- los bloques `P_1..P_4` muestran drift extremo de magnitud,
- el workflow concluye que no conviene reutilizar ciegamente toda la feature set 27D cruda para scoring.

El problema no era solo "hacerlo correr".

El problema era:

- entender que parte del paper era transferible al dominio,
- que parte estaba introduciendo ruido,
- y como producir salidas que un humano pudiera revisar.

### 3.6.2 Que hace cada etapa de la rama actual

`Stage 1`

- revisa artefactos `medoid_full`,
- conserva los top-3 medoids reales,
- y construye un template `DBA` agregado en coordenadas 2D normalizadas.

`Stage 2`

- ya no usa ciegamente un conjunto fijo generico,
- rankea joints informativos segun la accion,
- calcula aceleraciones,
- corre DBSCAN,
- y produce `anomaly_summary.json` y graficas por caso.

`Stage 3`

- abandona la dependencia exclusiva de las 27 features genericas,
- y construye matrices de features especificas por accion definidas en `qaqa_core/action_feature_spec.py`.

`Stage 4`

- usa DTW explicito con matrices de depuracion,
- escalado robusto por feature,
- discrepancia `q_k`,
- y un score final interpretado como:
- `adjusted_score = motor_alignment_score * t`

Este ultimo punto es crucial:

- en el workflow actual, `t` se usa como multiplicador de confianza de tracking,
- no como la formula exacta y literal del modulo `compute_score` paper-like.

Eso no es un detalle menor. Es una decision de diseno para resolver una tension del paper.

### 3.6.3 La tension mas delicada del paper: la semantica de `t`

El paper, segun el extracto guardado en `results/paper_extract_sensors_25_07160.txt`, plantea:

- una razon basada en diferencia de outliers,
- bins discretos para `t`,
- y una formula donde `q > 1` o `t = 1` lleva el score de frame a `0`.

Eso genera una tension conceptual:

- si `ratio = 0`, el paper asigna `t = 1`,
- pero en la Eq. (13) tambien aparece la condicion `t = 1 -> 0`,
- lo cual es dificil de interpretar como "sin penalizacion".

El repo detecto esta ambiguedad en dos lugares:

- `qaqa_core/anomaly.py` mantiene una implementacion paper-style,
- `qaqa_core/stage2_anomaly_stage.py` documenta explicitamente una nota de ambiguedad,
- y `qaqa_core/stage4_alignment.py` reinterpreta `t` como multiplicador de confianza.

Eso significa que hoy conviven dos lecturas de `t`:

- una replica mas literal del paper,
- y una reinterpretacion mas util para scoring clinico e interpretable.

### 3.6.4 Evidencia concreta del workflow actual

La cobertura actual de la rama `action_quality_workflow_*` es:

- grupo `A`: screening rapido de `749` muestras de test y `5` casos completos Stage 2-4,
- grupo `B`: screening rapido de `510` muestras de test y `5` casos completos Stage 2-4,
- grupo `C`: screening rapido de `759` muestras de test y `5` casos completos Stage 2-4.

Cada grupo tiene hoy:

- `4` acciones revisadas en Stage 1,
- `4` selecciones de template para visualizacion,
- `5` casos completos en Stage 2,
- `5` casos completos en Stage 3,
- `5` casos completos en Stage 4.

En total, esta rama produce:

- `15` casos validados con artefactos completos de stages 2-4.

Promedios observados sobre `validation_examples.json`:

- grupo `A`: `mean_t = 0.82`, `mean_adjusted_score = 0.2338`
- grupo `B`: `mean_t = 0.47`, `mean_adjusted_score = 0.0360`
- grupo `C`: `mean_t = 1.00`, `mean_adjusted_score = 0.3054`

Casos con `t < 1` detectados:

- `A2_A185_GMS_2_3_3`
- `B1_B068_GMS_1_4_3`
- `B2_B028_GMS_2_2_2`
- `B4_B030_GMS_4_4_3`

Esto sugiere algo importante:

- la rama actual ya esta siendo usada para inspeccion cualitativa y no solo para scoring global,
- y el comportamiento de tracking / anomalias parece diferenciar bastante entre grupos etarios.

## 3.7 Fase 6: empaquetado clinico y defensa tecnica

Evidencia principal:

- `clinician_demo/common.py`
- `clinician_demo/build_clinician_package.py`
- `clinician_demo/build_presentation_html.py`
- `results/clinician_demo/`
- `results/clinician_demo_technical/`
- `results/clinician_demo_smoke_A/`

Esta fase representa la madurez comunicacional del proyecto.

Ya no se trata solo de:

- correr un algoritmo,
- obtener un score,
- o guardar matrices.

Ahora tambien se produce:

- video de pose,
- comparacion con referencia,
- senales biomecanicas enfocadas,
- paneles listos para presentar,
- resumentes en lenguaje cercano a clinica o defensa tecnica.

Cobertura observable hoy:

- `results/clinician_demo`: `9` casos,
- `results/clinician_demo_technical`: `12` casos,
- `results/clinician_demo_smoke_A`: `3` casos.

Esta capa convierte el pipeline en un producto demostrable y explica por que el repo contiene tanto material audiovisual y HTML.

---

## 4. Inventario detallado de lo implementado hoy

## 4.1 Capa de datos y adaptacion

### `dhlab22/adapter.py`

Rol:

- cargar muestras desde JSON raw o splits preprocesados,
- detectar schema,
- unificar salida para el resto del pipeline.

Importancia:

- sin esta pieza no se podria mantener un flujo consistente entre experiments, templates y demos.

### `data/eval_raw`

Rol:

- fuente primaria de secuencias Body-25 2D.

Estado:

- esta fuera de Git por peso,
- pero el repo ya la utiliza como base de casi todos los resultados.

## 4.2 Capa legacy `core/`

### `core/data_loader.py`

- carga Body-25,
- parsea frames,
- y entrega secuencias estructuradas.

### `core/feature_extractor.py`

- genera una primera familia de features biomecanicas,
- mas ligada a una solucion baseline que a la replica exacta del paper.

### `core/dtw_scorer.py`

- implementa DTW, FastDTW y un scorer anomaly-aware previo o paralelo a la replica `qaqa_core`.

### `core/anomaly_detector.py`

- contiene logica de aceleracion, k-distance, DBSCAN y coeficiente de ajuste.

### `core/kinematic_features.py`

- agrega features biomecanicas mas ricas y utiles para inspeccion.

### `utils/visualization.py`

- permite mirar:
- warping paths,
- timelines de error,
- score matrices,
- y artefactos de depuracion.

Valor historico de esta capa:

- dio la primera herramienta usable,
- y muchas de sus ideas de visualizacion sobreviven indirectamente en etapas posteriores.

## 4.3 Capa paper-faithful `qaqa_core/`

### `geometry.py`

- primitivas geometricas seguras.

### `preprocess.py`

- interpolacion,
- suavizado,
- normalizacion,
- alineamiento de hombros.

### `features.py`

- implementacion de las `27` features paper-style.

### `anomaly.py`

- aceleracion con `i` e `i+2`,
- k-distance,
- seleccion de `epsilon`,
- DBSCAN,
- y coeficiente `t`.

### `dtw.py`

- `dtw_simple`,
- `acdtw`,
- recursion `qaqa`,
- `expand_windows`.

### `scoring.py`

- scoring anomaly-aware siguiendo la estructura de Eq. (12)-(14).

### `lifting.py`

- hook para lifting 2D -> 3D,
- con fallback heuristico.

### `template_builder.py`

- quality subset,
- medoid top-k,
- DBA barycenter,
- resampling temporal.

Valor de esta capa:

- es la replica mas cercana al paper dentro del repo,
- y la base sobre la que se construyeron las auditorias iniciales.

## 4.4 Capa de templates y evaluacion paper-like

### `scripts/build_templates_2d_dhlab22.py`

- construye templates completos por grupo/accion,
- guarda catalogos y auditorias,
- y materializa la capa experimental de S1-S3.

### `scripts/run_qaqa_dhlab22.py`

- ejecuta evaluacion sobre splits,
- compara `DTW`, `ACDTW` y `QAQA`,
- integra `t`,
- y produce metricas tipo paper.

Valor:

- esta es la rama que intenta responder "si aplico QAQA al dataset infantil, que tan bien funciona en terminos de metricas globales".

## 4.5 Capa de workflows por etapas

### `qaqa_core/action_feature_spec.py`

Este archivo marca un cambio conceptual muy fuerte:

- deja de tratar todas las acciones con la misma semantica 27D generica,
- y define features con significado biomecanico por accion.

Dimensionalidad actual:

- accion `1`: `7` features
- accion `2`: `7` features
- accion `3`: `7` features
- accion `4`: `8` features

Esto es una extension del proyecto, no una replica literal del paper.

La motivacion fue doble:

- mejorar estabilidad numerica,
- y poder explicar cada discrepancia con lenguaje motor interpretable.

### `stage1_review.py`

- encapsula la lectura critica de `medoid_full`.

### `stage2_anomaly_stage.py`

- selecciona joints informativos,
- corre anomalias por caso,
- deja notas explicitas sobre ambiguedades del paper.

### `stage4_alignment.py`

- guarda matrices y paths,
- resume discrepancias principales,
- produce video sincronizado `template_test_comparison.mp4`.

Valor:

- esta capa es la mas adecuada hoy para auditoria humana y trazabilidad por caso.

## 4.6 Capa clinica / presentacional

### `clinician_demo/common.py`

- utilidades comunes para pose, DTW, bundles interpretables y render.

### `clinician_demo/build_clinician_package.py`

- selecciona casos,
- calcula metricas respecto a referencias,
- renderiza paneles, videos y markdown de resumen.

### `clinician_demo/build_presentation_html.py`

- convierte un package en una presentacion HTML unica.

Valor:

- convierte el repo en algo que no solo investiga, sino que comunica.

---

## 5. Que se intento exactamente y que se aprendio en cada frente

## 5.1 Se intento trasladar el paper a 2D

Problema:

- el paper esta planteado sobre 3D de 17 joints,
- el dataset de trabajo vive en 2D Body-25.

Respuesta implementada:

- adaptacion de preprocessing,
- mapeo de joints,
- hook de lifting 2D -> 3D,
- fallback heuristico,
- y una primera etapa fuerte de trabajo enteramente en 2D.

Aprendizaje:

- el pipeline puede ejecutarse en 2D,
- pero la fidelidad metodologica al paper se vuelve parcial y hay que documentarla como tal.

## 5.2 Se intento usar las 27 features del paper como columna vertebral universal

Problema:

- las 27 features eran la representacion mas fiel al paper,
- pero no todas se comportaron establemente en este dominio.

Respuesta implementada:

- auditoria numerica de features,
- histograma por dimension,
- revisiones por Stage 1,
- y deteccion de drift fuerte en los bloques `P` en algunos casos, sobre todo en `A1`.

Aprendizaje:

- las 27D sirven para replica y para template building,
- pero no necesariamente son la mejor base unica para todo scoring interpretable en este dataset.

## 5.3 Se intento definir una estrategia de template robusta

Problema:

- el paper habla de accion estandar, pero el dataset infantil no entrega un template unico natural.

Respuesta implementada:

- medoid,
- DBA,
- top-k,
- subset de maxima calidad,
- y comparativa en validacion.

Resultado observable:

- `DBA` supera a `medoid` en la validacion disponible para `A/1`.

Aprendizaje:

- un template sintetico de consenso parece mas estable que elegir una unica muestra real como referencia.

## 5.4 Se intento correr medoid a escala real

Problema:

- pairwise DTW sobre subsets de entrenamiento grandes se vuelve pesado.

Respuesta implementada:

- pipeline `prepare/run/finalize/status`,
- logs,
- manifests,
- analisis de longitud-tiempo,
- recuperacion de corridas.

Aprendizaje:

- la parte operacional del proyecto era un problema por si misma,
- y quedo razonablemente resuelta.

## 5.5 Se intento usar la lectura literal del scoring del paper

Problema:

- la semantica de `t` en el paper no es transparente,
- especialmente cuando `ratio = 0` y a la vez la regla de score parece anular el frame si `t = 1`.

Respuesta implementada:

- una rama paper-style se mantuvo en `qaqa_core/scoring.py`,
- pero la rama de workflow actual reinterpreta `t` como confianza de tracking multiplicativa.

Aprendizaje:

- el repo ya reconoce que aqui hay una ambiguedad metodologica real,
- y todavia no existe una unificacion final entre replica estricta y scoring clinicamente interpretable.

## 5.6 Se intento convertir el proyecto en algo explicable a humanos

Problema:

- un score solo, sin trazabilidad, sirve poco para defensa y poco para clinica.

Respuesta implementada:

- workflows por etapas,
- matrices debug,
- selected joints,
- top discrepant features,
- videos comparativos sincronizados,
- paquetes clinicos y tecnicos.

Aprendizaje:

- esta rama probablemente es la mas transferible a presentaciones reales y uso practico,
- aunque ya no sea la replica mas pura del paper.

---

## 6. Donde hay fidelidad al paper y donde ya hay extension propia

## 6.1 Alta fidelidad

- pipeline conceptual `S1 -> S2 -> S3 -> S4`
- aceleracion basada en `i` y `i+2`
- DBSCAN con `epsilon` por k-distance
- bins discretos para `t`
- vector 27D de features en la rama paper-like
- ACDTW
- recursion QAQA con coarsening y expansion de ventanas
- metricas Spearman / MAE / RMAE / MSE en la rama de evaluacion

## 6.2 Adaptacion necesaria al dominio

- Body-25 en vez de 17 joints nativos del paper
- 2D como input principal
- lifting 2D -> 3D no consolidado como default
- templates por edad/accion
- subset de maxima calidad usando `label_index`
- templates medoid / DBA / top-k

## 6.3 Extension propia importante

- `action_feature_spec.py` con features especificas por accion
- workflows `action_quality_workflow_A/B/C`
- reinterpretacion operacional de `t` como tracking confidence multiplier
- videos de template y comparacion frame-aligned
- paquetes `clinician_demo` y `clinician_demo_technical`

La conclusion aqui es clara:

- el repo ya no es solo una replica del paper,
- y tampoco es solo un baseline previo.

Hoy es una plataforma hibrida con tres capas:

- baseline legado,
- replica paper-like,
- y extension interpretable orientada a validacion y demo.

---

## 7. Estado actual real del proyecto

Si se mira todo el workspace, el proyecto no esta "recien replicando el paper". Tampoco esta "terminado".

La etapa real actual puede describirse asi:

- la infraestructura de datos, templates y workflows ya existe,
- la replica paper-like 2D esta implementada,
- los jobs pesados de template centrality ya fueron operados,
- la rama por etapas ya produce casos auditables y materiales visuales,
- y la capa de demos clinicas ya esta funcional.

Pero todavia falta cerrar una unificacion metodologica y experimental.

## 7.1 Lo que ya esta suficientemente consolidado

- carga y adaptacion del dataset
- preprocesamiento estable
- templates 2D para las 12 combinaciones edad/accion
- auditoria S3 con 27 features sin NaN/Inf
- comparativa inicial medoid vs DBA
- infraestructura de medoid_full
- workflows por etapas en A, B y C
- demos clinicas y tecnicas empaquetadas
- repositorio Git inicializado y documentado

## 7.2 Lo que esta parcialmente resuelto

- scoring global paper-like sobre el dominio infantil
- interpretacion final de `t`
- uso de 3D real versus 2D adaptado
- definicion de la rama final "oficial" del proyecto
- consolidacion de rutas de artefactos (`templates` vs `templates_0203`, etc.)

## 7.3 Lo que sigue abierto

- evaluacion completa de QAQA sobre las 12 combinaciones con una conclusion final defendible
- comparacion sistematica 2D vs 3D
- analisis de sensibilidad de bins de `t`
- benchmark de complejidad / tiempo alineado con la narrativa O(n) del paper
- decision sobre si la salida final debe priorizar replica del paper o interpretabilidad clinica
- un reporte maestro que una resultados, limitaciones y conclusiones

---

## 8. Interpretacion honesta de en que etapa estamos ahora

La mejor forma de decirlo sin exagerar ni minimizar es esta:

El proyecto ya paso la etapa de "idea" y la etapa de "primer prototipo".

Tambien ya paso la etapa de "replica inicial del paper".

Hoy esta en una etapa de:

- consolidacion metodologica,
- comparacion entre variantes,
- refinamiento de interpretabilidad,
- y preparacion de narrativa final para reporte / defensa.

Mas precisamente:

- la rama `core/` representa el baseline inicial funcional,
- la rama `qaqa_core/ + build_templates_2d + run_qaqa_dhlab22` representa la replica QAQA 2D mas cercana al paper,
- la rama `action_quality_workflow_*` representa la solucion mas auditada y explicable del estado actual,
- y `clinician_demo/` representa la capa de empaquetado y comunicacion.

Si hubiera que resumir la situacion en una sola frase:

El proyecto ya implemento casi todas las piezas importantes del paper y varias extensiones propias, pero todavia esta cerrando cual de esas ramas sera la version final metodologicamente defendible y operacionalmente mas util.

---

## 9. Recomendacion de lectura del repo para continuidad

Si alguien tuviera que continuar este proyecto desde cero, el orden mas util no seria cronologico puro, sino este:

1. `README.md`
2. `PROJECT_STATUS.md`
3. `Documentation/IMPLEMENTACION_QAQA_2D_DETALLADA.md`
4. `docs/PROCESO_REPORTE_QAQA_DHLAB22.md`
5. `dhlab22/adapter.py`
6. `qaqa_core/`
7. `scripts/build_templates_2d_dhlab22.py`
8. `scripts/run_qaqa_dhlab22.py`
9. `scripts/medoid_parts.py` y `scripts/medoid_job.py`
10. `results/action_quality_workflow_A/index.md`
11. `results/action_quality_workflow_B/index.md`
12. `results/action_quality_workflow_C/index.md`
13. `clinician_demo/README.md`
14. `results/clinician_demo/index.md`
15. `results/clinician_demo_technical/index.md`

Ese recorrido deja ver claramente:

- la teoria,
- la implementacion,
- la evidencia experimental,
- la reinterpretacion por etapas,
- y la capa final de presentacion.

---

## 10. Conclusiones tecnicas

### 10.1 Lo mas valioso que ya tiene este repo

- una replica razonablemente profunda del paper,
- una adaptacion funcional al dominio infantil,
- una infraestructura operativa para templates y medoids,
- y una capa fuerte de interpretabilidad y demo.

### 10.2 Lo mas delicado que aun requiere cierre

- decidir la lectura final de `t`,
- decidir la rama final del scoring,
- y respaldar esa decision con metricas mas completas que el smoke actual.

### 10.3 La lectura correcta del estado actual

No estamos frente a un repo vacio ni frente a una simple prueba de concepto.

Tampoco estamos frente a una replica final cerrada con evidencia completa.

Estamos frente a un proyecto ya muy avanzado, con varias capas resueltas, donde el trabajo pendiente es menos "implementar desde cero" y mas:

- consolidar,
- escoger,
- comparar,
- y reportar con honestidad metodologica.
