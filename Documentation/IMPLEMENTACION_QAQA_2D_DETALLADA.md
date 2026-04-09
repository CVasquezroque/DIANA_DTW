# QAQA 2D Implementation Deep Dive (DTW-DIANA)

## 0. Purpose of this document

This document explains in maximum technical detail what was implemented, why each decision was made, which equations/algorithms from the paper are used, where in code each step lives, and what can be improved next.

Scope: QAQA pipeline adapted to 22ActionRecognitionTool data in `data/eval_raw` (2D keypoints), with template generation (Medoid, DBA, Top-K), anomaly auditing (S2), feature auditing (S3), and runnable CLI outputs.

---

## 1. High-level architecture

## 1.1 Data flow

1. Load samples by `(age, act, split)` from `eval_raw` JSON or split tensors.
2. Preprocess keypoints 2D:
   - interpolate short gaps
   - smooth temporal jitter
   - normalize root/scale
   - shoulder alignment rotation (2D)
3. Extract per-frame feature vector `F(t) in R^27`.
4. Build templates from `train` only:
   - quality subset selection
   - Medoid
   - DBA
   - Top-K
5. Audit anomaly module (S2):
   - acceleration sequence
   - k-distance curve
   - epsilon selection
   - DBSCAN outliers
   - discrete threshold coefficient `t`
6. Audit feature module (S3):
   - NaN/Inf checks
   - per-dimension stats
   - feature histograms
7. Persist artifacts and markdown/csv reports.

---

## 1.2 Main files and responsibility map

- Dataset adapter:
  - `dhlab22/adapter.py`
- Geometry + preprocessing:
  - `qaqa_core/geometry.py`
  - `qaqa_core/preprocess.py`
- Feature construction (27D):
  - `qaqa_core/features.py`
- Anomaly module:
  - `qaqa_core/anomaly.py`
- DTW family:
  - `qaqa_core/dtw.py`
- Template builders:
  - `qaqa_core/template_builder.py`
- 2D template + S2/S3 audit runner:
  - `scripts/build_templates_2d_dhlab22.py`
- End-to-end QAQA runner:
  - `scripts/run_qaqa_dhlab22.py`

---

## 2. Dataset ingestion and schema detection

## 2.1 What the adapter supports

`dhlab22/adapter.py` supports two sources:

1. Raw JSON in `data/eval_raw/{A|B|C}/{act}/{train|valid|test}/*.json`
2. Pre-split tensors (`evaluation/*_data_joint.npy + *_label.pkl`)

The same interface returns:

```python
{
  "id": str,
  "keypoints": np.ndarray,   # [T, J, C]
  "conf": np.ndarray|None,   # [T, J]
  "label_index": int,
  "label": str,
  "meta": dict
}
```

---

## 2.2 Schema detection

`detect_schema(one_json_path)` inspects a real sample and returns:
- source type (`json_raw` or `npy_split`)
- key names
- inferred shape and channels
- confidence availability
- joints mapping

Reasoning:
- downstream modules need stable `T,J,C`
- channel-aware behavior is required for 2D/3D switching
- mapping is needed because paper IDs differ from Body-25 IDs

---

## 2.3 Why this is important

Without robust schema detection:
- feature extraction can read wrong coordinates
- confidence handling fails (missing interpolation masks)
- 2D/3D logic can silently mix dimensions

This is why schema metadata is written to `schema.json` in output runs.

---

## 3. Preprocessing (S1)

Code location:
- `qaqa_core/preprocess.py`
- wrapper `preprocess_kp_2d(...)` in `scripts/build_templates_2d_dhlab22.py`

## 3.1 Pipeline

```python
def preprocess_kp_2d(kp, conf, mapping):
    x = np.asarray(kp, dtype=np.float32)
    if x.shape[2] > 2:
        x = x[:, :, :2]
    x, _ = interpolate_missing(x, conf=conf, max_gap=8)
    x = smooth_series(x, method="movavg", window=5)
    root_joint, scale_pair = infer_root_scale_joints(mapping)
    x = normalize_root_scale(
        x,
        root_joint=root_joint,
        scale_pair=scale_pair,
        rotate_align_shoulders=True
    )
    return x
```

---

## 3.2 Why these exact steps

1. Interpolation (`max_gap=8`)
- Keeps short missing segments recoverable.
- Avoids hallucinating long gaps.

2. Moving average smoothing (`window=5`)
- Suppresses frame-level OpenPose jitter.
- Lightweight and deterministic (vs heavier filters).

3. Root+scale normalization
- Makes trajectories comparable across camera distance and child size.
- Root: neck.
- Scale: shoulder width (hip width fallback).

4. Shoulder alignment rotation (2D)
- Reduces camera yaw variation in frontal plane.

---

## 3.3 Potential preprocessing upgrades

- Confidence-weighted smoothing (currently uniform kernel).
- Adaptive window by FPS or motion speed.
- Explicit invalid frame mask propagation to DTW costs.
- Bone-length consistency constraints.

---

## 4. Feature construction (S3, F=27D)

Code:
- `qaqa_core/features.py`

## 4.1 Feature vector definition

Per frame:

`F = [theta_1..theta_11, P_1..P_4, alpha_1..alpha_4, beta_1..beta_4, gamma_1..gamma_4]`

Total: 27 features.

---

## 4.2 Snippet: theta triplets

```python
triplets = [
    (8, 9, 14),
    (8, 0, 14),
    (14, 8, 15),
    (15, 14, 16),
    (11, 9, 12),
    (12, 11, 13),
    (0, 8, 1),
    (1, 0, 2),
    (2, 1, 3),
    (4, 0, 5),
    (5, 4, 6),
]
theta = [angle(vec(get(B), get(A)), vec(get(B), get(C))) for A, B, C in triplets]
```

Angle formula used in `geometry.py`:

`angle(u,v) = arccos( clamp( dot(u,v) / (||u|| ||v|| + eps), -1, 1 ) )`

Units: radians.

---

## 4.3 Snippet: P and alpha

```python
P.append(float(np.linalg.norm(op0) / shoulder_width))
alpha_vals.append(float(angle(M, op0)))
```

- `P_k`: dimensionless (distance normalized by shoulder width).
- `alpha_k`: radians.

---

## 4.4 Snippet: beta and gamma

```python
beta1 = 1.5 * np.pi if (ls[0] - rs[0]) > 0 else 0.5 * np.pi
beta2 = 1.5 * np.pi if (lh[0] - rh[0]) > 0 else 0.5 * np.pi
beta3 = 1.5 * np.pi if np.linalg.norm(get(3)[:2] - get(6)[:2]) > 0.5 * shoulder_width else 0.5 * np.pi
beta4 = 1.5 * np.pi if np.linalg.norm(get(16)[:2] - get(13)[:2]) > 1.5 * shoulder_width else 0.5 * np.pi
```

- `beta` is discrete in radians (`0.5*pi` or `1.5*pi`).

`gamma` is angle between contralateral segment pairs (radians).

---

## 4.5 Why features instead of raw keypoints for template distance

Decision:
- template distances are computed on feature sequences (`T x 27`), not raw keypoints (`T x J x 2`).

Reasoning:
- Features are semantically tied to quality and posture.
- More invariant to translation/scale/camera than raw coordinates.
- Better aligned with QAQA paper intent.

Tradeoff:
- Feature design bias: if mapping is imperfect, some nuance is lost.

---

## 5. Template generation (Medoid, DBA, Top-K)

Code:
- `qaqa_core/template_builder.py`
- orchestration in `scripts/build_templates_2d_dhlab22.py`

## 5.1 Quality subset selection

Snippet:

```python
def select_quality_subset(train_rows, quantile=0.75):
    labels = np.array([int(r["label_index"]) for r in train_rows])
    max_label = int(labels.max())
    subset = [r for r in train_rows if int(r["label_index"]) == max_label]
    if len(subset) >= 2:
        return subset
    thr = float(np.quantile(labels, quantile))
    subset = [r for r in train_rows if float(r["label_index"]) >= thr]
    return subset if subset else list(train_rows)
```

Interpretation:
- First priority: only highest human quality samples.
- Fallback: top quantile if max-label subset is too small.

---

## 5.2 Why capping is necessary

Medoid requires all-vs-all pair distances.

Complexity:
- Number of pairs ~ `N*(N-1)/2`
- Each DTW pair is roughly `O(T^2 * D)` in full matrix implementation.

For large `N`, this is prohibitive.

Deterministic capping:

```python
def cap_quality_subset(rows, max_items):
    srows = sorted(rows, key=lambda r: str(r.get("id", "")))
    idx = np.linspace(0, len(srows) - 1, num=max_items, dtype=int)
    return [srows[i] for i in idx]
```

Why deterministic instead of random:
- strict reproducibility.

---

## 5.3 Why temporal resampling is necessary

Resample sequence length before pairwise template-distance stage:

```python
def temporal_resample(seq, target_len):
    # linear interpolation per feature dimension
```

Reasoning:
- reduces DTW cost significantly.
- avoids long-vs-short sequence bias in compute time.
- helps keep DBA center length consistent.

Tradeoff:
- removes high-frequency temporal details.

---

## 5.4 Medoid computation details

Distance per candidate:

`avg_dist(i) = mean_{j!=i}( d(i,j) )`

Where:
- `d(i,j)` is mean local DTW cost along warping path.
- local metric: L2 in 27D feature space.

Snippet:

```python
_, _, med = dtw_simple(fs, ft, metric="l2")
d = float(np.mean(med) if med else np.inf)
```

Top-K medoids:
- sort candidates by `avg_dist`, take first `K`.

---

## 5.5 DBA computation details

Implemented via DTW Barycenter Averaging (Petitjean style):

1. Initialize center (seed medoid sequence).
2. Align each sequence to center with DTW.
3. For each center index `i`, average assigned points.
4. Iterate `n_iter`.

Snippet:

```python
for s in seqs:
    _, path, _ = dtw_simple(center, s, metric="l2")
    for i, j in path:
        buckets[i].append(s[j])
...
new_center[i] = np.mean(np.stack(pts, axis=0), axis=0)
```

Top-K DBA:
- choose K seed medoids.
- assign samples to nearest seed (1-pass).
- run DBA per cluster.

---

## 5.6 Why DTW simple for template selection and not QAQA full

Question: Why not use QAQA-DTW for medoid pairwise distances?

Reasoned decision:

1. Cost:
- QAQA full (multires + anomaly-aware) all-vs-all is expensive on large subsets.

2. Objective separation:
- template selection should estimate "central motion pattern".
- anomaly-aware term `t` introduces tracking condition dependence, which is not ideal for prototype centrality.

3. Stability:
- DTW simple on normalized 27D features is stable and deterministic.

Could we switch?
- Yes, with stronger capping and maybe Sakoe-Chiba band.
- Might increase fidelity, but compute budget rises sharply.

---

## 6. Anomaly module (S2, Algorithm 1)

Code:
- `qaqa_core/anomaly.py`
- integrated in `scripts/build_templates_2d_dhlab22.py`

## 6.1 Equation mapping

Acceleration (paper style):

`acc[i] = ||KP[i+2] - KP[i]|| / dt^2`

Snippet:

```python
d = x[i + 2, joints, :] - x[i, joints, :]
ed = np.linalg.norm(d, axis=1)
out.append(ed / dt2)
```

k-distance:
- for each point in acceleration space, distance to k-th nearest neighbor.

epsilon:
- choose index with maximum slope change in sorted k-distance curve.

Snippet:

```python
slopes = np.diff(d)
idx = int(np.argmax(slopes))
eps = d[min(idx + 1, d.size - 1)]
```

DBSCAN outliers:
- outliers = labels `-1`.

Threshold coefficient:

```python
ratio = abs(o1 - o2) / float(o1)
if ratio == 0: t = 1.0
elif ratio <= 0.3: t = 0.2
elif ratio <= 0.5: t = 0.15
else: t = 0.1
```

---

## 6.2 Why `kdist_*.png` exists and what it tells you

This plot is a sanity/diagnostic artifact for epsilon selection.

What you can read:
- clear elbow: good density separation, epsilon is meaningful.
- very flat curve: weak cluster separation, DBSCAN may be unstable.
- template vs sample curve gap: sample tracking/motion variability differs from template.

Operational role:
- validate S2 behavior, not final quality metric by itself.

---

## 6.3 Why `t_distribution.png` exists

Histogram of all computed `t` values across audit pairs.

Interpretation:
- concentration near `1.0`: similar outlier behavior between template and sample.
- concentration near `0.1`: large mismatch in outlier counts.

This helps verify that threshold bins are actually being exercised.

---

## 7. DTW / ACDTW / QAQA implementation notes

Code:
- `qaqa_core/dtw.py`

Implemented variants:
- `dtw_simple`: baseline.
- `acdtw`: insertion/deletion penalty using paper-inspired `C`.
- `qaqa`: recursive multiresolution refinement + expanded window.

Why keep all:
- needed for baseline comparisons and ablations.
- template selection uses cheap/stable DTW path.
- evaluation can use full QAQA scoring.

---

## 8. Script-by-script walkthrough

## 8.1 `scripts/build_templates_2d_dhlab22.py`

Primary purpose:
- run 2D stage only: templates + S2 + S3 outputs.

Core loop (simplified):

```python
for age in ages:
    for act in acts:
        train_rows = load_samples(...)
        qsubset = select_quality_subset(...)
        qsubset_capped = cap_quality_subset(...)
        for r in qsubset_capped:
            kp2d = preprocess_kp_2d(...)
            feat = extract_features(...)
        medoid_ids = choose_medoid_topk_ids(...)
        dba_templates, dba_seed_ids = build_dba_topk(...)
        save templates + json meta + template_overview
        run S2 audit and append csv rows
        collect S3 feature frames for audit report
```

Outputs:
- templates in `artifacts/templates/...`
- reports in `results/template_build_2d/...`

---

## 8.2 `scripts/run_qaqa_dhlab22.py`

Purpose:
- full evaluation pipeline (validation strategy selection + test scoring + metrics).

Key updates done:
- 2D defaults:
  - `--lift3d off`
  - `--compare_2d_3d false`
- same quality/capping knobs exposed for reproducibility and scalability.

---

## 9. Meaning of `template_overview.png`

Generated per `(age, act)`:
- left panel: mean over time for each of 27 features.
  - value at dimension `k`: `mean_t F[t, k]`
- right panel: temporal trace of `theta_1`.

Units:
- `theta`, `alpha`, `gamma`: radians.
- `beta`: discrete radians (`0.5*pi`, `1.5*pi`).
- `P`: normalized distances (dimensionless).

What it is good for:
- compare medoid vs DBA shape.
- detect outlier behavior in one template.
- verify DBA smoothing behavior.

What it is not:
- not a direct quality score.
- left panel mixes units across feature families, so cross-dim absolute magnitude must be interpreted carefully.

---

## 10. Complexity and scaling analysis

Let:
- `Nq` = quality subset size after capping.
- `T` = temporal length used in distance stage (after resampling).
- `D=27` = feature dimension.

Medoid stage:
- pair count: `O(Nq^2)`
- each DTW: roughly `O(T^2 * D)`
- total: `O(Nq^2 * T^2 * D)`

DBA stage (per iteration):
- align each sequence to center: `O(Nq * T^2 * D)`
- with `I` iterations: `O(I * Nq * T^2 * D)`

Why knobs exist:
- `max_quality_subset` controls `Nq`
- `medoid_max_time_len` / `dba_len` control `T`

---

## 11. Validation and sanity checks included

1. `t` value assert in discrete set:
- `{1.0, 0.2, 0.15, 0.1}`

2. S3 numeric health:
- global NaN/Inf counts in `m3_feature_audit.md`
- per-dimension stats and histograms

3. S2 diagnostics:
- `kdist_{age}_{act}.png`
- `t_distribution.png`

4. Artifact completeness:
- each action folder contains medoid + dba + top-k + overview

---

## 12. Known limitations

1. Beta orientation in pure 2D is heuristic.
2. Contralateral gamma definitions are adapted to available joints.
3. DBSCAN epsilon from max-slope can be noisy on nearly flat k-dist curves.
4. Template-overview left panel compares mixed-unit features on one axis.
5. Medoid stage uses DTW simple, not full QAQA.

---

## 13. Improvement roadmap (prioritized)

## 13.1 High impact, low-medium risk

1. Add unit-normalized panel in `template_overview`:
- z-score each feature before overlay.
- improves interpretability across feature families.

2. Add confidence-weighted local DTW cost:
- reduce influence of low-confidence joints/frames.

3. Add robust epsilon alternatives:
- knee detection (Kneedle), percentile fallback, or validated fixed-range.

4. Add per-action cache of preprocessed features:
- avoid recomputation in repeated runs.

---

## 13.2 High impact, higher cost

1. QAQA/ACDTW-based medoid distance with constrained band:
- more faithful selection but heavier.

2. Joint-level anomaly weighting in scoring:
- instead of frame-level scalar only.

3. Better 2D orientation model for beta1/beta2:
- infer facing direction from temporal torso dynamics.

4. Real 3D lifting + strict 2D vs 3D comparison gate:
- default mode selected by validation metrics.

---

## 13.3 Engineering quality upgrades

1. Add automated regression tests:
- schema parsing
- feature shape/range checks
- deterministic subset/capping
- t-bin behavior

2. Add experiment registry:
- single csv/json line per run with config hash, git hash, metrics.

3. Add deterministic seed plumbing across all stochastic components.

---

## 14. Reproducible commands

## 14.1 Build templates + S2/S3 audits (full 2D)

```bash
python scripts/build_templates_2d_dhlab22.py \
  --data_root data \
  --age all \
  --acts all \
  --topk 3 \
  --quality_quantile 0.75 \
  --max_quality_subset 40 \
  --medoid_max_time_len 96 \
  --dba_len 96 \
  --dba_iter 5 \
  --m2_pairs_per_group 12 \
  --feature_audit_samples_per_label 12 \
  --out_dir results/template_build_2d \
  --templates_dir artifacts/templates
```

## 14.2 QAQA smoke run (2D)

```bash
python scripts/run_qaqa_dhlab22.py \
  --data_root data \
  --age A \
  --acts 1 \
  --template_strategy medoid \
  --topk 1 \
  --quality_quantile 0.75 \
  --max_quality_subset 6 \
  --medoid_max_time_len 48 \
  --dba_len 48 \
  --dba_iter 2 \
  --lift3d off \
  --compare_2d_3d false \
  --out_dir results/qaqa_dhlab22_smoke
```

---

## 15. Quick glossary

- Medoid:
  - real sample from dataset minimizing average DTW distance to others.
- DBA:
  - synthetic barycenter under DTW alignments.
- Top-K templates:
  - K representatives (medoid or dba cluster centers) used for robust scoring.
- k-distance:
  - distance to k-th nearest neighbor in acceleration space.
- epsilon:
  - DBSCAN neighborhood radius chosen from k-distance curve.
- `t`:
  - anomaly-aware threshold coefficient from outlier mismatch ratio.
- temporal trace:
  - one feature dimension plotted over frame index.

---

## 16. Current status summary

Implemented and generated:
- templates for all `A/B/C x act 1..4`
- S2 anomaly audit artifacts
- S3 feature audit artifacts
- template catalog with action descriptions

Recommended next step:
- run final full evaluation/ablation report (DTW, ACDTW, QAQA; with/without anomaly; multiple `r`) and consolidate final model-selection criteria.

