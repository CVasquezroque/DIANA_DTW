# External QC-Tiered Medoid Clinical Evaluation

## 1. What Was Evaluated

This run evaluates external QC-tiered medoid templates for DTW-DIANA against human quality labels.

## 2. External Templates

- Template source: `external_qc_tiered`
- Templates dir: `artifacts/medoid_qc_tiered_20260514_194452`
- Templates were loaded from artifacts; no internal template reconstruction was performed.
- Validation/test feature transforms were loaded from `feature_transform.json`; no valid/test transform fitting was performed.

## 3. Validation-Selected Configuration

- Primary metric: `spearman`
- Template strategy: `medoid_k5_QC`
- Label pool: `perfect_only`
- Multi-template aggregation: `topk_mean`
- Score mode: `base_no_qt`
- Anomaly-aware: `off`
- Validation metric value: `0.177621`

## 4. Template Strategy

The selected template strategy was `medoid_k5_QC`.

## 5. Label Pool

The selected label pool was `perfect_only`.

## 6. Multi-Template Aggregation

The selected aggregation was `topk_mean`. `topk_min` uses the best matching medoid by lowest average DTW local distance.

## 7. Final Test Performance

- n: `1898`
- Spearman: `0.0798`
- MAE calibrated: `0.7241`
- Weighted kappa: `0.0856`
- Balanced accuracy: `0.5477`
- Sensitivity: `0.5802`
- Specificity: `0.5151`
- PPV: `0.2450`
- NPV: `0.8190`
- AUROC: `0.5583`
- AUPRC: `0.2397`

## 8. Consistency By Action

See `test_metrics_by_action.csv` and `score_orientation_by_action.csv`.

## 9. Consistency By Age

See `test_metrics_by_age_group.csv` and `score_orientation_by_age.csv`.

## 10. Problematic Age/Action Groups

- `B/3`: n=111, balanced_accuracy=0.2719, spearman=-0.4075
- `B/2`: n=114, balanced_accuracy=0.4183, spearman=-0.0922
- `C/4`: n=162, balanced_accuracy=0.4679, spearman=0.0131
- `C/2`: n=198, balanced_accuracy=0.5287, spearman=0.0487
- `B/1`: n=120, balanced_accuracy=0.5573, spearman=0.0433

## 11. Score Orientation

Score orientation is reported in `score_orientation_by_label.csv`, `score_orientation_by_action.csv`, and `score_orientation_by_age.csv`.
For `base_no_qt`, higher score is intended to mean closer to the QC-tiered template and therefore better technical/clinical quality alignment.

## 12. False Positives And False Negatives

- False positives, adequate labeled as altered: `724`.
- False negatives, altered labeled as adequate: `170`.

## 13. Screening Interpretation

Sensitivity/specificity should be interpreted as preliminary decision-support behavior, not standalone diagnosis.

## 14. Methodological Limitations

- The run evaluates 2D transformed pose features only.
- No 3D lifting was implemented.
- `base_no_qt` does not apply QAQA q/t gating.
- `t=1` in the QAQA paper is a cheating/no-scoring special case, not a baseline no-anomaly setting.
- Test was used only once after validation selected strategy, label pool, calibration, and thresholds.

## 15. Next Experimental Version

Whether these medoids justify the next version depends on the held-out test metrics and subgroup stability above.

## 16. Minimal Recommended Next Change

Inspect subgroups with inverted score orientation or weak sensitivity/specificity before changing the core DTW/QAQA implementation.
