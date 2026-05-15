# Diagnostic: external QC-tiered medoids

No code was modified. This folder contains diagnostic CSVs generated from the existing clinical evaluation and external template artifacts.

## Sample accounting
- Expected eligible samples from `load_samples`: train=15737, valid=1931, test=1898.
- Evaluated unique samples: valid=1931, test=1898.
- Validation prediction rows=34758; this is 1931 samples x 18 configs. Test prediction rows=1898; selected config only.
- Dropped valid/test samples: 0.

Conclusion: `test n=1898` is the actual eligible test split size in the current data. It is not caused by dropped samples.

## Feature-space check
- Recomputed each k1 medoid from train JSON, applied the saved `feature_transform.json`, resampled to 96, and compared against `medoid_k1_QC.npy`.
- Max L2 error=0; max_abs error=0.

Conclusion: templates and scored samples are using the same transformed feature space. A transform/load bug is unlikely.

## Post-hoc aggregation on test
| template_aggregation | n | spearman | balanced_accuracy | sensitivity | specificity | auroc | auprc | weighted_kappa |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| topk_mean | 1898 | 0.0798447 | 0.547659 | 0.580247 | 0.51507 | 0.558274 | 0.239697 | 0.0856105 |
| topk_min | 1898 | 0.0798302 | 0.555276 | 0.590123 | 0.520429 | 0.557262 | 0.239893 | 0.0810448 |
| topk_softmin | 1898 | 0.0800357 | 0.551487 | 0.592593 | 0.510382 | 0.557841 | 0.23988 | 0.0669582 |

Conclusion: aggregation is not the main failure. `topk_min` improves balanced accuracy only slightly, while Spearman/AUROC remain basically unchanged.

## Perfect-only behavior
| ground_truth_label_name | n | n_false_positive | false_positive_rate | mean_score | median_score |
| --- | --- | --- | --- | --- | --- |
| Good | 429 | 215 | 0.501166 | 0.0187989 | 0.00634111 |
| Perfect | 1064 | 509 | 0.478383 | 0.0202622 | 0.00745902 |

Worst Good false-positive rates by age/action:
| age_group | action | n_good | n_good_false_positive | good_false_positive_rate | mean_score | median_score |
| --- | --- | --- | --- | --- | --- | --- |
| A | 3 | 33 | 25 | 0.757576 | 0.0125866 | 0.000184115 |
| A | 2 | 24 | 18 | 0.75 | 0.0111382 | 0.00113288 |
| B | 2 | 27 | 19 | 0.703704 | 0.00635767 | 0.00222379 |
| C | 3 | 33 | 20 | 0.606061 | 0.0141984 | 0.00230052 |
| C | 2 | 36 | 20 | 0.555556 | 0.00894151 | 0.0044539 |
| A | 1 | 27 | 14 | 0.518519 | 0.0127762 | 0.00545588 |
| B | 4 | 33 | 17 | 0.515152 | 0.0108497 | 0.00306196 |
| C | 4 | 42 | 21 | 0.5 | 0.0275338 | 0.00692325 |

Conclusion: `perfect_only` is likely too narrow for the adequate class. Good and Perfect both suffer high false-positive rates, and Good is often close to or below the validation threshold.

## Age/action failure modes
Worst selected-score orientations:
| age_group | action | n | spearman | mean_score_Bad | mean_score_Good | mean_score_Perfect | good_minus_bad_mean | perfect_minus_good_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B | 3 | 111 | -0.407463 | 0.0334741 | 0.0337717 | 0.00812653 | 0.00029763 | -0.0256452 |
| B | 2 | 114 | -0.0921932 | 0.0146779 | 0.00635767 | 0.0146362 | -0.0083202 | 0.00827857 |
| C | 4 | 162 | 0.0130517 | 0.0225033 | 0.0275338 | 0.0282898 | 0.00503056 | 0.000755955 |
| B | 1 | 120 | 0.0433412 | 0.0126996 | 0.0157262 | 0.0172785 | 0.00302665 | 0.00155228 |
| C | 2 | 198 | 0.0487253 | 0.0107903 | 0.00894151 | 0.013394 | -0.00184878 | 0.00445254 |

Conclusion: B/3 is the clearest inversion: Bad and Good score much higher than Perfect. B/2 is weaker/inverted mainly because Good scores lower than Bad and Perfect is almost tied with Bad.

## B/2 and B/3 template metadata
| age | action | label_pool | label_only_candidates | strict_qc_candidates | relaxed_qc_candidates | v3_moderate_qc_candidates | selected_qc_tier | selected_candidates | selected_fraction_of_label_only | unique_medoid_subjects_top5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B | 2 | good_perfect | 480 | 55 | 68 | 170 | strict_qc | 55 | 0.114583 | 4 |
| B | 2 | perfect_only | 252 | 24 | 31 | 87 | v3_moderate_qc | 87 | 0.345238 | 5 |
| B | 3 | good_perfect | 723 | 40 | 55 | 184 | relaxed_qc | 55 | 0.0760719 | 4 |
| B | 3 | perfect_only | 552 | 33 | 43 | 138 | v3_moderate_qc | 138 | 0.25 | 5 |

| age | action | label_pool | selected_candidates | selected_unique_subjects | label_pool_candidates | label_pool_unique_subjects | selected_label_counts | selected_qc_tier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B | 2 | good_perfect | 55 | 26 | 480 | 48 | 1:31|2:24 | strict_qc |
| B | 2 | perfect_only | 87 | 29 | 252 | 33 | 2:87 | v3_moderate_qc |
| B | 3 | good_perfect | 55 | 31 | 723 | 71 | 1:12|2:43 | relaxed_qc |
| B | 3 | perfect_only | 138 | 52 | 552 | 60 | 2:138 | v3_moderate_qc |

Conclusion: there was no candidate cap and no label_only fallback. But selected pools can be a small technical subset of label-only candidates; for B/3 good_perfect, only 55/723 are selected. For the actually selected perfect_only config, B/2 and B/3 rely on `v3_moderate_qc`, not strict clean.

## Overall conclusion
- Probable bug: low probability. Sample accounting and feature-space reconstruction are clean.
- Transform problem: unlikely; reconstruction error is exactly zero for checked k1 medoids.
- Aggregation problem: minor at most; `topk_min` is slightly better in balanced accuracy but does not fix ordinal signal.
- Main issue: representativeness and clinical target mismatch. Exact medoids over QC-selected `perfect_only` pools are technically valid but can be too narrow for Good+Perfect adequacy, and B/3 shows a subgroup-specific inversion.
- Evidence against QC-tiered medoids helping as configured: the selected validation winner generalizes poorly; this is not because of missing samples or transform mismatch, but because the templates do not robustly encode clinical ordinal quality across subgroups.

## Files
- `drop_reason_summary.csv`
- `dropped_samples.csv`
- `evaluated_samples_by_split_action_age_label.csv`
- `expected_samples_by_split_action_age_label.csv`
- `external_template_metadata_diagnostic.csv`
- `false_positive_by_true_label.csv`
- `feature_space_medoid_reconstruction_check.csv`
- `good_error_analysis.csv`
- `good_error_summary_by_age_action.csv`
- `medoid_ranking_atypicality_diagnostic.csv`
- `posthoc_test_metrics_by_age_action_aggregation.csv`
- `posthoc_test_metrics_by_aggregation.csv`
- `posthoc_test_predictions_selected_strategy_pool_aggs.csv`
- `selected_score_distribution_by_label.csv`
- `selected_score_orientation_by_age_action.csv`
- `template_metadata_focus_B2_B3.csv`
- `template_pool_breadth.csv`