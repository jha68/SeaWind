# Weather Regime Classifier Analysis Report

## Analysis Model
- Objective: use overlapping SCADA and GFS/LDAPS weather periods to create SCADA-derived regime pseudo-labels, then test how well weather-only features can predict those regimes.
- Input features: GFS/LDAPS grid aggregates, group-specific nearby-grid wind features, LDAPS-GFS disagreement features, calendar features, group id, and group capacity.
- Target: hourly dominant regime derived from 10-minute SCADA records.
- Validation: train a LightGBM multiclass classifier before `2024-01-01 01:00:00` and evaluate agreement against SCADA-derived regimes in 2024.
- Note: `normal_ramp_up` keeps the existing SCADA label name, but its meaning is closer to normal partial-load operation.

## Summary
- Train rows: 43,800
- Validation rows: 26,352
- Feature count: 747
- Overall accuracy: 76.84%
- Balanced accuracy: 49.70%
- Macro F1: 0.4754
- Weighted F1: 0.7730

## Group Agreement
| Group | Rows | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| kpx_group_1 | 8,784 | 77.22% | 57.00% | 0.5435 | 0.7787 |
| kpx_group_2 | 8,784 | 74.41% | 56.21% | 0.5340 | 0.7509 |
| kpx_group_3 | 8,784 | 78.88% | 53.00% | 0.5019 | 0.7899 |

## Class Metrics
| Regime | Support | Predicted | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| low_wind | 4,847 | 6,188 | 0.6159 | 0.7863 | 0.6907 |
| normal_ramp_up | 17,351 | 15,233 | 0.8828 | 0.7751 | 0.8254 |
| rated_or_saturated | 2,753 | 3,670 | 0.5924 | 0.7897 | 0.6769 |
| curtailment_suspected | 71 | 2 | 0.5000 | 0.0141 | 0.0274 |
| stopped_or_fault | 1,320 | 1,257 | 0.6476 | 0.6167 | 0.6317 |
| unstable_or_sensor_abnormal | 10 | 2 | 0.0000 | 0.0000 | 0.0000 |

## Interpretation
- Overall accuracy is the exact-match rate between weather-predicted regimes and SCADA-derived regimes.
- Balanced accuracy and Macro F1 give rare regimes equal weight, so they are stricter than raw accuracy for this imbalanced classification problem.
- If this analysis is strong enough, the next step is to use classifier probabilities as extra features in the final power forecasting model.
