# LightGBM Regime Result Report

Generated at: 2026-07-08 11:56:46 UTC

## Model Run Description

- Model name: `LightGBM Regime`
- Model version: `lightgbm_regime_v1`
- Run ID: `lightgbm_regime`
- Created at: 2026-07-08 11:56:46 UTC

This run is a LightGBM-only power forecasting model with weather-derived turbine-regime features.

Model structure:
- A first-stage LightGBM multiclass classifier predicts turbine operating regime probabilities from GFS/LDAPS weather features only.
- SCADA is used only on the training period to create pseudo-labels for regimes. Hidden test prediction never uses SCADA measurements.
- The second-stage power model trains one independent LightGBM regressor per KPX group.
- The regression target is capacity factor (`generation_kWh / group_capacity_kWh`), and final predictions are multiplied by group capacity and clipped to physical capacity.

Regime features:
- `regime_proba_low_wind`
- `regime_proba_normal_ramp_up`
- `regime_proba_rated_or_saturated`
- `regime_proba_curtailment_suspected`
- `regime_proba_stopped_or_fault`
- `regime_proba_unstable_or_sensor_abnormal`
- `regime_pred_class_id`, `regime_pred_max_proba`, and `regime_pred_entropy`

Validation:
- The local validation split is time-based, not random.
- For validation, the regime classifier is fitted only on overlapping SCADA/weather rows before `2024-01-01 01:00:00`, then used to predict 2024 validation regime probabilities.
- The power model is also trained before `2024-01-01 01:00:00` and validated on 2024 rows.
- For final submission, the regime classifier and power models are retrained on all available labeled training data, then applied to the 2025 test weather period.

Base features:
- GFS/LDAPS timestamp aggregates, wind magnitude/direction/speed-power/shear features, group-specific nearby-grid features, LDAPS-GFS disagreement features, calendar features, group id/capacity, and historical climatology features.

Artifacts:
- Submission CSV: `open/lightgbm_regime_submit.csv`
- Model directory: `open/lightgbm_regime_models`
- Validation metrics: `open/lightgbm_regime_models/validation_metrics.csv`
- Validation residuals: `open/lightgbm_regime_models/validation_predictions.csv`



## Summary

- Prediction file: `open/lightgbm_regime_submit.csv`
- Rows: 8760
- Period: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- Portfolio total prediction: 163806.64 MWh
- Peak total hour: 2025-11-30 03:00:00 (56454.46 kWh)

## Official Score Status

The hidden test labels are not available locally, so the actual test `1-nMAE` and `FiCR` cannot be calculated before DACON scoring.

Official scoring reference: https://dacon.io/competitions/official/236727/overview/evaluation

| Metric | Value |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.75223 |
| Local validation FiCR | 0.18597 |
| Local validation Score | 0.46910 |

## Prediction Distribution

| Group | Mean kWh | Max kWh | Total MWh | Mean Capacity Factor |
|---|---:|---:|---:|---:|
| kpx_group_1 | 6595.77 | 19017.77 | 57778.99 | 30.54% |
| kpx_group_2 | 7245.18 | 19236.50 | 63467.79 | 33.54% |
| kpx_group_3 | 4858.43 | 18495.28 | 42559.86 | 23.14% |

## Local Validation

| Group | Eval rows | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 4990 | 3109.524 | 4778.604 | 0.20373 | 0.79627 | 0.21910 |
| kpx_group_2 | 4977 | 3277.518 | 4891.161 | 0.20377 | 0.79623 | 0.26274 |
| kpx_group_3 | 4567 | 4997.727 | 6726.242 | 0.33582 | 0.66418 | 0.07606 |

## Local Validation Deviation

Residual means `prediction - actual` on the local validation holdout.

| Group | Bias kWh | MAE kWh | P90 Abs Error kWh | Mean Error Rate | Over-pred Hours | Under-pred Hours |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -1061.580 | 3109.524 | 8508.039 | 0.14396 | 4575 | 4203 |
| kpx_group_2 | -536.597 | 3277.518 | 8458.281 | 0.15174 | 4813 | 3965 |
| kpx_group_3 | -2239.192 | 4997.727 | 12653.534 | 0.23799 | 4759 | 4019 |

## Largest Validation Deviations

| Time | Group | Actual | Prediction | Residual | Abs Error |
|---|---|---:|---:|---:|---:|
| 2024-01-22 05:00:00 | kpx_group_2 | 0.00 | 18846.19 | 18846.19 | 18846.19 |
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 18822.82 | 18822.82 | 18822.82 |
| 2024-02-13 23:00:00 | kpx_group_3 | 21130.67 | 2541.42 | -18589.25 | 18589.25 |
| 2024-01-22 10:00:00 | kpx_group_2 | 57.85 | 18605.17 | 18547.31 | 18547.31 |
| 2024-02-13 22:00:00 | kpx_group_3 | 21087.28 | 2541.42 | -18545.86 | 18545.86 |
| 2024-01-14 01:00:00 | kpx_group_3 | 21072.82 | 2541.42 | -18531.40 | 18531.40 |
| 2024-01-14 03:00:00 | kpx_group_3 | 21072.82 | 2541.42 | -18531.40 | 18531.40 |
| 2024-11-04 02:00:00 | kpx_group_3 | 21043.90 | 2541.42 | -18502.48 | 18502.48 |
