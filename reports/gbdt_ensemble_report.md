# GBDT Ensemble Result Report

Generated at: 2026-07-07 05:53:42 UTC

## Model Run Description

- Model name: `GBDT Ensemble`
- Model version: `gbdt_ensemble_v1`
- Run ID: `gbdt_ensemble`
- Created at: 2026-07-07 05:53:42 UTC

This run implements the requested `gbdt_ensemble` model family. It uses capacity factor as the target, trains separate models for each KPX group, and blends those group-specific models with a shared capacity-factor model.

Model structure:
- Target transformation: each group target is converted to capacity factor (`generation_kWh / group_capacity_kWh`) during training.
- Group models: one LightGBM L1, one LightGBM L2, and one CatBoost MAE model are trained independently for each of `kpx_group_1`, `kpx_group_2`, and `kpx_group_3`.
- Shared model: one LightGBM L1 model is trained on vertically stacked `(timestamp, group)` rows with `group_id` and `group_capacity` features.
- Final blend: `0.70 * group_model_blend + 0.30 * shared_model`, where the group blend is `0.50 * lgb_l1 + 0.25 * lgb_l2 + 0.25 * cat_mae`.

Feature engineering:
- LDAPS and GFS grid forecasts are aggregated by forecast timestamp using mean, std, min, and max.
- Wind-vector features are added from U/V components: wind speed magnitude, direction sine/cosine, squared speed, clipped cubed speed, and shear features.
- Hub-height proxy features include GFS 80m/100m wind speed and LDAPS 50m mean wind estimates.
- Spatial features include recommended nearby LDAPS grids per group and GFS grid 5, with selected grid-level wind features and nearby-grid statistics.
- LDAPS/GFS disagreement features are added for wind-speed differences and ratios.
- Time features include hour, month, day, day of week, day of year, cyclic hour/month/day-of-year encodings, and weekend flag.
- Historical climatology features are added from past labels by month-hour, day-of-year-hour, month, and hour. For 2024 validation these are built only from pre-2024 labels to avoid validation leakage.

Validation:
- Validation is a time holdout, not random split.
- Rows before `2024-01-01 01:00:00` are used for validation training and rows at or after that timestamp are used for validation scoring.
- Group 3 naturally uses only rows with available labels, so its 2022 missing-label period is excluded.
- Reported local validation metrics use the public DACON-style 10% capacity filter and FiCR thresholds.

Artifacts:
- Submission CSV: `open/gbdt_ensemble_submit.csv`
- Model directory: `open/gbdt_ensemble_models`
- Validation metrics: `open/gbdt_ensemble_models/validation_metrics.csv`
- Validation residuals: `open/gbdt_ensemble_models/validation_predictions.csv`



## Summary

- Prediction file: `open/gbdt_ensemble_submit.csv`
- Rows: 8760
- Period: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- Portfolio total prediction: 162230.26 MWh
- Peak total hour: 2025-11-29 22:00:00 (56770.62 kWh)

## Official Score Status

The hidden test labels are not available locally, so the actual test `1-nMAE` and `FiCR` cannot be calculated before DACON scoring.

Official scoring reference: https://dacon.io/competitions/official/236727/overview/evaluation

| Metric | Value |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.75860 |
| Local validation FiCR | 0.17843 |
| Local validation Score | 0.46851 |

## Prediction Distribution

| Group | Mean kWh | Max kWh | Total MWh | Mean Capacity Factor |
|---|---:|---:|---:|---:|
| kpx_group_1 | 6573.65 | 19397.63 | 57585.14 | 30.43% |
| kpx_group_2 | 7004.81 | 19375.98 | 61362.15 | 32.43% |
| kpx_group_3 | 4940.98 | 18149.65 | 43282.97 | 23.53% |

## Local Validation

| Group | Eval rows | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 4990 | 3487.958 | 5132.989 | 0.21185 | 0.78815 | 0.20798 |
| kpx_group_2 | 4977 | 3641.959 | 5337.143 | 0.21442 | 0.78558 | 0.23854 |
| kpx_group_3 | 4567 | 4712.215 | 6263.315 | 0.29794 | 0.70206 | 0.08877 |

## Local Validation Deviation

Residual means `prediction - actual` on the local validation holdout.

| Group | Bias kWh | MAE kWh | P90 Abs Error kWh | Mean Error Rate | Over-pred Hours | Under-pred Hours |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -797.872 | 3487.958 | 8992.639 | 0.16148 | 4785 | 3993 |
| kpx_group_2 | -457.258 | 3641.959 | 9401.602 | 0.16861 | 4932 | 3846 |
| kpx_group_3 | -1372.171 | 4712.215 | 11218.105 | 0.22439 | 5014 | 3764 |

## Largest Validation Deviations

| Time | Group | Actual | Prediction | Residual | Abs Error |
|---|---|---:|---:|---:|---:|
| 2024-02-14 04:00:00 | kpx_group_1 | 21217.45 | 1611.48 | -19605.97 | 19605.97 |
| 2024-02-14 05:00:00 | kpx_group_1 | 21217.45 | 1616.42 | -19601.03 | 19601.03 |
| 2024-02-14 03:00:00 | kpx_group_1 | 21188.53 | 1641.87 | -19546.66 | 19546.66 |
| 2024-02-14 06:00:00 | kpx_group_1 | 21202.99 | 1688.24 | -19514.75 | 19514.75 |
| 2024-02-13 22:00:00 | kpx_group_2 | 21072.82 | 1633.59 | -19439.23 | 19439.23 |
| 2024-02-13 17:00:00 | kpx_group_2 | 21072.82 | 1660.85 | -19411.97 | 19411.97 |
| 2024-02-13 23:00:00 | kpx_group_2 | 21043.90 | 1632.41 | -19411.48 | 19411.48 |
| 2024-02-14 02:00:00 | kpx_group_1 | 21014.97 | 1667.64 | -19347.32 | 19347.32 |
