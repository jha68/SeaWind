# LightGBM Result Report

Generated at: 2026-07-07 04:26:04 UTC

## Summary

- Prediction file: `open/lightgbm_submit.csv`
- Rows: 8760
- Period: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- Portfolio total prediction: 189172.95 MWh
- Peak total hour: 2025-01-13 06:00:00 (59044.15 kWh)

## Official Score Status

The hidden test labels are not available locally, so the actual test `1-nMAE` and `FiCR` cannot be calculated before DACON scoring.

Official scoring reference: https://dacon.io/competitions/official/236727/overview/evaluation

| Metric | Value |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86532 |
| Local validation FiCR | 0.32595 |
| Local validation Score | 0.59563 |

## Prediction Distribution

| Group | Mean kWh | Max kWh | Total MWh | Mean Capacity Factor |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7392.69 | 20240.37 | 64759.98 | 34.23% |
| kpx_group_2 | 7937.66 | 20866.19 | 69533.92 | 36.75% |
| kpx_group_3 | 6264.73 | 18967.95 | 54879.06 | 29.83% |

## Local Validation

| Group | Eval rows | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 4990 | 2113.177 | 3117.287 | 0.12512 | 0.87488 | 0.31969 |
| kpx_group_2 | 4977 | 2060.751 | 3086.070 | 0.12411 | 0.87589 | 0.40400 |
| kpx_group_3 | 4567 | 2170.573 | 3264.388 | 0.15483 | 0.84517 | 0.25416 |

## Local Validation Deviation

Residual means `prediction - actual` on the local validation holdout.

| Group | Bias kWh | MAE kWh | P90 Abs Error kWh | Mean Error Rate | Over-pred Hours | Under-pred Hours |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -83.864 | 2113.177 | 5010.856 | 0.09783 | 4938 | 3800 |
| kpx_group_2 | 349.466 | 2060.751 | 5036.209 | 0.09541 | 5362 | 3371 |
| kpx_group_3 | -202.436 | 2170.573 | 5865.688 | 0.10336 | 5345 | 3419 |

## Largest Validation Deviations

| Time | Group | Actual | Prediction | Residual | Abs Error |
|---|---|---:|---:|---:|---:|
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 18179.23 | 18077.99 | 18077.99 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 18054.99 | 18026.06 | 18026.06 |
| 2024-01-22 05:00:00 | kpx_group_2 | 0.00 | 17966.00 | 17966.00 | 17966.00 |
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 17955.55 | 17955.55 | 17955.55 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 17563.54 | 17389.98 | 17389.98 |
| 2024-01-23 09:00:00 | kpx_group_1 | 0.00 | 17016.94 | 17016.94 | 17016.94 |
| 2024-01-22 04:00:00 | kpx_group_2 | 0.00 | 16858.09 | 16858.09 | 16858.09 |
| 2024-01-23 08:00:00 | kpx_group_1 | 0.00 | 16852.86 | 16852.86 | 16852.86 |
