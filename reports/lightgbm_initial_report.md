# LightGBM initial Result Report

Generated at: 2026-07-07 01:32:43 UTC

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
| Local actual-file 1-nMAE | N/A |
| Local actual-file FiCR | N/A |
| Local actual-file Score | N/A |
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

## Output Files

- Dashboard: `reports/dashboard.html`
- Run JSON: `reports/runs/lightgbm_initial.json`
- Daily aggregate CSV: `reports/runs/lightgbm_initial_daily.csv`
- Monthly aggregate CSV: `reports/runs/lightgbm_initial_monthly.csv`
- Report Markdown: `reports/lightgbm_initial_report.md`
