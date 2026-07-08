# Monthly MAE Diagnostics Report

## Objective
- Source prediction run: `lightgbm_regime`
- Diagnose why January, March, June, and December validation MAE is high by comparing target distribution, LDAPS/GFS disagreement, ramp events, month-hour error, and SCADA operation proxies.

## Key Comparison
- Focus months: 1, 3, 6, 12
- Focus-month mean MAE: 4213.39 kWh
- Other-month mean MAE: 3578.01 kWh
- MAE gap: 635.38 kWh
- LDAPS/GFS absolute wind-speed difference gap: 0.507 m/s
- Ramp event share gap: 10.44%
- SCADA high-wind-low-power share gap: 3.06%
