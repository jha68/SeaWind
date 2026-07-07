# SCADA Generator Regime Analysis Report

## Analysis Model
- Objective: estimate generator operating regimes from 10-minute SCADA records and test whether those regimes are directly related to hourly KPX generation.
- Inputs: VESTAS/UNISON SCADA power, wind speed, wind direction, and `train_labels.csv` KPX group generation.
- Cleaning: VESTAS power was clipped to 0-600kWh per 10 minutes and UNISON power to 0-700kWh per 10 minutes. Extreme raw power and invalid wind-speed records were separated as sensor-abnormal candidates.
- Regime labeling: group-level median power curves were built by SCADA wind-speed bins. Wind speed, clipped power, and residual to expected power were then used to label low wind, normal ramp-up, rated/saturated, curtailment suspected, stopped/fault suspected, and unstable/sensor-abnormal regimes.
- Hourly join: turbine-level 10-minute regimes were aggregated with `ceil('h')` and joined to the hourly KPX labels.

## Summary
- Analyzed turbine-10-minute rows: 2,420,148
- Hourly group rows: 70,152
- Mean correlation between SCADA aggregated generation and KPX labels: 0.9987
- Mean eta^2 of dominant regime against capacity factor: 0.5282
- Most common regime: 정상 증가 구간 (kpx_group_1 / 66.9%)

## Group Relationship Summary
| Group | Label hours | SCADA-label corr | Regime eta^2 | CF spread by regime | Strongest regime relation | Corr |
|---|---:|---:|---:|---:|---|---:|
| kpx_group_1 | 26,200 | 0.9998 | 0.4637 | 0.8281 | rated_or_saturated | 0.7404 |
| kpx_group_2 | 26,201 | 0.9998 | 0.5549 | 0.8575 | rated_or_saturated | 0.8250 |
| kpx_group_3 | 17,538 | 0.9966 | 0.5660 | 0.8547 | rated_or_saturated | 0.7312 |

## Generation By Regime
| Group | Dominant regime | Hours | Mean kWh | Median kWh | Mean CF | Dominant share |
|---|---|---:|---:|---:|---:|---:|
| kpx_group_1 | curtailment_suspected | 40 | 5515.5 | 5423.7 | 25.5% | 53.1% |
| kpx_group_1 | low_wind | 3,113 | 28.7 | 0.0 | 0.1% | 82.0% |
| kpx_group_1 | normal_ramp_up | 19,359 | 6320.5 | 4758.4 | 29.3% | 84.7% |
| kpx_group_1 | rated_or_saturated | 2,805 | 17915.9 | 18324.8 | 82.9% | 71.5% |
| kpx_group_1 | stopped_or_fault | 883 | 649.0 | 0.0 | 3.0% | 82.5% |
| kpx_group_2 | curtailment_suspected | 71 | 7924.2 | 6146.8 | 36.7% | 56.0% |
| kpx_group_2 | low_wind | 3,131 | 28.8 | 0.0 | 0.1% | 80.0% |
| kpx_group_2 | normal_ramp_up | 18,289 | 6201.4 | 4454.7 | 28.7% | 83.4% |
| kpx_group_2 | rated_or_saturated | 3,826 | 18551.7 | 18845.5 | 85.9% | 71.8% |
| kpx_group_2 | stopped_or_fault | 884 | 419.5 | 0.0 | 1.9% | 85.1% |
| kpx_group_3 | curtailment_suspected | 50 | 8903.5 | 9299.8 | 42.4% | 61.4% |
| kpx_group_3 | low_wind | 5,097 | 97.9 | 0.0 | 0.5% | 84.1% |
| kpx_group_3 | normal_ramp_up | 10,443 | 6702.0 | 5308.0 | 31.9% | 81.3% |
| kpx_group_3 | rated_or_saturated | 1,415 | 18046.1 | 18860.0 | 85.9% | 69.1% |
| kpx_group_3 | stopped_or_fault | 526 | 2093.1 | 57.9 | 10.0% | 75.2% |
| kpx_group_3 | unstable_or_sensor_abnormal | 7 | 1239.7 | 0.0 | 5.9% | 87.6% |

## Strongest Regime-Share Correlation
| Group | Regime share | Corr with capacity factor |
|---|---|---:|
| kpx_group_1 | rated_or_saturated | 0.7404 |
| kpx_group_2 | rated_or_saturated | 0.8250 |
| kpx_group_3 | rated_or_saturated | 0.7312 |

## Interpretation
- High correlation between SCADA aggregated generation and KPX labels means the SCADA-derived regime labels are aligned with the target generation signal.
- `rated_or_saturated` usually carries a positive relationship with generation, while `low_wind` and `stopped_or_fault` are tied to low generation.
- `curtailment_suspected` marks cases where power is lower than the empirical SCADA power curve would expect for the observed wind speed. The next modeling step is to train a GFS/LDAPS-only regime classifier and feed predicted regime probabilities into the power forecasting model.
