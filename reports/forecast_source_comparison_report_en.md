# LDAPS-only vs GFS-only LightGBM Comparison

## Objective
- Compare which source-only LightGBM model is closer to actual validation generation in high LDAPS/GFS disagreement months: January, February, May, July, and December.
- Both models use only one forecast source plus calendar/group features. SCADA, regime features, and the other forecast source are excluded.

## Key Result
- Focus months LDAPS mean MAE: 2842.11 kWh
- Focus months GFS mean MAE: 2576.77 kWh
- Focus winner: GFS (265.33 kWh margin)
