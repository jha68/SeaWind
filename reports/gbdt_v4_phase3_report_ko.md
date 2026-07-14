# GBDT V4 Phase 3 후보 평가 보고서

| candidate | robust Δ | meta Δ | F3 Δ | residual corr | pair gain | core | objective pool |
|---|---:|---:|---:|---:|---:|---|---|
| lgb_spatial_l1_mixed_a225_b010_v4 | +0.001944 | +0.001944 | +0.002850 | 0.9858 | +0.002056 | PASS | nan |
| xgb_g3_a250_v4 | +0.001544 | +0.001544 | +0.000599 | 0.9877 | +0.001435 | PASS | nan |
| xgb_g3_a300_v4 | -0.001276 | +0.000000 | -0.000882 | 0.9869 | +0.001190 | FAIL | nan |
| lgb_spatial_huber_a020_genw_a225_v4 | -0.002857 | +0.000000 | -0.005094 | 0.9791 | +0.000134 | FAIL | FAIL |
| cat_spatial_rmse_genw_a225_v4 | -0.003502 | +0.000000 | -0.004254 | 0.9705 | +0.000982 | FAIL | PASS |
| xgb_spatial_pseudohuber_genw_a225_v4 | -0.005531 | +0.000000 | -0.007277 | 0.9727 | +0.000000 | FAIL | FAIL |
| cat_g3_mixed_a275_b025_v4 | -0.014264 | +0.000000 | -0.022637 | 0.9748 | +0.000000 | FAIL | nan |
| cat_spatial_mae_mixed_a225_b025_v4 | -0.016294 | +0.000000 | -0.017468 | 0.9678 | +0.000000 | FAIL | nan |

- 조건부 2차 wave: `[]`
