# GBDT V3 Phase 1 Sample Weighting 최적화

## 결론
- 비교 후보: `19`개
- 전체 최고 후보: `cat_spatial_mae_genw_a225_v3`
- 최고 robust score: `0.588033`
- LightGBM fine sweep gate: `SKIP` (v2 anchor `0.584187`)
- CatBoost는 기존 alpha=1.85 artifact가 validation weight를 사용하지 않아 Phase 1에서 새 run id로 재학습했습니다.

## Family별 Generation Weight 결정
| family | candidate | alpha | mean score | robust score | 1-nMAE | FiCR |
|---|---|---:|---:|---:|---:|---:|
| lightgbm | lgb_spatial_l1_genw_a225_v3 | 2.25 | 0.598971 | 0.584065 | 0.864037 | 0.333904 |
| catboost | cat_spatial_mae_genw_a225_v3 | 2.25 | 0.603321 | 0.588033 | 0.863246 | 0.343396 |
| xgboost | xgb_spatial_abs_genw_a225_v3 | 2.25 | 0.600184 | 0.585354 | 0.863883 | 0.336486 |

## 전체 후보
| candidate | family | policy | alpha | beta | mean score | robust score | mean MAE | volume warning |
|---|---|---|---:|---:|---:|---:|---:|---|
| cat_spatial_mae_genw_a225_v3 | catboost | generation | 2.25 | - | 0.603321 | 0.588033 | 2185.03 | OK |
| cat_spatial_mae_genw_a185_v3 | catboost | generation | 1.85 | - | 0.603125 | 0.587817 | 2168.40 | OK |
| cat_spatial_mae_genw_a150_v3 | catboost | generation | 1.50 | - | 0.601198 | 0.587487 | 2158.80 | OK |
| lgb_spatial_l1_mixed_a225_b025_v3 | lightgbm | mixed | 2.25 | 0.25 | 0.602053 | 0.586951 | 2358.76 | WARN |
| xgb_spatial_abs_genw_a225_v3 | xgboost | generation | 2.25 | - | 0.600184 | 0.585354 | 2193.83 | OK |
| lgb_spatial_l1_mixed_a225_b050_v3 | lightgbm | mixed | 2.25 | 0.50 | 0.600858 | 0.585275 | 2252.55 | OK |
| xgb_spatial_abs_genw_a150_v3 | xgboost | generation | 1.50 | - | 0.599448 | 0.584311 | 2160.85 | OK |
| cat_spatial_mae_genw_a100_v3 | catboost | generation | 1.00 | - | 0.599525 | 0.584269 | 2148.92 | OK |
| lgb_spatial_l1_genw_a225_v3 | lightgbm | generation | 2.25 | - | 0.598971 | 0.584065 | 2165.58 | OK |
| xgb_spatial_abs_genw_a185_v3 | xgboost | generation | 1.85 | - | 0.598658 | 0.583407 | 2181.97 | OK |
| lgb_spatial_l1_mixed_a185_b050_v3 | lightgbm | mixed | 1.85 | 0.50 | 0.599443 | 0.583321 | 2240.14 | OK |
| lgb_spatial_full_hardened_genw_a185_v3 | lightgbm | generation | 1.85 | - | 0.597793 | 0.582498 | 2153.78 | OK |
| lgb_spatial_l1_genw_a150_v3 | lightgbm | generation | 1.50 | - | 0.596724 | 0.581288 | 2149.44 | OK |
| lgb_spatial_l1_official_b010_v3 | lightgbm | official | - | 0.10 | 0.596404 | 0.580879 | 2417.65 | OK |
| xgb_spatial_abs_genw_a100_v3 | xgboost | generation | 1.00 | - | 0.595255 | 0.580350 | 2141.18 | OK |
| lgb_spatial_l1_genw_a100_v3 | lightgbm | generation | 1.00 | - | 0.594276 | 0.579815 | 2139.22 | OK |
| lgb_spatial_l1_official_b025_v3 | lightgbm | official | - | 0.25 | 0.592758 | 0.577784 | 2259.53 | OK |
| lgb_spatial_l1_genw_a050_v3 | lightgbm | generation | 0.50 | - | 0.591386 | 0.576810 | 2133.52 | OK |
| lgb_spatial_l1_official_b050_v3 | lightgbm | official | - | 0.50 | 0.590780 | 0.575794 | 2176.18 | OK |

## 판정 원칙
- feature와 hyperparameter는 family별 확정 Spatial full backbone으로 고정했습니다.
- early stopping은 weighted MAE, 후보 선택은 unweighted official robust score를 사용했습니다.
- 모든 validation weight는 fold-train normalization mean을 재사용했습니다.
- alpha=1.85 대비 test 총예측량이 5% 이상 이동한 후보는 분포 경고로 표시했습니다.
- 이 결과는 hidden test 점수가 아닙니다.
