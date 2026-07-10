# GBDT v2 최소 Atomic 후보 재학습 결과

## 목적
- `gbdt_weighted_ensemble` 업그레이드 계획의 3단계로 최소 atomic 후보를 rolling fold 기준으로 재학습했습니다.
- LightGBM, CatBoost, XGBoost를 각각 1개 이상 생성해 다음 ensemble 단계의 후보 기반을 만들었습니다.

## 후보 요약
| candidate | family | feature family | objective | clip | mean score | robust score | mean MAE |
|---|---|---|---|---|---:|---:|---:|
| cat_spatial_rmse_v2 | catboost | spatial_full | RMSE | capacity | 0.585619 | 0.570565 | 2196.89 |
| cat_disagreement_mae_v2 | catboost | disagreement | MAE | capacity | 0.583758 | 0.569963 | 2145.26 |
| xgb_spatial_pseudohuber_v2 | xgboost | spatial_full | reg:pseudohubererror | capacity | 0.584750 | 0.569899 | 2205.09 |
| lgb_disagreement_l1_v2 | lightgbm | disagreement | regression_l1 | capacity | 0.583148 | 0.569379 | 2167.69 |
| cat_highwind_mae_v2 | catboost | highwind | MAE | capacity | 0.582667 | 0.569122 | 2143.98 |
| lgb_spatial_l2_v2 | lightgbm | spatial_full | regression | capacity | 0.584522 | 0.568914 | 2207.28 |
| lgb_spatial_huber_v2 | lightgbm | spatial_full | huber | capacity | 0.584522 | 0.568914 | 2207.28 |
| lgb_highwind_l1_v2 | lightgbm | highwind | regression_l1 | capacity | 0.583045 | 0.568528 | 2169.05 |
| xgb_disagreement_abs_v2 | xgboost | disagreement | reg:absoluteerror | capacity | 0.581901 | 0.568162 | 2170.05 |
| xgb_highwind_abs_v2 | xgboost | highwind | reg:absoluteerror | capacity | 0.580636 | 0.567023 | 2171.12 |

## 해석
- 이번 결과는 hidden test 점수가 아니라 rolling OOF local validation입니다.
- 1단계에서 비어 있던 2023 fold를 새 후보들의 OOF prediction으로 채웠습니다.
- 다음 단계에서는 high-wind/disagreement/objective 후보를 확장하고, 성능과 fold 안정성을 함께 비교합니다.
