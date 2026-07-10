# GBDT v2 최소 Atomic 후보 재학습 결과

## 목적
- `gbdt_weighted_ensemble` 업그레이드 계획의 3단계로 최소 atomic 후보를 rolling fold 기준으로 재학습했습니다.
- LightGBM, CatBoost, XGBoost를 각각 1개 이상 생성해 다음 ensemble 단계의 후보 기반을 만들었습니다.

## 후보 요약
| candidate | family | objective | mean score | robust score | mean MAE |
|---|---|---|---:|---:|---:|
| cat_spatial_mae_v2 | catboost | MAE | 0.587871 | 0.573720 | 2106.08 |
| lgb_spatial_l1_v2 | lightgbm | regression_l1 | 0.588046 | 0.573136 | 2129.23 |
| xgb_spatial_abs_v2 | xgboost | reg:absoluteerror | 0.585603 | 0.570668 | 2135.68 |

## 해석
- 이번 결과는 hidden test 점수가 아니라 rolling OOF local validation입니다.
- 1단계에서 비어 있던 2023 fold를 새 후보들의 OOF prediction으로 채웠습니다.
- 다음 단계에서는 high-wind/disagreement/objective 후보를 확장하고, 성능과 fold 안정성을 함께 비교합니다.
