# GBDT V2 Stage 1 Candidates Audit

## 목적
- `stage1` 선택 후보를 rolling OOF 기준으로 비교했습니다.
- 각 후보의 rolling OOF prediction, validation metric, submit 파일을 생성하거나 기존 산출물을 재사용했습니다.
- 이 결과는 최종 weighted ensemble이 아니라 후보 비교용 분석 run입니다.

## 후보 요약
| candidate | family | feature family | objective | clip | mean score | robust score | mean MAE |
|---|---|---|---|---|---:|---:|---:|
| cat_spatial_mae_v2_hardened | catboost | spatial_full_hardened | MAE | capacity | 0.589714 | 0.575241 | 2107.57 |
| lgb_spatial_l1_v2_hardened | lightgbm | spatial_full_hardened | regression_l1 | capacity | 0.588549 | 0.572874 | 2131.32 |
| xgb_spatial_abs_v2_hardened | xgboost | spatial_full_hardened | reg:absoluteerror | capacity | 0.587079 | 0.571753 | 2126.28 |
| lgb_direction_interaction_l1_v2 | lightgbm | direction_interaction | regression_l1 | capacity | 0.581761 | 0.567816 | 2172.40 |
| lgb_time_interaction_l1_v2 | lightgbm | time_interaction | regression_l1 | capacity | 0.581664 | 0.567742 | 2175.94 |

## 해석
- 이번 결과는 hidden test 점수가 아니라 rolling OOF local validation입니다.
- robust score는 `mean(fold_score) - 0.3 * std(fold_score)`입니다.
- 최종 ensemble 후보 포함 여부는 robust score, fold 안정성, residual diversity를 함께 보고 결정합니다.
