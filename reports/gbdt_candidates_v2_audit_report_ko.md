# GBDT Candidates V2 Audit

## 목적
- `minimal` 선택 후보를 rolling OOF 기준으로 비교했습니다.
- 각 후보의 rolling OOF prediction, validation metric, submit 파일을 생성하거나 기존 산출물을 재사용했습니다.
- 이 결과는 최종 weighted ensemble이 아니라 후보 비교용 분석 run입니다.

## 후보 요약
| candidate | family | feature family | objective | clip | mean score | robust score | mean MAE |
|---|---|---|---|---|---:|---:|---:|
| cat_spatial_mae_v2 | catboost | spatial_full | MAE | capacity | 0.587799 | 0.572729 | 2144.27 |
| lgb_spatial_l1_v2 | lightgbm | spatial_full | regression_l1 | capacity | 0.587628 | 0.572246 | 2131.07 |
| xgb_spatial_abs_v2 | xgboost | spatial_full | reg:absoluteerror | capacity | 0.587482 | 0.571778 | 2126.99 |

## 해석
- 이번 결과는 hidden test 점수가 아니라 rolling OOF local validation입니다.
- robust score는 `mean(fold_score) - 0.3 * std(fold_score)`입니다.
- 최종 ensemble 후보 포함 여부는 robust score, fold 안정성, residual diversity를 함께 보고 결정합니다.
