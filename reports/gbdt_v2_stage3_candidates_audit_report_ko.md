# GBDT V2 Stage 3 Candidates Audit

## 목적
- `stage3` 선택 후보를 rolling OOF 기준으로 비교했습니다.
- 각 후보의 rolling OOF prediction, validation metric, submit 파일을 생성하거나 기존 산출물을 재사용했습니다.
- 이 결과는 최종 weighted ensemble이 아니라 후보 비교용 분석 run입니다.

## 후보 요약
| candidate | family | feature family | objective | clip | mean score | robust score | mean MAE |
|---|---|---|---|---|---:|---:|---:|
| lgb_spatial_l1_generation_weighted_v2 | lightgbm | spatial_full_hardened | regression_l1 | capacity | 0.599365 | 0.584187 | 2158.11 |
| lgb_spatial_l1_official_focus_v2 | lightgbm | spatial_full_hardened | regression_l1 | capacity | 0.593885 | 0.578885 | 2261.37 |
| lgb_spatial_l1_g3_regularized_v2 | lightgbm | spatial_full_hardened | regression_l1 | capacity | 0.587792 | 0.572943 | 2121.18 |
| lgb_spatial_l1_forward_interp_v2 | lightgbm | spatial_full_hardened | regression_l1 | capacity | 0.586149 | 0.571064 | 2132.72 |
| lgb_spatial_core_l1_v2 | lightgbm | spatial_core | regression_l1 | capacity | 0.581191 | 0.567667 | 2169.42 |

## 해석
- 이번 결과는 hidden test 점수가 아니라 rolling OOF local validation입니다.
- robust score는 `mean(fold_score) - 0.3 * std(fold_score)`입니다.
- 최종 ensemble 후보 포함 여부는 robust score, fold 안정성, residual diversity를 함께 보고 결정합니다.
