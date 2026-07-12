# GBDT V2 Stage 2 Candidates Audit

## 목적
- `stage2` 선택 후보를 rolling OOF 기준으로 비교했습니다.
- 각 후보의 rolling OOF prediction, validation metric, submit 파일을 생성하거나 기존 산출물을 재사용했습니다.
- 이 결과는 최종 weighted ensemble이 아니라 후보 비교용 분석 run입니다.

## 후보 요약
| candidate | family | feature family | objective | clip | mean score | robust score | mean MAE |
|---|---|---|---|---|---:|---:|---:|
| lgb_gfs_plus_disagreement_l1_v2 | lightgbm | gfs_plus_disagreement | regression_l1 | capacity | 0.585419 | 0.570374 | 2147.02 |
| lgb_group_highwind_l1_v2 | lightgbm | group_highwind | regression_l1 | capacity | 0.582152 | 0.568568 | 2170.35 |
| lgb_lowwind_l1_v2 | lightgbm | lowwind | regression_l1 | capacity | 0.581692 | 0.568424 | 2176.05 |
| lgb_gfs_only_l1_v2 | lightgbm | gfs_only | regression_l1 | capacity | 0.578783 | 0.563495 | 2223.07 |
| lgb_ldaps_only_l1_v2 | lightgbm | ldaps_only | regression_l1 | capacity | 0.563533 | 0.550912 | 2360.70 |

## 해석
- 이번 결과는 hidden test 점수가 아니라 rolling OOF local validation입니다.
- robust score는 `mean(fold_score) - 0.3 * std(fold_score)`입니다.
- 최종 ensemble 후보 포함 여부는 robust score, fold 안정성, residual diversity를 함께 보고 결정합니다.
