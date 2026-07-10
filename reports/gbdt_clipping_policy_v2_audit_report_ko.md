# GBDT v2 Clipping 정책 검증

## 목적
- Phase 4 후보들의 OOF raw prediction을 사용해 예측값 상한 clipping 정책을 비교했습니다.
- 최종 제출 파일은 아직 기본 `capacity` clipping을 유지하며, 이 결과는 다음 ensemble 단계에서 정책 선택 근거로 사용합니다.

## 정책별 후보 요약
| candidate | best policy | best score | capacity score | delta | mean MAE | robust |
|---|---|---:|---:|---:|---:|---:|
| cat_spatial_rmse_v2 | empirical_max | 0.585627 | 0.585619 | 0.000008 | 2196.87 | 0.570569 |
| xgb_spatial_pseudohuber_v2 | capacity | 0.584750 | 0.584750 | 0.000000 | 2205.09 | 0.569899 |
| lgb_spatial_huber_v2 | capacity | 0.584522 | 0.584522 | 0.000000 | 2207.28 | 0.568914 |
| lgb_spatial_l2_v2 | capacity | 0.584522 | 0.584522 | 0.000000 | 2207.28 | 0.568914 |
| cat_disagreement_mae_v2 | empirical_max | 0.583758 | 0.583758 | 0.000000 | 2145.25 | 0.569963 |
| lgb_disagreement_l1_v2 | capacity | 0.583148 | 0.583148 | 0.000000 | 2167.69 | 0.569379 |
| lgb_highwind_l1_v2 | capacity | 0.583045 | 0.583045 | 0.000000 | 2169.05 | 0.568528 |
| cat_highwind_mae_v2 | capacity | 0.582667 | 0.582667 | 0.000000 | 2143.98 | 0.569122 |
| xgb_disagreement_abs_v2 | capacity | 0.581901 | 0.581901 | 0.000000 | 2170.05 | 0.568162 |
| xgb_highwind_abs_v2 | capacity | 0.580636 | 0.580636 | 0.000000 | 2171.12 | 0.567023 |

## 해석 기준
- `capacity`: 기존과 동일하게 설비용량으로 clip합니다.
- `capacity_1005`, `capacity_101`: 설비용량보다 0.5%, 1.0% 높은 상한을 허용합니다.
- `empirical_max`: 각 rolling fold의 train 구간에서 관측된 최대 발전량을 상한으로 사용합니다. validation actual을 직접 쓰지 않습니다.
- 단일 fold 개선이 아니라 target 평균 score와 fold robust score를 같이 봐야 합니다.
