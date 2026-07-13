# XGBoost spatial_abs Generation Weight A2.25 V3 결과 보고서

생성 시각: 2026-07-13 02:15:29 UTC

## 모델 Run 설명

- 모델명: `XGBoost spatial_abs Generation Weight A2.25 V3`
- 모델 버전: `xgb_spatial_abs_genw_a225_v3`
- Run ID: `xgb_spatial_abs_genw_a225_v3`
- 생성 시각: 2026-07-13 02:15:29 UTC

이 run은 GBDT v3 Phase 1 sample-weight 후보입니다.

핵심 설정:
- family/objective: `xgboost` / `reg:absoluteerror`
- feature backbone: `spatial_full`
- sample weight: generation `1 + 2.25 * capacity_factor`
- weight normalization: fold-train 평균 1, validation에는 fold-train normalization 재사용
- early stopping: weighted MAE
- model selection: unweighted official score
- validation: `rolling_3fold_v3_frozen` target별 rolling 3-fold
- clip: `capacity`

로컬 OOF 요약:
- 평균 target score: 0.600184
- 평균 MAE: 2193.83 kWh
- fold robust score: 0.585354

이 값은 hidden test 점수가 아니며 sample-weight 정책 비교를 위한 local rolling OOF 결과입니다.



## 요약

- 예측 파일: `open/xgb_spatial_abs_genw_a225_v3_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 201149.32 MWh
- 최대 전체 발전량 시간: 2025-02-25 06:00:00 (61224.71 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86388 |
| Local validation FiCR | 0.33649 |
| Local validation Score | 0.60018 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7758.41 | 21208.17 | 67963.65 | 35.92% |
| kpx_group_2 | 8396.99 | 21170.59 | 73557.66 | 38.87% |
| kpx_group_3 | 6806.85 | 19839.12 | 59628.01 | 32.41% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2226.728 | 3223.326 | 0.13147 | 0.86853 | 0.31888 |
| kpx_group_2 | 10450 | 2240.114 | 3342.326 | 0.13058 | 0.86942 | 0.41518 |
| kpx_group_3 | 6877 | 2114.651 | 3161.520 | 0.14630 | 0.85370 | 0.27540 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -15.621 | 2226.728 | 5340.329 | 0.10309 | 9596 | 7799 |
| kpx_group_2 | 682.897 | 2240.114 | 5484.116 | 0.10371 | 10819 | 6568 |
| kpx_group_3 | 218.590 | 2114.651 | 5463.003 | 0.10070 | 8056 | 5019 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 19858.95 | 19106.87 | 19106.87 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 19078.47 | 19049.55 | 19049.55 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 18900.68 | 18799.44 | 18799.44 |
| 2023-12-16 09:00:00 | kpx_group_2 | 506.21 | 19234.39 | 18728.18 | 18728.18 |
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 18871.75 | 18539.10 | 18539.10 |
| 2023-12-16 06:00:00 | kpx_group_2 | 882.25 | 19304.15 | 18421.90 | 18421.90 |
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 18414.96 | 18414.96 | 18414.96 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 18744.74 | 18412.09 | 18412.09 |
