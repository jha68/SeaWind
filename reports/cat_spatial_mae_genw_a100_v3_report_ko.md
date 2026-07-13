# CatBoost spatial_mae Generation Weight A1.00 V3 결과 보고서

생성 시각: 2026-07-13 02:15:17 UTC

## 모델 Run 설명

- 모델명: `CatBoost spatial_mae Generation Weight A1.00 V3`
- 모델 버전: `cat_spatial_mae_genw_a100_v3`
- Run ID: `cat_spatial_mae_genw_a100_v3`
- 생성 시각: 2026-07-13 02:15:17 UTC

이 run은 GBDT v3 Phase 1 sample-weight 후보입니다.

핵심 설정:
- family/objective: `catboost` / `MAE`
- feature backbone: `spatial_full`
- sample weight: generation `1 + 1.00 * capacity_factor`
- weight normalization: fold-train 평균 1, validation에는 fold-train normalization 재사용
- early stopping: weighted MAE
- model selection: unweighted official score
- validation: `rolling_3fold_v3_frozen` target별 rolling 3-fold
- clip: `capacity`

로컬 OOF 요약:
- 평균 target score: 0.599525
- 평균 MAE: 2148.92 kWh
- fold robust score: 0.584269

이 값은 hidden test 점수가 아니며 sample-weight 정책 비교를 위한 local rolling OOF 결과입니다.



## 요약

- 예측 파일: `open/cat_spatial_mae_genw_a100_v3_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 195836.38 MWh
- 최대 전체 발전량 시간: 2025-02-25 03:00:00 (60848.25 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86240 |
| Local validation FiCR | 0.33666 |
| Local validation Score | 0.59953 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7564.00 | 21265.18 | 66260.60 | 35.02% |
| kpx_group_2 | 8199.53 | 21202.83 | 71827.86 | 37.96% |
| kpx_group_3 | 6592.23 | 21000.00 | 57747.92 | 31.39% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2205.356 | 3247.888 | 0.13405 | 0.86595 | 0.31555 |
| kpx_group_2 | 10450 | 2184.442 | 3318.060 | 0.13124 | 0.86876 | 0.41675 |
| kpx_group_3 | 6877 | 2056.959 | 3143.623 | 0.14752 | 0.85248 | 0.27767 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -223.425 | 2205.356 | 5339.462 | 0.10210 | 8636 | 8427 |
| kpx_group_2 | 462.704 | 2184.442 | 5431.588 | 0.10113 | 9892 | 7098 |
| kpx_group_3 | -4.970 | 2056.959 | 5411.565 | 0.09795 | 6888 | 5604 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 20672.23 | 20643.31 | 20643.31 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 20577.50 | 20476.26 | 20476.26 |
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 20352.56 | 20019.91 | 20019.91 |
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 19872.82 | 19872.82 | 19872.82 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 20067.03 | 19734.38 | 19734.38 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 19705.97 | 19532.41 | 19532.41 |
| 2024-01-23 07:00:00 | kpx_group_2 | 1113.66 | 20588.71 | 19475.04 | 19475.04 |
| 2024-01-22 05:00:00 | kpx_group_2 | 0.00 | 19378.15 | 19378.15 | 19378.15 |
