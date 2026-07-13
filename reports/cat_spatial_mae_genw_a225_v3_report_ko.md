# CatBoost spatial_mae Generation Weight A2.25 V3 결과 보고서

생성 시각: 2026-07-13 02:15:22 UTC

## 모델 Run 설명

- 모델명: `CatBoost spatial_mae Generation Weight A2.25 V3`
- 모델 버전: `cat_spatial_mae_genw_a225_v3`
- Run ID: `cat_spatial_mae_genw_a225_v3`
- 생성 시각: 2026-07-13 02:15:22 UTC

이 run은 GBDT v3 Phase 1 sample-weight 후보입니다.

핵심 설정:
- family/objective: `catboost` / `MAE`
- feature backbone: `spatial_full`
- sample weight: generation `1 + 2.25 * capacity_factor`
- weight normalization: fold-train 평균 1, validation에는 fold-train normalization 재사용
- early stopping: weighted MAE
- model selection: unweighted official score
- validation: `rolling_3fold_v3_frozen` target별 rolling 3-fold
- clip: `capacity`

로컬 OOF 요약:
- 평균 target score: 0.603321
- 평균 MAE: 2185.03 kWh
- fold robust score: 0.588033

이 값은 hidden test 점수가 아니며 sample-weight 정책 비교를 위한 local rolling OOF 결과입니다.



## 요약

- 예측 파일: `open/cat_spatial_mae_genw_a225_v3_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 201904.27 MWh
- 최대 전체 발전량 시간: 2025-02-25 03:00:00 (61615.27 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86325 |
| Local validation FiCR | 0.34340 |
| Local validation Score | 0.60332 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7807.11 | 21492.69 | 68390.29 | 36.14% |
| kpx_group_2 | 8368.96 | 21600.00 | 73312.13 | 38.75% |
| kpx_group_3 | 6872.36 | 20052.43 | 60201.85 | 32.73% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2231.520 | 3249.022 | 0.13238 | 0.86762 | 0.32371 |
| kpx_group_2 | 10450 | 2232.387 | 3369.544 | 0.13090 | 0.86910 | 0.42350 |
| kpx_group_3 | 6877 | 2091.175 | 3179.450 | 0.14698 | 0.85302 | 0.28297 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -9.842 | 2231.520 | 5299.417 | 0.10331 | 9064 | 7951 |
| kpx_group_2 | 680.209 | 2232.387 | 5506.533 | 0.10335 | 10309 | 6748 |
| kpx_group_3 | 214.007 | 2091.175 | 5441.231 | 0.09958 | 7232 | 5325 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 20588.47 | 20255.81 | 20255.81 |
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 20852.98 | 20100.89 | 20100.89 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 19834.77 | 19805.84 | 19805.84 |
| 2024-01-23 07:00:00 | kpx_group_2 | 1113.66 | 20909.64 | 19795.98 | 19795.98 |
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 20121.21 | 19788.56 | 19788.56 |
| 2024-01-24 06:00:00 | kpx_group_1 | 0.00 | 19517.57 | 19517.57 | 19517.57 |
| 2024-01-24 05:00:00 | kpx_group_1 | 0.00 | 19099.66 | 19099.66 | 19099.66 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 19191.55 | 19090.31 | 19090.31 |
