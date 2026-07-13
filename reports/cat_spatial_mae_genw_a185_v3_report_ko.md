# CatBoost spatial_mae Generation Weight A1.85 V3 결과 보고서

생성 시각: 2026-07-13 02:15:20 UTC

## 모델 Run 설명

- 모델명: `CatBoost spatial_mae Generation Weight A1.85 V3`
- 모델 버전: `cat_spatial_mae_genw_a185_v3`
- Run ID: `cat_spatial_mae_genw_a185_v3`
- 생성 시각: 2026-07-13 02:15:20 UTC

이 run은 GBDT v3 Phase 1 sample-weight 후보입니다.

핵심 설정:
- family/objective: `catboost` / `MAE`
- feature backbone: `spatial_full`
- sample weight: generation `1 + 1.85 * capacity_factor`
- weight normalization: fold-train 평균 1, validation에는 fold-train normalization 재사용
- early stopping: weighted MAE
- model selection: unweighted official score
- validation: `rolling_3fold_v3_frozen` target별 rolling 3-fold
- clip: `capacity`

로컬 OOF 요약:
- 평균 target score: 0.603125
- 평균 MAE: 2168.40 kWh
- fold robust score: 0.587817

이 값은 hidden test 점수가 아니며 sample-weight 정책 비교를 위한 local rolling OOF 결과입니다.



## 요약

- 예측 파일: `open/cat_spatial_mae_genw_a185_v3_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 200497.05 MWh
- 최대 전체 발전량 시간: 2025-02-25 03:00:00 (60782.58 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86266 |
| Local validation FiCR | 0.34359 |
| Local validation Score | 0.60312 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7742.54 | 21191.74 | 67824.66 | 35.85% |
| kpx_group_2 | 8347.27 | 21252.92 | 73122.09 | 38.64% |
| kpx_group_3 | 6797.98 | 20213.96 | 59550.31 | 32.37% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2218.801 | 3245.141 | 0.13336 | 0.86664 | 0.32117 |
| kpx_group_2 | 10450 | 2211.084 | 3349.542 | 0.13097 | 0.86903 | 0.42806 |
| kpx_group_3 | 6877 | 2075.312 | 3164.868 | 0.14770 | 0.85230 | 0.28156 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -77.977 | 2218.801 | 5336.040 | 0.10272 | 8905 | 8099 |
| kpx_group_2 | 620.526 | 2211.084 | 5513.056 | 0.10237 | 10165 | 6831 |
| kpx_group_3 | 132.870 | 2075.312 | 5441.869 | 0.09882 | 7137 | 5426 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 20090.05 | 20061.12 | 20061.12 |
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 20061.41 | 19728.76 | 19728.76 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 20026.82 | 19694.17 | 19694.17 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 19743.53 | 19642.29 | 19642.29 |
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 20198.52 | 19446.43 | 19446.43 |
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 19378.07 | 19378.07 | 19378.07 |
| 2024-01-22 10:00:00 | kpx_group_2 | 57.85 | 19380.34 | 19322.48 | 19322.48 |
| 2024-01-22 11:00:00 | kpx_group_2 | 43.39 | 19349.63 | 19306.25 | 19306.25 |
