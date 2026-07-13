# XGBoost spatial_abs Generation Weight A1.00 V3 결과 보고서

생성 시각: 2026-07-13 02:15:23 UTC

## 모델 Run 설명

- 모델명: `XGBoost spatial_abs Generation Weight A1.00 V3`
- 모델 버전: `xgb_spatial_abs_genw_a100_v3`
- Run ID: `xgb_spatial_abs_genw_a100_v3`
- 생성 시각: 2026-07-13 02:15:23 UTC

이 run은 GBDT v3 Phase 1 sample-weight 후보입니다.

핵심 설정:
- family/objective: `xgboost` / `reg:absoluteerror`
- feature backbone: `spatial_full`
- sample weight: generation `1 + 1.00 * capacity_factor`
- weight normalization: fold-train 평균 1, validation에는 fold-train normalization 재사용
- early stopping: weighted MAE
- model selection: unweighted official score
- validation: `rolling_3fold_v3_frozen` target별 rolling 3-fold
- clip: `capacity`

로컬 OOF 요약:
- 평균 target score: 0.595255
- 평균 MAE: 2141.18 kWh
- fold robust score: 0.580350

이 값은 hidden test 점수가 아니며 sample-weight 정책 비교를 위한 local rolling OOF 결과입니다.



## 요약

- 예측 파일: `open/xgb_spatial_abs_genw_a100_v3_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 194719.92 MWh
- 최대 전체 발전량 시간: 2025-02-25 03:00:00 (61167.61 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86355 |
| Local validation FiCR | 0.32697 |
| Local validation Score | 0.59526 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7519.88 | 21600.00 | 65874.13 | 34.81% |
| kpx_group_2 | 8130.30 | 21129.97 | 71221.47 | 37.64% |
| kpx_group_3 | 6578.12 | 19681.47 | 57624.32 | 31.32% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2203.691 | 3211.447 | 0.13352 | 0.86648 | 0.30323 |
| kpx_group_2 | 10450 | 2163.595 | 3245.454 | 0.12952 | 0.87048 | 0.40680 |
| kpx_group_3 | 6877 | 2056.255 | 3119.181 | 0.14632 | 0.85368 | 0.27087 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -242.470 | 2203.691 | 5251.631 | 0.10202 | 9217 | 8163 |
| kpx_group_2 | 417.238 | 2163.595 | 5314.459 | 0.10017 | 10337 | 7006 |
| kpx_group_3 | -23.388 | 2056.255 | 5416.835 | 0.09792 | 7623 | 5387 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 19929.91 | 19177.83 | 19177.83 |
| 2023-12-16 09:00:00 | kpx_group_2 | 506.21 | 19593.28 | 19087.07 | 19087.07 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 18903.07 | 18874.14 | 18874.14 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 19048.08 | 18715.42 | 18715.42 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 18797.12 | 18695.88 | 18695.88 |
| 2024-01-22 10:00:00 | kpx_group_2 | 57.85 | 18726.19 | 18668.33 | 18668.33 |
| 2024-01-24 05:00:00 | kpx_group_2 | 2068.23 | 20684.24 | 18616.01 | 18616.01 |
| 2024-01-24 06:00:00 | kpx_group_1 | 0.00 | 18561.74 | 18561.74 | 18561.74 |
