# XGBoost spatial_abs Generation Weight A1.85 V3 결과 보고서

생성 시각: 2026-07-13 02:15:27 UTC

## 모델 Run 설명

- 모델명: `XGBoost spatial_abs Generation Weight A1.85 V3`
- 모델 버전: `xgb_spatial_abs_genw_a185_v3`
- Run ID: `xgb_spatial_abs_genw_a185_v3`
- 생성 시각: 2026-07-13 02:15:27 UTC

이 run은 GBDT v3 Phase 1 sample-weight 후보입니다.

핵심 설정:
- family/objective: `xgboost` / `reg:absoluteerror`
- feature backbone: `spatial_full`
- sample weight: generation `1 + 1.85 * capacity_factor`
- weight normalization: fold-train 평균 1, validation에는 fold-train normalization 재사용
- early stopping: weighted MAE
- model selection: unweighted official score
- validation: `rolling_3fold_v3_frozen` target별 rolling 3-fold
- clip: `capacity`

로컬 OOF 요약:
- 평균 target score: 0.598658
- 평균 MAE: 2181.97 kWh
- fold robust score: 0.583407

이 값은 hidden test 점수가 아니며 sample-weight 정책 비교를 위한 local rolling OOF 결과입니다.



## 요약

- 예측 파일: `open/xgb_spatial_abs_genw_a185_v3_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 199437.17 MWh
- 최대 전체 발전량 시간: 2025-02-25 03:00:00 (60466.08 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86357 |
| Local validation FiCR | 0.33375 |
| Local validation Score | 0.59866 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7697.79 | 21123.35 | 67432.63 | 35.64% |
| kpx_group_2 | 8316.88 | 21049.58 | 72855.84 | 38.50% |
| kpx_group_3 | 6752.13 | 19709.75 | 59148.70 | 32.15% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2232.372 | 3235.180 | 0.13231 | 0.86769 | 0.31185 |
| kpx_group_2 | 10450 | 2211.289 | 3309.585 | 0.12992 | 0.87008 | 0.41186 |
| kpx_group_3 | 6877 | 2102.256 | 3162.510 | 0.14708 | 0.85292 | 0.27753 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -67.215 | 2232.372 | 5325.720 | 0.10335 | 9497 | 7887 |
| kpx_group_2 | 592.544 | 2211.289 | 5432.663 | 0.10237 | 10623 | 6734 |
| kpx_group_3 | 132.943 | 2102.256 | 5501.497 | 0.10011 | 7958 | 5142 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 19535.09 | 19202.44 | 19202.44 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 19345.31 | 19012.66 | 19012.66 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 18940.66 | 18911.73 | 18911.73 |
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 19652.70 | 18900.62 | 18900.62 |
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 18893.51 | 18893.51 | 18893.51 |
| 2023-12-16 09:00:00 | kpx_group_2 | 506.21 | 19191.32 | 18685.11 | 18685.11 |
| 2024-01-22 05:00:00 | kpx_group_2 | 0.00 | 18612.84 | 18612.84 | 18612.84 |
| 2024-01-24 05:00:00 | kpx_group_1 | 0.00 | 18610.60 | 18610.60 | 18610.60 |
