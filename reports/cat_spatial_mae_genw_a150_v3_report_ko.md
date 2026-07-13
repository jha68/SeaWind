# CatBoost spatial_mae Generation Weight A1.50 V3 결과 보고서

생성 시각: 2026-07-13 02:15:18 UTC

## 모델 Run 설명

- 모델명: `CatBoost spatial_mae Generation Weight A1.50 V3`
- 모델 버전: `cat_spatial_mae_genw_a150_v3`
- Run ID: `cat_spatial_mae_genw_a150_v3`
- 생성 시각: 2026-07-13 02:15:18 UTC

이 run은 GBDT v3 Phase 1 sample-weight 후보입니다.

핵심 설정:
- family/objective: `catboost` / `MAE`
- feature backbone: `spatial_full`
- sample weight: generation `1 + 1.50 * capacity_factor`
- weight normalization: fold-train 평균 1, validation에는 fold-train normalization 재사용
- early stopping: weighted MAE
- model selection: unweighted official score
- validation: `rolling_3fold_v3_frozen` target별 rolling 3-fold
- clip: `capacity`

로컬 OOF 요약:
- 평균 target score: 0.601198
- 평균 MAE: 2158.80 kWh
- fold robust score: 0.587487

이 값은 hidden test 점수가 아니며 sample-weight 정책 비교를 위한 local rolling OOF 결과입니다.



## 요약

- 예측 파일: `open/cat_spatial_mae_genw_a150_v3_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 199158.64 MWh
- 최대 전체 발전량 시간: 2025-02-25 03:00:00 (60633.36 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86266 |
| Local validation FiCR | 0.33973 |
| Local validation Score | 0.60120 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7693.86 | 21161.19 | 67398.26 | 35.62% |
| kpx_group_2 | 8297.41 | 21130.33 | 72685.27 | 38.41% |
| kpx_group_3 | 6743.73 | 20533.08 | 59075.11 | 32.11% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2205.716 | 3242.398 | 0.13340 | 0.86660 | 0.32474 |
| kpx_group_2 | 10450 | 2199.797 | 3331.011 | 0.13156 | 0.86844 | 0.41642 |
| kpx_group_3 | 6877 | 2070.876 | 3159.003 | 0.14705 | 0.85295 | 0.27804 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -129.051 | 2205.716 | 5339.509 | 0.10212 | 8858 | 8215 |
| kpx_group_2 | 539.030 | 2199.797 | 5501.521 | 0.10184 | 10133 | 6924 |
| kpx_group_3 | 104.224 | 2070.876 | 5404.395 | 0.09861 | 7207 | 5406 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 20009.04 | 20009.04 | 20009.04 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 19762.17 | 19733.24 | 19733.24 |
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 19969.74 | 19637.09 | 19637.09 |
| 2024-01-22 05:00:00 | kpx_group_2 | 0.00 | 19198.01 | 19198.01 | 19198.01 |
| 2024-01-23 04:00:00 | kpx_group_2 | 607.45 | 19780.22 | 19172.77 | 19172.77 |
| 2024-01-24 05:00:00 | kpx_group_1 | 0.00 | 19075.68 | 19075.68 | 19075.68 |
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 19744.09 | 18992.00 | 18992.00 |
| 2024-01-24 05:00:00 | kpx_group_2 | 2068.23 | 21056.01 | 18987.78 | 18987.78 |
