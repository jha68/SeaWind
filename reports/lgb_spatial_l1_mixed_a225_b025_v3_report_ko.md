# LightGBM Spatial L1 Mixed Weight A2.25 B0.25 V3 결과 보고서

생성 시각: 2026-07-13 02:15:32 UTC

## 모델 Run 설명

- 모델명: `LightGBM Spatial L1 Mixed Weight A2.25 B0.25 V3`
- 모델 버전: `lgb_spatial_l1_mixed_a225_b025_v3`
- Run ID: `lgb_spatial_l1_mixed_a225_b025_v3`
- 생성 시각: 2026-07-13 02:15:32 UTC

이 run은 SeaWind 풍력발전량 예측을 위한 초기 LightGBM tabular baseline입니다. `kpx_group_1`, `kpx_group_2`, `kpx_group_3`별로 독립적인 LightGBM 회귀 모델을 하나씩 학습하고, hidden test 기간에 대한 제출 형식의 시간별 예측 파일을 생성합니다.

타깃 그룹 의미:
- `kpx_group_1`, `kpx_group_2`, `kpx_group_3`는 KPX 평가용 발전기 그룹이며, 반드시 서로 다른 풍력단지명과 1:1로 대응된다는 뜻은 아닙니다.
- `open/info.xlsx` 기준 group 1은 태백가덕산 1단계의 VESTAS V126 터빈 6기로 구성되며 총 설비용량은 21.6 MW입니다.
- group 2는 태백가덕산 1단계의 나머지 VESTAS V126 터빈 6기로 구성되며 총 설비용량은 21.6 MW입니다.
- group 3은 태백가덕산/태백원동 2단계의 UNISON U136 터빈 5기로 구성되며 총 설비용량은 21.0 MW입니다.

주요 학습 파이프라인:
- 라벨은 `open/train/train_labels.csv`, 예보 입력은 LDAPS/GFS train/test weather 파일을 사용합니다.
- LDAPS와 GFS 예보는 `forecast_kst_dtm` 기준으로 grid 평균을 낸 뒤 라벨 또는 sample submission 시간과 병합합니다.
- month, day, hour, day of week, weekend flag, hour/month sine/cosine 등의 시간 feature를 추가합니다.
- 결측 feature는 training feature에 맞춘 median `SimpleImputer`로 처리합니다.
- validation은 random split이 아니라 `2024-01-01 01:00:00` 이후를 holdout으로 두는 시간 기준 split입니다.
- local validation 점수는 공개 DACON 산식과 맞춰 실제 발전량이 설비용량의 10% 이상인 시간만 평가하고, 1-nMAE와 FiCR을 계산합니다.
- 최종 제출 모델은 각 target의 best validation iteration을 사용해 가능한 모든 labeled row로 다시 학습한 뒤, 예측값을 그룹별 설비용량 범위로 clip합니다.

주요 LightGBM 설정:
- Objective: regression, metric: MAE, boosting: GBDT.
- Validation 학습은 최대 3000 estimators와 early stopping 100 rounds를 사용합니다.
- Learning rate: 0.03, num_leaves: 63, max_depth: -1, min_child_samples: 40.
- Subsample: 0.9, colsample_bytree: 0.85.
- Regularization: reg_alpha 0.1, reg_lambda 0.5.
- Random state: 42, force_col_wise enabled, n_jobs: -1.

생성 산출물:
- 제출 파일: `open/lightgbm_submit.csv`
- 모델 파일: `open/lightgbm_models/kpx_group_1.txt`, `kpx_group_2.txt`, `kpx_group_3.txt`
- 전처리 산출물: `open/lightgbm_models/imputer.joblib`, `features.csv`
- validation 산출물: `validation_metrics.csv`, `validation_predictions.csv`



## 요약

- 예측 파일: `open/lgb_spatial_l1_mixed_a225_b025_v3_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 208985.67 MWh
- 최대 전체 발전량 시간: 2025-11-30 21:00:00 (59930.57 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86636 |
| Local validation FiCR | 0.33774 |
| Local validation Score | 0.60205 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 8101.64 | 20907.66 | 70970.39 | 37.51% |
| kpx_group_2 | 8625.48 | 20959.10 | 75559.17 | 39.93% |
| kpx_group_3 | 7129.69 | 19938.49 | 62456.11 | 33.95% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2417.053 | 3332.083 | 0.12928 | 0.87072 | 0.31862 |
| kpx_group_2 | 10450 | 2379.548 | 3396.704 | 0.12711 | 0.87289 | 0.41949 |
| kpx_group_3 | 6877 | 2279.688 | 3227.227 | 0.14452 | 0.85548 | 0.27513 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 372.206 | 2417.053 | 5367.022 | 0.11190 | 10495 | 6798 |
| kpx_group_2 | 947.673 | 2379.548 | 5463.879 | 0.11016 | 11387 | 5860 |
| kpx_group_3 | 533.043 | 2279.688 | 5502.594 | 0.10856 | 8546 | 4313 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-22 07:00:00 | kpx_group_1 | 0.00 | 19246.04 | 19246.04 | 19246.04 |
| 2023-12-16 09:00:00 | kpx_group_2 | 506.21 | 19680.28 | 19174.07 | 19174.07 |
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 19795.90 | 19043.81 | 19043.81 |
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 18865.05 | 18865.05 | 18865.05 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 18962.53 | 18788.97 | 18788.97 |
| 2024-01-22 10:00:00 | kpx_group_2 | 57.85 | 18836.39 | 18778.54 | 18778.54 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 18829.43 | 18728.18 | 18728.18 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 18586.81 | 18557.89 | 18557.89 |
