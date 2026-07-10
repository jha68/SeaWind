# LightGBM Spatial L1 V2 결과 보고서

생성 시각: 2026-07-10 10:49:30 UTC

## 모델 Run 설명

- 모델명: `LightGBM Spatial L1 V2`
- 모델 버전: `lgb_spatial_l1_v2`
- Run ID: `lgb_spatial_l1_v2`
- 생성 시각: 2026-07-10 10:49:30 UTC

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

- 예측 파일: `open/lgb_spatial_l1_v2_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 184645.68 MWh
- 최대 전체 발전량 시간: 2025-11-29 21:00:00 (60140.62 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86057 |
| Local validation FiCR | 0.31552 |
| Local validation Score | 0.58805 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7204.12 | 20883.28 | 63108.13 | 33.35% |
| kpx_group_2 | 7740.32 | 21166.94 | 67805.23 | 35.83% |
| kpx_group_3 | 6133.83 | 20170.16 | 53732.31 | 29.21% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2188.825 | 3224.558 | 0.13584 | 0.86416 | 0.29472 |
| kpx_group_2 | 10450 | 2114.005 | 3209.279 | 0.12955 | 0.87045 | 0.40105 |
| kpx_group_3 | 6877 | 2084.870 | 3205.335 | 0.15291 | 0.84709 | 0.25080 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -497.543 | 2188.825 | 5354.150 | 0.10133 | 8699 | 8679 |
| kpx_group_2 | 122.529 | 2114.005 | 5238.657 | 0.09787 | 9839 | 7552 |
| kpx_group_3 | -394.234 | 2084.870 | 5766.054 | 0.09928 | 7176 | 5808 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 19983.69 | 19231.61 | 19231.61 |
| 2023-12-16 09:00:00 | kpx_group_2 | 506.21 | 19648.33 | 19142.12 | 19142.12 |
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 18814.50 | 18814.50 | 18814.50 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 19078.25 | 18745.60 | 18745.60 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 18810.57 | 18637.01 | 18637.01 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 18638.09 | 18609.16 | 18609.16 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 18707.92 | 18606.68 | 18606.68 |
| 2024-01-22 10:00:00 | kpx_group_2 | 57.85 | 18645.72 | 18587.87 | 18587.87 |
