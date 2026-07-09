# CatBoost High Wind Features 결과 보고서

생성 시각: 2026-07-09 11:56:16 UTC

## 모델 Run 설명

- 모델명: `CatBoost`
- 모델 버전: `catboost_high_wind_features_v1`
- Run ID: `catboost_high_wind_features`
- 생성 시각: 2026-07-09 11:56:16 UTC

이 run은 `lightgbm_high_wind_features`와 같은 고풍속 feature set을 사용하되, 모델만 순수 CatBoost 회귀 모델로 바꾼 비교 실험입니다.

기본 구조:
- `kpx_group_1`, `kpx_group_2`, `kpx_group_3`별로 독립적인 CatBoost 회귀 모델 3개를 학습합니다.
- validation split, median imputer, 최종 전체 label 재학습, 설비용량 clip 방식은 기존 LightGBM run들과 동일합니다.
- target은 발전량 원값 kWh입니다.

사용 feature:
- `lightgbm_high_wind_features`에서 만든 LDAPS/GFS 기본 예보 feature와 고풍속/cut-out risk feature를 그대로 사용합니다.
- 15/18/20/21/22m/s threshold flag, high-wind grid ratio/count, gust-minus-mean-wind, cutout risk score, group3 21m/s risk alias가 포함됩니다.

실험 의도:
- 같은 고풍속 feature를 LightGBM과 다른 tree boosting learner인 CatBoost가 다르게 활용하는지 확인합니다.
- 단독 CatBoost 성능뿐 아니라 이후 weighted ensemble 후보로 쓸 validation/test 예측값을 생성합니다.

생성 산출물:
- 제출 파일: `open/catboost_high_wind_features_submit.csv`
- 모델 디렉터리: `open/catboost_high_wind_features_models`
- validation metrics: `open/catboost_high_wind_features_models/validation_metrics.csv`
- validation residuals: `open/catboost_high_wind_features_models/validation_predictions.csv`



## 요약

- 예측 파일: `open/catboost_high_wind_features_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 186690.47 MWh
- 최대 전체 발전량 시간: 2025-04-26 23:00:00 (60068.29 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86726 |
| Local validation FiCR | 0.34055 |
| Local validation Score | 0.60390 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7244.49 | 21600.00 | 63461.70 | 33.54% |
| kpx_group_2 | 7767.45 | 21600.00 | 68042.85 | 35.96% |
| kpx_group_3 | 6299.76 | 19683.51 | 55185.92 | 30.00% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 4990 | 2010.740 | 3077.351 | 0.12604 | 0.87396 | 0.32930 |
| kpx_group_2 | 4977 | 1976.374 | 3128.929 | 0.12662 | 0.87338 | 0.42121 |
| kpx_group_3 | 4567 | 1982.882 | 3064.282 | 0.14557 | 0.85443 | 0.27114 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -264.643 | 2010.740 | 4907.059 | 0.09309 | 4377 | 4216 |
| kpx_group_2 | 146.791 | 1976.374 | 4988.649 | 0.09150 | 4779 | 3783 |
| kpx_group_3 | -289.374 | 1982.882 | 5410.811 | 0.09442 | 4523 | 4004 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 18915.91 | 18583.26 | 18583.26 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 18250.13 | 18221.20 | 18221.20 |
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 18386.58 | 18053.92 | 18053.92 |
| 2024-01-23 07:00:00 | kpx_group_2 | 1113.66 | 19156.94 | 18043.28 | 18043.28 |
| 2024-01-24 05:00:00 | kpx_group_2 | 2068.23 | 20052.81 | 17984.58 | 17984.58 |
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 17893.90 | 17893.90 | 17893.90 |
| 2024-01-22 18:00:00 | kpx_group_2 | 1012.42 | 18595.92 | 17583.50 | 17583.50 |
| 2024-01-24 05:00:00 | kpx_group_1 | 0.00 | 17543.95 | 17543.95 | 17543.95 |
