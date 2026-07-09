# XGBoost High Wind Features 결과 보고서

생성 시각: 2026-07-09 12:05:29 UTC

## 모델 Run 설명

- 모델명: `XGBoost`
- 모델 버전: `xgboost_high_wind_features_v1`
- Run ID: `xgboost_high_wind_features`
- 생성 시각: 2026-07-09 12:05:29 UTC

이 run은 `lightgbm_high_wind_features`와 같은 고풍속 feature set을 사용하되, 모델만 순수 XGBoost 회귀 모델로 바꾼 비교 실험입니다.

기본 구조:
- `kpx_group_1`, `kpx_group_2`, `kpx_group_3`별로 독립적인 XGBoost 회귀 모델 3개를 학습합니다.
- validation split, median imputer, 최종 전체 label 재학습, 설비용량 clip 방식은 기존 LightGBM run들과 동일합니다.
- target은 발전량 원값 kWh입니다.

사용 feature:
- `lightgbm_high_wind_features`에서 만든 LDAPS/GFS 기본 예보 feature와 고풍속/cut-out risk feature를 그대로 사용합니다.
- 15/18/20/21/22m/s threshold flag, high-wind grid ratio/count, gust-minus-mean-wind, cutout risk score, group3 21m/s risk alias가 포함됩니다.

실험 의도:
- 같은 고풍속 feature를 XGBoost의 histogram tree learner와 MAE objective가 어떻게 활용하는지 확인합니다.
- 단독 XGBoost 성능뿐 아니라 이후 weighted ensemble 후보로 쓸 validation/test 예측값을 생성합니다.

생성 산출물:
- 제출 파일: `open/xgboost_high_wind_features_submit.csv`
- 모델 디렉터리: `open/xgboost_high_wind_features_models`
- validation metrics: `open/xgboost_high_wind_features_models/validation_metrics.csv`
- validation residuals: `open/xgboost_high_wind_features_models/validation_predictions.csv`



## 요약

- 예측 파일: `open/xgboost_high_wind_features_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 185188.93 MWh
- 최대 전체 발전량 시간: 2025-02-25 04:00:00 (61220.09 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86727 |
| Local validation FiCR | 0.33723 |
| Local validation Score | 0.60225 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7194.03 | 20868.11 | 63019.71 | 33.31% |
| kpx_group_2 | 7762.26 | 20914.76 | 67997.43 | 35.94% |
| kpx_group_3 | 6183.99 | 20246.49 | 54171.79 | 29.45% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 4990 | 2018.492 | 3064.998 | 0.12544 | 0.87456 | 0.32618 |
| kpx_group_2 | 4977 | 1988.397 | 3106.477 | 0.12544 | 0.87456 | 0.42211 |
| kpx_group_3 | 4567 | 2032.561 | 3111.978 | 0.14730 | 0.85270 | 0.26339 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -335.720 | 2018.492 | 4913.737 | 0.09345 | 4413 | 4249 |
| kpx_group_2 | 109.099 | 1988.397 | 5028.355 | 0.09206 | 4938 | 3782 |
| kpx_group_3 | -306.782 | 2032.561 | 5536.848 | 0.09679 | 4796 | 3835 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 18537.99 | 18509.07 | 18509.07 |
| 2024-01-24 05:00:00 | kpx_group_1 | 0.00 | 18434.36 | 18434.36 | 18434.36 |
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 17953.24 | 17953.24 | 17953.24 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 18117.97 | 17944.41 | 17944.41 |
| 2024-01-22 11:00:00 | kpx_group_2 | 43.39 | 17976.11 | 17932.72 | 17932.72 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 17899.98 | 17798.73 | 17798.73 |
| 2024-01-22 10:00:00 | kpx_group_2 | 57.85 | 17703.96 | 17646.11 | 17646.11 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 17712.56 | 17379.91 | 17379.91 |
