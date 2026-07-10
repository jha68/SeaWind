# CatBoost Wind Features 결과 보고서

생성 시각: 2026-07-10 04:34:52 UTC

## 모델 Run 설명

- 모델명: `CatBoost`
- 모델 버전: `catboost_wind_features_v1`
- Run ID: `catboost_wind_features`
- 생성 시각: 2026-07-10 04:34:52 UTC

이 run은 `lightgbm_wind_features`와 같은 풍속/풍향 feature set을 사용하되, 모델만 순수 CatBoost 회귀 모델로 바꾼 비교 실험입니다.

기본 구조:
- `kpx_group_1`, `kpx_group_2`, `kpx_group_3`별로 독립적인 CatBoost 회귀 모델 3개를 학습합니다.
- validation split, median imputer, 최종 전체 label 재학습, 설비용량 clip 방식은 기존 LightGBM run들과 동일합니다.
- target은 발전량 원값 kWh입니다.

사용 feature:
- `lightgbm_wind_features`에서 만든 LDAPS/GFS 기본 예보 feature와 풍속/풍향 feature를 그대로 사용합니다.
- GFS 80m/100m 및 LDAPS 50m 풍속 magnitude, mean/max/std/p90 통계, 풍속 초과량, 풍향 sin/cos, W/SW/NW favorable sector feature가 포함됩니다.

실험 의도:
- 풍속/풍향 feature를 CatBoost가 어떻게 활용하는지 확인합니다.
- 단독 CatBoost 성능뿐 아니라 이후 weighted ensemble 후보로 쓸 validation/test 예측값을 생성합니다.

생성 산출물:
- 제출 파일: `open/catboost_wind_features_submit.csv`
- 모델 디렉터리: `open/catboost_wind_features_models`
- validation metrics: `open/catboost_wind_features_models/validation_metrics.csv`
- validation residuals: `open/catboost_wind_features_models/validation_predictions.csv`



## 요약

- 예측 파일: `open/catboost_wind_features_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 186907.02 MWh
- 최대 전체 발전량 시간: 2025-02-25 04:00:00 (60152.92 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86729 |
| Local validation FiCR | 0.33778 |
| Local validation Score | 0.60253 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7246.75 | 20734.70 | 63481.52 | 33.55% |
| kpx_group_2 | 7781.64 | 21600.00 | 68167.17 | 36.03% |
| kpx_group_3 | 6308.03 | 19298.59 | 55258.33 | 30.04% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 4990 | 2021.560 | 3094.771 | 0.12651 | 0.87349 | 0.32807 |
| kpx_group_2 | 4977 | 1998.802 | 3146.878 | 0.12739 | 0.87261 | 0.41155 |
| kpx_group_3 | 4567 | 1954.319 | 3023.613 | 0.14424 | 0.85576 | 0.27372 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -282.149 | 2021.560 | 4912.838 | 0.09359 | 4366 | 4251 |
| kpx_group_2 | 145.938 | 1998.802 | 5006.410 | 0.09254 | 4844 | 3773 |
| kpx_group_3 | -292.221 | 1954.319 | 5373.901 | 0.09306 | 4422 | 4055 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 18986.94 | 18986.94 | 18986.94 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 18858.98 | 18830.05 | 18830.05 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 18969.85 | 18637.20 | 18637.20 |
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 18845.99 | 18513.34 | 18513.34 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 18569.21 | 18467.97 | 18467.97 |
| 2024-01-24 05:00:00 | kpx_group_1 | 0.00 | 18092.61 | 18092.61 | 18092.61 |
| 2024-01-22 05:00:00 | kpx_group_2 | 0.00 | 17985.95 | 17985.95 | 17985.95 |
| 2024-01-23 07:00:00 | kpx_group_2 | 1113.66 | 19054.75 | 17941.09 | 17941.09 |
