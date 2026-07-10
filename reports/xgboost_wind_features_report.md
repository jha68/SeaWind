# XGBoost Wind Features 결과 보고서

생성 시각: 2026-07-10 04:41:10 UTC

## 모델 Run 설명

- 모델명: `XGBoost`
- 모델 버전: `xgboost_wind_features_v1`
- Run ID: `xgboost_wind_features`
- 생성 시각: 2026-07-10 04:41:10 UTC

이 run은 `lightgbm_wind_features`와 같은 풍속/풍향 feature set을 사용하되, 모델만 순수 XGBoost 회귀 모델로 바꾼 비교 실험입니다.

기본 구조:
- `kpx_group_1`, `kpx_group_2`, `kpx_group_3`별로 독립적인 XGBoost 회귀 모델 3개를 학습합니다.
- validation split, median imputer, 최종 전체 label 재학습, 설비용량 clip 방식은 기존 LightGBM run들과 동일합니다.
- target은 발전량 원값 kWh입니다.

사용 feature:
- `lightgbm_wind_features`에서 만든 LDAPS/GFS 기본 예보 feature와 풍속/풍향 feature를 그대로 사용합니다.
- GFS 80m/100m 및 LDAPS 50m 풍속 magnitude, mean/max/std/p90 통계, 풍속 초과량, 풍향 sin/cos, W/SW/NW favorable sector feature가 포함됩니다.

실험 의도:
- 풍속/풍향 feature를 XGBoost의 histogram tree learner와 MAE objective가 어떻게 활용하는지 확인합니다.
- 단독 XGBoost 성능뿐 아니라 이후 weighted ensemble 후보로 쓸 validation/test 예측값을 생성합니다.

생성 산출물:
- 제출 파일: `open/xgboost_wind_features_submit.csv`
- 모델 디렉터리: `open/xgboost_wind_features_models`
- validation metrics: `open/xgboost_wind_features_models/validation_metrics.csv`
- validation residuals: `open/xgboost_wind_features_models/validation_predictions.csv`



## 요약

- 예측 파일: `open/xgboost_wind_features_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 185638.05 MWh
- 최대 전체 발전량 시간: 2025-11-29 22:00:00 (59915.49 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86739 |
| Local validation FiCR | 0.33845 |
| Local validation Score | 0.60292 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7228.11 | 21029.26 | 63318.24 | 33.46% |
| kpx_group_2 | 7776.76 | 20905.41 | 68124.45 | 36.00% |
| kpx_group_3 | 6186.68 | 19612.59 | 54195.35 | 29.46% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 4990 | 2006.763 | 3053.409 | 0.12531 | 0.87469 | 0.33034 |
| kpx_group_2 | 4977 | 1982.806 | 3104.588 | 0.12557 | 0.87443 | 0.42041 |
| kpx_group_3 | 4567 | 2011.348 | 3076.092 | 0.14695 | 0.85305 | 0.26459 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -341.373 | 2006.763 | 4896.444 | 0.09291 | 4425 | 4224 |
| kpx_group_2 | 104.500 | 1982.806 | 4905.499 | 0.09180 | 4900 | 3806 |
| kpx_group_3 | -322.382 | 2011.348 | 5477.589 | 0.09578 | 4873 | 3780 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 18463.99 | 18362.75 | 18362.75 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 18385.19 | 18356.26 | 18356.26 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 18418.44 | 18085.79 | 18085.79 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 18183.78 | 18010.22 | 18010.22 |
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 18294.08 | 17961.43 | 17961.43 |
| 2024-01-22 11:00:00 | kpx_group_2 | 43.39 | 17853.22 | 17809.83 | 17809.83 |
| 2024-01-24 05:00:00 | kpx_group_1 | 0.00 | 17734.40 | 17734.40 | 17734.40 |
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 17588.30 | 17588.30 | 17588.30 |
