# LightGBM High Wind Features 결과 보고서

생성 시각: 2026-07-09 06:50:43 UTC

## 모델 Run 설명

- 모델명: `LightGBM`
- 모델 버전: `lightgbm_high_wind_features_v1`
- Run ID: `lightgbm_high_wind_features`
- 생성 시각: 2026-07-09 06:50:43 UTC

이 run은 `lightgbm_initial`을 기본 틀로 유지하고 고풍속/cut-out risk feature만 추가한 비교 실험입니다.

기본 구조:
- `kpx_group_1`, `kpx_group_2`, `kpx_group_3`별로 독립적인 LightGBM 회귀 모델 3개를 학습합니다.
- validation split, median imputer, 최종 전체 label 재학습, 설비용량 clip 방식은 `lightgbm_initial`과 동일합니다.
- target은 발전량 원값 kWh입니다.

추가한 고풍속 feature:
- GFS 80m/100m U,V와 LDAPS 50m max/min U,V에서 풍속 magnitude를 계산했습니다.
- 15, 18, 20, 21, 22m/s threshold별 `high_wind_flag`, `high_wind_grid_ratio`, `high_wind_grid_count`, `high_wind_excess`, `cutout_risk_score`를 생성했습니다.
- `high_wind_grid_ratio`, `high_wind_grid_count`, `cutout_risk_score`는 18m/s 기준 공통 alias입니다.
- `group3_cutout_risk_score`는 그룹 3의 21m/s 이상 고풍속 발전 저하 인사이트를 확인하기 위한 21m/s 기준 risk alias입니다.
- GFS gust가 있는 경우 `gust_high_flag`, `gust_minus_mean_wind`, `gust_minus_mean_wind_max`, `gust_minus_mean_wind_p90`를 추가했습니다.

실험 의도:
- 그룹 1~3 모두 18m/s 이상에서 발전량이 낮아지는 패턴을 threshold flag, grid ratio/count, 초과량으로 직접 제공합니다.
- 그룹 3이 21m/s 이상 풍속에서 거의 발전하지 못한다는 인사이트를 `group3_cutout_risk_score`와 21/22m/s threshold feature로 반영합니다.
- hidden test 정답이나 SCADA test 값은 사용하지 않고, LDAPS/GFS 예보 feature만 사용합니다.

생성 산출물:
- 제출 파일: `open/lightgbm_high_wind_features_submit.csv`
- 모델 디렉터리: `open/lightgbm_high_wind_features_models`
- validation metrics: `open/lightgbm_high_wind_features_models/validation_metrics.csv`
- validation residuals: `open/lightgbm_high_wind_features_models/validation_predictions.csv`



## 요약

- 예측 파일: `open/lightgbm_high_wind_features_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 189124.81 MWh
- 최대 전체 발전량 시간: 2025-11-30 21:00:00 (59485.57 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86652 |
| Local validation FiCR | 0.33246 |
| Local validation Score | 0.59949 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7379.21 | 20787.81 | 64641.92 | 34.16% |
| kpx_group_2 | 7933.66 | 20730.50 | 69498.89 | 36.73% |
| kpx_group_3 | 6276.71 | 19781.39 | 54984.01 | 29.89% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 4990 | 2083.850 | 3092.030 | 0.12378 | 0.87622 | 0.33447 |
| kpx_group_2 | 4977 | 2049.123 | 3098.089 | 0.12282 | 0.87718 | 0.41720 |
| kpx_group_3 | 4567 | 2168.798 | 3264.080 | 0.15385 | 0.84615 | 0.24571 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -83.920 | 2083.850 | 4946.742 | 0.09647 | 4917 | 3806 |
| kpx_group_2 | 334.192 | 2049.123 | 4977.248 | 0.09487 | 5360 | 3378 |
| kpx_group_3 | -210.621 | 2168.798 | 5798.419 | 0.10328 | 5309 | 3446 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 17863.26 | 17834.34 | 17834.34 |
| 2024-01-22 13:00:00 | kpx_group_2 | 0.00 | 17782.38 | 17782.38 | 17782.38 |
| 2024-01-22 12:00:00 | kpx_group_2 | 0.00 | 17769.22 | 17769.22 | 17769.22 |
| 2024-01-22 11:00:00 | kpx_group_2 | 43.39 | 17511.16 | 17467.77 | 17467.77 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 17562.32 | 17461.07 | 17461.07 |
| 2024-01-22 05:00:00 | kpx_group_2 | 0.00 | 17348.11 | 17348.11 | 17348.11 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 17389.98 | 17216.43 | 17216.43 |
| 2024-01-22 10:00:00 | kpx_group_2 | 57.85 | 17250.70 | 17192.84 | 17192.84 |
