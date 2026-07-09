# LightGBM Wind Features 결과 보고서

생성 시각: 2026-07-09 06:28:18 UTC

## 모델 Run 설명

- 모델명: `LightGBM Wind Features`
- 모델 버전: `lightgbm_wind_features_v1`
- Run ID: `lightgbm_wind_features`
- 생성 시각: 2026-07-09 06:28:18 UTC

이 run은 `lightgbm_initial`을 기본 틀로 유지하고 풍속/풍향 feature만 추가한 비교 실험입니다.

기본 구조:
- `kpx_group_1`, `kpx_group_2`, `kpx_group_3`별로 독립적인 LightGBM 회귀 모델 3개를 학습합니다.
- validation split, median imputer, 최종 전체 label 재학습, 설비용량 clip 방식은 `lightgbm_initial`과 동일합니다.
- target은 발전량 원값 kWh입니다.

추가한 풍속 feature:
- GFS 80m: `gfs_ws80_mean`, `gfs_ws80_max`, `gfs_ws80_std`, `gfs_ws80_p90`
- GFS 100m: `gfs_ws100_mean`, `gfs_ws100_max`, `gfs_ws100_std`, `gfs_ws100_p90`
- LDAPS 50m: `ldaps_ws50_mean`, `ldaps_ws50_max`, `ldaps_ws50_std`, `ldaps_ws50_p90`
- 각 풍속 높이별 `over18`, `over20`, `over25` grid share와 18/20m/s 초과량 feature를 추가했습니다.

추가한 풍향 feature:
- GFS 80m/100m, LDAPS 50m U/V 성분에서 meteorological from-direction을 계산하고 sin/cos로 인코딩했습니다.
- GFS 100m 기준 alias로 `wind_dir_sin`, `wind_dir_cos`, `sector_W`, `sector_SW`, `sector_NW`, `is_favorable_wind_dir`를 추가했습니다.
- W/SW/NW 풍향에서 발전량이 높았다는 데이터 분석 인사이트를 반영하기 위한 feature입니다.

실험 의도:
- 풍속 18m/s 부근 이후 발전량이 감소하는 패턴을 `max`, `p90`, 강풍 grid share로 포착합니다.
- W/SW/NW 풍향의 높은 발전량 패턴을 풍향 sin/cos와 favorable sector flag로 모델에 직접 제공합니다.
- hidden test 정답이나 SCADA test 값은 사용하지 않고, LDAPS/GFS 예보 feature만 사용합니다.

생성 산출물:
- 제출 파일: `open/lightgbm_wind_features_submit.csv`
- 모델 디렉터리: `open/lightgbm_wind_features_models`
- validation metrics: `open/lightgbm_wind_features_models/validation_metrics.csv`
- validation residuals: `open/lightgbm_wind_features_models/validation_predictions.csv`



## 요약

- 예측 파일: `open/lightgbm_wind_features_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 189419.02 MWh
- 최대 전체 발전량 시간: 2025-11-30 21:00:00 (59708.29 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86566 |
| Local validation FiCR | 0.32329 |
| Local validation Score | 0.59447 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7397.97 | 20975.06 | 64806.24 | 34.25% |
| kpx_group_2 | 7933.86 | 21088.68 | 69500.60 | 36.73% |
| kpx_group_3 | 6291.34 | 20024.53 | 55112.18 | 29.96% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 4990 | 2094.820 | 3094.939 | 0.12452 | 0.87548 | 0.31960 |
| kpx_group_2 | 4977 | 2060.990 | 3108.236 | 0.12387 | 0.87613 | 0.40219 |
| kpx_group_3 | 4567 | 2177.406 | 3293.725 | 0.15464 | 0.84536 | 0.24807 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -89.694 | 2094.820 | 4958.654 | 0.09698 | 4983 | 3772 |
| kpx_group_2 | 326.499 | 2060.990 | 4962.177 | 0.09542 | 5325 | 3406 |
| kpx_group_3 | -215.054 | 2177.406 | 5872.320 | 0.10369 | 5273 | 3477 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-22 12:00:00 | kpx_group_2 | 0.00 | 18235.85 | 18235.85 | 18235.85 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 18279.18 | 18177.94 | 18177.94 |
| 2024-01-22 11:00:00 | kpx_group_2 | 43.39 | 18178.07 | 18134.68 | 18134.68 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 18065.20 | 18036.27 | 18036.27 |
| 2024-01-22 10:00:00 | kpx_group_2 | 57.85 | 17895.54 | 17837.68 | 17837.68 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 17804.53 | 17630.97 | 17630.97 |
| 2024-01-22 05:00:00 | kpx_group_2 | 0.00 | 17471.17 | 17471.17 | 17471.17 |
| 2024-01-22 13:00:00 | kpx_group_2 | 0.00 | 17456.53 | 17456.53 | 17456.53 |
