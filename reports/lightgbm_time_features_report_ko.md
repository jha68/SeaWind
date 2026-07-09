# LightGBM Time Features 결과 보고서

생성 시각: 2026-07-09 05:54:14 UTC

## 모델 Run 설명

- 모델명: `LightGBM Time Features`
- 모델 버전: `lightgbm_time_features_v1`
- Run ID: `lightgbm_time_features`
- 생성 시각: 2026-07-09 05:54:14 UTC

이 run은 `lightgbm_initial`을 기본 틀로 유지하고 시간 패턴 feature만 추가한 비교 실험입니다.

기본 구조:
- `kpx_group_1`, `kpx_group_2`, `kpx_group_3`별로 독립적인 LightGBM 회귀 모델 3개를 학습합니다.
- weather feature 생성, median imputer, 2024년 time holdout validation, 최종 전체 label 재학습, 설비용량 clip 방식은 `lightgbm_initial`과 동일합니다.
- target은 발전량 원값 kWh입니다.

추가한 시간 feature:
- `dayofyear`
- `doy_sin`, `doy_cos`
- `season`
- `is_winter`: 12월, 1월, 2월이면 1
- `is_daytime_10_19`: 10시부터 19시까지면 1
- `is_winter_daytime_10_19`: 겨울과 10~19시 구간의 interaction

실험 의도:
- 데이터 분석에서 10~19시는 다른 시간대보다 발전량이 낮고, 1월/12월은 다른 월보다 발전량이 높은 패턴이 확인됐습니다.
- 기존 `lightgbm_initial`에도 `hour`, `month`, `hour_sin/cos`, `month_sin/cos`는 이미 있으므로, 이 run은 계절성/연중 위치/명시적 daytime flag가 validation MAE와 월별·시간대별 bias를 줄이는지 확인하기 위한 비교 run입니다.

생성 산출물:
- 제출 파일: `open/lightgbm_time_features_submit.csv`
- 모델 디렉터리: `open/lightgbm_time_features_models`
- validation metrics: `open/lightgbm_time_features_models/validation_metrics.csv`
- validation residuals: `open/lightgbm_time_features_models/validation_predictions.csv`



## 요약

- 예측 파일: `open/lightgbm_time_features_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 189121.89 MWh
- 최대 전체 발전량 시간: 2025-11-30 22:00:00 (59153.51 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86421 |
| Local validation FiCR | 0.32052 |
| Local validation Score | 0.59237 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7401.92 | 20099.59 | 64840.80 | 34.27% |
| kpx_group_2 | 7931.46 | 21206.32 | 69479.61 | 36.72% |
| kpx_group_3 | 6255.88 | 19264.47 | 54801.48 | 29.79% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 4990 | 2135.056 | 3147.214 | 0.12661 | 0.87339 | 0.31535 |
| kpx_group_2 | 4977 | 2069.282 | 3101.580 | 0.12453 | 0.87547 | 0.39872 |
| kpx_group_3 | 4567 | 2198.422 | 3298.044 | 0.15622 | 0.84378 | 0.24748 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -82.006 | 2135.056 | 5039.035 | 0.09885 | 4993 | 3753 |
| kpx_group_2 | 348.577 | 2069.282 | 4987.189 | 0.09580 | 5346 | 3395 |
| kpx_group_3 | -178.999 | 2198.422 | 5976.151 | 0.10469 | 5400 | 3375 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 18856.24 | 18827.32 | 18827.32 |
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 18434.43 | 18434.43 | 18434.43 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 18448.26 | 18347.02 | 18347.02 |
| 2024-01-22 05:00:00 | kpx_group_2 | 0.00 | 18293.65 | 18293.65 | 18293.65 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 18166.70 | 17993.14 | 17993.14 |
| 2024-01-22 04:00:00 | kpx_group_2 | 0.00 | 17231.39 | 17231.39 | 17231.39 |
| 2024-01-22 10:00:00 | kpx_group_2 | 57.85 | 17006.37 | 16948.52 | 16948.52 |
| 2024-01-22 11:00:00 | kpx_group_2 | 43.39 | 16936.88 | 16893.49 | 16893.49 |
