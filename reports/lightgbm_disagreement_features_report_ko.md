# LightGBM Disagreement Features 결과 보고서

생성 시각: 2026-07-09 07:02:43 UTC

## 모델 Run 설명

- 모델명: `LightGBM`
- 모델 버전: `lightgbm_disagreement_features_v1`
- Run ID: `lightgbm_disagreement_features`
- 생성 시각: 2026-07-09 07:02:43 UTC

이 run은 `lightgbm_initial`을 기본 틀로 유지하고 LDAPS-GFS 예보 불일치 feature만 추가한 비교 실험입니다.

기본 구조:
- `kpx_group_1`, `kpx_group_2`, `kpx_group_3`별로 독립적인 LightGBM 회귀 모델 3개를 학습합니다.
- validation split, median imputer, 최종 전체 label 재학습, 설비용량 clip 방식은 `lightgbm_initial`과 동일합니다.
- target은 발전량 원값 kWh입니다.

추가한 LDAPS-GFS disagreement feature:
- LDAPS는 50m max/min U,V 평균으로 기준 풍속 벡터를 만들고, GFS는 100m U,V를 기준 풍속 벡터로 사용했습니다.
- `gfs_ldaps_ws_diff_mean`, `gfs_ldaps_ws_abs_diff_mean`, `gfs_ldaps_ws_diff_max`, `gfs_ldaps_ws_abs_diff_max`, `gfs_ldaps_ws_ratio_mean`을 추가했습니다.
- `gfs_ldaps_u_diff`, `gfs_ldaps_v_diff`, `gfs_ldaps_vector_diff`로 예보 벡터 차이를 추가했습니다.
- `gfs_ldaps_direction_diff`로 두 예보의 풍향 차이를 0~180도 각도 차이로 추가했습니다.
- 풍속 차이, 벡터 차이, 풍향 차이를 합쳐 `forecast_disagreement_index`를 만들었습니다.
- 2/3/5/12월은 `is_high_disagreement_month`, 1/7월은 `is_extreme_disagreement_month`로 표시하고, `month_x_disagreement`, `high_month_x_disagreement`, `extreme_month_x_disagreement`, `gfs_preference_disagreement` interaction을 추가했습니다.

실험 의도:
- LDAPS와 GFS가 서로 다르게 예보하는 달과 시간대를 모델이 별도 regime처럼 인식하게 합니다.
- GFS-only LightGBM이 LDAPS-only보다 validation MAE가 낮았던 분석 결과를 반영해, 예보 불일치가 큰 구간에서 GFS 계열 feature를 더 잘 선택할 수 있도록 interaction feature를 제공합니다.
- hidden test 정답이나 SCADA test 값은 사용하지 않고, LDAPS/GFS 예보 feature만 사용합니다.

생성 산출물:
- 제출 파일: `open/lightgbm_disagreement_features_submit.csv`
- 모델 디렉터리: `open/lightgbm_disagreement_features_models`
- validation metrics: `open/lightgbm_disagreement_features_models/validation_metrics.csv`
- validation residuals: `open/lightgbm_disagreement_features_models/validation_predictions.csv`



## 요약

- 예측 파일: `open/lightgbm_disagreement_features_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 188513.88 MWh
- 최대 전체 발전량 시간: 2025-11-30 23:00:00 (59704.34 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86618 |
| Local validation FiCR | 0.32671 |
| Local validation Score | 0.59644 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7375.40 | 20478.64 | 64608.51 | 34.15% |
| kpx_group_2 | 7882.54 | 20938.55 | 69051.09 | 36.49% |
| kpx_group_3 | 6261.91 | 19458.34 | 54854.29 | 29.82% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 4990 | 2071.542 | 3082.813 | 0.12279 | 0.87721 | 0.33107 |
| kpx_group_2 | 4977 | 2049.607 | 3096.223 | 0.12310 | 0.87690 | 0.41017 |
| kpx_group_3 | 4567 | 2177.013 | 3277.880 | 0.15559 | 0.84441 | 0.23890 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -65.691 | 2071.542 | 4876.006 | 0.09590 | 4970 | 3781 |
| kpx_group_2 | 347.902 | 2049.607 | 4913.900 | 0.09489 | 5335 | 3384 |
| kpx_group_3 | -268.352 | 2177.013 | 5839.674 | 0.10367 | 5280 | 3491 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-22 10:00:00 | kpx_group_2 | 57.85 | 18244.69 | 18186.83 | 18186.83 |
| 2024-01-22 11:00:00 | kpx_group_2 | 43.39 | 17950.17 | 17906.78 | 17906.78 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 18040.96 | 17867.40 | 17867.40 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 17851.10 | 17749.86 | 17749.86 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 17672.72 | 17643.79 | 17643.79 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 17926.32 | 17593.66 | 17593.66 |
| 2024-01-24 08:00:00 | kpx_group_1 | 0.00 | 17555.48 | 17555.48 | 17555.48 |
| 2024-01-22 12:00:00 | kpx_group_2 | 0.00 | 17510.24 | 17510.24 | 17510.24 |
