# LightGBM Regime 결과 보고서

생성 시각: 2026-07-08 11:56:46 UTC

## 모델 Run 설명

- 모델명: `LightGBM Regime`
- 모델 버전: `lightgbm_regime_v1`
- Run ID: `lightgbm_regime`
- 생성 시각: 2026-07-08 11:56:46 UTC

이 run은 기상 데이터 기반 발전기 상태 추정값을 feature로 추가한 LightGBM-only 발전량 예측 모델입니다.

모델 구조:
- 1단계 모델은 GFS/LDAPS 기상 feature만 사용해 발전기 운전 상태 regime 확률을 예측하는 LightGBM multiclass classifier입니다.
- SCADA는 train 기간에서만 regime pseudo-label을 만들기 위해 사용합니다. hidden test 예측 시점에는 SCADA 실측값을 사용하지 않습니다.
- 2단계 모델은 `kpx_group_1`, `kpx_group_2`, `kpx_group_3` 각각에 대해 독립적으로 학습한 LightGBM 회귀 모델입니다.
- 발전량 원값 대신 capacity factor(`generation_kWh / group_capacity_kWh`)를 타깃으로 학습하고, 예측 후 그룹별 설비용량을 곱한 뒤 물리적 상한으로 clip합니다.

Regime feature:
- `regime_proba_low_wind`
- `regime_proba_normal_ramp_up`
- `regime_proba_rated_or_saturated`
- `regime_proba_curtailment_suspected`
- `regime_proba_stopped_or_fault`
- `regime_proba_unstable_or_sensor_abnormal`
- `regime_pred_class_id`, `regime_pred_max_proba`, `regime_pred_entropy`

Validation:
- validation은 random split이 아니라 시간 기준 holdout입니다.
- validation에서는 regime classifier를 `2024-01-01 01:00:00` 이전의 SCADA/기상 겹침 row로만 학습한 뒤, 2024 validation 기간의 regime 확률을 예측합니다.
- 발전량 예측 LightGBM도 같은 기준으로 2024 이전 row를 학습하고 2024 row에서 검증합니다.
- 최종 제출 파일은 regime classifier와 발전량 모델을 사용 가능한 전체 train label 기간으로 다시 학습한 뒤 2025 test weather에 적용해 생성합니다.

Base feature:
- GFS/LDAPS 예보 집계 feature, 풍속 magnitude/direction/speed-power/shear feature, 그룹별 근접 grid feature, LDAPS-GFS 차이 feature, 시간 feature, group id/capacity, historical climatology feature를 사용합니다.

생성 산출물:
- 제출 파일: `open/lightgbm_regime_submit.csv`
- 모델 디렉터리: `open/lightgbm_regime_models`
- validation metrics: `open/lightgbm_regime_models/validation_metrics.csv`
- validation residuals: `open/lightgbm_regime_models/validation_predictions.csv`



## 요약

- 예측 파일: `open/lightgbm_regime_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 163806.64 MWh
- 최대 전체 발전량 시간: 2025-11-30 03:00:00 (56454.46 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.75223 |
| Local validation FiCR | 0.18597 |
| Local validation Score | 0.46910 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 6595.77 | 19017.77 | 57778.99 | 30.54% |
| kpx_group_2 | 7245.18 | 19236.50 | 63467.79 | 33.54% |
| kpx_group_3 | 4858.43 | 18495.28 | 42559.86 | 23.14% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 4990 | 3109.524 | 4778.604 | 0.20373 | 0.79627 | 0.21910 |
| kpx_group_2 | 4977 | 3277.518 | 4891.161 | 0.20377 | 0.79623 | 0.26274 |
| kpx_group_3 | 4567 | 4997.727 | 6726.242 | 0.33582 | 0.66418 | 0.07606 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -1061.580 | 3109.524 | 8508.039 | 0.14396 | 4575 | 4203 |
| kpx_group_2 | -536.597 | 3277.518 | 8458.281 | 0.15174 | 4813 | 3965 |
| kpx_group_3 | -2239.192 | 4997.727 | 12653.534 | 0.23799 | 4759 | 4019 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-22 05:00:00 | kpx_group_2 | 0.00 | 18846.19 | 18846.19 | 18846.19 |
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 18822.82 | 18822.82 | 18822.82 |
| 2024-02-13 23:00:00 | kpx_group_3 | 21130.67 | 2541.42 | -18589.25 | 18589.25 |
| 2024-01-22 10:00:00 | kpx_group_2 | 57.85 | 18605.17 | 18547.31 | 18547.31 |
| 2024-02-13 22:00:00 | kpx_group_3 | 21087.28 | 2541.42 | -18545.86 | 18545.86 |
| 2024-01-14 01:00:00 | kpx_group_3 | 21072.82 | 2541.42 | -18531.40 | 18531.40 |
| 2024-01-14 03:00:00 | kpx_group_3 | 21072.82 | 2541.42 | -18531.40 | 18531.40 |
| 2024-11-04 02:00:00 | kpx_group_3 | 21043.90 | 2541.42 | -18502.48 | 18502.48 |
