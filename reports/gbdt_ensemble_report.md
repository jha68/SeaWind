# GBDT Ensemble 결과 보고서

생성 시각: 2026-07-07 05:53:42 UTC

## 모델 Run 설명

- 모델명: `GBDT Ensemble`
- 모델 버전: `gbdt_ensemble_v1`
- Run ID: `gbdt_ensemble`
- 생성 시각: 2026-07-07 05:53:42 UTC

이 run은 요청한 `gbdt_ensemble` 모델 계열입니다. 발전량 원값 대신 capacity factor를 타깃으로 사용하고, KPX 그룹별 개별 모델을 학습한 뒤 shared capacity-factor 모델과 ensemble합니다.

모델 구조:
- 타깃 변환: 각 그룹의 발전량을 `generation_kWh / group_capacity_kWh` 형태의 capacity factor로 변환해 학습합니다.
- 그룹별 모델: `kpx_group_1`, `kpx_group_2`, `kpx_group_3` 각각에 대해 LightGBM L1, LightGBM L2, CatBoost MAE 모델을 독립적으로 학습합니다.
- Shared 모델: `(timestamp, group)` row를 세로로 쌓고 `group_id`, `group_capacity` feature를 추가해 LightGBM L1 shared 모델을 학습합니다.
- 최종 blend: `0.70 * group_model_blend + 0.30 * shared_model`입니다. group blend는 `0.50 * lgb_l1 + 0.25 * lgb_l2 + 0.25 * cat_mae`입니다.

Feature engineering:
- LDAPS/GFS grid 예보를 forecast timestamp 기준으로 mean, std, min, max 집계합니다.
- U/V 성분으로 wind speed magnitude, direction sine/cosine, squared speed, clipped cubed speed, shear feature를 생성합니다.
- 허브고도 근처 proxy로 GFS 80m/100m wind speed와 LDAPS 50m mean wind estimate를 사용합니다.
- 그룹별 권장 LDAPS 근접 grid와 GFS grid 5를 사용해 grid-level wind feature와 근접 grid 통계를 추가합니다.
- LDAPS와 GFS의 풍속 차이/비율 feature를 추가해 예보 불확실성을 반영합니다.
- hour, month, day, day of week, day of year, cyclic encoding, weekend flag 등의 시간 feature를 추가합니다.
- 과거 라벨로 month-hour, day-of-year-hour, month, hour 기반 climatology feature를 만듭니다. 2024 validation에서는 validation leakage를 막기 위해 pre-2024 라벨만 사용합니다.

Validation:
- validation은 random split이 아니라 시간 기준 holdout입니다.
- `2024-01-01 01:00:00` 이전 row로 validation training을 하고, 이후 row로 validation score를 계산합니다.
- group 3은 2022 라벨 결측 기간을 자연스럽게 제외하고 사용 가능한 labeled row만 학습/검증에 사용합니다.
- local validation metric은 공개 DACON 산식처럼 10% capacity filter와 FiCR threshold를 적용합니다.

생성 산출물:
- 제출 파일: `open/gbdt_ensemble_submit.csv`
- 모델 디렉터리: `open/gbdt_ensemble_models`
- validation metrics: `open/gbdt_ensemble_models/validation_metrics.csv`
- validation residuals: `open/gbdt_ensemble_models/validation_predictions.csv`



## 요약

- 예측 파일: `open/gbdt_ensemble_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 162230.26 MWh
- 최대 전체 발전량 시간: 2025-11-29 22:00:00 (56770.62 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.75860 |
| Local validation FiCR | 0.17843 |
| Local validation Score | 0.46851 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 6573.65 | 19397.63 | 57585.14 | 30.43% |
| kpx_group_2 | 7004.81 | 19375.98 | 61362.15 | 32.43% |
| kpx_group_3 | 4940.98 | 18149.65 | 43282.97 | 23.53% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 4990 | 3487.958 | 5132.989 | 0.21185 | 0.78815 | 0.20798 |
| kpx_group_2 | 4977 | 3641.959 | 5337.143 | 0.21442 | 0.78558 | 0.23854 |
| kpx_group_3 | 4567 | 4712.215 | 6263.315 | 0.29794 | 0.70206 | 0.08877 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -797.872 | 3487.958 | 8992.639 | 0.16148 | 4785 | 3993 |
| kpx_group_2 | -457.258 | 3641.959 | 9401.602 | 0.16861 | 4932 | 3846 |
| kpx_group_3 | -1372.171 | 4712.215 | 11218.105 | 0.22439 | 5014 | 3764 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-02-14 04:00:00 | kpx_group_1 | 21217.45 | 1611.48 | -19605.97 | 19605.97 |
| 2024-02-14 05:00:00 | kpx_group_1 | 21217.45 | 1616.42 | -19601.03 | 19601.03 |
| 2024-02-14 03:00:00 | kpx_group_1 | 21188.53 | 1641.87 | -19546.66 | 19546.66 |
| 2024-02-14 06:00:00 | kpx_group_1 | 21202.99 | 1688.24 | -19514.75 | 19514.75 |
| 2024-02-13 22:00:00 | kpx_group_2 | 21072.82 | 1633.59 | -19439.23 | 19439.23 |
| 2024-02-13 17:00:00 | kpx_group_2 | 21072.82 | 1660.85 | -19411.97 | 19411.97 |
| 2024-02-13 23:00:00 | kpx_group_2 | 21043.90 | 1632.41 | -19411.48 | 19411.48 |
| 2024-02-14 02:00:00 | kpx_group_1 | 21014.97 | 1667.64 | -19347.32 | 19347.32 |
