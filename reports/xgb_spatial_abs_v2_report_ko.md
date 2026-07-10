# XGBoost Spatial Absolute Error V2 결과 보고서

생성 시각: 2026-07-10 11:35:34 UTC

## 모델 Run 설명

- 모델명: `XGBoost Spatial Absolute Error V2`
- 모델 버전: `xgb_spatial_abs_v2`
- Run ID: `xgb_spatial_abs_v2`
- 생성 시각: 2026-07-10 11:35:34 UTC

이 run은 `gbdt_weighted_ensemble` 업그레이드 계획의 3단계 최소 atomic 후보입니다.

핵심 구조:
- 모델 family: `xgboost`
- objective/loss: `reg:absoluteerror`
- feature 생성: `features_gbdt_v2.py`
- target: 발전량 원값이 아니라 capacity factor
- 학습 단위: `kpx_group_1`, `kpx_group_2`, `kpx_group_3`별 독립 모델
- 검증 방식: `validation_gbdt_v2.py`의 target별 rolling fold
- 최종 제출 모델: 사용 가능한 전체 label row로 다시 학습

사용 feature:
- 시간 feature: hour/month/dayofyear sin/cos, winter/daytime flag 등
- GFS/LDAPS global weather 통계
- 터빈 좌표 기반 group별 nearest grid 및 inverse-distance weighted spatial feature
- cleaned high-wind/cutout-risk feature
- LDAPS-GFS disagreement feature

로컬 OOF 요약:
- 평균 official-style score: 0.585603
- 평균 MAE: 2135.68 kWh
- fold robust score: 0.570668

주의:
- 이 값은 hidden test 점수가 아니라 rolling OOF local validation 결과입니다.
- 이번 단계는 최소 후보 재학습이며, 아직 최종 v2 weighted ensemble은 만들지 않았습니다.



## 요약

- 예측 파일: `open/xgb_spatial_abs_v2_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 185365.52 MWh
- 최대 전체 발전량 시간: 2025-11-29 23:00:00 (60523.84 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.85988 |
| Local validation FiCR | 0.31132 |
| Local validation Score | 0.58560 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7206.42 | 21291.39 | 63128.21 | 33.36% |
| kpx_group_2 | 7756.34 | 21281.89 | 67945.53 | 35.91% |
| kpx_group_3 | 6197.69 | 20055.26 | 54291.77 | 29.51% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2200.999 | 3240.071 | 0.13679 | 0.86321 | 0.29293 |
| kpx_group_2 | 10450 | 2132.973 | 3229.609 | 0.13127 | 0.86873 | 0.38980 |
| kpx_group_3 | 6877 | 2073.081 | 3173.845 | 0.15229 | 0.84771 | 0.25124 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -528.281 | 2200.999 | 5394.099 | 0.10190 | 8610 | 8769 |
| kpx_group_2 | 61.691 | 2132.973 | 5310.024 | 0.09875 | 9728 | 7655 |
| kpx_group_3 | -368.649 | 2073.081 | 5673.247 | 0.09872 | 7184 | 5824 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 19686.14 | 18934.05 | 18934.05 |
| 2023-12-16 09:00:00 | kpx_group_2 | 506.21 | 19437.24 | 18931.03 | 18931.03 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 18976.86 | 18875.62 | 18875.62 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 18854.38 | 18825.46 | 18825.46 |
| 2024-01-22 16:00:00 | kpx_group_2 | 43.39 | 18868.01 | 18824.62 | 18824.62 |
| 2024-01-24 05:00:00 | kpx_group_1 | 0.00 | 18720.54 | 18720.54 | 18720.54 |
| 2024-01-22 10:00:00 | kpx_group_2 | 57.85 | 18706.63 | 18648.78 | 18648.78 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 18787.84 | 18614.28 | 18614.28 |
