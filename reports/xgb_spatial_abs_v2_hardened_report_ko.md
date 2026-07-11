# XGBoost Spatial Absolute Error V2 Hardened 결과 보고서

생성 시각: 2026-07-11 09:19:48 UTC

## 모델 Run 설명

- 모델명: `XGBoost Spatial Absolute Error V2 Hardened`
- 모델 버전: `xgb_spatial_abs_v2_hardened`
- Run ID: `xgb_spatial_abs_v2_hardened`
- 생성 시각: 2026-07-11 09:19:48 UTC

이 run은 `gbdt_weighted_ensemble` 업그레이드 계획의 v2 atomic 후보입니다.

핵심 구조:
- 모델 family: `xgboost`
- objective/loss: `reg:absoluteerror`
- feature family: `spatial_full_hardened`
- clip policy: `capacity`
- feature 생성: `features_gbdt_v2.py`
- target: 발전량 원값이 아니라 capacity factor
- 학습 단위: `kpx_group_1`, `kpx_group_2`, `kpx_group_3`별 독립 모델
- 검증 방식: `validation_gbdt_v2.py`의 target별 rolling fold
- 최종 제출 모델: 사용 가능한 전체 label row로 다시 학습

사용 feature:
- 시간 feature: hour/month/dayofyear sin/cos, winter/daytime flag 등
- GFS/LDAPS global weather 통계 및 선택된 feature family
- 터빈 좌표 기반 group별 nearest grid 및 inverse-distance weighted spatial feature
- highwind 후보는 cleaned high-wind/cutout-risk feature를 강조
- disagreement 후보는 LDAPS-GFS disagreement feature를 강조

로컬 OOF 요약:
- 평균 official-style score: 0.587079
- 평균 MAE: 2126.28 kWh
- fold robust score: 0.571753

주의:
- 이 값은 hidden test 점수가 아니라 rolling OOF local validation 결과입니다.
- 이번 단계는 최소 후보 재학습이며, 아직 최종 v2 weighted ensemble은 만들지 않았습니다.



## 요약

- 예측 파일: `open/xgb_spatial_abs_v2_hardened_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 185304.50 MWh
- 최대 전체 발전량 시간: 2025-02-25 03:00:00 (60158.51 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.85998 |
| Local validation FiCR | 0.31417 |
| Local validation Score | 0.58708 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7217.69 | 21600.00 | 63227.00 | 33.42% |
| kpx_group_2 | 7746.94 | 21162.62 | 67863.19 | 35.87% |
| kpx_group_3 | 6188.85 | 19349.48 | 54214.31 | 29.47% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2195.562 | 3238.021 | 0.13678 | 0.86322 | 0.29557 |
| kpx_group_2 | 10450 | 2120.418 | 3213.026 | 0.13064 | 0.86936 | 0.39466 |
| kpx_group_3 | 6877 | 2062.847 | 3170.122 | 0.15263 | 0.84737 | 0.25229 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -523.038 | 2195.562 | 5363.004 | 0.10165 | 8712 | 8672 |
| kpx_group_2 | 59.693 | 2120.418 | 5240.599 | 0.09817 | 9655 | 7728 |
| kpx_group_3 | -414.206 | 2062.847 | 5644.316 | 0.09823 | 7065 | 5929 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 19257.97 | 19156.73 | 19156.73 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 19198.76 | 19025.20 | 19025.20 |
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 19761.83 | 19009.75 | 19009.75 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 18926.51 | 18897.58 | 18897.58 |
| 2023-12-16 09:00:00 | kpx_group_2 | 506.21 | 19330.88 | 18824.67 | 18824.67 |
| 2024-01-22 10:00:00 | kpx_group_2 | 57.85 | 18861.45 | 18803.60 | 18803.60 |
| 2024-01-24 06:00:00 | kpx_group_1 | 0.00 | 18571.39 | 18571.39 | 18571.39 |
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 18446.54 | 18446.54 | 18446.54 |
