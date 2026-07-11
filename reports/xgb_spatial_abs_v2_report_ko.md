# XGBoost Spatial Absolute Error V2 결과 보고서

생성 시각: 2026-07-11 14:25:06 UTC

## 모델 Run 설명

- 모델명: `XGBoost Spatial Absolute Error V2`
- 모델 버전: `xgb_spatial_abs_v2`
- Run ID: `xgb_spatial_abs_v2`
- 생성 시각: 2026-07-11 14:25:06 UTC

이 run은 `gbdt_weighted_ensemble` 업그레이드 계획의 v2 atomic 후보입니다.

핵심 구조:
- 모델 family: `xgboost`
- objective/loss: `reg:absoluteerror`
- feature family: `spatial_full`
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
- 평균 official-style score: 0.587482
- 평균 MAE: 2126.99 kWh
- fold robust score: 0.571778

주의:
- 이 값은 hidden test 점수가 아니라 rolling OOF local validation 결과입니다.
- 이번 단계는 최소 후보 재학습이며, 아직 최종 v2 weighted ensemble은 만들지 않았습니다.



## 요약

- 예측 파일: `open/xgb_spatial_abs_v2_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 185423.62 MWh
- 최대 전체 발전량 시간: 2025-01-13 06:00:00 (60116.94 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86012 |
| Local validation FiCR | 0.31484 |
| Local validation Score | 0.58748 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7208.77 | 21165.24 | 63148.80 | 33.37% |
| kpx_group_2 | 7761.43 | 21402.60 | 67990.11 | 35.93% |
| kpx_group_3 | 6196.88 | 19518.09 | 54284.71 | 29.51% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2181.702 | 3217.401 | 0.13571 | 0.86429 | 0.30058 |
| kpx_group_2 | 10450 | 2125.602 | 3213.128 | 0.13065 | 0.86935 | 0.39477 |
| kpx_group_3 | 6877 | 2073.673 | 3189.780 | 0.15326 | 0.84674 | 0.24916 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -509.903 | 2181.702 | 5320.627 | 0.10100 | 8736 | 8636 |
| kpx_group_2 | 88.707 | 2125.602 | 5227.967 | 0.09841 | 9801 | 7574 |
| kpx_group_3 | -427.854 | 2073.673 | 5705.055 | 0.09875 | 7069 | 5899 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 19368.64 | 19339.72 | 19339.72 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 19354.35 | 19253.11 | 19253.11 |
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 19321.69 | 18989.04 | 18989.04 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 19303.49 | 18970.84 | 18970.84 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 19020.70 | 18847.14 | 18847.14 |
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 19493.52 | 18741.44 | 18741.44 |
| 2024-01-22 10:00:00 | kpx_group_2 | 57.85 | 18656.03 | 18598.17 | 18598.17 |
| 2024-01-24 05:00:00 | kpx_group_1 | 0.00 | 18513.04 | 18513.04 | 18513.04 |
