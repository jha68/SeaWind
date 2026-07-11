# CatBoost Spatial MAE V2 Hardened 결과 보고서

생성 시각: 2026-07-11 09:19:47 UTC

## 모델 Run 설명

- 모델명: `CatBoost Spatial MAE V2 Hardened`
- 모델 버전: `cat_spatial_mae_v2_hardened`
- Run ID: `cat_spatial_mae_v2_hardened`
- 생성 시각: 2026-07-11 09:19:47 UTC

이 run은 `gbdt_weighted_ensemble` 업그레이드 계획의 v2 atomic 후보입니다.

핵심 구조:
- 모델 family: `catboost`
- objective/loss: `MAE`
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
- 평균 official-style score: 0.589714
- 평균 MAE: 2107.57 kWh
- fold robust score: 0.575241

주의:
- 이 값은 hidden test 점수가 아니라 rolling OOF local validation 결과입니다.
- 이번 단계는 최소 후보 재학습이며, 아직 최종 v2 weighted ensemble은 만들지 않았습니다.



## 요약

- 예측 파일: `open/cat_spatial_mae_v2_hardened_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 186954.04 MWh
- 최대 전체 발전량 시간: 2025-02-25 03:00:00 (60688.75 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.85955 |
| Local validation FiCR | 0.31987 |
| Local validation Score | 0.58971 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7246.91 | 21430.89 | 63482.97 | 33.55% |
| kpx_group_2 | 7798.61 | 21249.79 | 68315.84 | 36.10% |
| kpx_group_3 | 6296.26 | 19981.52 | 55155.23 | 29.98% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2183.511 | 3255.061 | 0.13792 | 0.86208 | 0.29674 |
| kpx_group_2 | 10450 | 2118.442 | 3246.887 | 0.13275 | 0.86725 | 0.39956 |
| kpx_group_3 | 6877 | 2020.747 | 3130.528 | 0.15067 | 0.84933 | 0.26332 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -506.919 | 2183.511 | 5403.380 | 0.10109 | 8258 | 8922 |
| kpx_group_2 | 111.229 | 2118.442 | 5338.662 | 0.09808 | 9462 | 7749 |
| kpx_group_3 | -310.206 | 2020.747 | 5547.753 | 0.09623 | 6785 | 5998 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 19719.96 | 19387.31 | 19387.31 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 19353.25 | 19324.32 | 19324.32 |
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 19581.87 | 19249.22 | 19249.22 |
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 19761.59 | 19009.50 | 19009.50 |
| 2024-01-24 05:00:00 | kpx_group_2 | 2068.23 | 20707.26 | 18639.03 | 18639.03 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 18489.78 | 18388.53 | 18388.53 |
| 2024-01-23 07:00:00 | kpx_group_2 | 1113.66 | 19484.81 | 18371.15 | 18371.15 |
| 2024-01-24 05:00:00 | kpx_group_1 | 0.00 | 18293.17 | 18293.17 | 18293.17 |
