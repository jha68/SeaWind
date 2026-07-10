# CatBoost Spatial MAE V2 결과 보고서

생성 시각: 2026-07-10 11:11:46 UTC

## 모델 Run 설명

- 모델명: `CatBoost Spatial MAE V2`
- 모델 버전: `cat_spatial_mae_v2`
- Run ID: `cat_spatial_mae_v2`
- 생성 시각: 2026-07-10 11:11:46 UTC

이 run은 `gbdt_weighted_ensemble` 업그레이드 계획의 3단계 최소 atomic 후보입니다.

핵심 구조:
- 모델 family: `catboost`
- objective/loss: `MAE`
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
- 평균 official-style score: 0.587871
- 평균 MAE: 2106.08 kWh
- fold robust score: 0.573720

주의:
- 이 값은 hidden test 점수가 아니라 rolling OOF local validation 결과입니다.
- 이번 단계는 최소 후보 재학습이며, 아직 최종 v2 weighted ensemble은 만들지 않았습니다.



## 요약

- 예측 파일: `open/cat_spatial_mae_v2_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 187294.65 MWh
- 최대 전체 발전량 시간: 2025-11-29 21:00:00 (59912.72 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.85946 |
| Local validation FiCR | 0.31629 |
| Local validation Score | 0.58787 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7260.33 | 21095.18 | 63600.48 | 33.61% |
| kpx_group_2 | 7810.80 | 20992.13 | 68422.58 | 36.16% |
| kpx_group_3 | 6309.54 | 19651.63 | 55271.58 | 30.05% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2179.903 | 3243.911 | 0.13747 | 0.86253 | 0.29660 |
| kpx_group_2 | 10450 | 2122.348 | 3257.728 | 0.13348 | 0.86652 | 0.39539 |
| kpx_group_3 | 6877 | 2015.998 | 3122.520 | 0.15068 | 0.84932 | 0.25687 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -492.311 | 2179.903 | 5365.006 | 0.10092 | 8372 | 8857 |
| kpx_group_2 | 100.603 | 2122.348 | 5322.312 | 0.09826 | 9371 | 7822 |
| kpx_group_3 | -339.975 | 2015.998 | 5526.162 | 0.09600 | 6648 | 6118 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 19244.18 | 19215.25 | 19215.25 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 19362.03 | 19029.38 | 19029.38 |
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 19717.73 | 18965.64 | 18965.64 |
| 2024-01-24 05:00:00 | kpx_group_1 | 0.00 | 18765.79 | 18765.79 | 18765.79 |
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 19001.65 | 18669.00 | 18669.00 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 18743.86 | 18642.62 | 18642.62 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 18801.64 | 18628.09 | 18628.09 |
| 2024-01-23 07:00:00 | kpx_group_2 | 1113.66 | 19686.79 | 18573.12 | 18573.12 |
