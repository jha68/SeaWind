# CatBoost Disagreement MAE V2 결과 보고서

생성 시각: 2026-07-10 13:32:28 UTC

## 모델 Run 설명

- 모델명: `CatBoost Disagreement MAE V2`
- 모델 버전: `cat_disagreement_mae_v2`
- Run ID: `cat_disagreement_mae_v2`
- 생성 시각: 2026-07-10 13:32:28 UTC

이 run은 `gbdt_weighted_ensemble` 업그레이드 계획의 v2 atomic 후보입니다.

핵심 구조:
- 모델 family: `catboost`
- objective/loss: `MAE`
- feature family: `disagreement`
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
- 평균 official-style score: 0.583758
- 평균 MAE: 2145.26 kWh
- fold robust score: 0.569963

주의:
- 이 값은 hidden test 점수가 아니라 rolling OOF local validation 결과입니다.
- 이번 단계는 최소 후보 재학습이며, 아직 최종 v2 weighted ensemble은 만들지 않았습니다.



## 요약

- 예측 파일: `open/cat_disagreement_mae_v2_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 186665.74 MWh
- 최대 전체 발전량 시간: 2025-11-29 21:00:00 (59368.97 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.85626 |
| Local validation FiCR | 0.31126 |
| Local validation Score | 0.58376 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7206.37 | 21310.79 | 63127.81 | 33.36% |
| kpx_group_2 | 7779.81 | 21483.30 | 68151.14 | 36.02% |
| kpx_group_3 | 6322.69 | 19279.55 | 55386.79 | 30.11% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2225.837 | 3313.445 | 0.14118 | 0.85882 | 0.28485 |
| kpx_group_2 | 10450 | 2165.132 | 3331.000 | 0.13636 | 0.86364 | 0.39128 |
| kpx_group_3 | 6877 | 2044.798 | 3171.269 | 0.15369 | 0.84631 | 0.25765 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -562.249 | 2225.837 | 5484.169 | 0.10305 | 8174 | 9052 |
| kpx_group_2 | 24.830 | 2165.132 | 5433.068 | 0.10024 | 9244 | 7986 |
| kpx_group_3 | -385.697 | 2044.798 | 5599.187 | 0.09737 | 6700 | 6150 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 20098.28 | 19765.62 | 19765.62 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 19944.87 | 19612.21 | 19612.21 |
| 2024-01-23 04:00:00 | kpx_group_2 | 607.45 | 20096.84 | 19489.39 | 19489.39 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 19429.82 | 19328.57 | 19328.57 |
| 2024-01-23 07:00:00 | kpx_group_2 | 1113.66 | 20413.20 | 19299.54 | 19299.54 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 19285.47 | 19256.54 | 19256.54 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 19289.40 | 19115.84 | 19115.84 |
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 19656.63 | 18904.55 | 18904.55 |
