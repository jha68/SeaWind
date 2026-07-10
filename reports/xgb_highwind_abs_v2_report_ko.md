# XGBoost High-Wind Absolute Error V2 결과 보고서

생성 시각: 2026-07-10 13:59:22 UTC

## 모델 Run 설명

- 모델명: `XGBoost High-Wind Absolute Error V2`
- 모델 버전: `xgb_highwind_abs_v2`
- Run ID: `xgb_highwind_abs_v2`
- 생성 시각: 2026-07-10 13:59:22 UTC

이 run은 `gbdt_weighted_ensemble` 업그레이드 계획의 v2 atomic 후보입니다.

핵심 구조:
- 모델 family: `xgboost`
- objective/loss: `reg:absoluteerror`
- feature family: `highwind`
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
- 평균 official-style score: 0.580636
- 평균 MAE: 2171.12 kWh
- fold robust score: 0.567023

주의:
- 이 값은 hidden test 점수가 아니라 rolling OOF local validation 결과입니다.
- 이번 단계는 최소 후보 재학습이며, 아직 최종 v2 weighted ensemble은 만들지 않았습니다.



## 요약

- 예측 파일: `open/xgb_highwind_abs_v2_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 185090.60 MWh
- 최대 전체 발전량 시간: 2025-11-29 21:00:00 (59900.83 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.85716 |
| Local validation FiCR | 0.30411 |
| Local validation Score | 0.58064 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7171.63 | 21162.54 | 62823.45 | 33.20% |
| kpx_group_2 | 7738.50 | 20746.76 | 67789.28 | 35.83% |
| kpx_group_3 | 6218.94 | 19671.89 | 54477.87 | 29.61% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2241.879 | 3300.190 | 0.13976 | 0.86024 | 0.28531 |
| kpx_group_2 | 10450 | 2186.649 | 3293.581 | 0.13426 | 0.86574 | 0.37874 |
| kpx_group_3 | 6877 | 2084.845 | 3203.772 | 0.15451 | 0.84549 | 0.24829 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -574.847 | 2241.879 | 5449.432 | 0.10379 | 8529 | 8817 |
| kpx_group_2 | 15.939 | 2186.649 | 5414.966 | 0.10123 | 9623 | 7772 |
| kpx_group_3 | -431.374 | 2084.845 | 5688.669 | 0.09928 | 7078 | 5953 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 19913.86 | 19581.21 | 19581.21 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 19761.80 | 19429.15 | 19429.15 |
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 19790.99 | 19038.90 | 19038.90 |
| 2024-01-22 10:00:00 | kpx_group_2 | 57.85 | 18718.00 | 18660.15 | 18660.15 |
| 2024-01-24 06:00:00 | kpx_group_1 | 0.00 | 18609.18 | 18609.18 | 18609.18 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 18694.92 | 18593.68 | 18593.68 |
| 2024-01-22 11:00:00 | kpx_group_2 | 43.39 | 18627.92 | 18584.53 | 18584.53 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 18701.28 | 18527.72 | 18527.72 |
