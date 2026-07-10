# XGBoost Disagreement Absolute Error V2 결과 보고서

생성 시각: 2026-07-10 14:11:44 UTC

## 모델 Run 설명

- 모델명: `XGBoost Disagreement Absolute Error V2`
- 모델 버전: `xgb_disagreement_abs_v2`
- Run ID: `xgb_disagreement_abs_v2`
- 생성 시각: 2026-07-10 14:11:44 UTC

이 run은 `gbdt_weighted_ensemble` 업그레이드 계획의 v2 atomic 후보입니다.

핵심 구조:
- 모델 family: `xgboost`
- objective/loss: `reg:absoluteerror`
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
- 평균 official-style score: 0.581901
- 평균 MAE: 2170.05 kWh
- fold robust score: 0.568162

주의:
- 이 값은 hidden test 점수가 아니라 rolling OOF local validation 결과입니다.
- 이번 단계는 최소 후보 재학습이며, 아직 최종 v2 weighted ensemble은 만들지 않았습니다.



## 요약

- 예측 파일: `open/xgb_disagreement_abs_v2_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 184941.06 MWh
- 최대 전체 발전량 시간: 2025-11-29 23:00:00 (59421.56 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.85730 |
| Local validation FiCR | 0.30650 |
| Local validation Score | 0.58190 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7172.77 | 21142.97 | 62833.48 | 33.21% |
| kpx_group_2 | 7736.01 | 20704.67 | 67767.47 | 35.81% |
| kpx_group_3 | 6203.21 | 19561.78 | 54340.12 | 29.54% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2235.726 | 3291.211 | 0.13947 | 0.86053 | 0.28450 |
| kpx_group_2 | 10450 | 2188.240 | 3299.110 | 0.13452 | 0.86548 | 0.38248 |
| kpx_group_3 | 6877 | 2086.174 | 3211.853 | 0.15412 | 0.84588 | 0.25254 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -570.530 | 2235.726 | 5430.198 | 0.10351 | 8505 | 8856 |
| kpx_group_2 | 23.583 | 2188.240 | 5415.285 | 0.10131 | 9640 | 7742 |
| kpx_group_3 | -410.069 | 2086.174 | 5675.820 | 0.09934 | 7011 | 5928 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 19781.29 | 19448.64 | 19448.64 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 19429.10 | 19096.45 | 19096.45 |
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 19613.00 | 18860.92 | 18860.92 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 18951.15 | 18777.60 | 18777.60 |
| 2024-01-22 11:00:00 | kpx_group_2 | 43.39 | 18775.41 | 18732.02 | 18732.02 |
| 2024-01-22 10:00:00 | kpx_group_2 | 57.85 | 18728.83 | 18670.97 | 18670.97 |
| 2024-01-23 04:00:00 | kpx_group_2 | 607.45 | 19263.51 | 18656.06 | 18656.06 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 18625.76 | 18596.83 | 18596.83 |
