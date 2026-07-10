# XGBoost Spatial Pseudo-Huber V2 결과 보고서

생성 시각: 2026-07-10 13:47:54 UTC

## 모델 Run 설명

- 모델명: `XGBoost Spatial Pseudo-Huber V2`
- 모델 버전: `xgb_spatial_pseudohuber_v2`
- Run ID: `xgb_spatial_pseudohuber_v2`
- 생성 시각: 2026-07-10 13:47:54 UTC

이 run은 `gbdt_weighted_ensemble` 업그레이드 계획의 v2 atomic 후보입니다.

핵심 구조:
- 모델 family: `xgboost`
- objective/loss: `reg:pseudohubererror`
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
- 평균 official-style score: 0.584750
- 평균 MAE: 2205.09 kWh
- fold robust score: 0.569899

주의:
- 이 값은 hidden test 점수가 아니라 rolling OOF local validation 결과입니다.
- 이번 단계는 최소 후보 재학습이며, 아직 최종 v2 weighted ensemble은 만들지 않았습니다.



## 요약

- 예측 파일: `open/xgb_spatial_pseudohuber_v2_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 189094.43 MWh
- 최대 전체 발전량 시간: 2025-01-13 06:00:00 (59664.57 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86023 |
| Local validation FiCR | 0.30927 |
| Local validation Score | 0.58475 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7367.70 | 20937.38 | 64541.05 | 34.11% |
| kpx_group_2 | 7902.78 | 20967.74 | 69228.35 | 36.59% |
| kpx_group_3 | 6315.64 | 19173.36 | 55325.04 | 30.07% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2251.407 | 3248.261 | 0.13542 | 0.86458 | 0.29442 |
| kpx_group_2 | 10450 | 2175.547 | 3216.534 | 0.12881 | 0.87119 | 0.38832 |
| kpx_group_3 | 6877 | 2188.315 | 3268.320 | 0.15507 | 0.84493 | 0.24506 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -296.881 | 2251.407 | 5359.018 | 0.10423 | 9419 | 7992 |
| kpx_group_2 | 283.745 | 2175.547 | 5258.446 | 0.10072 | 10279 | 7107 |
| kpx_group_3 | -222.180 | 2188.315 | 5765.570 | 0.10421 | 7844 | 5238 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 20164.47 | 19412.38 | 19412.38 |
| 2023-12-16 09:00:00 | kpx_group_2 | 506.21 | 19632.72 | 19126.51 | 19126.51 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 19032.64 | 19003.72 | 19003.72 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 19028.47 | 18927.23 | 18927.23 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 18634.46 | 18460.90 | 18460.90 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 18713.94 | 18381.28 | 18381.28 |
| 2023-12-16 10:00:00 | kpx_group_2 | 1026.88 | 19377.52 | 18350.64 | 18350.64 |
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 18572.35 | 18239.70 | 18239.70 |
