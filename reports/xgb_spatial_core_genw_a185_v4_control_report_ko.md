# XGBoost Spatial Core Generation-Weighted A1.85 V4 Control 결과 보고서

생성 시각: 2026-07-14 15:11:58 UTC

## 모델 Run 설명

- 모델명: `XGBoost Spatial Core Generation-Weighted A1.85 V4 Control`
- 모델 버전: `xgb_spatial_core_genw_a185_v4_control`
- Run ID: `xgb_spatial_core_genw_a185_v4_control`
- 생성 시각: 2026-07-14 15:11:58 UTC

이 run은 GBDT v3 Spatial backbone paired validation 후보입니다.

핵심 설정:
- family: `xgboost`
- objective: `reg:absoluteerror`
- feature backbone: `spatial_core`
- generation weight: `1 + 1.85 * capacity_factor`, fold-train 평균 1로 정규화
- validation: `rolling_3fold_v3_frozen` target별 rolling 3-fold
- target: capacity factor
- 최종 모델: 사용 가능한 전체 label로 재학습
- clip: `capacity`

로컬 OOF 요약:
- 평균 target score: 0.597407
- 평균 MAE: 2207.95 kWh
- fold robust score: 0.583855

이 값은 hidden test 점수가 아니며 Spatial full backbone 채택 여부를 판정하기 위한 local rolling OOF 결과입니다.



## 요약

- 예측 파일: `open/xgb_spatial_core_genw_a185_v4_control_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 199699.23 MWh
- 최대 전체 발전량 시간: 2025-02-25 20:00:00 (59708.74 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86246 |
| Local validation FiCR | 0.33235 |
| Local validation Score | 0.59741 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7701.40 | 20963.30 | 67464.27 | 35.65% |
| kpx_group_2 | 8338.38 | 20775.99 | 73044.20 | 38.60% |
| kpx_group_3 | 6756.94 | 19873.89 | 59190.76 | 32.18% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2252.216 | 3265.377 | 0.13282 | 0.86718 | 0.31322 |
| kpx_group_2 | 10450 | 2284.501 | 3402.860 | 0.13240 | 0.86760 | 0.40433 |
| kpx_group_3 | 6877 | 2087.127 | 3156.285 | 0.14739 | 0.85261 | 0.27951 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -72.174 | 2252.216 | 5365.379 | 0.10427 | 9405 | 7987 |
| kpx_group_2 | 622.000 | 2284.501 | 5545.373 | 0.10576 | 10602 | 6810 |
| kpx_group_3 | 98.631 | 2087.127 | 5460.213 | 0.09939 | 7967 | 5103 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 20242.12 | 19909.46 | 19909.46 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 20062.92 | 19730.27 | 19730.27 |
| 2024-01-22 11:00:00 | kpx_group_2 | 43.39 | 19143.50 | 19100.11 | 19100.11 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 19156.85 | 19055.61 | 19055.61 |
| 2024-01-24 06:00:00 | kpx_group_1 | 0.00 | 18960.75 | 18960.75 | 18960.75 |
| 2024-01-22 10:00:00 | kpx_group_2 | 57.85 | 18990.27 | 18932.42 | 18932.42 |
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 19546.04 | 18793.96 | 18793.96 |
| 2024-01-22 16:00:00 | kpx_group_2 | 43.39 | 18820.21 | 18776.83 | 18776.83 |
