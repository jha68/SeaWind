# XGBoost Spatial Full Generation-Weighted A1.85 V3 결과 보고서

생성 시각: 2026-07-12 23:40:08 UTC

## 모델 Run 설명

- 모델명: `XGBoost Spatial Full Generation-Weighted A1.85 V3`
- 모델 버전: `xgb_spatial_full_genw_a185_v3`
- Run ID: `xgb_spatial_full_genw_a185_v3`
- 생성 시각: 2026-07-12 23:40:08 UTC

이 run은 GBDT v3 Spatial backbone paired validation 후보입니다.

핵심 설정:
- family: `xgboost`
- objective: `reg:absoluteerror`
- feature backbone: `spatial_full`
- generation weight: `1 + 1.85 * capacity_factor`, fold-train 평균 1로 정규화
- validation: `rolling_3fold_v3_frozen` target별 rolling 3-fold
- target: capacity factor
- 최종 모델: 사용 가능한 전체 label로 재학습
- clip: `capacity`

로컬 OOF 요약:
- 평균 target score: 0.599613
- 평균 MAE: 2178.53 kWh
- fold robust score: 0.584092

이 값은 hidden test 점수가 아니며 Spatial full backbone 채택 여부를 판정하기 위한 local rolling OOF 결과입니다.



## 요약

- 예측 파일: `open/xgb_spatial_full_genw_a185_v3_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 199346.75 MWh
- 최대 전체 발전량 시간: 2025-02-25 04:00:00 (61163.18 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86365 |
| Local validation FiCR | 0.33558 |
| Local validation Score | 0.59961 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7689.52 | 21492.23 | 67360.22 | 35.60% |
| kpx_group_2 | 8314.08 | 21600.00 | 72831.31 | 38.49% |
| kpx_group_3 | 6752.88 | 19536.53 | 59155.22 | 32.16% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2223.771 | 3230.048 | 0.13206 | 0.86794 | 0.31588 |
| kpx_group_2 | 10450 | 2219.420 | 3322.697 | 0.13010 | 0.86990 | 0.41522 |
| kpx_group_3 | 6877 | 2092.390 | 3151.221 | 0.14688 | 0.85312 | 0.27563 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -75.294 | 2223.771 | 5343.867 | 0.10295 | 9439 | 7939 |
| kpx_group_2 | 633.642 | 2219.420 | 5458.825 | 0.10275 | 10661 | 6688 |
| kpx_group_3 | 128.316 | 2092.390 | 5503.055 | 0.09964 | 7915 | 5169 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2023-12-16 09:00:00 | kpx_group_2 | 506.21 | 19683.91 | 19177.70 | 19177.70 |
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 19760.23 | 19008.14 | 19008.14 |
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 19272.66 | 18940.00 | 18940.00 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 18894.28 | 18865.36 | 18865.36 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 18787.60 | 18686.36 | 18686.36 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 18980.14 | 18647.48 | 18647.48 |
| 2023-12-16 10:00:00 | kpx_group_2 | 1026.88 | 19479.64 | 18452.75 | 18452.75 |
| 2024-01-23 04:00:00 | kpx_group_2 | 607.45 | 18953.28 | 18345.83 | 18345.83 |
