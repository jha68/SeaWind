# CatBoost Spatial Core Generation-Weighted A1.85 V4 Control 결과 보고서

생성 시각: 2026-07-14 15:11:54 UTC

## 모델 Run 설명

- 모델명: `CatBoost Spatial Core Generation-Weighted A1.85 V4 Control`
- 모델 버전: `cat_spatial_core_genw_a185_v4_control`
- Run ID: `cat_spatial_core_genw_a185_v4_control`
- 생성 시각: 2026-07-14 15:11:54 UTC

이 run은 GBDT v3 Spatial backbone paired validation 후보입니다.

핵심 설정:
- family: `catboost`
- objective: `MAE`
- feature backbone: `spatial_core`
- generation weight: `1 + 1.85 * capacity_factor`, fold-train 평균 1로 정규화
- validation: `rolling_3fold_v3_frozen` target별 rolling 3-fold
- target: capacity factor
- 최종 모델: 사용 가능한 전체 label로 재학습
- clip: `capacity`

로컬 OOF 요약:
- 평균 target score: 0.583841
- 평균 MAE: 2147.85 kWh
- fold robust score: 0.569921

이 값은 hidden test 점수가 아니며 Spatial full backbone 채택 여부를 판정하기 위한 local rolling OOF 결과입니다.



## 요약

- 예측 파일: `open/cat_spatial_core_genw_a185_v4_control_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 188150.32 MWh
- 최대 전체 발전량 시간: 2025-12-04 06:00:00 (58172.63 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.85710 |
| Local validation FiCR | 0.31059 |
| Local validation Score | 0.58384 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7271.99 | 20667.94 | 63702.61 | 33.67% |
| kpx_group_2 | 7845.59 | 21014.72 | 68727.34 | 36.32% |
| kpx_group_3 | 6360.77 | 19505.09 | 55720.37 | 30.29% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2231.471 | 3301.054 | 0.14054 | 0.85946 | 0.27840 |
| kpx_group_2 | 10450 | 2166.354 | 3328.036 | 0.13532 | 0.86468 | 0.39396 |
| kpx_group_3 | 6877 | 2045.715 | 3168.223 | 0.15286 | 0.84714 | 0.25940 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -492.654 | 2231.471 | 5452.488 | 0.10331 | 8263 | 9007 |
| kpx_group_2 | 99.556 | 2166.354 | 5456.262 | 0.10029 | 9289 | 7915 |
| kpx_group_3 | -298.898 | 2045.715 | 5531.088 | 0.09741 | 6709 | 6069 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 20220.98 | 19888.32 | 19888.32 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 19645.01 | 19616.08 | 19616.08 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 19929.84 | 19597.19 | 19597.19 |
| 2024-01-22 11:00:00 | kpx_group_2 | 43.39 | 19309.19 | 19265.80 | 19265.80 |
| 2024-01-23 07:00:00 | kpx_group_2 | 1113.66 | 20305.33 | 19191.67 | 19191.67 |
| 2024-01-22 10:00:00 | kpx_group_2 | 57.85 | 19195.29 | 19137.43 | 19137.43 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 19248.85 | 19075.29 | 19075.29 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 19149.87 | 19048.63 | 19048.63 |
