# CatBoost Spatial Full Generation-Weighted A1.85 V3 결과 보고서

생성 시각: 2026-07-12 23:40:05 UTC

## 모델 Run 설명

- 모델명: `CatBoost Spatial Full Generation-Weighted A1.85 V3`
- 모델 버전: `cat_spatial_full_genw_a185_v3`
- Run ID: `cat_spatial_full_genw_a185_v3`
- 생성 시각: 2026-07-12 23:40:05 UTC

이 run은 GBDT v3 Spatial backbone paired validation 후보입니다.

핵심 설정:
- family: `catboost`
- objective: `MAE`
- feature backbone: `spatial_full`
- generation weight: `1 + 1.85 * capacity_factor`, fold-train 평균 1로 정규화
- validation: `rolling_3fold_v3_frozen` target별 rolling 3-fold
- target: capacity factor
- 최종 모델: 사용 가능한 전체 label로 재학습
- clip: `capacity`

로컬 OOF 요약:
- 평균 target score: 0.591693
- 평균 MAE: 2105.78 kWh
- fold robust score: 0.576860

이 값은 hidden test 점수가 아니며 Spatial full backbone 채택 여부를 판정하기 위한 local rolling OOF 결과입니다.



## 요약

- 예측 파일: `open/cat_spatial_full_genw_a185_v3_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 188996.75 MWh
- 최대 전체 발전량 시간: 2025-02-25 03:00:00 (60364.69 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86037 |
| Local validation FiCR | 0.32301 |
| Local validation Score | 0.59169 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7319.35 | 21512.19 | 64117.52 | 33.89% |
| kpx_group_2 | 7869.35 | 21068.47 | 68935.51 | 36.43% |
| kpx_group_3 | 6386.27 | 19423.31 | 55943.73 | 30.41% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2177.576 | 3236.338 | 0.13680 | 0.86320 | 0.29574 |
| kpx_group_2 | 10450 | 2118.504 | 3252.981 | 0.13205 | 0.86795 | 0.40440 |
| kpx_group_3 | 6877 | 2021.247 | 3139.642 | 0.15004 | 0.84996 | 0.26890 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -433.834 | 2177.576 | 5360.621 | 0.10081 | 8400 | 8754 |
| kpx_group_2 | 171.437 | 2118.504 | 5307.991 | 0.09808 | 9441 | 7706 |
| kpx_group_3 | -249.263 | 2021.247 | 5476.132 | 0.09625 | 6701 | 6041 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 19663.17 | 19330.52 | 19330.52 |
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 19560.26 | 19227.61 | 19227.61 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 19083.51 | 19054.59 | 19054.59 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 19092.44 | 18991.19 | 18991.19 |
| 2024-01-23 07:00:00 | kpx_group_2 | 1113.66 | 19797.82 | 18684.15 | 18684.15 |
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 19395.67 | 18643.59 | 18643.59 |
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 18593.63 | 18593.63 | 18593.63 |
| 2023-12-16 09:00:00 | kpx_group_2 | 506.21 | 18850.47 | 18344.25 | 18344.25 |
