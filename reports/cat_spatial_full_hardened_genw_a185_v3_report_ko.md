# CatBoost Spatial Full Hardened Generation-Weighted A1.85 V3 결과 보고서

생성 시각: 2026-07-14 15:11:53 UTC

## 모델 Run 설명

- 모델명: `CatBoost Spatial Full Hardened Generation-Weighted A1.85 V3`
- 모델 버전: `cat_spatial_full_hardened_genw_a185_v3`
- Run ID: `cat_spatial_full_hardened_genw_a185_v3`
- 생성 시각: 2026-07-14 15:11:53 UTC

이 run은 GBDT v3 Spatial backbone paired validation 후보입니다.

핵심 설정:
- family: `catboost`
- objective: `MAE`
- feature backbone: `spatial_full_hardened`
- generation weight: `1 + 1.85 * capacity_factor`, fold-train 평균 1로 정규화
- validation: `rolling_3fold_v3_frozen` target별 rolling 3-fold
- target: capacity factor
- 최종 모델: 사용 가능한 전체 label로 재학습
- clip: `capacity`

로컬 OOF 요약:
- 평균 target score: 0.589866
- 평균 MAE: 2109.71 kWh
- fold robust score: 0.575485

이 값은 hidden test 점수가 아니며 Spatial full backbone 채택 여부를 판정하기 위한 local rolling OOF 결과입니다.



## 요약

- 예측 파일: `open/cat_spatial_full_hardened_genw_a185_v3_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 188838.25 MWh
- 최대 전체 발전량 시간: 2025-02-25 03:00:00 (59434.54 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.85985 |
| Local validation FiCR | 0.31988 |
| Local validation Score | 0.58987 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7303.98 | 21228.80 | 63982.86 | 33.81% |
| kpx_group_2 | 7882.45 | 21452.18 | 69050.30 | 36.49% |
| kpx_group_3 | 6370.44 | 18965.80 | 55805.09 | 30.34% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2178.972 | 3241.151 | 0.13711 | 0.86289 | 0.29835 |
| kpx_group_2 | 10450 | 2118.980 | 3257.376 | 0.13228 | 0.86772 | 0.39973 |
| kpx_group_3 | 6877 | 2031.165 | 3149.121 | 0.15106 | 0.84894 | 0.26157 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -439.707 | 2178.972 | 5355.546 | 0.10088 | 8422 | 8801 |
| kpx_group_2 | 169.606 | 2118.980 | 5348.410 | 0.09810 | 9464 | 7692 |
| kpx_group_3 | -278.749 | 2031.165 | 5513.704 | 0.09672 | 6642 | 6082 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 19719.08 | 19386.43 | 19386.43 |
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 18958.85 | 18958.85 | 18958.85 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 18932.57 | 18903.64 | 18903.64 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 19205.20 | 18872.55 | 18872.55 |
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 19459.46 | 18707.38 | 18707.38 |
| 2024-01-24 06:00:00 | kpx_group_1 | 0.00 | 18512.21 | 18512.21 | 18512.21 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 18607.69 | 18506.44 | 18506.44 |
| 2024-01-24 05:00:00 | kpx_group_2 | 2068.23 | 20573.43 | 18505.19 | 18505.19 |
