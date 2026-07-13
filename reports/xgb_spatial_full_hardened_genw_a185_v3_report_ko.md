# XGBoost Spatial Full Hardened Generation-Weighted A1.85 V3 결과 보고서

생성 시각: 2026-07-12 23:40:09 UTC

## 모델 Run 설명

- 모델명: `XGBoost Spatial Full Hardened Generation-Weighted A1.85 V3`
- 모델 버전: `xgb_spatial_full_hardened_genw_a185_v3`
- Run ID: `xgb_spatial_full_hardened_genw_a185_v3`
- 생성 시각: 2026-07-12 23:40:09 UTC

이 run은 GBDT v3 Spatial backbone paired validation 후보입니다.

핵심 설정:
- family: `xgboost`
- objective: `reg:absoluteerror`
- feature backbone: `spatial_full_hardened`
- generation weight: `1 + 1.85 * capacity_factor`, fold-train 평균 1로 정규화
- validation: `rolling_3fold_v3_frozen` target별 rolling 3-fold
- target: capacity factor
- 최종 모델: 사용 가능한 전체 label로 재학습
- clip: `capacity`

로컬 OOF 요약:
- 평균 target score: 0.598464
- 평균 MAE: 2173.80 kWh
- fold robust score: 0.583662

이 값은 hidden test 점수가 아니며 Spatial full backbone 채택 여부를 판정하기 위한 local rolling OOF 결과입니다.



## 요약

- 예측 파일: `open/xgb_spatial_full_hardened_genw_a185_v3_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 199276.39 MWh
- 최대 전체 발전량 시간: 2025-02-25 03:00:00 (60857.13 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86361 |
| Local validation FiCR | 0.33331 |
| Local validation Score | 0.59846 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7681.13 | 21319.47 | 67286.74 | 35.56% |
| kpx_group_2 | 8304.98 | 21166.67 | 72751.65 | 38.45% |
| kpx_group_3 | 6762.33 | 19541.24 | 59238.00 | 32.20% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2219.829 | 3224.732 | 0.13205 | 0.86795 | 0.31495 |
| kpx_group_2 | 10450 | 2214.256 | 3308.362 | 0.13014 | 0.86986 | 0.41513 |
| kpx_group_3 | 6877 | 2087.301 | 3143.706 | 0.14697 | 0.85303 | 0.26986 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -84.277 | 2219.829 | 5318.902 | 0.10277 | 9409 | 7950 |
| kpx_group_2 | 599.827 | 2214.256 | 5463.165 | 0.10251 | 10725 | 6657 |
| kpx_group_3 | 111.163 | 2087.301 | 5454.698 | 0.09940 | 7836 | 5195 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 19065.17 | 19036.25 | 19036.25 |
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 19002.82 | 19002.82 | 19002.82 |
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 19599.78 | 18847.70 | 18847.70 |
| 2023-12-16 09:00:00 | kpx_group_2 | 506.21 | 19247.51 | 18741.30 | 18741.30 |
| 2024-01-22 05:00:00 | kpx_group_2 | 0.00 | 18707.94 | 18707.94 | 18707.94 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 18736.11 | 18634.87 | 18634.87 |
| 2024-01-24 04:00:00 | kpx_group_1 | 28.93 | 18591.66 | 18562.73 | 18562.73 |
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 18568.11 | 18235.46 | 18235.46 |
