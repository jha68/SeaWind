# CatBoost Spatial RMSE V2 결과 보고서

생성 시각: 2026-07-10 13:07:41 UTC

## 모델 Run 설명

- 모델명: `CatBoost Spatial RMSE V2`
- 모델 버전: `cat_spatial_rmse_v2`
- Run ID: `cat_spatial_rmse_v2`
- 생성 시각: 2026-07-10 13:07:41 UTC

이 run은 `gbdt_weighted_ensemble` 업그레이드 계획의 v2 atomic 후보입니다.

핵심 구조:
- 모델 family: `catboost`
- objective/loss: `RMSE`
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
- 평균 official-style score: 0.585619
- 평균 MAE: 2196.89 kWh
- fold robust score: 0.570565

주의:
- 이 값은 hidden test 점수가 아니라 rolling OOF local validation 결과입니다.
- 이번 단계는 최소 후보 재학습이며, 아직 최종 v2 weighted ensemble은 만들지 않았습니다.



## 요약

- 예측 파일: `open/cat_spatial_rmse_v2_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 189222.26 MWh
- 최대 전체 발전량 시간: 2025-11-30 21:00:00 (57766.46 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86124 |
| Local validation FiCR | 0.31000 |
| Local validation Score | 0.58562 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7371.09 | 20423.86 | 64570.78 | 34.13% |
| kpx_group_2 | 7867.03 | 20625.41 | 68915.21 | 36.42% |
| kpx_group_3 | 6362.59 | 18259.73 | 55736.27 | 30.30% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2243.073 | 3230.888 | 0.13467 | 0.86533 | 0.29310 |
| kpx_group_2 | 10450 | 2184.959 | 3208.520 | 0.12893 | 0.87107 | 0.38761 |
| kpx_group_3 | 6877 | 2162.640 | 3206.104 | 0.15269 | 0.84731 | 0.24930 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -306.146 | 2243.073 | 5337.832 | 0.10385 | 9182 | 8070 |
| kpx_group_2 | 250.913 | 2184.959 | 5263.118 | 0.10116 | 10226 | 7045 |
| kpx_group_3 | -221.775 | 2162.640 | 5708.194 | 0.10298 | 7646 | 5319 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 19092.24 | 19063.31 | 19063.31 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 18949.17 | 18775.61 | 18775.61 |
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 19525.56 | 18773.47 | 18773.47 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 18825.51 | 18724.27 | 18724.27 |
| 2024-01-24 05:00:00 | kpx_group_2 | 2068.23 | 20491.16 | 18422.93 | 18422.93 |
| 2024-01-24 06:00:00 | kpx_group_1 | 0.00 | 18371.20 | 18371.20 | 18371.20 |
| 2024-01-24 05:00:00 | kpx_group_1 | 0.00 | 18335.79 | 18335.79 | 18335.79 |
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 18563.36 | 18230.70 | 18230.70 |
