# CatBoost Spatial MAE V2 결과 보고서

생성 시각: 2026-07-11 14:21:58 UTC

## 모델 Run 설명

- 모델명: `CatBoost Spatial MAE V2`
- 모델 버전: `cat_spatial_mae_v2`
- Run ID: `cat_spatial_mae_v2`
- 생성 시각: 2026-07-11 14:21:58 UTC

이 run은 `gbdt_weighted_ensemble` 업그레이드 계획의 v2 atomic 후보입니다.

핵심 구조:
- 모델 family: `catboost`
- objective/loss: `MAE`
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
- 평균 official-style score: 0.587799
- 평균 MAE: 2144.27 kWh
- fold robust score: 0.572729

주의:
- 이 값은 hidden test 점수가 아니라 rolling OOF local validation 결과입니다.
- 이번 단계는 최소 후보 재학습이며, 아직 최종 v2 weighted ensemble은 만들지 않았습니다.



## 요약

- 예측 파일: `open/cat_spatial_mae_v2_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 187165.04 MWh
- 최대 전체 발전량 시간: 2025-11-29 21:00:00 (60999.23 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.85927 |
| Local validation FiCR | 0.31633 |
| Local validation Score | 0.58780 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7275.48 | 21439.22 | 63733.23 | 33.68% |
| kpx_group_2 | 7830.45 | 21277.26 | 68594.73 | 36.25% |
| kpx_group_3 | 6259.94 | 19450.48 | 54837.08 | 29.81% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2206.239 | 3261.198 | 0.13761 | 0.86239 | 0.30054 |
| kpx_group_2 | 10450 | 2146.537 | 3266.524 | 0.13273 | 0.86727 | 0.39104 |
| kpx_group_3 | 6877 | 2080.037 | 3182.961 | 0.15184 | 0.84816 | 0.25740 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -509.137 | 2206.239 | 5380.975 | 0.10214 | 8125 | 8901 |
| kpx_group_2 | 89.559 | 2146.537 | 5343.637 | 0.09938 | 9278 | 7710 |
| kpx_group_3 | -379.388 | 2080.037 | 5628.974 | 0.09905 | 6639 | 6004 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 19958.52 | 19625.87 | 19625.87 |
| 2024-01-22 11:00:00 | kpx_group_2 | 43.39 | 19215.48 | 19172.09 | 19172.09 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 19254.15 | 19152.91 | 19152.91 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 19254.79 | 19081.23 | 19081.23 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 19228.41 | 18895.76 | 18895.76 |
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 18891.16 | 18891.16 | 18891.16 |
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 19575.25 | 18823.17 | 18823.17 |
| 2024-01-24 05:00:00 | kpx_group_1 | 0.00 | 18806.44 | 18806.44 | 18806.44 |
