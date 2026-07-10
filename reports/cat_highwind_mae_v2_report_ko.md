# CatBoost High-Wind MAE V2 결과 보고서

생성 시각: 2026-07-10 13:19:27 UTC

## 모델 Run 설명

- 모델명: `CatBoost High-Wind MAE V2`
- 모델 버전: `cat_highwind_mae_v2`
- Run ID: `cat_highwind_mae_v2`
- 생성 시각: 2026-07-10 13:19:27 UTC

이 run은 `gbdt_weighted_ensemble` 업그레이드 계획의 v2 atomic 후보입니다.

핵심 구조:
- 모델 family: `catboost`
- objective/loss: `MAE`
- feature family: `highwind`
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
- 평균 official-style score: 0.582667
- 평균 MAE: 2143.98 kWh
- fold robust score: 0.569122

주의:
- 이 값은 hidden test 점수가 아니라 rolling OOF local validation 결과입니다.
- 이번 단계는 최소 후보 재학습이며, 아직 최종 v2 weighted ensemble은 만들지 않았습니다.



## 요약

- 예측 파일: `open/cat_highwind_mae_v2_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 187026.86 MWh
- 최대 전체 발전량 시간: 2025-11-29 23:00:00 (59533.74 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.85623 |
| Local validation FiCR | 0.30910 |
| Local validation Score | 0.58267 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7233.21 | 21423.97 | 63362.94 | 33.49% |
| kpx_group_2 | 7811.51 | 20592.87 | 68428.87 | 36.16% |
| kpx_group_3 | 6305.37 | 19389.71 | 55235.05 | 30.03% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2225.516 | 3305.014 | 0.14120 | 0.85880 | 0.28281 |
| kpx_group_2 | 10450 | 2170.860 | 3328.452 | 0.13707 | 0.86293 | 0.38862 |
| kpx_group_3 | 6877 | 2035.570 | 3153.984 | 0.15304 | 0.84696 | 0.25588 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -551.184 | 2225.516 | 5476.295 | 0.10303 | 8260 | 8992 |
| kpx_group_2 | 34.327 | 2170.860 | 5458.287 | 0.10050 | 9326 | 7944 |
| kpx_group_3 | -386.712 | 2035.570 | 5560.715 | 0.09693 | 6660 | 6174 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 20154.36 | 19821.71 | 19821.71 |
| 2024-01-23 04:00:00 | kpx_group_2 | 607.45 | 20267.45 | 19660.00 | 19660.00 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 19838.80 | 19506.15 | 19506.15 |
| 2024-01-24 05:00:00 | kpx_group_1 | 0.00 | 19134.91 | 19134.91 | 19134.91 |
| 2024-01-23 07:00:00 | kpx_group_2 | 1113.66 | 20235.77 | 19122.11 | 19122.11 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 19184.03 | 19082.78 | 19082.78 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 18965.39 | 18936.46 | 18936.46 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 18887.16 | 18713.61 | 18713.61 |
