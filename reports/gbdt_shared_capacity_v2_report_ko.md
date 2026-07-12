# GBDT Shared Capacity-Factor V2 결과 보고서

생성 시각: 2026-07-12 05:44:20 UTC

## 모델 Run 설명

- 모델명: `GBDT Shared Capacity-Factor V2`
- 모델 버전: `gbdt_shared_capacity_v2`
- Run ID: `gbdt_shared_capacity_v2`
- 생성 시각: 2026-07-12 05:44:20 UTC

이 run은 `gbdt_weighted_ensemble` 업그레이드 계획 v2의 shared capacity-factor 후보입니다.

핵심 구조:
- 세 KPX group을 `(timestamp, group)` row로 세로로 쌓아 하나의 LightGBM L1 모델을 학습합니다.
- target은 발전량 원값이 아니라 capacity factor입니다.
- feature family는 `shared_capacity`이며, 각 group의 target-specific spatial feature에 `shared_group_id`, `shared_group_capacity`를 추가합니다.
- rolling OOF에서는 각 validation fold 시작 전 시점의 모든 group label만 학습에 사용합니다.
- 최종 제출 모델은 사용 가능한 전체 label row를 함께 학습합니다.

로컬 OOF 요약:
- 평균 official-style score: 0.583579
- 평균 MAE: 2142.82 kWh
- fold robust score: 0.571125



## 요약

- 예측 파일: `open/gbdt_shared_capacity_v2_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 185375.50 MWh
- 최대 전체 발전량 시간: 2025-01-13 06:00:00 (60635.76 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.85890 |
| Local validation FiCR | 0.30826 |
| Local validation Score | 0.58358 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7229.72 | 21044.78 | 63332.32 | 33.47% |
| kpx_group_2 | 7634.03 | 20993.96 | 66874.07 | 35.34% |
| kpx_group_3 | 6297.84 | 19019.81 | 55169.10 | 29.99% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2224.615 | 3282.121 | 0.13857 | 0.86143 | 0.28624 |
| kpx_group_2 | 10450 | 2181.553 | 3299.256 | 0.13547 | 0.86453 | 0.38382 |
| kpx_group_3 | 6877 | 2022.301 | 3088.858 | 0.14926 | 0.85074 | 0.25471 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -467.989 | 2224.615 | 5410.790 | 0.10299 | 8761 | 8662 |
| kpx_group_2 | -28.324 | 2181.553 | 5426.259 | 0.10100 | 9566 | 7874 |
| kpx_group_3 | -304.951 | 2022.301 | 5394.375 | 0.09630 | 7310 | 5684 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 19378.56 | 19277.32 | 19277.32 |
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 20000.59 | 19248.50 | 19248.50 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 19183.86 | 19154.93 | 19154.93 |
| 2023-12-16 09:00:00 | kpx_group_2 | 506.21 | 19397.79 | 18891.58 | 18891.58 |
| 2024-01-22 11:00:00 | kpx_group_2 | 43.39 | 18888.05 | 18844.66 | 18844.66 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 18998.50 | 18824.94 | 18824.94 |
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 18779.75 | 18779.75 | 18779.75 |
| 2024-01-22 10:00:00 | kpx_group_2 | 57.85 | 18762.33 | 18704.48 | 18704.48 |
