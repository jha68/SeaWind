# XGBoost spatial_abs Generation Weight A1.50 V3 결과 보고서

생성 시각: 2026-07-13 02:15:25 UTC

## 모델 Run 설명

- 모델명: `XGBoost spatial_abs Generation Weight A1.50 V3`
- 모델 버전: `xgb_spatial_abs_genw_a150_v3`
- Run ID: `xgb_spatial_abs_genw_a150_v3`
- 생성 시각: 2026-07-13 02:15:25 UTC

이 run은 GBDT v3 Phase 1 sample-weight 후보입니다.

핵심 설정:
- family/objective: `xgboost` / `reg:absoluteerror`
- feature backbone: `spatial_full`
- sample weight: generation `1 + 1.50 * capacity_factor`
- weight normalization: fold-train 평균 1, validation에는 fold-train normalization 재사용
- early stopping: weighted MAE
- model selection: unweighted official score
- validation: `rolling_3fold_v3_frozen` target별 rolling 3-fold
- clip: `capacity`

로컬 OOF 요약:
- 평균 target score: 0.599448
- 평균 MAE: 2160.85 kWh
- fold robust score: 0.584311

이 값은 hidden test 점수가 아니며 sample-weight 정책 비교를 위한 local rolling OOF 결과입니다.



## 요약

- 예측 파일: `open/xgb_spatial_abs_genw_a150_v3_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 197544.19 MWh
- 최대 전체 발전량 시간: 2025-02-25 03:00:00 (61220.29 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86403 |
| Local validation FiCR | 0.33486 |
| Local validation Score | 0.59945 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7632.54 | 21600.00 | 66861.07 | 35.34% |
| kpx_group_2 | 8244.22 | 21283.03 | 72219.34 | 38.17% |
| kpx_group_3 | 6673.95 | 19762.14 | 58463.77 | 31.78% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2214.762 | 3223.062 | 0.13245 | 0.86755 | 0.31178 |
| kpx_group_2 | 10450 | 2196.981 | 3288.687 | 0.12935 | 0.87065 | 0.41464 |
| kpx_group_3 | 6877 | 2070.814 | 3132.940 | 0.14611 | 0.85389 | 0.27818 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -135.250 | 2214.762 | 5342.468 | 0.10254 | 9391 | 8014 |
| kpx_group_2 | 545.395 | 2196.981 | 5408.800 | 0.10171 | 10558 | 6803 |
| kpx_group_3 | 72.382 | 2070.814 | 5444.134 | 0.09861 | 7900 | 5191 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 18933.49 | 18904.57 | 18904.57 |
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 18895.10 | 18895.10 | 18895.10 |
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 19206.64 | 18873.98 | 18873.98 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 18956.54 | 18855.30 | 18855.30 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 19055.90 | 18723.25 | 18723.25 |
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 19187.14 | 18435.05 | 18435.05 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 18562.91 | 18389.36 | 18389.36 |
| 2024-01-22 18:00:00 | kpx_group_2 | 1012.42 | 19291.46 | 18279.04 | 18279.04 |
