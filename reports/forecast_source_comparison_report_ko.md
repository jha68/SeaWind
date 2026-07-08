# LDAPS-only vs GFS-only LightGBM 비교 분석

## 분석 목적
- LDAPS와 GFS 예보 격차가 큰 1/2/5/7/12월에서 어느 예보원만 사용한 LightGBM이 실제 발전량에 더 가까운지 비교합니다.
- 두 모델 모두 SCADA, regime feature, 다른 예보원을 사용하지 않습니다.
- 학습은 `2024-01-01 01:00:00` 이전, 평가는 2024 validation 기간으로 고정했습니다.

## 핵심 결과
- Focus months: 1, 2, 5, 7, 12
- Focus months LDAPS 평균 MAE: 2842.11 kWh
- Focus months GFS 평균 MAE: 2576.77 kWh
- Focus months winner: **GFS** (265.33 kWh 차이)
- Month-target winner count: LDAPS 0개, GFS 15개

## Focus month별 결과
| Month | LDAPS MAE | GFS MAE | Winner | Margin | LDAPS Bias | GFS Bias |
|---:|---:|---:|---|---:|---:|---:|
| 01 | 3747.31 | 3533.63 | GFS | 213.68 | 712.62 | 712.21 |
| 02 | 2274.86 | 1908.13 | GFS | 366.73 | 216.50 | 119.03 |
| 05 | 2503.19 | 2233.62 | GFS | 269.57 | -238.94 | -942.98 |
| 07 | 2835.85 | 2655.06 | GFS | 180.79 | -975.77 | -635.92 |
| 12 | 2849.32 | 2553.41 | GFS | 295.90 | -903.04 | -255.85 |

## 해석
- MAE가 낮은 예보원이 해당 월 validation 실제 발전량에 더 가깝게 예측한 것입니다.
- Bias가 양수이면 과대예측, 음수이면 과소예측입니다.
- 이 결과는 2024 validation 기준 source-only LightGBM 비교이며, 두 예보원을 함께 쓰는 ensemble이 항상 더 나쁠 것이라는 뜻은 아닙니다.
