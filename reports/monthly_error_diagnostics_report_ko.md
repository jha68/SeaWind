# 월별 MAE 원인 진단 보고서

## 분석 목적
- 기준 prediction run: `lightgbm_regime`
- 2024 validation residual에서 1/3/6/12월 MAE가 높은 이유를 target 분포, LDAPS/GFS 불일치, ramp event, 시간대별 오차, SCADA 운영상태 proxy로 분해합니다.
- hidden test 정답을 쓰는 분석이 아니라, train/validation 기간에서 발생한 오차 원인을 설명하기 위한 진단 분석입니다.

## 핵심 비교
- Focus months: 1, 3, 6, 12
- Focus months 평균 MAE: 4213.39 kWh
- Other months 평균 MAE: 3578.01 kWh
- MAE gap: 635.38 kWh
- Focus months LDAPS/GFS 평균 절대 풍속 차이 gap: 0.507 m/s
- Focus months ramp event share gap: 10.44%
- Focus months SCADA high-wind-low-power share gap: 3.06%

## 해석 가이드
- `low_generation_share`가 높으면 실제로 발전이 거의 없는 구간이 많다는 뜻입니다. 이때 모델이 작은 발전량을 과대예측하면 MAE가 커질 수 있습니다.
- `middle_generation_share`가 높으면 풍속-발전량 비선형 구간이 많아 상대적으로 예측이 어려울 수 있습니다.
- `high_disagreement_share`와 `abs_ws_diff_mean`이 높으면 LDAPS와 GFS가 서로 다른 풍속을 예보한 구간이 많다는 뜻입니다.
- `ramp_event_share`가 높고 ramp MAE gap이 크면 갑작스러운 기상/발전량 변화가 오차를 키웠을 가능성이 큽니다.
- `high_wind_low_power_share`가 높으면 풍속은 충분한데 SCADA 발전량이 낮은 운영상태, 출력제한, 정지, 착빙 가능성을 의심할 수 있습니다.

## Month x Hour worst cells
| Month | Hour | Group | Rows | MAE kWh | Bias kWh | Actual mean kWh | CF mean |
|---:|---:|---|---:|---:|---:|---:|---:|
| 7 | 3 | kpx_group_3 | 31 | 9682.29 | -8039.81 | 11438.96 | 54.47% |
| 7 | 4 | kpx_group_3 | 31 | 9266.61 | -7641.71 | 11053.12 | 52.63% |
| 7 | 23 | kpx_group_3 | 31 | 9157.62 | -7437.60 | 10709.74 | 51.00% |
| 7 | 22 | kpx_group_3 | 31 | 9084.33 | -7096.94 | 10360.29 | 49.33% |
| 7 | 2 | kpx_group_3 | 31 | 8908.79 | -7231.39 | 10644.42 | 50.69% |
| 7 | 5 | kpx_group_3 | 31 | 8905.70 | -7007.69 | 10394.81 | 49.50% |
| 7 | 0 | kpx_group_3 | 31 | 8890.07 | -7101.62 | 10390.15 | 49.48% |
| 7 | 19 | kpx_group_3 | 31 | 8856.16 | -6623.18 | 9815.35 | 46.74% |
| 7 | 21 | kpx_group_3 | 31 | 8837.79 | -6839.26 | 10048.16 | 47.85% |
| 7 | 20 | kpx_group_3 | 31 | 8783.08 | -6752.43 | 9895.60 | 47.12% |
| 12 | 5 | kpx_group_3 | 31 | 8664.77 | -8230.63 | 11925.57 | 56.79% |
| 7 | 6 | kpx_group_3 | 31 | 8589.08 | -6560.16 | 9872.27 | 47.01% |
