# Weather Regime Classifier 분석 보고서

## 분석 모델 설명
- 목적: SCADA와 GFS/LDAPS 기상 데이터가 겹치는 구간에서 SCADA 기반 발전기 상태를 pseudo-label로 만들고, 기상 데이터만으로 그 상태를 얼마나 맞히는지 검증합니다.
- 입력 feature: GFS/LDAPS grid 집계 feature, 그룹별 근접 grid 풍속 feature, LDAPS-GFS 차이 feature, 시간 feature, group id/capacity입니다.
- 타깃: SCADA 10분 데이터로 만든 시간별 dominant regime입니다.
- 검증 방식: `2024-01-01 01:00:00` 이전 겹치는 구간으로 LightGBM multiclass classifier를 학습하고, 2024년 겹치는 구간에서 SCADA 기반 상태와 기상 기반 예측 상태의 일치율을 계산합니다.
- 주의: `normal_ramp_up` 이름은 기존 SCADA 분석 라벨을 그대로 쓴 것이며, 실제 의미는 정상 부분부하/정상 운전 구간에 가깝습니다.

## 요약
- Train rows: 43,800
- Validation rows: 26,352
- Feature count: 747
- Overall accuracy: 76.84%
- Balanced accuracy: 49.70%
- Macro F1: 0.4754
- Weighted F1: 0.7730

## 그룹별 일치율
| Group | Rows | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| kpx_group_1 | 8,784 | 77.22% | 57.00% | 0.5435 | 0.7787 |
| kpx_group_2 | 8,784 | 74.41% | 56.21% | 0.5340 | 0.7509 |
| kpx_group_3 | 8,784 | 78.88% | 53.00% | 0.5019 | 0.7899 |

## 상태별 성능
| Regime | Support | Predicted | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| 저풍속 | 4,847 | 6,188 | 0.6159 | 0.7863 | 0.6907 |
| 정상 증가 구간 | 17,351 | 15,233 | 0.8828 | 0.7751 | 0.8254 |
| 정격/포화 구간 | 2,753 | 3,670 | 0.5924 | 0.7897 | 0.6769 |
| 출력제한 의심 | 71 | 2 | 0.5000 | 0.0141 | 0.0274 |
| 정지/고장 의심 | 1,320 | 1,257 | 0.6476 | 0.6167 | 0.6317 |
| 불안정/센서 이상 | 10 | 2 | 0.0000 | 0.0000 | 0.0000 |

## 해석
- Overall accuracy는 전체 시간 중 기상 기반 예측 상태가 SCADA 기반 상태와 정확히 일치한 비율입니다.
- Balanced accuracy와 Macro F1은 저빈도 상태까지 같은 비중으로 반영하므로, class imbalance가 큰 regime 문제에서는 accuracy보다 더 엄격한 지표입니다.
- 이 분석의 결과가 충분히 좋으면, 다음 단계에서 classifier의 class probability를 발전량 예측 모델의 추가 feature로 사용할 수 있습니다.
