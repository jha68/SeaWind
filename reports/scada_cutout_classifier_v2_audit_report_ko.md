# SCADA Cutout Classifier V2 Audit

## 목적
- SCADA pseudo-label을 기준으로 기상 feature만으로 cutout/stopped 상태가 예측 가능한지 rolling fold로 검증했습니다.
- gate 기준은 mean ROC-AUC >= 0.70, mean AP lift >= 2.0, 유효 fold 2개 이상입니다.
- gate를 통과하지 못하면 probability feature를 발전량 모델에 넣지 않고 보류합니다.

## 요약
- cutout_label_kpx_group_3: AUC=None, AP lift=None, gate_pass=False

## 해석
- ROC-AUC가 높아도 positive rate가 매우 낮으면 실제 발전량 feature로는 불안정할 수 있으므로 AP lift를 같이 봅니다.
- 이 분석은 hidden test 정답이나 test SCADA를 사용하지 않습니다.
