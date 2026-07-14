# GBDT V4 LOFO Meta-validation 구현 결과

## 적용 범위

- alpha 선택
- target source 선택
- pair/ensemble weight 선택

각 held-out temporal fold의 prediction은 해당 fold를 제외한 두 fold에서 선택한 후보 또는 weight로만 평가한다. 결과에는 held-out exclusion hash, split별 선택 trace, target-balanced robust, worst-target delta와 positive-fold 수를 저장한다.

## 선택 metric과 gate

- 주 metric: `meta_target_balanced_robust`
- full-OOF 보조 metric: `target_balanced_robust`, `pooled_robust`
- core 승격: meta delta `>= +0.0003`, 양의 temporal fold `>= 2/3`, worst-target meta delta `>= -0.0010`, full delta `>= -0.0005`, F3 delta `>= -0.0015`, test movement `<= 5%`
- deterministic tie-break와 사전 family cap을 적용한 simplex weight 선택

이 검증은 같은 frozen OOF를 선택 fold와 held-out fold로 나눈 selection-bias guard다. 완전히 새로운 기간의 독립 검증으로 해석하지 않는다.
