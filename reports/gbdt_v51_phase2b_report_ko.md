# GBDT V5.1 Phase 2B 공식 지표·High-wind Actionability 검토

## 검증 범위

- Anchor: `gbdt_weighted_ensemble_v3`
- 공식 평가지표의 nMAE peak, FiCR peak, total-score peak를 독립 재계산했다.
- High-wind proxy correction은 `F1→F2`, `F1+F2→F3` forward-nested OOF로만 평가했다.
- 신규 forecast 학습, 제출 CSV, public 제출은 수행하지 않았다.

## 공식 peak 재정렬

- target×year 6개 중 peak 기준이 서로 다른 cell: 5개
- 설명용 peak catalog: 18행
- score-primary/FiCR-secondary action cohort: 7행

## Target별 high-wind correction gate

- kpx_group_1: `diagnostic_only` — mean score +0.008853, mean FiCR +0.017264, global 대비 score -0.013860; failed correction gates: action_cohort_guard, matched_control
- kpx_group_2: `diagnostic_only` — mean score -0.000956, mean FiCR -0.001527, global 대비 score -0.005988; failed correction gates: material_gain, worst_fold, migration, action_cohort_guard, matched_control
- kpx_group_3: `diagnostic_only` — mean score +0.000001, mean FiCR -0.000603, global 대비 score -0.005398; failed correction gates: material_gain, worst_fold, migration, matched_control

## Freeze 결론

- Phase 3 허가 slot: **0 / 3**
- Parent V5 freeze SHA256: `d0827641a41212ab71a5cd5cf49f90f9cf6d78461f7b62f7a38e046f013fae10`
- V5.1 freeze SHA256: `bea20c8f504854ad676c3af3f99fc711a912beb27710e21ee17420ac03c6a787`
- 기존 V5 freeze와 실제 제출로 닫힌 세 탐색축은 변경하지 않았다.
- `diagnostic_only` target은 탐지 신호가 있더라도 correction mechanism으로 재개하지 않는다.
