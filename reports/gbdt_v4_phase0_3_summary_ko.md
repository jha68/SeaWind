# GBDT V4 Phase 0~3 통합 요약

Phase 0~3에서 신규 모델 10개와 기존 artifact 기반 진단 run 7개를 실행했다. OOF 프로토콜과 backbone gate를 고정하고, LOFO meta-validation을 구축한 뒤, 사전 고정 catalog가 허용한 후보만 학습했다.

Core gate를 통과한 신규 후보는 다음 두 개다.

- `lgb_spatial_l1_mixed_a225_b010_v4`: 전체 meta robust `+0.001944`, positive fold 3/3
- `xgb_g3_a250_v4`: G3 meta robust `+0.001544`, candidate 자체는 3개 fold 모두 anchor 대비 양수

CatBoost Mixed는 global/G3 모두 큰 하락과 8%대 test movement를 보여 beta/power 후속 wave를 중단했다. Objective diversity에서는 Cat RMSE만 pair 관점 gate를 통과했지만 단독 core gate는 실패했으므로 보조 slot으로 제한한다.

이 결과는 public leaderboard를 아직 사용하지 않은 OOF/meta 판단이다. Phase 4에서는 atomic 후보를 그대로 제출하지 않고 V3 ensemble 안에서 target 하나와 factor 하나만 교체한 정보형 제출을 만든다. 상세 결과와 우선순위는 `reports/gbdt_v4_candidate_report_ko.md`에 기록했다.
