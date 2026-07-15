# GBDT V4 Phase 5 승격 게이트

생성 시각: 2026-07-15 06:16:55 UTC

## 현재 상태

- Phase 5 상태: **V3_RETAINED**
- Active ensemble weight search: **CLOSED**
- Composition check: **NOT_STARTED**
- 다음 작업: 승격 가능한 source가 없으므로 V3를 유지하고 Phase 5 탐색 종료

실제 결과가 승격 기준을 충족하지 않아 최종 가중치, composition 또는 V4 제출 파일을 만들지 않는다.

## 고정 판정 기준

- actual total `+0.0003` 이상: 유효한 방향 신호
- actual total `+0.0005` 이상 + core gate PASS: champion 후보
- actual total `-0.0003` 이하: 변경 제외
- `|delta| < 0.0003`: 동일 factor refinement 종료

## 후보 상태

| Run | Target | Core | Actual Δ | 판정 |
|---|---|---|---:|---|
| gbdt_v4_confirm_g1_lgb_b010 | kpx_group_1 | PASS | +0.0001916288 | STOP_REFINEMENT |
