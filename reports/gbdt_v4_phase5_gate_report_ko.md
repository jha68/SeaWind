# GBDT V4 Phase 5 승격 게이트

생성 시각: 2026-07-14 23:46:05 UTC

## 현재 상태

- Phase 5 상태: **WAITING_ACTUAL**
- Active ensemble weight search: **CLOSED**
- Composition check: **BLOCKED_ACTUAL**
- 다음 작업: Phase 4 READY 제출의 total, 1-nMAE, FiCR을 registry에 기록

실제 제출 점수가 없는 상태에서는 최종 가중치, composition 또는 V4 제출 파일을 만들지 않는다.

## 고정 판정 기준

- actual total `+0.0003` 이상: 유효한 방향 신호
- actual total `+0.0005` 이상 + core gate PASS: champion 후보
- actual total `-0.0003` 이하: 변경 제외
- `|delta| < 0.0003`: 동일 factor refinement 종료

## 후보 상태

| Run | Target | Core | Actual Δ | 판정 |
|---|---|---|---:|---|
| gbdt_v4_confirm_g1_lgb_b010 | kpx_group_1 | PASS | 대기 | WAITING_ACTUAL |
