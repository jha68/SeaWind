# GBDT V4 Core 종료 보고서

생성 시각: 2026-07-15 06:16:55 UTC

## 종료 결정

- Core 상태: **COMPLETE**
- 승격 결정: **RETAIN_V3 (V3 유지)**
- 권장 run: **gbdt_weighted_ensemble_v3**
- 권장 실제 총점: **0.6291529638**
- 최고 확인 실험: **gbdt_v4_confirm_g1_lgb_b010** (`+0.0001916288`)

실제 총점 변화가 방향 신호 기준 `+0.0003`에 미달해 active weight search를 열지 않았다. 따라서 신규 V4 component composition, 최종 가중치 및 제출 파일은 만들지 않고 V3를 유지한다.

## 확인 실험 판정

| Run | 실제 총점 | V3 대비 Δ | 판정 |
|---|---:|---:|---|
| gbdt_v4_confirm_g1_lgb_b010 | 0.6293445926 | +0.0001916288 | STOP_REFINEMENT |

## 산출물 상태

- Composition: **SKIPPED_NO_PROMOTED_COMPONENT**
- V4 prediction: **NOT_CREATED_BY_GATE**
- V4 weight path: `None`
- V4 submission path: `None`

## 다음 연구

V3를 제출 champion으로 유지하고, V4 후속 연구는 새 독립 신호 또는 팀원 상위 제출 artifact 확보 후 재개
