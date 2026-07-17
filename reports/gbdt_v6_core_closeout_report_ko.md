# GBDT V6 Core 종료 보고서

## 최종 결정

- Core status: `COMPLETE / RETAIN_V3`
- Recommended run: `gbdt_weighted_ensemble_v3`
- V6 prediction: `NOT_CREATED_BY_GATE`
- Composition: `SKIPPED_NO_STRONG_EXTERNAL_REGIME`
- Submission authorized: `false`
- Final submission: `null`
- Final weights: `null`

## Phase별 종료 요약

| Phase | 질문 | 종료 상태 | 생존 수 | 해석 |
|---|---|---|---:|---|
| 0 | 외부데이터 local/submission 적격성 | COMPLETE/BLOCKED_PROVENANCE | - | local 검증은 가능하지만 제출 provenance는 차단됨 |
| 1 | integration/control parity | COMPLETE | - | 기존 pipeline parity와 외부 block 계약 확인 |
| 2 | direct model promotion | CLOSED | 0 | 전역 직접 승격 근거 없음 |
| 3A | conditional family candidates | COMPLETE | 2 | 제한된 detector 질문으로만 유지 |
| 4A | detectable correction regime | CLOSED | 0 | 안정적인 교정 regime을 검출하지 못함 |
| 5 | forward-nested composition | NOT_OPENED_BY_GATE | - | strong external regime 부재로 열지 않음 |
| 6 | information submission | BLOCKED_NO_SURVIVOR_AND_PROVENANCE | - | 생존 후보와 provenance가 모두 없어 차단 |

## 추천 anchor 실제 제출 점수

| run | total | 1-nMAE | FiCR |
|---|---:|---:|---:|
| `gbdt_weighted_ensemble_v3` | 0.6291529638 | 0.8698336600 | 0.3884722676 |

## V7 handoff 가설

1. 원시 LDAPS/GFS 결측에 대한 deterministic fallback
2. LDAPS–GFS 고-disagreement에서 외부예보 합의에 의한 source arbitration
3. 앞 두 구조가 통과한 경우에만 제한적으로 여는 bounded residual correction
