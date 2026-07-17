# GBDT V6 Core Closeout Design

## 목적

V6의 최종 실행 상태를 하나의 재현 가능한 closeout analysis run으로 고정한다. V6는 외부 forecast·terrain 후보를 단계적으로 검증했지만 Phase 4A의 paired detector strong gate를 통과한 branch가 없었으므로 Phase 5 composition과 Phase 6 제출을 열지 않는다. 최종 추천 모델은 기존 `gbdt_weighted_ensemble_v3`이며, V6 prediction이나 submission을 V3 복사본으로 생성하지 않는다.

이 closeout은 실패를 숨기거나 후보를 사후 재선택하는 절차가 아니다. Phase별 질문, 생존 수, 종료 사유, 외부데이터 provenance 상태와 미생성 산출물을 한곳에서 확인할 수 있도록 만드는 종료 기록이다.

## 동결된 최종 상태

Closeout의 핵심 상태는 다음으로 고정한다.

```text
analysis_type       = gbdt_v6_core_closeout
core_status         = COMPLETE
promotion_decision  = RETAIN_V3
recommended_run_id  = gbdt_weighted_ensemble_v3

phase5_status       = NOT_OPENED_BY_GATE
phase6_status       = BLOCKED_NO_SURVIVOR_AND_PROVENANCE
composition_status  = SKIPPED_NO_STRONG_EXTERNAL_REGIME
v6_prediction_status = NOT_CREATED_BY_GATE

final_submission_path = null
weight_path           = null
```

추천 anchor의 실제 제출 결과는 다음과 정확히 일치해야 한다.

```text
total    = 0.6291529638
1-nMAE   = 0.8698336600
FiCR     = 0.3884722676
```

팀 최고 public benchmark `NEXT_SUBMIT_coordinate_spatial_gridcoords_w0p30`의 `0.6337835672`는 문맥 정보로만 표시한다. exact prediction artifact가 없으므로 V6 promotion·diversity·closeout 추천 판정에 사용하지 않는다.

## 입력과 무결성 계약

Closeout builder는 manifest가 가리키는 다음 canonical artifact를 직접 읽고 SHA256을 기록한다.

- `reports/analysis_runs/gbdt_v6_phase0_decision.json`
- `reports/gbdt_v6_candidate_decisions.json`
- `reports/gbdt_v6_phase3a_decisions.json`
- `reports/gbdt_v6_phase4a_decisions.json`
- `configs/gbdt_v6_artifact_manifest.json`
- `configs/gbdt_v6_anchor_registry.json`
- `docs/gbdt_weighted_ensemble_upgrade_plan_v6.md`

Phase별 review JSON은 대시보드 reconciliation에 사용하되 결정의 source of truth는 위 decision artifact다. 실제 canonical 경로가 manifest에 다른 이름으로 등록되어 있으면 하드코딩보다 manifest를 우선하되, 역할과 artifact hash가 일치해야 한다. 필수 입력이 없거나 manifest와 hash가 다르면 closeout 생성을 중단한다.

다음 사실을 모두 검증해야 한다.

1. Phase 4A의 `strong_pass_count`가 `0`이다.
2. Phase 4A 또는 V6 계획의 Phase 5 상태가 `CLOSED_NO_DETECTABLE_REGIME`과 의미상 일치한다.
3. Phase 5 forward-nested composition, confirmatory retrain, V6 final submission과 final weight artifact가 존재하지 않는다.
4. 외부데이터 provenance가 승인되지 않았으며 submission이 계속 차단되어 있다.
5. 추천 V3 run과 public registry의 total·component 점수가 위 동결값과 일치한다.
6. V6 Phase 2~4A의 결정 파일은 모두 strict JSON이며 NaN·Infinity를 포함하지 않는다.

Phase 5나 Phase 6 산출물이 발견되거나 strong branch가 하나라도 존재하면 현재 closeout 계약과 모순이므로 조용히 덮어쓰지 않고 실패한다.

## Phase별 종료 요약

Closeout은 각 단계의 결과를 다음 의미로 요약한다.

| Phase | 종료 기록 | 해석 |
|---|---|---|
| 0 | audit complete, provenance blocked | local 검증은 가능하지만 제출 재현 증빙은 미완료 |
| 1 | integration/control complete | 기존 pipeline parity와 외부 block 계약 확인 |
| 2 | direct promotion survivor 0 | standalone LGB 전역 교체 근거 없음 |
| 3A | conditional family survivor만 유지 | 전역 교체가 아니라 제한된 detector 질문으로 축소 |
| 4A | strong detector pass 0 | 외부 block이 실제 교정 대상을 안정적으로 탐지하지 못함 |
| 5 | not opened | nested composition을 만들 근거 없음 |
| 6 | not opened | 정보획득형 제출 후보와 provenance 모두 없음 |

이 표는 단순 상태 문자열을 수동 입력하지 않는다. 각 decision artifact에서 상태와 수를 집계한 뒤 예상 계약과 대조한다.

## 산출물

Closeout 실행은 다음 파일만 새로 만든다.

- `reports/analysis_runs/gbdt_v6_core_closeout.json`
- `reports/gbdt_v6_core_closeout_report_ko.md`
- 갱신된 `reports/results_manifest.json`
- 갱신된 self-contained dashboard HTML
- 갱신된 `configs/gbdt_v6_artifact_manifest.json`
- 종료 상태가 반영된 `docs/gbdt_weighted_ensemble_upgrade_plan_v6.md`

`reports/analysis_runs/gbdt_v6_core_closeout.json`에는 최소한 다음을 포함한다.

- schema version과 생성 시각
- 동결된 최종 상태
- V3 anchor와 team benchmark 역할 구분
- Phase별 입력 artifact path·SHA256·status·candidate count
- direct/conditional/strong survivor 수
- provenance·submission eligibility 상태
- 생성하지 않은 prediction/submission/weight artifact의 명시적 `null`
- V7로 넘기는 검증 가설 목록

V7 handoff는 다음 세 가설만 기록한다.

1. 원시 LDAPS/GFS 결측에 대한 deterministic fallback
2. LDAPS–GFS 고-disagreement에서 외부예보 합의에 의한 source arbitration
3. 앞 두 구조가 통과한 경우에만 제한적으로 여는 bounded residual correction

V7 실험 결과나 미래 run ID를 V6 closeout에 선반영하지 않는다.

## 대시보드 표현

별도 analysis run `gbdt_v6_core_closeout`을 `reports/analysis_runs`에만 게시한다. 같은 JSON을 `reports/runs`에 중복 생성하지 않는다. 화면은 다음 질문에 한 번에 답해야 한다.

- V6는 어느 단계까지 실행됐는가?
- 직접 승격 후보와 conditional 후보는 몇 개였는가?
- 왜 Phase 5와 제출이 열리지 않았는가?
- 최종 추천 모델과 실제 점수는 무엇인가?
- 외부데이터 submission eligibility는 어떤 상태인가?

상단 카드에는 다음을 표시한다.

- `COMPLETE / RETAIN_V3`
- Phase 2 direct survivor `0`
- Phase 4A detector strong pass `0`
- Phase 5 `NOT_OPENED_BY_GATE`
- provenance `BLOCKED`
- V6 submit `NOT_CREATED`

Phase timeline은 Phase 0~4A를 완료로, Phase 5~6을 gate에 의한 미실행으로 구분한다. “학습 실패”나 “파일 누락”처럼 오해될 표현을 사용하지 않는다. 외부데이터 후보별 상세 차트는 기존 Phase 2~4A run으로 연결하고 closeout JSON에 중복 복제하지 않는다.

## 구현 범위 밖

- V6 후보 재학습 또는 threshold 재조정
- V6 후보끼리의 신규 blend 탐색
- V3 prediction 복사본을 V6 이름으로 생성
- 외부데이터 provenance 승인 처리
- 실제 대회 제출
- V7 모델·라우터 구현

## 오류 처리

- 필수 artifact가 없거나 hash가 다르면 즉시 실패한다.
- Phase 상태 간 모순이 있으면 closeout을 만들지 않는다.
- public score를 문자열에서 느슨하게 추출하지 않고 registry의 구조화 필드를 사용한다.
- 최종 submission·weight path에는 빈 문자열 대신 JSON `null`만 허용한다.
- NaN·Infinity를 `null`로 조용히 바꾸지 않는다. 원본 결정 artifact의 오류로 처리한다.

## 검증 기준

- closeout JSON strict parse 및 schema 검증 통과
- 입력 artifact hash와 manifest reconciliation 통과
- `strong_pass_count=0` 및 Phase 5/6 미실행 상태 확인
- V3 actual total·1-nMAE·FiCR가 동결값과 `1e-12` 이내 일치
- V6 final submission과 weight artifact 미생성 확인
- dashboard manifest와 self-contained HTML에 closeout run 포함
- dashboard HTML 크기 `4 MB` 이하 유지
- 기존 V3·V6 Phase 0~4A 산출물 byte mutation 없음
- 관련 단위 테스트와 전체 regression suite 통과
