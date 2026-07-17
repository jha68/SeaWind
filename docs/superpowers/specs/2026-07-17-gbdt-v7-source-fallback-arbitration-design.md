# GBDT V7 Source Fallback and External-Consensus Arbitration Design

## 목적

V7은 외부 기상예보를 기존 GBDT의 일반 feature로 다시 추가하지 않는다. 외부예보는 두 가지 명확한 상황에서만 사용한다.

1. LDAPS 또는 GFS 원시 입력이 실제로 부족할 때 대체 expert를 선택하는 deterministic fallback
2. LDAPS와 GFS가 크게 충돌할 때 독립 외부예보 합의가 어느 source를 더 지지하는지 판단하는 source arbitration

정상 행에서는 `gbdt_weighted_ensemble_v3`의 예측을 정확히 보존한다. “기존 모델이 틀릴 것 같은 날”을 포괄적으로 분류하는 residual correction은 첫 두 구조가 forward-nested gate를 통과한 뒤에도 material recoverable loss가 남을 때만 별도 Phase로 연다.

## 설계 원칙

- 결측 판단은 imputation 전 원시 source·grid mask로만 한다.
- 고-disagreement 판단은 actual, residual, FiCR class를 사용하지 않는다.
- 외부 합의는 예측 오차 classifier가 아니라 기상 source 간 물리적 거리로 만든다.
- 모든 routing weight는 음수가 아니며 합이 `1`이다.
- 정상·저-gap 행은 V3 anchor와 prediction parity를 유지한다.
- 자연 결측이 희소하면 fallback은 안전장치로만 평가하며 leaderboard gain을 주장하지 않는다.
- 기존 V2 GFS-only/LDAPS-only 산출물은 descriptive prior로만 사용한다. V7 expert 승격에는 frozen V3 fold·weighting으로 다시 학습한 OOF만 사용한다.
- Open-Meteo는 V7 전체에서 제외한다.
- GEFS·KMA·ECMWF 등 외부 source는 cutoff·availability·license·reproducibility gate를 통과하기 전까지 `LOCAL_ONLY / SUBMISSION_BLOCKED`다.

## 검토한 접근과 선택

### 접근 A — Deterministic fallback + physical arbitration

원시 결측 상태는 고정 규칙으로 routing하고, 고-gap 행에서는 외부예보 합의와 LDAPS/GFS의 거리를 이용해 제한된 expert weight를 계산한다.

장점은 가설과 개입 이유가 명확하고, 정상 행을 보존하며, 같은 OOF에서 “누가 이겼는지”를 학습하는 selection leakage를 줄인다는 점이다. V7의 기본 구조로 선택한다.

### 접근 B — Learned mixture-of-experts router

NWP·family disagreement로 최적 expert를 직접 분류한다. 유연하지만 실제 winner label이 actual에 의존하고, 자연 결측 표본이 적으며, V5/V6에서 hard-row detectability가 약했던 결과를 반복할 위험이 크다. 초기 V7에서는 사용하지 않는다.

### 접근 C — 모든 고-gap 행에 고정 외부 blend

구현은 간단하지만 외부 source가 틀린 경우에도 동일하게 개입하고, 어느 source를 지지하는지 설명하지 못한다. Phase 3 cheap-policy control로만 비교한다.

## 전체 구조

```text
raw LDAPS/GFS availability masks
  ├─ LDAPS/GFS both usable ── gap small ───────────────> P_both exactly
  │                         └─ gap high + consensus ──> bounded arbitration
  ├─ LDAPS unusable, GFS usable ──────────────────────> P_gfs_ext
  ├─ GFS unusable, LDAPS usable ──────────────────────> P_ldaps_ext
  └─ both unusable ───────────────────────────────────> P_ext_only
                                                       or frozen safe fallback
```

Expert 집합은 다음 역할로 정의한다.

```text
P_both       = frozen V3 LDAPS+GFS weighted ensemble
P_gfs        = GFS-only expert
P_ldaps      = LDAPS-only expert
P_gfs_ext    = GFS + eligible external-source expert
P_ldaps_ext  = LDAPS + eligible external-source expert
P_ext_only   = eligible external-source-only fallback
```

`P_both`는 재학습한 유사 모델이 아니라 실제 V3 anchor prediction이다. 외부 source가 없거나 arbitration confidence가 낮으면 V3의 기존 imputation 경로를 frozen safe fallback으로 사용한다.

## Phase와 run budget

| Phase | 목적 | 최대 신규 forecast run | 비고 |
|---|---|---:|---|
| 0 | 원시 결측·grid coverage·gap audit | 0 | source-quality contract 동결 |
| 1 | source/fallback expert 학습 | 7 | LightGBM 5개 + gate형 family rescue 2개 |
| 2 | deterministic missingness fallback | 0 | 자연 결측 primary, masking secondary |
| 3 | external-consensus arbitration | 0 | 사전 정의 policy 계산 |
| 4 | forward-nested portfolio 판정 | 0 | F2/F3 selection evidence |
| 5 | optional bounded residual correction | 3 | strong branch가 있을 때 target당 최대 1개 |
| **최대 합계** | 모든 gate가 열린 경우 | **10** | 일반적인 실행은 이보다 적음 |

하나의 run은 세 target을 함께 산출할 수 있으며 target별 model fit 수와 run artifact 수를 별도로 보고한다. Phase 5는 별도 설계 승인 전에는 실행하지 않는다.

## Phase 0 — Raw availability and disagreement audit

신규 forecast 학습은 없다.

### 원시 결측 계약

Feature builder는 imputation·aggregation 전에 다음 mask를 저장한다.

- source별 필수 변수의 cell availability
- required grid availability와 usable grid fraction
- source별 target-location coverage
- 연속 missing hour 수
- full-source outage와 partial-source degradation
- issue/cutoff alignment 실패

`LDAPS_missing`, `GFS_missing`, `both_missing`은 사전에 동결한 essential-variable coverage contract로 계산한다. 사후 생성된 feature의 NaN 여부나 모델 prediction으로 결측을 추론하지 않는다. Partial degradation은 `usable`, `degraded`, `unusable` 세 수준으로 고정하고 target별 규칙을 결과 확인 전에 config에 저장한다.

필요한 pre-imputation 원본 또는 source-level missing mask를 재구성할 수 없으면 post-feature-build all-NA 통계로 대신하지 않고 해당 fallback branch를 `BLOCKED_RAW_MASK_UNAVAILABLE`로 닫는다.

Audit은 train/OOF/test에 대해 target·월·시간·source별 다음을 보고한다.

- missing cell/grid/row 비율
- affected official row 수와 actual-weighted mass
- distinct affected day 수와 최대 연속 outage
- train-fold와 test coverage shift
- source issue/cutoff 실패 비율

자연 결측의 promotion evidence가 되려면 target별로 최소 `30`개 distinct day와 `200`개 official row가 있어야 한다. 미달하면 fallback은 `SAFETY_ONLY_INSUFFICIENT_NATURAL_EVIDENCE`로 남고 synthetic masking 결과로 public-score 승격을 주장하지 않는다. 이 숫자는 candidate score를 보기 전에 config에 동결한다.

### Disagreement 계약

LDAPS–GFS gap은 target-location으로 정렬한 동일 valid time의 다음 값으로 구성한다.

- robust-scaled U/V vector distance
- 풍속 절대 차이
- wrapped 풍향 차이
- source별 spatial dispersion과 usable-grid fraction 차이
- lead-time과 predicted capacity factor

고-gap trigger는 Phase 0 분포만 보고 고정한다. 기본 후보는 earlier-history의 target별 `q90`과 물리적 absolute floor를 동시에 넘는 행이다. 정확한 absolute floor, quantile, 최소 지속시간은 prediction·actual·residual을 열지 않은 상태에서 `configs/gbdt_v7_source_quality_contract.json`에 기록한다. Candidate 결과를 본 뒤 trigger를 바꾸면 새 exploratory catalog로 분리한다.

## Phase 1 — Expert training

Phase 0을 통과한 source만 사용해 frozen `rolling_3fold_v3_frozen` OOF와 V3의 target weighting·objective·clip 계약으로 source expert를 재학습한다.

초기 catalog는 최대 여섯 역할만 허용한다. `P_both`는 기존 artifact를 재사용하므로 초기 신규 forecast 학습은 최대 `5`개다.

| Role | Input | 목적 |
|---|---|---|
| `P_both` | 기존 LDAPS+GFS | frozen V3 anchor |
| `P_gfs` | GFS | source attribution control |
| `P_ldaps` | LDAPS | source attribution control |
| `P_gfs_ext` | GFS+external consensus block | LDAPS 결측 fallback |
| `P_ldaps_ext` | LDAPS+external consensus block | GFS 결측 fallback |
| `P_ext_only` | external consensus block | 양 source 결측 fallback |

외부 consensus block은 target label 성능이 아니라 Phase 0의 cutoff eligibility, coverage, 지리·고도 적합성과 source 독립성만으로 선택한다. 기본 구성은 eligible GEFS와 KMA이고, ECMWF는 V6와 동일하게 G3 scope에서만 허용한다. 여러 외부 source를 하나의 block으로 쓸 때 source별 raw value, consensus, dispersion, availability를 구분해 보존한다.

처음에는 LightGBM expert catalog로 screening한다. source-only expert가 standalone official score와 source-ablation stability gate를 통과한 경우에만 CatBoost/XGBoost family rescue slot을 최대 두 개 연다. 따라서 Phase 1의 gate 미적용 학습 상한은 `7`개다. Global alpha fine sweep과 기존 V5 closure의 재개방은 금지한다.

모든 expert artifact는 같은 OOF key, actual, capacity, fold role을 사용해야 한다. Source expert끼리 공통 row가 다르면 교집합 점수와 coverage loss를 모두 기록하고, 누락 행을 성능이 좋은 행만 남기는 방식으로 제거하지 않는다.

## Phase 2 — Deterministic missingness fallback

초기 fallback은 source state가 `unusable`일 때만 발동한다. `degraded`는 Phase 0에서 별도 slice로 진단하지만 초기 router에서는 usable과 동일하게 취급한다. Degraded 상태에 개입하는 후속 policy는 자연 표본이 충분할 때 별도 catalog와 승인을 거쳐야 한다.

라우팅 표는 이 operational state를 기준으로 exhaustive하게 고정한다.

| LDAPS | GFS | External | Route |
|---|---|---|---|
| non-unusable | non-unusable | any | `P_both` |
| unusable | non-unusable | usable | `P_gfs_ext` |
| non-unusable | unusable | usable | `P_ldaps_ext` |
| unusable | unusable | usable | `P_ext_only` |
| unusable | non-unusable | unusable | `P_gfs` |
| non-unusable | unusable | unusable | `P_ldaps` |
| unusable | unusable | unusable | frozen V3 safe fallback |

Phase 2의 `non-unusable/non-unusable` 결과는 Phase 3 portfolio가 열릴 경우 high-gap 행에 대해서만 arbitration으로 대체될 수 있다. Actual 또는 어떤 model이 더 잘 맞았는지는 routing 조건에 포함하지 않는다.

평가는 두 층으로 분리한다.

1. 자연 결측 OOF: promotion의 primary evidence
2. source masking simulation: outage 대응의 secondary safety evidence

Synthetic masking은 source별 historical outage block length와 grid pattern을 보존해 outer-validation 입력에만 적용한다. 이는 모델이나 threshold를 선택하는 primary score로 사용하지 않고, fallback이 median imputation보다 심각하게 악화되지 않는지 확인하는 stress test다.

정상 행에서 router output은 `P_both`와 `1e-9 kWh` 절대 허용오차 이내여야 한다. 자연 결측이 promotion minimum에 미달하면 Phase 2는 구현 가능한 안전장치로 끝나며 V7 leaderboard candidate에 포함하지 않는다.

## Phase 3 — External-consensus source arbitration

이 단계는 LDAPS와 GFS가 모두 usable이면서 고-gap trigger를 만족한 행에만 적용한다.

### External consensus

모든 source를 같은 issue/cutoff, valid time, 단위, 높이 계약으로 정렬한다. External consensus는 robust median U/V vector를 기본으로 하고, 사용 가능한 독립 source가 두 개 미만이거나 source 간 dispersion이 Phase 0의 confidence ceiling을 넘으면 `LOW_CONFIDENCE`로 처리한다.

```text
d_ldaps = robust_distance(LDAPS, external_consensus)
d_gfs   = robust_distance(GFS, external_consensus)
```

거리에는 U/V, speed, wrapped direction과 spatial dispersion을 사용한다. 발전량 actual, residual, FiCR class, 해당 행에서의 family winner는 사용하지 않는다.

### Bounded weight policy

`LOW_CONFIDENCE` 또는 gap-small 행은 `P_both`를 그대로 반환한다. Confidence가 충분한 high-gap 행에서는 inner history에서 고정한 temperature로 source support를 계산한다.

```text
support_ldaps, support_gfs = softmax(-d_ldaps / tau, -d_gfs / tau)

w_both >= 0.60
w_ext  <= 0.10
w_ldaps + w_gfs + w_both + w_ext = 1
all weights >= 0
```

`w_ldaps`는 `P_ldaps` 또는 `P_ldaps_ext`, `w_gfs`는 `P_gfs` 또는 `P_gfs_ext`에 적용한다. 초기 policy에서 direct `P_ext_only` weight는 `0`이며, inner-fold cheap-policy evidence가 material하면 최대 `0.10`까지 catalog가 허용한다. 최종 prediction delta는 `±3% × capacity`로 한 번 더 제한하고 제출 경로와 같은 `[0, capacity]` clipping을 적용한다.

Fixed high-gap blend, nearest-source hard switch, soft distance blend를 사전 catalog의 cheap-policy control로 비교한다. Learned winner classifier나 unconstrained row-wise optimizer는 허용하지 않는다.

## Phase 4 — Forward-nested portfolio validation

라우팅·weight·temperature·delta cap을 같은 OOF에서 최적화하고 평가하지 않는다.

```text
F1 history        -> catalog option 선택 -> F2 평가
F1 + F2 history   -> catalog option 선택 -> F3 평가
```

F1은 discovery-only다. Selection evidence는 동일 F2/F3 evaluation key에서 재계산한 candidate와 V3 anchor의 delta다. Full OOF refit score는 descriptive-only로 표시한다. Phase 4 시작 전에 `configs/gbdt_v7_routing_catalog.json`에 component, trigger, temperature grid, weight ceiling, delta cap, objective와 tie-break를 동결한다.

평가는 전체 official score뿐 아니라 다음 slice를 분리한다.

- natural LDAPS-missing, GFS-missing, both-missing
- partial grid degradation
- high LDAPS–GFS gap
- high gap + high/low external confidence
- target별·fold별·겨울별
- FiCR 6%·8% boundary migration

Promotion 조건은 다음과 같다.

### Missingness branch

- 자연 결측 promotion minimum 충족
- F2와 F3 affected slice delta 방향이 모두 음수가 아님
- affected-slice official score delta `>= +0.0003` 또는 FiCR delta `>= +0.0006`
- 정상 행 prediction parity 통과
- synthetic outage stress에서 median-imputation baseline보다 심각한 악화 없음

자연 결측 표본이 부족하면 이 branch는 safety-only로 남고 total-score material gate를 요구하지 않는다.

### Arbitration branch

- nested F2/F3 mean total delta `>= +0.0003` 또는 FiCR delta `>= +0.0006`
- F2와 F3 total delta 방향이 모두 양수
- worst target total delta `>= -0.0010`
- frozen hard-cohort FiCR delta `>= -0.0020`
- prediction volume relative shift `<= 0.05`
- normal/low-gap parity 통과
- correction cap·weight simplex·coverage shift guard 통과

Test trigger coverage가 OOF historical range에서 심하게 벗어나면 제출을 막는다. Warning은 absolute shift `> max(0.02, 2×IQR)` 또는 coverage ratio가 `[0.5, 2.0]` 밖일 때, block은 absolute shift `> max(0.05, 3×IQR)` 또는 ratio가 `[1/3, 3]` 밖일 때 발생한다. OOF median coverage가 `1%` 미만이면 absolute 기준을 우선하고 ratio는 참고만 한다.

## Phase 5 — Optional bounded residual correction

Phase 5는 자동 실행하지 않는다. 다음을 모두 만족해야 열린다.

1. Missingness 또는 arbitration branch가 Phase 4 strong gate를 통과한다.
2. 통과 branch가 적용되는 동일 population에 `+0.0006` 이상의 optimistic oracle FiCR gain이 남는다.
3. External provenance가 local modeling에 적격이며 inference-safe feature contract가 완성됐다.

Residual model은 기존 발전량을 다시 예측하지 않고 `actual - routed_prediction`만 outer-train에서 학습한다. Application population은 strong-pass router와 동일하며, generic bad-day detector로 확대하지 않는다.

```text
final = clip(
    routed_prediction
    + gate_probability * clip(delta_hat, -0.02*capacity, +0.02*capacity),
    0,
    capacity
)
```

Gate와 residual prediction은 모두 cross-fitted여야 한다. Actual error band, residual sign 또는 FiCR class는 inference feature에 포함할 수 없다. Constant correction과 linear shrinkage가 oracle gain의 대부분을 회수하면 complex residual GBDT branch를 열지 않는다.

## Candidate selection objective

각 branch의 primary objective는 동일 nested population의 official total score다. Tie-break는 다음 순서로 고정한다.

1. FiCR gain
2. actual-weighted positive migration net value
3. worst target·fold stability
4. 더 작은 개입 coverage
5. 더 작은 prediction delta와 더 단순한 policy

Public leaderboard 결과는 selection objective에 fit하지 않는다. 제출은 provenance 승인을 포함한 모든 gate를 통과한 최종 후보의 정보가치 확인에만 사용한다.

## 산출물 계약

V7 구현은 최소한 다음 artifact를 만든다.

- `configs/gbdt_v7_source_quality_contract.json`
- `configs/gbdt_v7_expert_catalog.json`
- `configs/gbdt_v7_routing_catalog.json`
- `configs/gbdt_v7_artifact_manifest.json`
- source availability·gap audit CSV/JSON
- expert OOF·submission predictions와 metrics
- natural/synthetic fallback evaluation
- arbitration row weights·distance·confidence audit
- forward-nested decisions JSON
- Korean phase reports
- 결과 dashboard analysis runs

각 row-level arbitration artifact에는 timestamp, target, fold, raw availability state, gap trigger, external confidence, source distance, selected policy, 모든 weight와 capped delta를 포함한다. Actual·residual·FiCR class는 evaluation artifact에만 두고 inference artifact와 schema를 분리한다.

## 제출 eligibility

외부데이터를 포함한 prediction은 다음이 모두 충족되기 전에는 제출 CSV를 만들지 않는다.

- provider·파일별 source URL과 license
- 수집·전처리 script와 dependency lock
- 원본 및 파생 artifact SHA256
- issue/publication/cutoff evidence
- 각 prediction row의 cutoff-safe source selection 재현
- Open-Meteo 미사용 검사
- team provenance review 승인

자연 결측 fallback이 local safety gate를 통과해도 provenance가 막혀 있으면 `LOCAL_ONLY / SUBMISSION_BLOCKED`다.

## 오류 처리

- imputation 후 값에서 raw availability를 역추론하면 integrity failure다.
- source issue 또는 valid time 정렬이 안 되면 해당 source를 unavailable로 처리하고 감사 로그를 남긴다.
- External consensus에 독립 source가 부족하면 arbitration하지 않는다.
- routing table에 정의되지 않은 상태가 있으면 V3 safe fallback으로 조용히 흘리지 않고 exhaustive-state test를 실패시킨다.
- weight 합, 음수 weight, delta cap 또는 clipping 계약 위반은 prediction 생성 중단 사유다.
- OOF fold role이 다른 target/source prediction을 같은 timestamp에서 합치지 않는다.

## 테스트 전략

### 단위 테스트

- pre-imputation mask가 imputation에 의해 변하지 않음
- essential-variable coverage와 usable/degraded/unusable 경계
- 모든 availability 조합의 deterministic route
- 정상·low-gap 행의 V3 prediction parity
- U/V distance, wrapped direction, external median consensus
- confidence low일 때 no-op
- weight nonnegative·sum-to-one·ceiling
- delta cap과 lower/upper capacity clipping
- Open-Meteo path·column·feature 부재

### 인과·누수 테스트

- issue/publication time이 row cutoff 이전인지 검증
- actual·residual·FiCR·winner feature 금지
- outer evaluation role과 timestamp alignment
- routing threshold와 catalog가 held-out outcome 전에 고정됐는지 hash 검증
- natural missingness와 synthetic masking 결과의 명확한 분리

### 평가 reconciliation

- router no-op population과 V3 anchor key·prediction parity
- F2/F3 candidate와 anchor가 동일 evaluation key 사용
- migration matrix settlement delta와 실제 FiCR delta 일치
- row weight 합과 final prediction 재계산 일치
- source coverage·gate coverage·prediction volume reconciliation
- dashboard·manifest strict JSON과 전체 regression suite 통과

## 구현 순서

1. V6 closeout을 완료하고 V7 handoff를 고정한다.
2. V7 Phase 0 raw availability/gap audit와 source-quality contract를 구현한다.
3. Phase 0 결과만으로 expert catalog를 확정한다.
4. Phase 1 source experts를 학습하고 공통 OOF integrity를 확인한다.
5. Phase 2 deterministic fallback을 평가한다.
6. Phase 3 physical arbitration catalog를 실행한다.
7. Phase 4 forward-nested gate로 portfolio를 판정한다.
8. strong branch와 남은 recoverable loss가 있을 때만 Phase 5 설계를 별도로 승인받는다.
