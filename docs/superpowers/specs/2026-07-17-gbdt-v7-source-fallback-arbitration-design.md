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
- 모든 arbitration prediction은 같은 prediction unit에서만 결합한다. Full ensemble과 single-family expert를 직접 convex blend하지 않는다.
- 모든 component routing weight는 음수가 아니며 합이 `1`이다.
- 정상·저-gap 행은 V3 anchor와 prediction parity를 유지한다.
- 자연 결측이 희소하면 fallback은 안전장치로만 평가하며 leaderboard gain을 주장하지 않는다.
- 기존 V2 GFS-only/LDAPS-only 산출물은 descriptive prior로만 사용한다. V7 expert 승격에는 frozen V3 fold·weighting으로 다시 학습한 OOF만 사용한다.
- Open-Meteo는 V7 전체에서 제외한다.
- GEFS·KMA·ECMWF 등 외부 source는 cutoff·availability·license·reproducibility gate를 통과하기 전까지 `LOCAL_ONLY / SUBMISSION_BLOCKED`다.
- Source 수가 아니라 `independence_family` 수를 세며 같은 model lineage의 여러 product를 독립 투표로 중복 계산하지 않는다.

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
  ├─ both non-unusable ── gap small/no consensus ─────> P_both_lgb
  │                      └─ gap high + ready ─────────> bounded LGB-slot arbitration
  ├─ LDAPS unusable, GFS non-unusable ────────────────> P_gfs_ext_lgb or P_gfs_lgb
  ├─ GFS unusable, LDAPS non-unusable ────────────────> P_ldaps_ext_lgb or P_ldaps_lgb
  └─ both unusable ───────────────────────────────────> P_ext_only_lgb or P_both_lgb

P_final = P_anchor + frozen LGB slot replacement delta
```

Expert 집합은 모두 LightGBM component 단위로 정의한다.

```text
P_anchor          = frozen V3 CatBoost+XGBoost+LightGBM weighted ensemble
P_both_lgb        = frozen V3 LDAPS+GFS LightGBM component
P_gfs_lgb         = GFS-only LightGBM expert
P_ldaps_lgb       = LDAPS-only LightGBM expert
P_gfs_ext_lgb     = GFS+eligible-external LightGBM expert
P_ldaps_ext_lgb   = LDAPS+eligible-external LightGBM expert
P_ext_only_lgb    = eligible-external-only LightGBM fallback
```

최종 예측은 V3의 LightGBM slot만 교체한다.

```text
s_lgb(G1, G2, G3) = (0.20, 0.50, 0.05)

P_final
  = P_anchor
  + s_lgb(target) * (P_routed_lgb - P_both_lgb)
```

`P_anchor`와 `P_both_lgb`는 재학습한 유사 모델이 아니라 실제 V3 artifact prediction이다. CatBoost·XGBoost slot은 항상 보존한다. 초기 V7에서 full-ensemble GFS-only/LDAPS-only expert는 만들지 않으며, 필요하면 별도 budget·설계로만 연다. 외부 source가 없거나 arbitration confidence가 낮으면 `P_routed_lgb=P_both_lgb`로 두어 V3를 정확히 반환한다.

## Phase와 run budget

| Phase | 목적 | 최대 신규 artifact run | 비고 |
|---|---|---:|---|
| 0A/0B | teacher-blind contract / label-based coverage audit | 0 | source-quality contract hash 동결 |
| 1 | source/fallback LGB expert + masked replay control | 6 | expert 5개, V3 LGB replay 1개 |
| 2 | deterministic missingness fallback | 0 | 자연 결측 primary, masking secondary |
| 3 | external-consensus arbitration | 0 | 사전 정의 policy 계산 |
| 4 | forward-nested portfolio 판정 | 0 | F2/F3 selection evidence |
| 5 | optional bounded residual correction | 3 | strong branch가 있을 때 target당 최대 1개 |
| **최대 합계** | 모든 gate가 열린 경우 | **9** | Phase 5 미개방 시 6개 |

하나의 Phase 1 expert run은 세 target을 함께 산출한다. V3 LGB masked replay control은 final refit 없이 target×fold `9`회 fit한다. Gate 미적용 상한은 Phase 1 `6 artifact run / 54 outer-fold fit / 15 final refit`, Phase 5까지 열리면 총 `9 artifact run / 63 outer-fold fit / 18 final refit`, 합계 `81 model fit`이다. Phase 0 catalog는 실제 target scope를 반영해 이보다 작은 exact fit budget을 다시 기록한다. Phase 5는 별도 설계 승인 전에는 실행하지 않는다.

## Phase 0 — Contract freeze and coverage audit

신규 forecast 학습은 없다.

### Phase 0A — Teacher-blind contract freeze

Phase 0A process는 target·actual·residual·official-evaluation 파일을 로드할 수 없다. Raw forecast와 cutoff metadata만으로 다음을 동결한다.

- essential-variable coverage와 raw availability state
- source `independence_family`, provider, canonical height
- physical gap 공식·history scaler·absolute floor·quantile
- external fallback usability와 consensus readiness
- source별 cutoff·license·coverage state
- feature lineage allowlist

결과는 `configs/gbdt_v7_source_quality_contract.json`과 SHA256으로 저장한다.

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

Teacher-blind audit은 train/OOF/test에 대해 target·월·시간·source별 다음을 보고한다.

- missing cell/grid/row 비율
- distinct affected day 수와 최대 연속 outage
- train-fold와 test coverage shift
- source issue/cutoff 실패 비율

### External source 상태와 독립성

외부 상태는 하나의 `usable` boolean으로 축약하지 않는다.

```text
external_fallback_usable
  = 최소 한 개의 cutoff-safe source로 해당 fallback expert inference 가능

external_consensus_ready
  = {NOAA_GFS_FAMILY, KMA_FAMILY}와 다른 family가 최소 2개이고
    primary 10m U/V가 가용하며 dispersion ceiling 통과
```

Source lineage는 최소 다음으로 분리한다.

```text
NOAA_GFS_FAMILY = GFS, GEFS
KMA_FAMILY      = LDAPS, KMA short-term forecast
ECMWF_FAMILY    = IFS deterministic, ENFO
```

GEFS는 GFS–LDAPS arbitration의 primary vote에서 제외하고 uncertainty·spread 보조 정보로만 사용한다. KMA short-term forecast도 LDAPS와의 독립 model lineage가 provider 문서로 입증되기 전에는 primary vote에서 제외한다. ECMWF deterministic과 ENFO는 파일이 둘이어도 한 family vote다. 따라서 fallback은 가능하지만 독립 family 두 개가 없어 arbitration이 `INDEPENDENT_CONSENSUS_UNAVAILABLE`로 종료될 수 있음을 정상 결과로 인정한다.

Source 선택 결과는 `reports/analysis_runs/gbdt_v7_external_source_selection.csv`에 다음 필드로 저장한다.

- target, source_id, provider, independence_family
- canonical_height
- eligible_for_fallback, eligible_for_consensus
- exclusion_reason, cutoff_state, coverage_state

### Physical disagreement 계약

Primary arbitration vector는 모든 source에 공통인 `10m U/V`만 사용한다. 50m·80m·100m·pressure-level 자료는 직접 median에 넣지 않고 secondary confidence·diagnostic에만 사용한다. Hub-height 변환은 초기 V7 범위 밖이다.

같은 target-location·valid time에서 다음 nonnegative component를 만든다.

```text
uv_gap    = ||(u10_gfs-u10_ldaps, v10_gfs-v10_ldaps)||2
speed_gap = abs(ws10_gfs-ws10_ldaps)
direction_gap_deg = wrapped_angle_difference(wd10_gfs, wd10_ldaps)
dir_gap   = direction_gap_deg / 180
dir_on    = 1 if min(ws10_gfs, ws10_ldaps) >= 2.0 m/s else 0
disp_gap  = abs(spatial_sd_ws10_gfs-spatial_sd_ws10_ldaps)
```

Stage history에서만 다음 scale을 fit한다.

```text
scale_uv    = max(Q75_history(uv_gap),    1.0 m/s)
scale_speed = max(Q75_history(speed_gap), 0.5 m/s)
scale_disp  = max(Q75_history(disp_gap),  0.5 m/s)

physical_gap_score
  = 0.50 * clip(uv_gap/scale_uv, 0, 5)
  + 0.20 * clip(speed_gap/scale_speed, 0, 5)
  + 0.15 * dir_on * dir_gap
  + 0.15 * clip(disp_gap/scale_disp, 0, 5)
```

Physical absolute floor는 다음 boolean으로 동결한다.

```text
material_physical_gap
  = uv_gap >= 3.0 m/s
    OR speed_gap >= 2.0 m/s
    OR (min(ws10_gfs, ws10_ldaps) >= 4.0 m/s AND direction_gap_deg >= 60)
```

U/V와 speed가 모두 없으면 gap은 unavailable이다. Direction 또는 dispersion만 없으면 해당 항목을 빼고 남은 고정 weight가 합 `1`이 되도록 재정규화하며 missing-component mask를 남긴다. GFS/LDAPS의 grid가 다르므로 target-local spatial aggregation 후 component를 계산한다.

Scaler·q90·absolute floor는 forward deployment와 동일하게 fit한다.

```text
F2 evaluation: F1 history
F3 evaluation: F1+F2 history
test inference: full OOF history
```

Predicted CF·lead time·month/hour는 `physical_gap_score`에 넣지 않는다. `operating_slice` 진단과 intervention cap 보고에만 사용한다.

### Phase 0B — Evaluation coverage report

Phase 0A config hash를 고정한 뒤에만 target/actual을 로드해 다음을 계산한다.

- affected official row 수와 actual-weighted mass
- target·fold·월별 official coverage
- F2/F3 distinct day·official row·actual-mass 비율

자연 결측의 promotion evidence는 target 전체에서 최소 `30` distinct day와 `200` official row, 그리고 F2·F3 각각 최소 `10` distinct day, `60` official row, 해당 target-fold official actual mass의 `0.5%`를 요구한다. 전체 minimum 미달은 `SAFETY_ONLY_INSUFFICIENT_NATURAL_EVIDENCE`, confirmatory fold minimum 미달은 `SAFETY_ONLY_INSUFFICIENT_CONFIRMATORY_EVIDENCE`다. Phase 0B는 Phase 0A config를 수정할 수 없다.

고-gap trigger는 stage history의 target별 `q90`과 Phase 0A에서 동결한 물리적 absolute floor를 동시에 넘는 행이다. Candidate 결과를 본 뒤 공식·weight·trigger를 바꾸면 새 exploratory catalog로 분리하고 confirmatory evidence로 합치지 않는다.

## Phase 1 — Expert training

Phase 0을 통과한 source만 사용해 frozen `rolling_3fold_v3_frozen` OOF와 V3 LightGBM component의 target weighting·objective·clip 계약으로 source expert를 재학습한다.

초기 catalog는 최대 여섯 역할만 허용한다. `P_both_lgb`는 기존 artifact를 재사용하므로 초기 신규 forecast 학습은 최대 `5`개다.

| Role | Input | 목적 |
|---|---|---|
| `P_both_lgb` | 기존 LDAPS+GFS | frozen V3 LGB component |
| `P_gfs_lgb` | GFS | source attribution control |
| `P_ldaps_lgb` | LDAPS | source attribution control |
| `P_gfs_ext_lgb` | GFS+external fallback block | LDAPS 결측 fallback |
| `P_ldaps_ext_lgb` | LDAPS+external fallback block | GFS 결측 fallback |
| `P_ext_only_lgb` | external fallback block | 양 source 결측 fallback |

외부 fallback block은 target label 성능이 아니라 Phase 0A의 cutoff eligibility, coverage, 지리·고도 적합성으로 선택한다. 외부 fallback에 source 하나만 들어갈 수 있지만 arbitration vote에는 independence contract를 별도로 적용한다. ECMWF raw feature는 V6와 동일하게 G3 expert scope에서만 허용한다. 여러 외부 source를 하나의 block으로 쓸 때 source별 raw value, consensus, dispersion, availability를 구분해 보존한다.

Initial catalog는 위 LightGBM expert `5`개와 masked replay control `1`개만 학습한다. 전체 standalone official score는 descriptive quality floor이며 `P_both_lgb`를 전 구간에서 이기지 못했다는 이유만으로 fallback expert를 닫지 않는다. Primary gate는 예측 integrity, catastrophic hard-cohort failure 부재, source-ablation stability, 자연 missing slice와 masked stress의 route-specific value다. CatBoost/XGBoost rescue, global alpha sweep과 기존 V5 closure의 재개방은 초기 V7에서 금지한다.

Feature 선택은 column-name blacklist를 사용하지 않는다. 모든 feature에 `source_lineage` metadata를 부여한다.

```text
P_gfs_lgb allowlist      = {GFS, TIME, STATIC}
P_ldaps_lgb allowlist    = {LDAPS, TIME, STATIC}
P_gfs_ext_lgb allowlist  = {GFS, eligible EXTERNAL families, TIME, STATIC}
P_ldaps_ext_lgb allowlist= {LDAPS, eligible EXTERNAL families, TIME, STATIC}
P_ext_only_lgb allowlist = {eligible EXTERNAL families, TIME, STATIC}
```

두 source 평균, disagreement, cross-source missing flag, source-composed spatial feature처럼 lineage set이 allowlist를 벗어나면 이름과 무관하게 제외한다. Feature-lineage manifest와 schema hash를 artifact로 저장한다.

모든 expert artifact는 같은 OOF key, actual, capacity, fold role을 사용해야 한다. Source expert끼리 공통 row가 다르면 교집합 점수와 coverage loss를 모두 기록하고, 누락 행을 성능이 좋은 행만 남기는 방식으로 제거하지 않는다.

## Phase 2 — Deterministic missingness fallback

초기 fallback은 source state가 `unusable`일 때만 발동한다. `degraded`는 Phase 0에서 별도 slice로 진단하지만 초기 router에서는 usable과 동일하게 취급한다. Degraded 상태에 개입하는 후속 policy는 자연 표본이 충분할 때 별도 catalog와 승인을 거쳐야 한다.

라우팅 표는 이 operational state를 기준으로 exhaustive하게 고정한다.

| LDAPS | GFS | `external_fallback_usable` | LGB slot route |
|---|---|---|---|
| non-unusable | non-unusable | any | `P_both_lgb` |
| unusable | non-unusable | true | `P_gfs_ext_lgb` |
| non-unusable | unusable | true | `P_ldaps_ext_lgb` |
| unusable | unusable | true | `P_ext_only_lgb` |
| unusable | non-unusable | false | `P_gfs_lgb` |
| non-unusable | unusable | false | `P_ldaps_lgb` |
| unusable | unusable | false | `P_both_lgb` frozen safe fallback |

Phase 2의 `non-unusable/non-unusable` 결과는 Phase 3 portfolio가 열릴 경우 high-gap 행에 대해서만 arbitration으로 대체될 수 있다. Actual 또는 어떤 model이 더 잘 맞았는지는 routing 조건에 포함하지 않는다.

평가는 두 층으로 분리한다.

1. 자연 결측 OOF: promotion의 primary evidence
2. source masking simulation: outage 대응의 secondary safety evidence

Synthetic masking은 source별 historical outage block length와 grid pattern을 보존해 outer-validation 입력에만 적용한다. 현재 V3 artifact에는 모든 fold model binary가 저장되어 있지 않으므로 V3 LightGBM component를 exact frozen spec으로 재학습한다. Unmasked replay가 원래 `P_both_lgb` OOF와 numerical parity를 통과한 fold에서만 mask를 적용한다.

```text
P_anchor_natural
  = 실제 자연 입력으로 생성된 frozen V3 prediction

P_lgb_slot_masked_baseline
  = P_anchor_natural
    + s_lgb * (P_both_lgb_masked_replay-P_both_lgb_natural)

P_lgb_slot_fallback_stress
  = P_anchor_natural
    + s_lgb * (P_source_fallback_lgb-P_both_lgb_natural)
```

Masked fallback은 `P_lgb_slot_masked_baseline`과 비교한다. CatBoost/XGBoost까지 masking한 full-production outage simulation으로 해석하지 않으며, LightGBM slot replacement가 같은 slot의 production imputation보다 나은지 확인하는 secondary evidence다. Replay parity를 만들 수 없으면 `SYNTHETIC_BASELINE_UNAVAILABLE`로 닫고 synthetic 결과를 산출하지 않는다.

정상 행에서 router output은 `P_anchor`와 `1e-9 kWh` 절대 허용오차 이내여야 한다. 자연 결측이 promotion minimum에 미달하면 Phase 2는 구현 가능한 안전장치로 끝나며 V7 leaderboard candidate에 포함하지 않는다.

## Phase 3 — External-consensus source arbitration

이 단계는 LDAPS와 GFS가 모두 usable이고 고-gap trigger를 만족하며 `external_consensus_ready=true`인 행에만 적용한다. Fallback usability만 있고 consensus readiness가 없으면 `INDEPENDENT_CONSENSUS_UNAVAILABLE`로 no-op 처리한다.

### External consensus

모든 source를 같은 issue/cutoff, valid time, 단위와 canonical `10m U/V` 계약으로 정렬한다. 비교 대상인 GFS와 LDAPS의 두 independence family를 모두 제외한 뒤 family별 10m U/V를 먼저 하나의 vote로 집계하고, family vote들의 robust median을 external consensus로 사용한다. 독립 family가 두 개 미만이면 `INDEPENDENT_CONSENSUS_UNAVAILABLE`, family 간 dispersion이 Phase 0A ceiling을 넘으면 `LOW_CONFIDENCE`로 처리한다.

```text
d_ldaps = robust_distance(LDAPS, external_consensus)
d_gfs   = robust_distance(GFS, external_consensus)
```

거리에는 U/V, speed, wrapped direction과 spatial dispersion을 사용한다. 발전량 actual, residual, FiCR class, 해당 행에서의 family winner는 사용하지 않는다.

`d_ldaps`와 `d_gfs`는 Phase 0A의 `physical_gap_score`와 같은 10m component·stage-history scale·저풍속 direction gate를 재사용하되 비교 상대만 external consensus로 바꾼 값이다. Consensus에 spatial grid dispersion이 없으면 해당 항목을 제외하고 고정 weight를 재정규화한다.

### 동일-unit routing과 policy family

`LOW_CONFIDENCE`, `INDEPENDENT_CONSENSUS_UNAVAILABLE` 또는 gap-small 행은 `P_routed_lgb=P_both_lgb`를 반환한다. Confidence가 충분한 high-gap 행에서는 stage history에서 고정한 temperature로 source support를 계산한다.

```text
support_ldaps, support_gfs = softmax(-d_ldaps / tau, -d_gfs / tau)

r = intervention fraction in [0, r_max]

P_routed_lgb
  = (1-r) * P_both_lgb
  + r * (support_ldaps * P_ldaps_lgb
       + support_gfs   * P_gfs_lgb)

P_final
  = P_anchor + s_lgb(target) * (P_routed_lgb-P_both_lgb)
```

Arbitration의 full-ensemble anchor retention이 최소 `0.60`이 되도록 `r_max(G1,G2,G3)=(1.0,0.8,1.0)`으로 제한한다. Hard missingness fallback은 확실한 raw state이므로 LGB slot의 `r=1` replacement를 허용한다. 최종 prediction delta는 `±3% × capacity`로 한 번 더 제한하고 제출 경로와 같은 `[0, capacity]` clipping을 적용한다.

외부정보 이중 반영을 막기 위해 다음 policy family를 별도 catalog로 평가하며 하나의 수식에 섞지 않는다.

1. `SOURCE_ONLY_ARBITRATION`: `P_both_lgb`, `P_gfs_lgb`, `P_ldaps_lgb`; 외부예보는 weight 결정에만 사용한다.
2. `EXTERNAL_ASSISTED_ARBITRATION`: `P_both_lgb`, `P_gfs_ext_lgb`, `P_ldaps_ext_lgb`; `P_ext_only_lgb` direct weight는 항상 `0`이다.
3. `FIXED_EXTERNAL_BLEND_CONTROL`: `P_both_lgb`와 `P_ext_only_lgb`만 `alpha ∈ {0.05, 0.10}`으로 결합하며 source expert를 함께 쓰지 않는다.

Nearest-source hard switch는 LGB component 내부의 anchor weight가 `0`인 정책이므로 diagnostic upper-control로만 계산하고 promotion·submission eligibility가 없다. Promotion 가능한 catalog는 capped soft distance routing과 fixed external blend control뿐이다. Learned winner classifier나 unconstrained row-wise optimizer는 허용하지 않는다.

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
- F2와 F3 affected-slice official total delta가 각각 `>= 0`
- 동일 evaluation key의 F2+F3 confirmatory row를 합쳐 공식 metric을 재계산했을 때 total delta `>= +0.0003` 또는 FiCR delta `>= +0.0006`
- 정상 행 prediction parity 통과
- synthetic outage stress에서 `P_lgb_slot_masked_baseline`보다 심각한 악화 없음

자연 결측 표본이 부족하면 이 branch는 safety-only로 남고 total-score material gate를 요구하지 않는다.

### Arbitration branch

- 동일 evaluation key의 F2+F3 confirmatory row를 합쳐 재계산한 total delta `>= +0.0003` 또는 FiCR delta `>= +0.0006`
- F2와 F3 total delta 방향이 모두 양수
- worst target total delta `>= -0.0010`
- frozen hard-cohort FiCR delta `>= -0.0020`
- `abs(candidate_volume / anchor_volume - 1) <= 0.05`
- normal/low-gap parity 통과
- correction cap·weight simplex·coverage shift guard 통과

Test trigger coverage가 OOF historical range에서 심하게 벗어나면 제출을 막는다. Reference distribution은 `target × route × fold × year_month` 단위의 OOF coverage로 만들고 test의 각 target×route×month coverage와 비교한다. Warning은 absolute shift `> max(0.02, 2×IQR)` 또는 coverage ratio가 `[0.5, 2.0]` 밖일 때, block은 absolute shift `> max(0.05, 3×IQR)` 또는 ratio가 `[1/3, 3]` 밖일 때 발생한다. OOF median coverage가 `1%` 미만이면 absolute 기준을 우선하고 ratio는 참고만 한다.

## Phase 5 — Optional bounded residual correction

Phase 5는 자동 실행하지 않는다. 다음을 모두 만족해야 열린다.

1. Missingness 또는 arbitration branch가 Phase 4 strong gate를 통과한다.
2. 통과 branch가 적용되는 동일 population에 `+0.0006` 이상의 optimistic oracle FiCR gain이 남는다.
3. External provenance가 local modeling에 적격이며 inference-safe feature contract가 완성됐다.

Residual model은 기존 발전량을 다시 예측하지 않고 `actual - routed_prediction`만 outer-train에서 학습한다. Application population은 strong-pass router와 동일하며, generic bad-day detector로 확대하지 않는다.

```text
final = clip(
    routed_prediction
    + application_mask * clip(delta_hat, -0.02*capacity, +0.02*capacity),
    0,
    capacity
)
```

`application_mask`는 Phase 4에서 이미 strong-pass한 deterministic missingness 또는 physical arbitration population과 동일하다. Learned gate를 이 문서에서 다시 도입하지 않는다. Residual prediction은 cross-fitted여야 하며 actual error band, residual sign 또는 FiCR class는 inference feature에 포함할 수 없다. Gate가 필요하다고 판단되면 label·feature·cross-fitting·promotion gate를 별도 Phase 5 명세로 승인받는다. Constant correction과 linear shrinkage가 oracle gain의 대부분을 회수하면 complex residual GBDT branch를 열지 않는다.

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
- `reports/analysis_runs/gbdt_v7_external_source_selection.csv`
- `reports/analysis_runs/gbdt_v7_feature_lineage_manifest.csv`
- source availability·gap audit CSV/JSON
- expert OOF predictions·local `test_predictions.parquet`와 metrics
- natural/synthetic fallback evaluation
- arbitration row weights·distance·confidence audit
- forward-nested decisions JSON
- Korean phase reports
- 결과 dashboard analysis runs

각 row-level arbitration artifact에는 timestamp, target, fold, raw availability state, gap trigger, external confidence, source distance, selected policy, 모든 weight와 capped delta를 포함한다. Actual·residual·FiCR class는 evaluation artifact에만 두고 inference artifact와 schema를 분리한다.

`configs/gbdt_v7_artifact_manifest.json`은 source-selection과 feature-lineage artifact의 canonical path·SHA256·schema version을 필수 항목으로 참조한다.

Provenance 승인 전 test prediction은 sample-submission schema가 아닌 local Parquet 또는 `test_predictions.csv`로만 저장한다. `_submit.csv` suffix와 `submission.csv` 파일명은 promotion·provenance gate 통과 후에만 허용한다.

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
- External consensus에 독립 family가 부족하면 `INDEPENDENT_CONSENSUS_UNAVAILABLE`을 기록하고 arbitration하지 않는다.
- routing table에 정의되지 않은 상태가 있으면 V3 safe fallback으로 조용히 흘리지 않고 exhaustive-state test를 실패시킨다.
- weight 합, 음수 weight, delta cap 또는 clipping 계약 위반은 prediction 생성 중단 사유다.
- OOF fold role이 다른 target/source prediction을 같은 timestamp에서 합치지 않는다.

## 테스트 전략

### 단위 테스트

- pre-imputation mask가 imputation에 의해 변하지 않음
- essential-variable coverage와 usable/degraded/unusable 경계
- 모든 availability 조합의 deterministic route
- 정상·low-gap 행의 V3 prediction parity
- 동일-family expert만 LGB slot delta로 결합되고 full ensemble과 단일 expert 직접 blend가 없음
- U/V distance, wrapped direction, 저풍속 direction-off, 10m-only external median consensus
- stage-history scaler와 q90의 F2/F3/test fit 범위
- independence-family deduplication과 GEFS/KMA primary-vote 제외
- fallback usability와 consensus readiness의 독립 상태
- source-lineage allowlist와 cross-source feature 차단
- confidence low일 때 no-op
- weight nonnegative·sum-to-one·ceiling
- delta cap과 lower/upper capacity clipping
- natural anchor와 synthetic masked baseline 분리
- Open-Meteo path·column·feature 부재

### 인과·누수 테스트

- issue/publication time이 row cutoff 이전인지 검증
- actual·residual·FiCR·winner feature 금지
- Phase 0A에서 target·actual 파일 접근 시 즉시 실패
- Phase 0B 실행 전후 Phase 0A config SHA256 불변
- outer evaluation role과 timestamp alignment
- routing threshold와 catalog가 held-out outcome 전에 고정됐는지 hash 검증
- natural missingness와 synthetic masking 결과의 명확한 분리

### 평가 reconciliation

- router no-op population과 V3 anchor key·prediction parity
- F2/F3 candidate와 anchor가 동일 evaluation key 사용
- F2+F3 pooled confirmatory metric을 동일 key에서 재계산
- migration matrix settlement delta와 실제 FiCR delta 일치
- row weight 합과 final prediction 재계산 일치
- target×route×fold×year_month coverage와 test month shift reconciliation
- `abs(candidate_volume/anchor_volume-1)` volume guard reconciliation
- dashboard·manifest strict JSON과 전체 regression suite 통과

## 구현 순서

1. V6 closeout을 완료하고 V7 handoff를 고정한다.
2. V7 Phase 0A teacher-blind contract를 구현하고 hash를 동결한다.
3. Phase 0B evaluation coverage를 생성하되 Phase 0A config 불변을 검증한다.
4. Phase 0A/0B의 data-quality·coverage 결과만으로 expert catalog를 확정한다.
5. Phase 1 source experts와 masked replay control을 학습하고 공통 OOF integrity를 확인한다.
6. Phase 2 deterministic fallback을 평가한다.
7. Phase 3 physical arbitration catalog를 실행한다.
8. Phase 4 forward-nested gate로 portfolio를 판정한다.
9. strong branch와 남은 recoverable loss가 있을 때만 Phase 5 설계를 별도로 승인받는다.
