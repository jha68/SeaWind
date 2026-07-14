# GBDT Weighted Ensemble Upgrade Plan v4

작성일: 2026-07-14
상태: Phase 0~3 실행 완료, Phase 4 confirmatory 1개 제출 대기

> **For agentic workers:** 구현 시 `superpowers:subagent-driven-development` 또는 `superpowers:executing-plans`를 사용해 아래 work package를 순서대로 실행한다. 각 단계는 테스트, 산출물 검증, 독립 커밋까지 끝나야 완료다.

**Goal:** workspace에서 재현 가능한 GBDT 기준선인 `gbdt_weighted_ensemble_v3`의 실제 제출 점수 `0.6291529638`을 기준으로, 반복적인 동일 OOF 선택과 public leaderboard 과적합을 줄이면서 재현 가능한 `gbdt_weighted_ensemble_v4`를 만든다. 이 기준선은 다른 팀원이 제출한 workspace 외부 상위 run을 포함한 팀 전체 champion을 뜻하지 않는다.

**Architecture:** V4는 먼저 V3에서 확인된 후보 중복과 backbone gate 결함을 수정한다. 그다음 sample-weight alpha, target-specific 후보, 최종 ensemble weight의 세 고위험 결정에만 leave-one-fold-out meta-validation을 적용한다. 이 gate를 통과한 소수의 후보만 target 하나·factor 하나씩 실제 제출하고, 마지막에 target별 변경을 결합한다.

**Tech Stack:** Python 3.11/3.12, pandas, NumPy, LightGBM, XGBoost, CatBoost, scikit-learn, pytest, 기존 `rolling_3fold_v3_frozen` OOF artifact와 DACON 제출 형식.

## Global Constraints

- workspace 내 GBDT 재현 기준 제출은 `gbdt_weighted_ensemble_v3`이다. 팀 전체 제출 순위와는 구분한다.
- 기준 실제 점수는 total `0.6291529638`, `1-nMAE=0.8698336600`, `FiCR=0.3884722670`이다.
- 공식 점수 검산식은 `0.5 * (1-nMAE) + 0.5 * FiCR`이다.
- OOF schema는 `rolling_3fold_v3_frozen`, expected row는 `48,265`, key fingerprint는 `25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100`이다.
- Fold를 freeze했다는 사실을 독립 검증으로 해석하지 않는다. 후보 생성과 선택에 같은 fold를 반복 사용한 편향은 meta-validation으로 별도 측정한다.
- 신규 candidate catalog는 meta-validation 전에 고정한다. 결과를 본 뒤 후보를 추가하면 catalog version을 올리고 해당 결과를 `exploratory`로 표시한다.
- 실제 제출은 원칙적으로 target 하나와 factor 하나만 바꾼다. 둘 이상의 target을 바꾸는 제출은 `composition_check`와 최종 후보에만 허용한다.
- public leaderboard는 factor 방향 확인에만 사용한다. 미세한 public delta를 따라 연속 grid를 확장하지 않는다.
- V2/V3 artifact는 덮어쓰지 않는다. 모든 신규 run은 `_v4` suffix와 독립 config/hash를 가진다.
- 모델·OOF·feature schema는 `open/*_models/`에 로컬 보관하고 Git에서 추적하지 않는다. 대시보드용 집계 산출물만 `reports/`에 둔다.
- 영어 markdown 보고서는 만들지 않는다. 한국어 report와 dashboard run만 생성한다.

---

## 1. 기준 상태

### 1.1 실제 제출 결과

| 제출 | Total | 1-nMAE | FiCR | Cat A2.25 기준 변화 | 판정 |
|---|---:|---:|---:|---:|---|
| CatBoost A2.25 기준선 | 0.6249280505 | 0.8678069767 | 0.3820491244 | 0.0000000000 | 비교 기준 |
| G1 hardening only | 0.6231895889 | 0.8676415272 | 0.3787376506 | -0.0017384616 | 폐기 |
| G3 Cat α=2.75 only | 0.6270140765 | 0.8679495764 | 0.3860785766 | +0.0020860260 | 채택 근거 |
| LGB generation A2.25 | 0.6214201340 | **0.8700432017** | 0.3727970662 | -0.0035079165 | pure-generation control |
| LGB mixed A2.25/B0.25 | 0.6259543038 | **0.8705102906** | 0.3813983170 | +0.0010262533 | LGB actual anchor |
| XGB target-composed | 0.6264652644 | 0.8686940594 | **0.3842364693** | +0.0015372139 | XGB actual anchor |
| GBDT weighted ensemble V3 | **0.6291529638** | **0.8698336600** | **0.3884722670** | **+0.0042249133** | workspace GBDT 기준선 |

V3 개선분은 FiCR 기여가 크다. V4도 평균 오차만 낮추기보다 고발전량 row를 6%·8% 오차 경계 안으로 옮기는지를 함께 본다. 2026-07-14 추가 제출은 LGB Mixed와 XGB의 actual 성격을 확인했지만 모두 full submission이므로 target별 한계 기여까지 확인한 것은 아니다.

### 1.2 V3 ensemble

| Target | CatBoost | XGBoost | LightGBM generation | LightGBM mixed |
|---|---:|---:|---:|---:|
| G1 | 0.70 | 0.10 | 0.00 | 0.20 |
| G2 | 0.25 | 0.25 | 0.00 | 0.50 |
| G3 | 0.60 | 0.35 | 0.00 | 0.05 |

V4에서 먼저 해소할 불확실성은 다음 네 가지다.

1. G1 CatBoost의 hardened backbone을 basic으로 되돌려야 하는가?
2. LGB Mixed의 global actual 이득이 확인된 상황에서 G2의 LGB Mixed 50%도 양의 한계 기여를 하는가?
3. G2 alpha를 2.25로 고정한 선택이 target별로도 유효한가?
4. XGB target-composed의 standalone actual은 강하지만 G3 XGB α=2.75와 현재 family weight도 target-only/meta 평가에서 재선택되는가?

### 1.3 2026-07-14 추가 제출 인사이트

| 비교 | ΔTotal | Δ1-nMAE | ΔFiCR | 해석 |
|---|---:|---:|---:|---|
| LGB Mixed B0.25 - LGB generation | **+0.0045341698** | +0.0004670889 | **+0.0086012508** | Mixed 효과 확인, 개선의 약 94.9%가 FiCR 기여 |
| XGB target-composed - LGB Mixed | +0.0005109606 | -0.0018162312 | +0.0028381523 | LGB는 nMAE, XGB는 FiCR 강점 |
| V3 ensemble - LGB Mixed | +0.0031986600 | -0.0006766306 | +0.0070739500 | 작은 nMAE 양보보다 family blend의 FiCR 이득이 큼 |
| V3 ensemble - XGB target-composed | +0.0026876994 | +0.0011396006 | +0.0042357977 | blend가 XGB의 두 metric을 모두 개선 |

확정하는 변경:

1. `lgb_spatial_l1_mixed_a225_b025_v3`를 LGB actual anchor로 승격한다.
2. `lgb_spatial_l1_genw_a225_v3`는 core 성능 후보가 아니라 pure-generation control로 유지한다.
3. LGB Mixed의 test total은 generation 대비 약 5.5% 높지만 actual total도 `+0.004534` 개선됐다. 기존 volume warning은 risk flag로 유지하되 자동 탈락 근거로 사용하지 않는다.
4. `xgb_group3_target_composed_v3`는 Cat A2.25보다 total `+0.001537`, 1-nMAE `+0.000887`, FiCR `+0.002187`이므로 단순 diversity slot이 아니라 강한 core family anchor다.
5. XGB와 LGB의 hidden metric trade-off가 반대 방향으로 확인됐고 최종 V3가 두 atomic 후보보다 높다. V4는 family 제거보다 target별 한계 기여와 weight 안정성을 먼저 측정한다.

남은 한계:

- LGB generation과 Mixed의 full submission 차이는 global mixed policy의 유효성을 보여주지만 어느 target이 이득을 만들었는지는 알 수 없다.
- XGB target-composed 점수만으로는 G3 α=2.25→2.75 효과를 분리할 수 없다.
- public 결과로 확인한 방향은 LOFO meta gate를 대체하지 않는다.

---

## 2. 계획 검토 결론

### 2.1 반드시 반영하는 항목

| 문제 | 확인 결과 | V4 조치 |
|---|---|---|
| Fine sweep의 최고 alpha 중복 | 실제 코드에서 coarse의 best alpha를 fine에서 다시 학습·추가할 수 있음 | Phase 0에서 학습 전 semantic dedup과 선택 전 candidate/alpha dedup을 모두 구현 |
| Cat/XGB backbone 자동 PASS | 두 family에 control이 없어 `best_control is None`이면 PASS | Cat/XGB `spatial_core` control 추가, control 부재는 `INCOMPLETE` 처리 |
| 동일 OOF 반복 선택 | V3의 가장 큰 구조적 위험 | alpha, target-specific 선택, ensemble weight에 LOFO meta-validation 필수 적용 |
| pooled robust의 group 난이도 혼입 | 9개 target-fold std에 group 간 난이도가 섞임 | target-balanced robust를 주 selection metric으로 추가 |
| G2 alpha=2.25 고정 | XGB target별 최적 alpha와 충돌 가능 | meta-validation 구축 후 G2 Cat/XGB alpha를 target-only 비교 |
| LGB Mixed actual sign 미확인 | B0.25가 pure generation보다 actual `+0.004534`, FiCR `+0.008601` | B0.25를 LGB actual anchor로 승격하고 beta target contrast를 alpha보다 먼저 실행 |
| XGB의 역할이 diversity로만 해석됨 | target-composed가 Cat A2.25보다 actual `+0.001537`, LGB Mixed보다 `+0.000511` | XGB를 core anchor로 유지하고 G3 A2.75 효과만 target/component 단위로 분리 |

### 2.2 조건부로 반영하는 항목

- `p_stopped`의 fallback, calibration, label threshold는 타당한 문제지만 V3 downstream gate를 통과하지 못했다. V4 core와 분리하고 재개 조건을 만족할 때만 실행한다.
- final iteration multiplier는 full-train에 대한 독립 평가셋이 없어 새 선택 자유도만 늘릴 수 있다. core champion이 정해지고 underfit 근거가 있을 때 한 후보에서만 검증한다.
- FiCR-margin weight는 잠재 가치가 있지만 inner cross-fitting 비용이 크다. 단순 power generation weight가 meta gate를 통과할 때만 연다.

### 2.3 제거하거나 축소한 내용

- 사전에 23~36개의 public 제출을 예약하는 방식은 제거한다.
- 가까운 alpha/beta와 ensemble weight를 모두 제출하는 세밀한 grid는 제거한다.
- 임의 가중치의 `information_gain_score` 산식은 제거한다. 제출 가능 여부는 명시적인 체크리스트로 판정한다.
- V3에서 실패한 동일 conditional shift 15개와 동일 `p_stopped` 구현은 반복하지 않는다.
- 후보별 상세 분기는 실제 meta-validation 결과가 나오기 전에는 run ID 수준으로 과도하게 확정하지 않는다.

---

## 3. 평가 metric과 선택 규칙

### 3.1 세 종류의 robust score

후보 `c`, target `g`, fold `f`의 공식 OOF score를 `s[c,g,f]`라 한다.

```text
target_robust(c, g)
= mean_f(s[c,g,f]) - 0.3 * std_f(s[c,g,f])

target_balanced_robust(c)
= mean_g(target_robust(c,g))

pooled_robust(c)
= mean_{g,f}(s[c,g,f]) - 0.3 * std_{g,f}(s[c,g,f])
```

- Meta held-out 결과를 최우선 승격 근거로 사용하고, `target_balanced_robust`를 full-OOF의 주 secondary selection metric으로 사용한다.
- `pooled_robust`는 V2/V3 호환성과 진단을 위해 유지하지만 단독 승격 기준으로 사용하지 않는다.
- mean score, target별 robust, worst-target delta, F3 delta를 항상 함께 저장한다.
- 모든 표와 JSON에서 metric 이름을 생략하지 않는다. `robust_score`라는 모호한 단독 field는 사용하지 않고 `target_balanced_robust`와 `pooled_robust`를 구분한다.

### 3.2 Leave-one-fold-out meta-validation

Meta-validation은 완전한 신규 holdout이 아니라, **후보 선택 규칙이 보지 않은 fold에서도 작동하는지 측정하는 selection-bias guard**다. V4 후보 pool 자체가 V3 결과의 영향을 받았으므로 이를 완전 독립 추정치라고 보고하지 않는다.

각 고위험 결정에 다음 절차를 적용한다.

```text
for heldout_fold in [F1, F2, F3]:
    selection_folds = all_folds - heldout_fold
    selected = decision_rule(candidate_catalog, selection_folds)
    heldout_metric = evaluate(selected, heldout_fold)
aggregate all heldout decisions and metrics
```

적용 범위:

1. family별 또는 target별 sample-weight alpha 선택
2. target-specific source 후보 선택
3. target별 constrained ensemble weight 선택

Ensemble weight는 selection fold의 OOF row만으로 최적화하고, held-out fold에는 고정된 weight를 그대로 적용한다. Held-out prediction을 본 뒤 weight를 재정규화하거나 component를 교체하지 않는다.

### 3.3 Meta-validation 산출 metric

- held-out target/fold official score와 anchor delta
- held-out fold별 target 평균 delta
- `meta_target_balanced_robust`
- `meta_mean_score`
- positive held-out temporal fold 수
- worst-target meta robust delta
- 각 meta split에서 선택된 alpha/source/weight
- alpha/source selection frequency
- ensemble weight의 split 간 range와 standard deviation
- full-OOF selection 결과와 meta selection 결과의 일치 여부

### 3.4 Core 승격 gate

신규 선택 규칙 또는 후보는 다음을 모두 만족해야 core path로 승격한다.

- `meta_target_balanced_robust_delta >= +0.0003`
- held-out temporal fold 3개 중 최소 2개에서 target 평균 delta > 0
- worst-target meta robust delta `>= -0.0010`
- full-OOF `target_balanced_robust_delta >= -0.0005`
- F3 delta `>= -0.0015`
- test target total movement 5% 이내
- OOF/submission integrity PASS

실제 점수가 강하지만 이 gate를 통과하지 못한 후보는 `aggressive`로만 유지한다. Meta 결과가 좋지만 public delta가 `-0.0003` 이하인 후보도 champion으로 승격하지 않는다.

### 3.5 Tie-break

Gate 통과 후보가 여러 개면 다음 순서로 선택한다.

1. 높은 `meta_target_balanced_robust`
2. 높은 worst-target meta robust
3. 낮은 split 간 selection/weight 변동
4. 높은 full-OOF `target_balanced_robust`
5. 더 단순하고 V3 anchor에 가까운 후보

---

## 4. Phase 0 — 코드 정확성과 기준선 고정

이 단계가 통과하기 전에는 신규 대량 학습과 실제 제출을 시작하지 않는다.

### 4.1 Fine sweep duplicate 수정

현재 `fine_generation_specs(best_alpha)`가 `best_alpha` 자체를 다시 포함하고, 결과 selection도 alpha 중복을 제거하지 않는다. 다음 세 방어선을 모두 둔다.

1. spec 생성 후 semantic key `(family, target_scope, feature_family, objective, weight_kind, alpha, beta)`로 dedup한다.
2. 이미 `results`에 같은 run/config가 있으면 재학습하지 않고 기존 결과를 재사용한다.
3. summary는 candidate를 dedup한 뒤, alpha ranking에서 다시 alpha를 dedup한다.

필수 동작:

```text
refined_summary = summary.drop_duplicates("candidate")
lgb_generation = lgb_generation.drop_duplicates("alpha")
```

- `best_alpha != second_alpha`를 assert한다.
- unique alpha가 2개 미만이면 mixed sweep을 중단하고 명시적인 오류를 낸다.
- `mixed_candidate_specs()` 결과의 semantic key도 unique여야 한다.
- 과거 V3 artifact는 수정하지 않고 V4 실행 경로에 수정 로직을 적용한다.

### 4.2 Backbone gate 수정

V4 control을 추가한다.

- `cat_spatial_core_genw_a185_v4_control`
- `xgb_spatial_core_genw_a185_v4_control`

Family별 gate는 두 질문을 분리한다.

1. `spatial_full support`: best full/basic-or-hardened가 `spatial_core`보다 target-balanced robust 기준 `-0.0005` 이상인가?
2. `full vs hardened selection`: full과 hardened 중 어느 쪽이 target별/전체에서 우세한가?

Control이 없거나 artifact integrity가 실패하면 자동 PASS하지 않고 `INCOMPLETE`로 처리한다. 전체 공통 backbone PASS는 세 family가 모두 support gate를 통과할 때만 표시한다. Cat/XGB control 학습이 불가능하면 명칭을 `full vs hardened paired selection`으로 제한하고 공통 support를 주장하지 않는다.

### 4.3 기존 제출·artifact registry

다음을 기준 registry에 등록한다.

- `cat_spatial_mae_genw_a225_v3`
- `cat_g1_hardened_only_experiment_v3`
- `cat_g3_a275_only_experiment_v3`
- `lgb_spatial_l1_genw_a225_v3`
- `lgb_spatial_l1_mixed_a225_b025_v3`
- `xgb_group3_target_composed_v3`
- `gbdt_weighted_ensemble_v3`

2026-07-14 추가 제출의 계산 근거와 contrast는 다음 실행 완료 notebook을 source로 유지한다.

- `reports/submission_experiment_2026-07-14/gbdt_v3_core_actual_score_analysis.ipynb`

검증 항목:

- actual total 공식 검산 오차 `<= 1e-7`
- submit shape `(8760, 5)`, exact key/date, finite/non-negative/capacity
- target별 총예측량과 SHA-256
- V3 target별 source와 weight 복원
- 동일 submit SHA 중복 0
- OOF key/fingerprint 일치

### 4.4 Phase 0 완료 기준

- duplicate 회귀 테스트 PASS
- Cat/XGB control 누락 자동 PASS 방지 테스트 PASS
- 세 family의 backbone gate 상태가 `PASS/FAIL/INCOMPLETE` 중 하나로 명시됨
- baseline registry와 V3 reproduction audit PASS
- 이후 모든 run이 registry의 parent와 contrast를 참조함

---

## 5. Phase 1 — Meta-validation 기반 구축

### 5.1 Candidate catalog

예정 파일: `configs/gbdt_v4_candidate_catalog.json`

각 항목의 필수 field:

```text
catalog_version
candidate_id
decision_scope
family
target_scope
feature_family
objective
weight_policy
source_run_id
oof_path
config_sha256
status = confirmatory | exploratory | diagnostic
```

Catalog v4.0은 meta 결과를 보기 전에 고정한다. Public 또는 meta 결과를 보고 후보를 추가하면 v4.1 이상으로 올리고, 새 후보가 포함된 비교는 exploratory로 표시한다.

### 5.2 Meta-validation engine

예정 파일: `meta_validate_gbdt_v4.py`

지원 decision type:

- `alpha_selection`
- `target_source_selection`
- `ensemble_weight_selection`

필수 interface:

```python
run_meta_validation(
    decision_type: str,
    candidates: list[CandidateArtifact],
    anchor: CandidateArtifact,
    fold_ids: tuple[str, ...] = ("F1", "F2", "F3"),
) -> MetaValidationResult
```

`MetaValidationResult`는 selection trace, held-out prediction/metric, aggregate summary를 가진다. 같은 input catalog/hash로 반복 실행하면 byte-equivalent summary가 생성돼야 한다.

### 5.3 Synthetic tests

테스트는 최소한 다음 반례를 포함한다.

- 전체 OOF 최고 후보가 selection fold에서는 선택되지만 held-out에서 실패하는 경우
- target 난이도 차이 때문에 pooled robust와 target-balanced robust 순위가 뒤집히는 경우
- ensemble optimizer가 held-out row를 읽으면 실패하는 chronology/leakage sentinel
- 두 alpha가 동률일 때 candidate ID로 deterministic tie-break하는 경우
- weight 합 1, non-negative, family cap 제약이 meta split마다 유지되는 경우

### 5.4 Phase 1 완료 기준

- 세 decision type의 synthetic test PASS
- V3 final ensemble을 입력한 reproduction mode PASS
- 모든 held-out fold row가 selection input에서 제외됐다는 hash audit PASS
- dashboard에 meta selection stability와 held-out delta를 표시할 schema 확정

---

## 6. Phase 2 — 기존 artifact 구조 분해와 target 선택

기존 artifact로 답할 수 있는 질문을 신규 학습보다 먼저 처리한다.

### 6.1 Target별 family 기여

| Run | Parent 대비 단일 변경 | 질문 |
|---|---|---|
| `gbdt_v4_info_g1_basic_restore` | G1 Cat hardened → basic, weight 유지 | G1 hardening을 ensemble에서도 제거해야 하는가? |
| `gbdt_v4_info_g2_no_lgb_mixed` | G2 LGB 제거, Cat/XGB 비율 재정규화 | G2 LGB의 한계 기여가 양수인가? |
| `gbdt_v4_info_g2_lgb_mixed_only` | G2 LGB 1.0 | LGB 단독 효과와 pair interaction은 무엇인가? |
| `gbdt_v4_info_g2_lgb_b050_component` | G2 LGB component만 B0.25→B0.50, weight 유지 | global Mixed 이득 안에서 beta 공격성이 G2에도 필요한가? |
| `gbdt_v4_info_g3_no_lgb_mixed` | G3 LGB 제거, Cat/XGB 비율 유지 | G3 LGB 5%가 필요한가? |
| `gbdt_v4_info_g3_cat_a275_only` | G3 Cat A2.75 1.0 | G3 XGB diversity가 실제로 필요한가? |
| `gbdt_v4_info_g3_xgb_a225_component` | G3 XGB component만 A2.75→A2.25, weight 유지 | XGB composed의 강한 actual에 G3 high-alpha가 기여했는가? |

이 run들은 OOF/meta 분석을 먼저 생성한다. 실제 제출은 서로 다른 결정을 해제하는 run만 선택하며 표의 run을 자동으로 모두 제출하지 않는다. LGB global Mixed sign과 XGB full-candidate strength는 이미 확인됐으므로 같은 full submission을 반복하지 않고 target/component 단위로 남은 불확실성을 분해한다.

### 6.2 Group 2 alpha unlock

G2를 A2.25 anchor로 고정하지 않는다. 기존 artifact를 우선 사용해 다음을 비교한다.

- XGBoost G2: A1.50 / A1.85 / A2.25
- CatBoost G2: A1.50 / A1.85 / A2.25

선택은 G2의 다른 두 fold에서 alpha를 고르고 held-out fold에서 평가하는 LOFO 방식으로 한다. 다음을 만족할 때만 V3 component를 교체한다.

- 3개 meta split 중 최소 2개에서 같은 alpha 또는 인접 alpha 선택
- held-out G2 robust delta `>= +0.0003`
- G2 test total movement 5% 이내

선택이 불안정하면 A2.25를 유지하고 추가 미세 alpha를 만들지 않는다.

### 6.3 G1 target-specific 선택

- G1: basic Cat A1.50/A1.85/A2.25와 필요한 XGB anchor만 비교한다.

Alpha와 family weight를 한 결정에서 동시에 바꾸지 않는다. 기존 alpha 사이에서 meta 선택이 불안정하면 anchor를 유지하고 추가 grid를 열지 않는다.

### 6.4 Phase 2 gate

- target source와 alpha 선택 모두 Section 3 core gate 통과
- 한 target에서 동시에 바뀐 factor 1개 이하
- public 제출 전 prediction correlation, class migration, total movement 기록
- 실제 delta 절댓값이 `0.0003` 미만이면 해당 factor 축 종료

---

## 7. Phase 3 — 제한된 신규 후보 학습

### 7.1 G3 alpha bracket

- G3 Cat: A2.50/A2.75/A3.00을 비교한다.
- G3 XGB: 신규 학습 전에 기존 A2.25 artifact로 `gbdt_v4_info_g3_xgb_a225_component`를 구성해 현재 A2.75 component와 비교한다. A2.75의 target-only/meta 방향이 양수이고 Phase 2 family 기여 분석에서도 XGB가 남을 때만 A2.50/A2.75/A3.00을 비교한다.

Alpha와 family weight를 한 결정에서 동시에 바꾸지 않는다. Meta split에서 선택 alpha가 양 끝점을 오가면 A2.75를 유지하고 2.625/2.875 같은 추가 grid를 열지 않는다.

### 7.2 CatBoost mixed weight

V3에서 LGB에만 확인한 mixed weight를 CatBoost에 제한적으로 이식한다.

- global control: `cat_spatial_mae_mixed_a225_b025_v4`
- beta contrast: `cat_spatial_mae_mixed_a225_b010_v4`
- G3 control: `cat_g3_mixed_a275_b025_v4`

먼저 B0.25의 meta sign을 본다. 양수일 때만 B0.10을 실행한다. A1.85와 추가 beta grid는 기본 catalog에서 제외한다.

### 7.3 LightGBM mixed boundary

LGB Mixed A2.25/B0.25는 pure generation A2.25보다 actual total `+0.0045341698`, 1-nMAE `+0.0004670889`, FiCR `+0.0086012508`로 global sign test를 통과했다. 따라서 pure generation을 다시 core 후보로 비교하지 않고 B0.25를 actual anchor로 사용한다.

신규 학습 전에 기존 `lgb_spatial_l1_mixed_a225_b050_v3` artifact로 `gbdt_v4_info_g2_lgb_b050_component`를 구성해 G2 component의 beta 방향을 먼저 확인한다. 이 target-only/meta 결과에 따라 신규 후보를 연다.

- B0.25가 B0.50보다 우세: `lgb_spatial_l1_mixed_a225_b010_v4` 실행
- B0.50이 우세: `lgb_spatial_l1_mixed_a250_b050_v4`만 alpha contrast로 실행
- 차이 절댓값이 0.0003 미만: beta 축 종료, `lgb_spatial_l1_mixed_a250_b025_v4` 한 점만 alpha contrast로 허용

조건부 신규 후보는 다음 세 점을 상한으로 한다.

- `lgb_spatial_l1_mixed_a225_b010_v4`
- `lgb_spatial_l1_mixed_a250_b025_v4`
- `lgb_spatial_l1_mixed_a250_b050_v4`

Alpha와 beta의 효과를 한 번에 추정하지 않는다. 동일 beta 안에서 alpha를 비교하고, 동일 alpha 안에서 beta를 비교한다. Meta gate가 실패하면 A2.75나 추가 beta로 확장하지 않는다. B0.25의 generation 대비 약 `+5.5%` test total movement는 distribution warning으로 계속 기록하되 실제 개선이 확인됐으므로 자동 탈락시키지 않는다.

### 7.4 Objective diversity

최대 세 후보만 재생성한다.

- `lgb_spatial_huber_a020_genw_a225_v4`
- `cat_spatial_rmse_genw_a225_v4`
- `xgb_spatial_pseudohuber_genw_a225_v4`

Pool 진입 조건:

- best atomic target-balanced robust와 0.010 이내
- core candidate와 official-row residual Pearson `< 0.98` 또는 pair gain `>= 0.0005`
- meta held-out pair gain이 2개 fold 이상에서 양수

통과 후보가 여러 개여도 objective diversity slot은 최대 1개다.

### 7.5 FiCR-aware power weight

Actual capacity factor `cf`만 사용하는 단순한 power weight를 먼저 검증한다.

```text
raw_weight = official_focus(beta) * (1 + alpha * cf^power)
weight = raw_weight / mean(raw_weight on fold train)
```

후보는 각 family/target의 Phase 2 alpha를 고정하고 `power=1.5, 2.0` 두 값만 비교한다. Alpha, beta, power를 동시에 바꾸지 않는다.

### 7.6 FiCR-margin weight 조건부 연구

Power weight가 core gate를 통과할 때만 진행한다.

```text
error_rate_inner_oof = abs(pred_inner_oof - actual) / capacity
margin = exp(-abs(error_rate_inner_oof - 0.06) / tau)
       + 0.5 * exp(-abs(error_rate_inner_oof - 0.08) / tau)
raw_weight = base_weight * (1 + gamma * cf * margin)
```

- outer-train row의 error는 시간순 inner cross-fitting으로만 만든다.
- outer-valid actual/prediction은 train weight 생성에 사용하지 않는다.
- warm-up row의 margin multiplier는 1.0이다.
- 사전 grid는 `(tau, gamma) = (0.01, 0.25), (0.02, 0.25)` 두 개뿐이다.
- 두 후보가 모두 실패하면 custom objective나 conditional correction으로 확장하지 않는다.

### 7.7 Phase 3 완료 기준

- 신규 학습 후보 예상 8~14개
- core pool 신규 진입 최대 3개
- 모든 후보의 target-balanced/meta/pooled metric과 distribution guard 저장
- 후보 생성 규칙을 결과를 본 뒤 바꾸면 catalog version 상승 및 exploratory 표시

---

## 8. Phase 4 — Information-first 실제 제출

2026-07-14에 완료한 LGB generation, LGB Mixed B0.25, XGB target-composed의 세 full submission은 V4 catalog 고정 전의 `pre_v4_exploratory_evidence`로 registry에 등록한다. 이 결과는 global policy/family 방향을 정하는 근거지만 target 하나·factor 하나 confirmatory run을 대체하지 않는다. 같은 세 파일은 다시 제출하지 않는다.

### 8.1 Submit-ready 체크리스트

모든 실제 제출 run은 생성 전에 다음을 기록한다.

```text
hypothesis_id
parent_run_id
contrast_run_id
changed_target
changed_factor
information_role
question
possible_outcomes
decision_unlocked
next_if_positive
next_if_neutral
next_if_negative
```

제출 조건:

- 한 target·한 factor만 변경
- meta-validation 결과 존재
- 결과가 최소 한 개의 선택 결정을 해제하거나 후보 두 개 이상을 제거
- parent와 submit hash가 다름
- prediction correlation이 지나치게 높으면 bracket/confirmation 목적이 명시됨
- OOF와 test distribution guard 존재

### 8.2 Actual 결과 해석

- actual total `+0.0003` 이상을 유효한 방향 신호로 본다.
- actual total `+0.0005` 이상이면서 core gate를 통과해야 champion 후보가 된다.
- actual `-0.0003` 이하는 해당 변경을 기본 champion에서 제외한다.
- `|delta| < 0.0003`이면 같은 factor의 fine refinement를 종료한다.
- public 결과를 보고 만든 동일 factor refinement는 최대 1회다.
- Total뿐 아니라 `1-nMAE`와 `FiCR` delta를 항상 분해 기록한다.

### 8.3 Active ensemble weight search

Family 포함 여부와 source/alpha가 확정된 뒤에만 실행한다.

1. Meta selection fold에서 target별 constrained weight를 학습한다.
2. Held-out fold에 고정 weight를 적용한다.
3. 세 meta split의 component별 weight 중앙값을 구하고, 이를 사전 제약 simplex에 deterministic projection한 값을 public contrast 중심점 후보로 사용한다.
4. V3 또는 직전 champion 대비 가장 불확실한 component 하나만 `-0.10/+0.10` 대칭 이동한다.
5. 나머지 component는 기존 비율로 재정규화한다.
6. 한쪽만 actual과 meta에서 개선되면 그 방향 `0.05` 한 번만 refinement한다.
7. 양쪽 모두 하락하거나 meta 선택 weight range가 0.20을 넘으면 중심점을 유지한다.

Weight 승격 조건:

- Section 3 core gate 통과
- actual delta `>= +0.0003`
- target test total movement 3% 이내
- portfolio movement 2% 이내
- non-negative, 합 1, 사전 family cap 준수

### 8.4 제출 예산

| 영역 | 예상 | 최대 |
|---|---:|---:|
| 기존 artifact target 분해 | 3~5 | 6 |
| Alpha/source confirmation | 3~5 | 7 |
| 신규 mixed/FiCR 후보 | 2~4 | 5 |
| Ensemble weight contrast | 2~4 | 5 |
| Composition/final confirmation | 2~3 | 4 |
| **합계** | **12~18** | **27** |

최대치는 상한일 뿐 목표가 아니다. 최소 3회의 제출 여유는 예상 밖 결과 확인과 final confirmation을 위해 남긴다.

---

## 9. Phase 5 — Composition과 최종 승격

### 9.1 Composition check

같은 parent를 공유하는 target별 변경만 결합한다.

```text
expected_composed_score
= parent_score + G1_delta + G2_delta + G3_delta
```

`1-nMAE`와 `FiCR`도 별도로 계산한다. Parent가 다른 delta는 합산하지 않는다.

필수 run:

- `gbdt_v4_info_composition_check_01`

실제와 예상 총점 차이 `<= 1e-7`이면 가산성과 source composition을 PASS로 본다. 차이가 크면 신규 학습을 중단하고 score precision, parent/contrast, source file과 submission builder를 감사한다.

### 9.2 최종 후보

| Run | 목적 |
|---|---|
| `gbdt_weighted_ensemble_v4` | actual과 meta-validation이 함께 지지하는 champion |
| `gbdt_weighted_ensemble_v4_safe` | distribution warning이 없고 worst-target/meta 안정성 우선 |
| `gbdt_weighted_ensemble_v4_aggressive` | actual FiCR 이득은 크지만 meta 또는 분포 경고가 있음 |

Prediction hash가 같으면 하나만 유지한다.

### 9.3 최종 승격 조건

- actual total `>= 0.6296529638`로 V3 대비 최소 `+0.0005`
- actual `1-nMAE`와 `FiCR` 중 하나가 개선되고 다른 하나의 하락이 개선분을 초과하지 않음
- 최종 ensemble weight의 LOFO meta-validation이 Section 3 core gate 통과
- 각 target source/alpha 결정도 해당 meta gate 통과
- composition check PASS
- champion/safe의 test target total movement 5% 이내
- aggressive는 이 분포 기준을 넘을 수 있지만 기본 권장 모델로 승격하지 않음
- submission/source/config hash audit PASS

조건을 충족하지 못하면 연구 결과와 후보는 기록하되 최종 권장 모델은 V3로 유지한다.

---

## 10. `p_stopped` 조건부 연구

`p_stopped`는 V4 core가 아니다. V3 결과는 overall robust `+0.000128`, G3 robust `-0.003000`으로 승격 기준에 미달했다. 아래 순서를 모두 지킬 때만 별도 work package로 재개한다.

### 10.1 Timestamp semantics audit

먼저 `ceil("h")`가 실제 label 시간 정의와 맞는지 확인한다.

- SCADA 10분 구간이 시각 종료값에 대응하면 `ceil("h")`를 유지한다.
- 시각 시작값에 대응하면 `floor("h")`를 검토한다.
- 데이터 설명, 시간별 발전량과 SCADA 합계 정렬, 경계 시각 샘플을 근거로 결정한다.
- 근거 없이 local score가 높은 쪽을 선택하지 않는다.

### 10.2 Warm-up fallback ablation

최초 cross-fit block의 “과거 데이터 없음”을 정지 확률 0으로 해석하지 않는다. 다음 세 방식을 비교한다.

1. `NaN + fallback flag`
2. 사전 선언한 train-only neutral prior + fallback flag
3. 기존 `0.0 + fallback flag` control

같은 block label로 prior를 계산하지 않는다. NaN을 허용할 경우 join/schema validation과 각 GBDT family의 missing 처리를 명시적으로 테스트한다.

### 10.3 Chronological calibration

Class weight가 `balanced`이므로 raw probability의 calibration을 가정하지 않는다.

- A: raw probability
- B: chronological Platt calibration
- C: chronological isotonic calibration

Calibration fit은 prediction 시점보다 과거인 inner data만 사용한다. 다음을 모두 만족할 때만 채택한다.

- Brier가 3개 fold 중 최소 2개에서 개선
- 평균 Brier 개선 `>= 0.002`
- average precision 하락 `<= 0.01`
- downstream target-balanced meta delta가 raw보다 양수

표본이 부족하면 isotonic은 `INELIGIBLE`로 기록한다.

### 10.4 Label sensitivity

Timestamp audit와 calibration/fallback 중 하나가 개선된 뒤에만 실행한다. 27개 조합 전체 grid 대신 one-factor-at-a-time 7개만 비교한다.

- baseline: wind 4 m/s, power 3%, hourly ratio 45%
- wind: 3 / 5 m/s, 나머지 baseline
- power: 2 / 5%, 나머지 baseline
- ratio: 30 / 60%, 나머지 baseline

Classifier metric만으로 승격하지 않는다. G1/G2 target-specific downstream meta gate를 통과해야 power model feature로 사용한다. G3는 별도 gate를 통과하지 않으면 제외한다.

### 10.5 재개·중단 기준

재개 조건 중 하나:

- timestamp 정의 변경의 데이터 근거 확보
- calibrated Brier의 유의한 개선
- G1/G2-only downstream meta delta `>= +0.0003`

Downstream core gate를 통과하지 못하면 `p_stopped` 연구를 종료하고 threshold를 추가 확장하지 않는다.

---

## 11. Final iteration 정책

V4 기본은 V3의 target별 fold best iteration 중앙값을 유지한다.

```text
final_iteration = max(80, median(target_fold_best_iterations))
```

Full-train은 fold model보다 학습 row가 많지만 이를 평가할 독립 holdout이 없으므로 `mean`, `1.10×median`, `1.15×median`을 일괄 탐색하지 않는다.

다음 조건을 모두 만족할 때만 top 1개 후보에서 `median` 대 `1.10×median`을 비교한다.

- fold best iteration이 세 fold 모두 upper limit의 80% 이상
- 최근 fold에서 early stopping이 명확한 underfit 신호를 보임
- 시간순 inner proxy를 후보 선택과 분리해 만들 수 있음
- iteration multiplier를 public 결과로 두 번 이상 조정하지 않음

독립 proxy를 만들 수 없으면 V4 범위에서 보류한다.

---

## 12. 공통 artifact와 registry

### 12.1 Atomic candidate

```text
open/<run_id>_submit.csv
open/<run_id>_models/oof_predictions.csv
open/<run_id>_models/fold_metrics.csv
open/<run_id>_models/candidate_config.json
reports/runs/<run_id>.json
reports/<run_id>_report_ko.md
```

### 12.2 Meta-validation

```text
reports/meta_validation/<decision_id>_selection_trace.csv
reports/meta_validation/<decision_id>_heldout_metrics.csv
reports/meta_validation/<decision_id>_summary.json
```

### 12.3 Submission registry

예정 파일:

- `reports/submissions/gbdt_v4_submission_registry.csv`
- `reports/submissions/gbdt_v4_submission_registry.json`
- `record_gbdt_submission_v4.py`

필수 field:

```text
submission_id, run_id, hypothesis_id, parent_run_id, contrast_run_id
changed_target, changed_factor, information_role, question, decision_unlocked
catalog_version, meta_validation_id, target_balanced_robust, pooled_robust
meta_target_balanced_robust, worst_target_meta_delta
test_total_delta, submission_path, submission_sha256, submitted_at_utc
actual_total_score, actual_one_minus_nmae, actual_ficr
actual_total_delta, decision, interpretation, next_run_id
```

Registry validator는 공식식, duplicate hash, parent score, required hypothesis, meta result reference를 검사한다.

---

## 13. Distribution·무결성 gate

### 13.1 OOF 진단

- target/fold official score, 1-nMAE, FiCR
- target-balanced robust와 pooled robust
- bias, MAE, RMSE
- FiCR class migration: failure ↔ success_3 ↔ success_4
- actual CF bin, 월, 시간대별 score
- parent와 prediction/residual Pearson·Spearman
- pair blend gain

### 13.2 Test distribution

- 전체/target별 total movement
- 월별 total movement
- prediction mean/std/P05/P50/P95/P99
- zero/near-zero 비율
- capacity 95% 이상 비율과 clipping 비율
- OOF actual CF와 test predicted CF 분포 거리

경고 기준:

- target total movement `>= 5%`
- portfolio movement `>= 3%`
- P99 movement가 capacity의 `3%p` 이상
- near-capacity frequency가 parent의 2배 이상

경고는 자동 탈락이 아니라 aggressive 분류 조건이다.

### 13.3 Artifact integrity

- duplicate/missing/unexpected OOF key 0
- actual mismatch 0
- finite prediction
- capacity clipping policy 일치
- config와 실제 objective/feature schema 일치
- train-only weight normalization
- held-out/validation target으로 train weight 또는 threshold 생성 금지
- source/config/submission SHA-256 일치

---

## 14. 구현 파일과 work package

### WP1. V3 selection bug와 backbone gate 수정

**Files**

- Modify: `train_gbdt_weight_sweep_v3.py`
- Modify: `train_gbdt_backbone_v3.py`
- Modify: `tests/test_train_gbdt_weight_sweep_v3.py`
- Create: `tests/test_train_gbdt_backbone_v3.py`

**Exit gate**

- duplicate alpha/spec 회귀 테스트 PASS
- missing control이 PASS되지 않는 테스트 PASS
- Cat/XGB spatial_core control spec identity 테스트 PASS

**Verification**

```bash
uv run --with pytest pytest -q \
  tests/test_train_gbdt_weight_sweep_v3.py \
  tests/test_train_gbdt_backbone_v3.py
```

### WP2. V4 metric과 meta-validation

**Files**

- Create: `selection_gbdt_v4.py`
- Create: `meta_validate_gbdt_v4.py`
- Create: `configs/gbdt_v4_candidate_catalog.json`
- Create: `tests/test_selection_gbdt_v4.py`
- Create: `tests/test_meta_validate_gbdt_v4.py`

**Exit gate**

- pooled/target-balanced 반례 테스트 PASS
- 세 decision type의 held-out exclusion audit PASS
- deterministic selection trace PASS

**Verification**

```bash
uv run --with pytest pytest -q \
  tests/test_selection_gbdt_v4.py \
  tests/test_meta_validate_gbdt_v4.py
```

### WP3. Target/component composition과 registry

**Files**

- Create: `compose_gbdt_submission_v4.py`
- Create: `record_gbdt_submission_v4.py`
- Create: `tests/test_compose_gbdt_submission_v4.py`
- Create: `tests/test_record_gbdt_submission_v4.py`

**Exit gate**

- target 하나만 바뀌는 byte-level 테스트 PASS
- 공식식, parent delta, duplicate hash 테스트 PASS

**Verification**

```bash
uv run --with pytest pytest -q \
  tests/test_compose_gbdt_submission_v4.py \
  tests/test_record_gbdt_submission_v4.py
```

### WP4. 제한된 V4 후보 학습

**Files**

- Create: `weights_gbdt_v4.py`
- Create: `train_gbdt_candidates_v4.py`
- Create: `tests/test_weights_gbdt_v4.py`
- Create: `tests/test_train_gbdt_candidates_v4.py`

**Exit gate**

- candidate catalog 밖의 실행 거부
- train-only normalization/leakage sentinel PASS
- config/objective/schema/hash audit PASS

**Verification**

```bash
uv run --with pytest pytest -q \
  tests/test_weights_gbdt_v4.py \
  tests/test_train_gbdt_candidates_v4.py
```

### WP5. 최종 ensemble과 publication

**Files**

- Create: `train_gbdt_weighted_ensemble_v4.py`
- Create: `tests/test_train_gbdt_weighted_ensemble_v4.py`
- Modify: `report_results.py`
- Create: `tests/test_v4_dashboard_scope.py`

**Exit gate**

- final/safe/aggressive promotion rule 테스트 PASS
- meta-validation reference 없는 final 생성 거부
- strict submission validator PASS
- 한국어 report와 dashboard 두 run 렌더링 PASS

**Verification**

```bash
uv run --with pytest pytest -q \
  tests/test_train_gbdt_weighted_ensemble_v4.py \
  tests/test_v4_dashboard_scope.py
```

### WP6. `p_stopped` 조건부 재설계

Core WP1~WP5 완료 후 Section 10 재개 조건을 만족할 때만 연다.

**Files**

- Create: `stopped_probability_v4.py`
- Modify: `train_gbdt_candidates_v4.py`
- Create: `tests/test_stopped_probability_v4.py`

**Exit gate**

- timestamp audit 산출물 존재
- fallback/calibration chronology 테스트 PASS
- downstream meta gate PASS

**Verification**

```bash
uv run --with pytest pytest -q tests/test_stopped_probability_v4.py
```

---

## 15. 실행 순서

- [ ] WP1: duplicate와 backbone gate 결함 수정
- [ ] Phase 0 baseline registry와 reproduction audit
- [ ] WP2: target-balanced metric과 LOFO meta-validation 구축
- [ ] Phase 2 기존 artifact target/family/alpha 재평가
- [ ] WP3: deterministic component composition과 actual registry 구축
- [ ] Phase 2 정보형 제출 중 decision value가 높은 소수 실행
- [ ] WP4: mixed/objective/power 후보 제한 학습
- [ ] Meta gate 통과 후보만 추가 실제 제출
- [ ] WP5: LOFO ensemble weight, composition check, final 후보 생성
- [ ] 전체 테스트·shallow clone·dashboard 검증 후 main 반영
- [ ] 조건 충족 시에만 WP6 `p_stopped` 실행

중간 단계에서 V4 승격 가능성이 사라져도 분석과 registry는 완성한다. 실제 개선이 없으면 억지로 V4를 champion으로 만들지 않는다.

---

## 16. Dashboard와 보고서

필수 analysis run:

- `gbdt_v4_protocol_audit`
- `gbdt_v4_meta_validation`
- `gbdt_v4_candidate_diagnostics`
- `gbdt_v4_submission_registry`

최종 prediction run:

- `gbdt_weighted_ensemble_v4`

한국어 보고서:

```text
reports/gbdt_v4_phase0_protocol_report_ko.md
reports/gbdt_v4_meta_validation_report_ko.md
reports/gbdt_v4_candidate_report_ko.md
reports/gbdt_v4_submission_report_ko.md
reports/gbdt_weighted_ensemble_v4_report_ko.md
```

최종 report는 다음을 명시한다.

1. pooled robust와 target-balanced robust의 차이
2. 세 고위험 결정의 LOFO selection trace
3. OOF/meta/public 방향의 일치와 불일치
4. target별 source·alpha·ensemble weight 선정 근거
5. public overfit 및 distribution risk
6. V3 유지 또는 V4 승격의 최종 이유

---

## 17. 완료 정의

### 방법론 완료

- fine sweep duplicate와 backbone 자동 PASS 결함 수정
- target-balanced robust 구현·검증
- alpha, target-specific source, ensemble weight의 LOFO meta-validation 완료
- candidate catalog version과 confirmatory/exploratory 구분 완료

### 실험 완료

- 실제 제출마다 사전 가설, parent, contrast, meta result 존재
- V4 catalog 고정 이후 confirmatory 제출의 target 하나/factor 하나 원칙 위반 0건
- 동일 hash 중복 제출 0건
- 실제 결과가 있는 run의 decision/interpretation 기록률 100%

### 모델 완료

- composition check PASS
- final submission `(8760, 5)`, exact key/date, finite/non-negative/capacity PASS
- V3보다 actual `+0.0005` 이상이고 meta core gate를 통과하면 V4 승격
- 조건 미달이면 V3 유지 결정과 실패 원인을 report/dashboard에 기록

### 배포 완료

- 전체 테스트 PASS
- `git diff --check` PASS
- fresh shallow clone에 model directory/binary 0개
- V4 dashboard analysis/prediction run 렌더링 PASS
- 원격 main SHA와 배포 checkout SHA 일치 확인

V4의 성공은 후보 수나 제출 횟수가 아니라, 선택 편향을 줄인 근거로 V3보다 나은 모델을 승격하거나 V3 유지가 더 안전함을 재현 가능하게 증명하는 것이다.
