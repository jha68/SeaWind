# GBDT Weighted Ensemble Upgrade Plan v4

작성일: 2026-07-14

> **For agentic workers:** 실제 구현을 시작할 때는 `superpowers:writing-plans`로 세부 구현 계획을 먼저 만들고, 이후 `superpowers:subagent-driven-development` 또는 `superpowers:executing-plans`로 단계별 실행한다. 이 문서는 실험 설계와 의사결정 기준을 고정하는 계획서이며, 작성 시점에는 신규 학습·예측 생성·DACON 제출을 수행하지 않는다.

**Goal:** `gbdt_weighted_ensemble_v3`의 실제 제출 점수 `0.6291529638`을 기준으로, 제출 횟수를 단순 점수 탐색에 소모하지 않고 각 제출이 model family, target, sample weight, ensemble weight 중 하나의 효과를 최대한 분리하도록 설계해 재현 가능한 `gbdt_weighted_ensemble_v4`를 만든다.

**Architecture:** frozen rolling OOF를 1차 안전장치로 유지하고, 실제 제출은 한 번에 target 하나와 factor 하나만 바꾸는 active experiment로 운영한다. 모든 제출 후보는 생성 전에 가설·대조 run·가능한 결과·해제할 의사결정을 manifest에 기록하며, 실제 `총점/1-nMAE/FiCR`을 공통 registry에 입력한 뒤 다음 run을 결정한다.

**Tech Stack:** Python 3.11/3.12, pandas, NumPy, LightGBM, XGBoost, CatBoost, pytest, 기존 `rolling_3fold_v3_frozen` OOF artifact와 DACON 제출 파일 형식.

## Global Constraints

- 실제 업그레이드 실행은 이 문서의 범위가 아니다. 이 문서에서는 코드, 모델, OOF, 제출 CSV를 생성하지 않는다.
- 기준 제출은 `gbdt_weighted_ensemble_v3`이며 실제 점수는 `0.6291529638`, `1-nMAE=0.86983366`, `FiCR=0.388472267`이다.
- 공식 점수 검산식은 `0.5 * (1-nMAE) + 0.5 * FiCR`이다.
- 기존 OOF schema는 `rolling_3fold_v3_frozen`, expected OOF row는 48,265개, OOF key fingerprint는 `25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100`이다.
- 실제 제출은 원칙적으로 target 하나와 factor 하나만 바꾼다. 둘 이상의 target을 바꾸는 제출은 사전 등록한 `composition_check`에만 허용한다.
- 실제 제출 여부는 예상 점수보다 정보 획득량을 우선한다. 단순히 OOF 순위가 높다는 이유만으로 제출하지 않는다.
- 50회 이상의 제출 여유는 상한으로만 본다. 가까운 설정의 중복 제출로 횟수를 채우지 않는다.
- public leaderboard 개선은 private leaderboard 개선의 보장이 아니다. 실제 점수는 factor 방향 확인에 사용하고 소수점 단위 미세 최적화에는 사용하지 않는다.
- v2/v3 artifact는 덮어쓰지 않는다. 모든 신규 run은 `_v4` suffix와 독립 manifest/hash를 가진다.
- 영어 markdown 결과 보고서는 만들지 않고 한국어 report 하나를 생성한다.

---

## 1. 기준 상태와 실제 제출에서 확인된 사실

### 1.1 실제 제출 점수

| 제출 | 총점 | 1-nMAE | FiCR | Cat A2.25 기준 변화 | 판정 |
|---|---:|---:|---:|---:|---|
| CatBoost A2.25 기준선 | 0.6249280505 | 0.8678069767 | 0.3820491244 | 0.0000000000 | 비교 기준 |
| G1 hardening only | 0.6231895889 | 0.8676415272 | 0.3787376506 | -0.0017384616 | 폐기 |
| G3 Cat α=2.75 only | 0.6270140765 | 0.8679495764 | 0.3860785766 | +0.0020860260 | 채택 근거 |
| GBDT weighted ensemble v3 | **0.6291529638** | **0.8698336600** | **0.3884722670** | **+0.0042249133** | 현 기준선 |

v3는 CatBoost A2.25 기준보다 1-nMAE가 약 `+0.00202668`, FiCR이 약 `+0.00642314` 개선됐다. 총점 개선분의 약 76%가 FiCR 변화에서 나왔으므로 v4의 핵심 병목은 평균 오차만 낮추는 것이 아니라 고발전량 row를 6%·8% 오차 경계 안으로 더 많이 이동시키는 것이다.

### 1.2 공식 metric이 v4 설계에 주는 의미

target별 설비용량은 G1/G2 21,600 kWh, G3 21,000 kWh다.

| Target | 공식 평가 포함 기준 | FiCR 4점 경계 | FiCR 3점 경계 |
|---|---:|---:|---:|
| G1/G2 | actual ≥ 2,160 kWh | 절대오차 ≤ 1,296 kWh | 절대오차 ≤ 1,728 kWh |
| G3 | actual ≥ 2,100 kWh | 절대오차 ≤ 1,260 kWh | 절대오차 ≤ 1,680 kWh |

FiCR은 성공 row 수의 단순 비율이 아니라 actual 발전량으로 가중된다. 따라서 generation weighting이 세 family에서 공통으로 효과가 있었던 것은 metric 구조와 일치한다. v4에서는 다음 두 질문을 분리한다.

1. 고발전량 row를 더 강조하면 6% 경계 안으로 이동하는가?
2. 지나친 강조가 bias와 test prediction volume을 올려 1-nMAE 또는 private 안정성을 훼손하는가?

### 1.3 현재 v3 ensemble 구조

| Target | CatBoost | XGBoost | LightGBM generation | LightGBM mixed |
|---|---:|---:|---:|---:|
| G1 | 0.70 | 0.10 | 0.00 | 0.20 |
| G2 | 0.25 | 0.25 | 0.00 | 0.50 |
| G3 | 0.60 | 0.35 | 0.00 | 0.05 |

중요한 불확실성은 다음과 같다.

- G1 CatBoost 70%는 실제 단독 제출에서 하락한 `spatial_full_hardened`를 사용한다.
- G2는 LGB Mixed 비중이 50%로 가장 높지만 실제 target-only 기여가 분해되지 않았다.
- G3 Cat/XGB α=2.75 조합은 로컬과 실제 점수가 모두 긍정적이지만 2.75 주변의 hidden 최적점은 확인하지 않았다.
- v3 OOF pair 결과는 Cat+LGB Mixed와 Cat+XGB의 상보성을 보였지만 public 결과로 family별 기여를 직접 분해하지 않았다.

---

## 2. v4의 핵심 원칙: Information-First Submission

### 2.1 제출 전에 반드시 답해야 할 질문

모든 제출 run은 생성 전에 다음을 선언한다.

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
next_run_if_positive
next_run_if_neutral
next_run_if_negative
```

이 항목 중 하나라도 비어 있으면 submit-ready 상태로 승격하지 않는다.

### 2.2 허용하는 information role

| Role | 목적 | 대표 예시 |
|---|---|---|
| `sign_test` | 변경 효과의 방향 확인 | G1 hardened → basic 원복 |
| `drop_one` | ensemble 구성요소의 한계 기여 확인 | G2에서 LGB Mixed 제거 |
| `only_one` | atomic 후보의 단독 hidden 성격 확인 | G2 LGB Mixed 단독 |
| `bracket_low/high` | 최적점의 방향과 곡률 확인 | G3 α=2.50/3.00 |
| `orthogonal_contrast` | alpha와 beta 같은 두 factor 분리 | alpha 고정 beta 비교 |
| `interaction_test` | pair가 atomic 합보다 추가 이득이 있는지 확인 | G3 Cat+XGB pair |
| `composition_check` | target별 delta의 가산성과 파일 조합 검증 | G1/G2/G3 채택 변경 결합 |
| `confirmation` | public 선택이 OOF·분포 guard와 함께 유지되는지 확인 | champion 대 safe anchor |

### 2.3 Information Gain Score

submit-ready run은 아래 점수를 사전 계산한다.

```text
information_gain_score
= 2  한 target·한 factor만 변경
+= 2  결과에 따라 후보를 2개 이상 제거하거나 탐색 방향을 확정
+= 2  bracket/interaction/가산성 중 하나를 직접 식별
+= 1  1-nMAE와 FiCR 변화가 서로 다른 가설을 구분
+= 1  기존 제출이 다루지 않은 prediction 방향 또는 weight 영역
-= 2  대조 run과 prediction correlation > 0.999이고 bracket 목적도 아님
-= 2  사전 정의 없이 둘 이상의 target 또는 factor를 동시에 변경
-= 2  유일한 근거가 public 점수 기대값임
```

기본 제출 기준은 `information_gain_score >= 4`다. 점수가 낮아도 champion 후보 제출은 가능하지만 `information_run=false`, `champion_candidate=true`로 분리 기록한다.

### 2.4 실제 점수의 사용 범위

- 실제 delta의 부호와 `1-nMAE/FiCR` 분해를 factor 방향 판단에 사용한다.
- `+0.00005` 같은 미세 차이를 근거로 연속 grid를 확장하지 않는다.
- 실제 총점 `+0.0003` 이상을 실질 개선 신호로 본다.
- 실제 총점 `+0.001` 이상은 강한 신호로 보되 OOF robust 하락이 0.0015보다 크거나 volume guard를 위반하면 공격형 후보로만 유지한다.
- 실제 점수가 하락한 변경은 OOF가 좋아도 기본 champion에서 제외한다.
- public 결과를 보고 선택한 factor는 동일 factor에서 최대 두 번까지만 refinement한다.

---

## 3. 공통 artifact와 submission registry 계획

### 3.1 후보 run 산출물

향후 구현 시 각 atomic candidate는 다음을 만든다.

```text
open/<run_id>_submit.csv
open/<run_id>_models/oof_predictions.csv
open/<run_id>_models/fold_metrics.csv
open/<run_id>_models/candidate_config.json
reports/runs/<run_id>.json
reports/<run_id>_report_ko.md
```

각 실제 제출용 composition run은 다음을 추가한다.

```text
open/<run_id>_models/submission_manifest.json
open/<run_id>_models/source_weights.csv
reports/submissions/<run_id>_submission_card.md
```

### 3.2 `submission_manifest.json` 필수 필드

```json
{
  "run_id": "gbdt_v4_info_g1_basic_restore",
  "run_type": "information",
  "hypothesis_id": "H-G1-BACKBONE-001",
  "parent_run_id": "gbdt_weighted_ensemble_v3",
  "contrast_run_id": "gbdt_weighted_ensemble_v3",
  "changed_targets": ["kpx_group_1"],
  "changed_factors": ["catboost.feature_family"],
  "information_role": "sign_test",
  "question": "G1 CatBoost hardened를 basic으로 원복하면 hidden score가 개선되는가?",
  "decision_unlocked": "G1 backbone을 basic 또는 hardened로 고정",
  "source_runs": {},
  "target_weights": {},
  "oof_summary": {},
  "distribution_summary": {},
  "submission_path": "open/gbdt_v4_info_g1_basic_restore_submit.csv",
  "artifact_status": "not_generated"
}
```

실제 hash와 metric 값은 실행 시 생성하며 계획서에서 임의의 값을 미리 채우지 않는다. 구현자는 값이 생성되기 전 field 자체를 쓰지 않거나 상태를 `not_generated`로 명시한다.

### 3.3 공통 submission registry

예정 파일:

- `reports/submissions/gbdt_v4_submission_registry.csv`
- `reports/submissions/gbdt_v4_submission_registry.json`
- `record_gbdt_submission_v4.py`

필수 column:

```text
submission_id
run_id
run_type
hypothesis_id
parent_run_id
contrast_run_id
changed_targets
changed_factors
information_role
information_gain_score
question
decision_unlocked
oof_mean_score
oof_robust_score
oof_delta_vs_parent
prediction_correlation_vs_parent
test_total_delta_vs_parent
submission_path
submission_sha256
submitted_at_utc
actual_total_score
actual_one_minus_nmae
actual_ficr
actual_total_delta
actual_one_minus_nmae_delta
actual_ficr_delta
decision
interpretation
next_run_id
```

`record_gbdt_submission_v4.py`는 다음을 검증한다.

- `(1-nMAE + FiCR) / 2`와 표시 총점 차이 `<= 1e-7`
- 동일 submission SHA-256의 중복 등록 금지
- contrast run에 실제 점수가 없으면 delta 계산 금지
- `information` run은 hypothesis와 decision field가 모두 존재
- 실제 점수 입력 후 `decision`, `interpretation`, `next_run_id` 중 최소 하나를 기록

---

## 4. Phase 0 — 기준선과 프로토콜 고정

목표는 새 후보를 만들기 전에 실제 점수와 artifact identity를 하나의 기준으로 고정하는 것이다. 이 phase에는 DACON 제출이 없다.

### 4.1 기존 실제 결과 등록

등록 대상:

- `cat_spatial_mae_genw_a225_v3`
- `cat_g1_hardened_only_experiment_v3`
- `cat_g3_a275_only_experiment_v3`
- `gbdt_weighted_ensemble_v3`

기존 `reports/submission_experiment_2026-07-13/`의 값과 사용자가 제공한 v3 실제 점수를 함께 검산한다.

### 4.2 v3 reproduction audit

실행 시 새 예측을 만들지 않고 기존 v3 submit의 다음 항목을 기록한다.

- row 수와 key
- target별 총예측량
- SHA-256
- target별 source run과 weight
- OOF mean/robust/1-nMAE/FiCR
- 실제 total/1-nMAE/FiCR

같은 hash의 reproduction 파일은 제출하지 않는다. 동일 파일 제출은 정보량이 0이다.

### 4.3 Phase 0 완료 기준

- 모든 기존 실제 점수의 총점 공식 검산 PASS
- v3 source hash와 target weight 복원 PASS
- registry duplicate hash 0
- 이후 모든 run이 v3 또는 실제 점수가 등록된 descendant를 parent로 사용

---

## 5. Phase 1 — 재학습 없는 target별 ensemble 분해

이 phase가 v4에서 정보 효율이 가장 높은 첫 단계다. 기존 test/OOF artifact만 재조합하며 한 제출에서 target 하나만 바꾼다.

### 5.1 사전 등록 run

| 순서 | Run ID | Role | Parent 대비 변경 | 핵심 질문 | 제출 |
|---:|---|---|---|---|---|
| 1 | `gbdt_v4_info_g1_basic_restore` | sign_test | G1 Cat source를 hardened A2.25에서 basic A2.25로 변경, weight 유지 | 단독 제출에서 손해였던 hardening을 v3 내부에서도 제거해야 하는가? | 필수 |
| 2 | `gbdt_v4_info_g2_no_lgb_mixed` | drop_one | G2 LGB Mixed 0.50 제거, Cat/XGB를 0.50/0.50으로 재정규화 | G2에서 LGB Mixed의 한계 기여가 양수인가? | 필수 |
| 3 | `gbdt_v4_info_g2_lgb_mixed_only` | only_one | G2를 LGB Mixed 1.00으로 변경 | LGB Mixed의 단독 hidden 성격과 Cat/XGB interaction은 무엇인가? | 필수 |
| 4 | `gbdt_v4_info_g3_no_lgb_mixed` | drop_one | G3 LGB Mixed 0.05 제거, Cat/XGB 비율을 기존 비율로 재정규화 | G3의 작은 LGB 비중이 실제로 필요한가? | 필수 |
| 5 | `gbdt_v4_info_g3_cat_a275_only` | only_one | G3를 Cat A2.75 1.00으로 변경 | Cat 단독과 현재 Cat/XGB pair 중 어느 쪽이 hidden에서 강한가? | 필수 |
| 6 | `gbdt_v4_info_g1_basic_cat_lgb_pair` | interaction_test | G1 XGB 제거, basic Cat/LGB를 기존 비율로 재정규화 | XGB 0.10이 작은 양의 diversity를 제공하는가? | 조건부 |

### 5.2 결과 해석 트리

#### H-G1-BACKBONE-001

`gbdt_v4_info_g1_basic_restore` 결과:

- `delta >= +0.0003`: G1 basic을 v4 기본으로 고정하고 hardening ablation은 진단 우선순위를 낮춘다.
- `-0.0003 < delta < +0.0003`: basic을 안전형, hardened를 공격형으로 유지하고 G1 feature block ablation 하나만 허용한다.
- `delta <= -0.0003`: 단독 Cat hardening 결과와 ensemble 내부 효과가 다르므로 G1 Cat/LGB/XGB interaction을 한 번만 추가 검증한다.

#### H-G2-LGB-001

`no_lgb`와 `lgb_only`를 현재 v3와 비교한다.

- no-LGB 하락 + LGB-only 하락: LGB의 가치는 pair interaction이며 현재 세 family 구조를 유지한다.
- no-LGB 상승 + LGB-only 하락: LGB Mixed를 제거하고 Cat/XGB weight 탐색으로 이동한다.
- no-LGB 하락 + LGB-only 상승: LGB weight를 늘리는 symmetric contrast로 이동한다.
- 둘 다 상승: 현재 G2 weight가 비효율적이므로 Cat/XGB 각각의 only-one은 제출하지 않고 LGB 중심 pair를 비교한다.

#### H-G3-LGB-001 / H-G3-PAIR-001

- no-LGB가 개선되면 G3 LGB weight를 0으로 고정한다.
- Cat-only가 current보다 개선되면 XGB 기여는 음수이므로 XGB alpha sweep보다 weight 축소를 먼저 검증한다.
- Cat-only가 하락하고 no-LGB도 하락하면 현재 3-family 구조를 유지하고 alpha bracket으로 이동한다.
- Cat-only는 하락하지만 no-LGB가 개선되면 Cat/XGB pair만 유지한다.

### 5.3 Phase 1 중단 기준

- 동일 질문을 답하는 추가 근접 weight 제출 금지
- 한 target의 family 포함 여부가 결정되면 Phase 4 전까지 weight refinement 금지
- 예상과 다른 결과가 나와도 한 번에 둘 이상의 family를 동시에 바꾼 rescue 제출 금지

---

## 6. Phase 2 — v3 후속 후보 학습과 직교 제출

Phase 2에서는 30~50개까지 학습할 수 있지만 실제 제출은 OOF gate를 통과한 직교 대조군만 선택한다. 학습 후보 수와 제출 후보 수를 분리한다.

### 6.1 CatBoost G3 alpha bracket

기존 실제 근거:

- A2.25 기준보다 G3 A2.75 교체가 실제 총점 `+0.0020860260`
- v3 G3 Cat component도 A2.75 사용

필수 학습:

- `cat_g3_genw_a250_v4`
- `cat_g3_genw_a300_v4`

조건부 학습:

- `cat_g3_genw_a325_v4`: A3.00 실제 delta가 A2.75보다 양수일 때만
- `cat_g3_genw_a2625_v4` 또는 `cat_g3_genw_a2875_v4`: 양쪽 bracket 중 한쪽만 개선되고 추가 곡률 확인 가치가 있을 때 하나만

실제 제출 composition:

- `gbdt_v4_info_g3_cat_component_a250`
- `gbdt_v4_info_g3_cat_component_a300`

두 run은 현재 G3 ensemble에서 Cat component만 교체하고 다른 family와 weight는 고정한다. 이 방식으로 alpha와 family weight를 혼동하지 않는다.

결정:

- 양쪽 모두 A2.75보다 낮음: A2.75 고정
- A2.50만 높음: 2.50~2.75 사이 한 번만 refinement
- A3.00만 높음: A3.00 제출 결과가 강할 때만 A3.25 확장
- 양쪽 모두 높음: OOF robust와 volume guard가 더 안정적인 방향을 선택하고 중심부 한 번만 확인

### 6.2 XGBoost G3 alpha bracket

필수 학습:

- `xgb_g3_genw_a250_v4`
- `xgb_g3_genw_a300_v4`

Phase 1에서 XGB G3 기여가 양수로 남을 때만 다음 composition을 제출한다.

- `gbdt_v4_info_g3_xgb_component_a250`
- `gbdt_v4_info_g3_xgb_component_a300`

Cat alpha와 XGB alpha를 같은 제출에서 바꾸지 않는다.

### 6.3 CatBoost Mixed Weight

v3에서 LightGBM에만 확인된 Mixed Weight 시너지를 CatBoost로 이식한다.

필수 학습 후보:

- `cat_spatial_mae_mixed_a185_b025_v4`
- `cat_spatial_mae_mixed_a225_b025_v4`
- `cat_spatial_mae_mixed_a225_b010_v4`
- `cat_g3_mixed_a275_b025_v4`

실제 제출 순서:

1. OOF target gain이 가장 큰 target 하나에서 `A2.25/B0.25`를 pure A2.25와 비교한다.
2. mixed sign이 양수일 때만 같은 target에서 `A2.25/B0.10`을 제출해 beta 방향을 본다.
3. alpha 효과가 불명확할 때만 `A1.85/B0.25`를 제출한다.
4. G3 mixed는 global mixed와 별개로 `A2.75/B0.25`를 pure A2.75와 비교한다.

예정 composition run ID:

- `gbdt_v4_info_<target>_cat_mixed_a225_b025`
- `gbdt_v4_info_<target>_cat_mixed_a225_b010`
- `gbdt_v4_info_<target>_cat_mixed_a185_b025`
- `gbdt_v4_info_g3_cat_mixed_a275_b025`

`<target>`은 OOF gate 후 `g1`, `g2`, `g3` 중 하나로 확정하며 동일 후보를 세 target에 자동 제출하지 않는다.

### 6.4 LightGBM Mixed Weight 경계

v3 계획에서 남은 우선 후보를 모두 학습 pool에 포함한다.

- `lgb_spatial_l1_mixed_a225_b010_v4`
- `lgb_spatial_l1_mixed_a250_b010_v4`
- `lgb_spatial_l1_mixed_a250_b025_v4`
- `lgb_spatial_l1_mixed_a275_b010_v4`
- 안전형 control `lgb_spatial_l1_mixed_a250_b050_v4`

직교 비교:

| 질문 | 고정 factor | 비교 |
|---|---|---|
| alpha 방향 | beta=0.10 | A2.25 대 A2.75 |
| beta 방향 | alpha=2.50 | B0.10 대 B0.50 |
| 중심부 비선형성 | alpha=2.50 | B0.25 대 양 끝점 |

실제 제출은 target별 OOF pair gain이 가장 큰 곳에서만 시작한다. 같은 target에서 다음 순서로 최대 3회 사용한다.

1. alpha bracket 2회
2. beta contrast 1회
3. 중심점은 양 끝점 결과로 결정할 수 없을 때만 1회

기존 `A2.25/B0.25`의 test volume warning 때문에 신규 후보는 다음을 함께 기록한다.

- target별 test total
- 월별 total과 capacity factor
- P95/P99
- capacity 95% 이상 예측 비율
- official-eval OOF bias
- v3 parent 대비 prediction correlation

### 6.5 기존 artifact로 가능한 group alpha 대조

재학습 없이 먼저 활용할 수 있는 후보:

- XGB G2: A1.50 대 A2.25
- Cat G2: A1.85 대 A2.25
- Cat G1 basic: A1.50/A1.85/A2.25
- XGB G1 basic: A1.50/A2.25

실제 제출 원칙:

- 현재 component만 교체하고 다른 component weight를 유지한다.
- 각 target에서 양 끝점 두 개를 모두 제출하지 않고 현재 설정의 반대쪽 한 점으로 slope를 먼저 확인한다.
- 실제 delta가 `|0.0003|` 미만이면 해당 alpha 축을 종료한다.

예정 run:

- `gbdt_v4_info_g2_xgb_component_a150`
- `gbdt_v4_info_g2_cat_component_a185`
- `gbdt_v4_info_g1_cat_basic_component_a150`
- `gbdt_v4_info_g1_xgb_component_a150`

### 6.6 G1 hardening feature block ablation

전체 `spatial_full_hardened`는 actual에서 폐기됐으므로 기본 후보로 재사용하지 않는다. 원인 분리를 위해 basic에서 다음 block을 하나씩 제거한다.

- `spatial_full_no_daytime_interaction_v4`
- `spatial_full_no_sector_interaction_v4`
- `spatial_full_no_direction_sincos_interaction_v4`
- `spatial_full_no_jan_dec_flag_v4`

실제 제출 gate:

- G1 robust `+0.001` 이상
- 3개 fold 중 최소 2개에서 FiCR 개선
- basic parent와 prediction correlation이 0.9995 미만이거나 6%/8% class migration이 충분히 다름
- 네 후보 중 정보량이 가장 높은 최대 1개만 G1-only 제출

이 phase의 목적은 feature removal을 다시 최적화하는 것이 아니라 local→hidden 반전의 원인을 찾는 것이다.

### 6.7 Objective diversity 복구

v3에서는 신뢰 가능한 full-OOF Huber/L2/RMSE 후보가 없어 objective diversity가 최종 pool에 들어오지 못했다. v4에서는 최대 세 후보만 다시 만든다.

- `lgb_spatial_huber_a020_genw_a225_v4`
- `cat_spatial_rmse_genw_a225_v4`
- `xgb_spatial_pseudohuber_genw_a225_v4`

ensemble pool gate:

- best atomic robust와 0.010 이내
- core candidate와 official-row residual Pearson < 0.98 또는 pair blend gain ≥ 0.0005
- 단독 점수가 낮고 pair gain도 없으면 실제 제출하지 않는다.
- 통과 후보가 여러 개여도 family/objective diversity slot은 최대 1개다.

### 6.8 Phase 2 학습·제출 예산

- 예상 학습: 18~28 atomic/target-only candidate
- 예상 실제 제출: 8~14 information run
- 조건부 확장 포함 최대 제출: 18회
- 가까운 alpha/beta 후보를 모두 제출하지 않고 bracket과 orthogonal contrast만 제출

---

## 7. Phase 3 — FiCR-aware weighting 연구

Phase 3는 v3 weight sweep의 연장선이지만 바로 복잡한 custom loss로 가지 않는다.

### 7.1 Power generation weight

1차 후보는 target만으로 계산할 수 있어 누수 위험이 낮다.

```text
cf = clip(actual / capacity, 0, 1)
raw_weight = official_focus(beta) * (1 + alpha * cf^power)
weight = raw_weight / mean(raw_weight on fold train)
```

후보:

- `cat_spatial_mae_genpow_a225_p150_v4`
- `cat_spatial_mae_genpow_a225_p200_v4`
- `cat_g3_genpow_a275_p150_v4`
- `cat_g3_genpow_a275_p200_v4`
- `lgb_spatial_l1_genpow_a250_b025_p150_v4`
- `xgb_g3_genpow_a275_p150_v4`

power 변경은 alpha 변경과 동시에 제출하지 않는다. alpha와 beta는 각 family/target에서 Phase 2가 선택한 값을 고정한다.

### 7.2 OOF-safe FiCR margin weight

power weight가 OOF에서 유효할 때만 2차 연구로 진행한다. baseline cross-fitted error가 6%·8% 경계 주변인 학습 row를 추가 강조한다.

```text
error_rate_oof = abs(pred_oof - actual) / capacity
margin = exp(-abs(error_rate_oof - 0.06) / tau)
       + 0.5 * exp(-abs(error_rate_oof - 0.08) / tau)
raw_weight = base_weight * (1 + gamma * cf * margin)
```

사전 grid:

- `tau = 0.01, 0.02`
- `gamma = 0.25, 0.50`
- 정규화 전 추가 배율 상한 2.0

누수 방지:

1. outer-train row의 error는 시간순 inner cross-fitting prediction으로만 계산한다.
2. outer-valid actual/prediction은 outer-train weight 생성에 사용하지 않는다.
3. inner OOF를 만들 수 없는 최초 warm-up row는 margin multiplier 1.0을 사용한다.
4. test 최종 모델용 margin은 full train 안에서 시간순 cross-fitting으로 만든다.
5. 같은 OOF residual로 gamma/tau를 선택하고 점수를 보고하는 낙관 편향을 줄이기 위해 outer fold metric만 승격에 사용한다.

후보 run ID:

- `cat_spatial_mae_ficrmargin_t010_g025_v4`
- `cat_spatial_mae_ficrmargin_t010_g050_v4`
- `cat_spatial_mae_ficrmargin_t020_g025_v4`
- `cat_spatial_mae_ficrmargin_t020_g050_v4`

### 7.3 Phase 3 gate

- 전체 robust `+0.0005` 이상 또는 target robust `+0.001`
- 최소 2개 outer fold에서 같은 방향
- FiCR 개선이 1-nMAE 하락의 두 배 이상을 보상
- test total movement 5% 이내
- P99와 capacity 95% 이상 예측 비율에 비정상 이동 없음
- 최대 2개 후보만 실제 target-only 제출

margin 후보가 실패하면 smoothing, row-wise conditional correction, custom objective로 자동 확장하지 않는다.

---

## 8. Phase 4 — Active Ensemble Weight Search

v3처럼 전체 simplex를 먼저 세밀하게 탐색하지 않는다. Phase 1~3 실제 결과로 family 포함 여부를 고정한 뒤 한 target·한 component의 local slope를 symmetric contrast로 측정한다.

### 8.1 Symmetric contrast 절차

1. 현재 champion의 target weight를 중심점으로 둔다.
2. 불확실성이 가장 큰 component 하나를 선택한다.
3. 해당 weight를 `-0.10`, `+0.10` 이동한다.
4. 나머지 weight는 기존 비율로 재정규화한다.
5. 두 실제 delta로 slope와 curvature 방향을 판단한다.
6. 한쪽만 개선할 때 그 방향에서 `0.05` 한 번만 refinement한다.
7. 양쪽 모두 하락하면 중심점을 유지하고 해당 target weight 탐색을 종료한다.

### 8.2 시작 중심점

Phase 1 결과 전에는 다음 v3 weight를 기준으로만 보관한다.

- G1: Cat 0.70 / XGB 0.10 / LGB Mixed 0.20
- G2: Cat 0.25 / XGB 0.25 / LGB Mixed 0.50
- G3: Cat 0.60 / XGB 0.35 / LGB Mixed 0.05

G1 basic restore 또는 family drop이 채택되면 그 결과를 새 중심점으로 사용한다. Phase 1 판정 전에 weight grid run ID를 확정하지 않는다.

### 8.3 Run ID 규칙

```text
gbdt_v4_info_<target>_<component>_weight_down10
gbdt_v4_info_<target>_<component>_weight_up10
gbdt_v4_info_<target>_<component>_weight_refine_<value>
```

예:

- `gbdt_v4_info_g2_lgb_weight_down10`
- `gbdt_v4_info_g2_lgb_weight_up10`
- `gbdt_v4_info_g2_lgb_weight_refine_055`

### 8.4 Weight 승격 기준

- 실제 delta ≥ +0.0003
- OOF robust delta ≥ -0.0005
- 실제 FiCR 개선이 있다면 1-nMAE delta도 기록하고 trade-off를 명시
- target test total movement 3% 이내, 전체 portfolio movement 2% 이내
- refinement는 factor당 최대 2회
- 같은 target에서 family 포함 여부와 weight를 동시에 바꾸지 않음

### 8.5 Phase 4 예산

- target별 symmetric contrast 2회 × 최대 3 target = 6회
- 실제 개선 방향 refinement target별 최대 1회 = 최대 3회
- interaction clarification 최대 2회
- 총 6~11회 예상

---

## 9. Phase 5 — Composition Check와 최종 후보

### 9.1 가산성 기반 예상

각 target 변경 run이 v3 또는 동일 champion parent를 공유할 때 다음을 계산한다.

```text
expected_composed_score
= parent_score
+ G1_delta
+ G2_delta
+ G3_delta
```

1-nMAE와 FiCR도 같은 방식으로 별도 예상한다. parent가 다른 delta를 그대로 합산하지 않는다.

### 9.2 필수 composition run

- `gbdt_v4_info_composition_check_01`

역할:

- target별 채택 변경을 처음 결합
- 예상 total/1-nMAE/FiCR과 실제 값 비교
- submission builder가 target source를 올바르게 조합했는지 검증
- actual metric 집계의 target 가산성 가정 확인

판정:

- actual과 예상 총점 차이 `<= 1e-7`: 가산성/기록 정밀도 PASS
- 차이가 크면 신규 후보 학습을 중단하고 parent/contrast, score 정밀도, 제출 파일 source를 감사

### 9.3 최종 3개 후보

| Run | 목적 | 구성 원칙 |
|---|---|---|
| `gbdt_weighted_ensemble_v4` | 주력 champion | actual과 OOF가 함께 지지하는 target별 설정 |
| `gbdt_weighted_ensemble_v4_safe` | private 안정형 | volume warning 없는 후보, OOF robust 우선 |
| `gbdt_weighted_ensemble_v4_aggressive` | FiCR 공격형 | actual FiCR 이득이 크지만 분포 또는 OOF 경고가 있는 후보 |

세 후보가 실제로 같은 prediction이면 hash가 같은 하나만 유지한다.

### 9.4 최종 승격 조건

v4 champion은 다음을 모두 만족해야 한다.

- 실제 total score가 v3 `0.6291529638`보다 최소 `+0.0005`
- actual 1-nMAE와 FiCR 중 하나가 개선되고 다른 하나의 하락이 개선분을 초과하지 않음
- OOF robust가 v3보다 `0.0015` 넘게 하락하지 않음
- target별 채택 변경이 최소 하나의 information run으로 설명됨
- composition check PASS
- test target total movement 5% 이내 또는 공격형으로 명시
- submission/file/source hash audit PASS

실제 개선이 `+0.0005` 미만이면 v4 연구 결과는 기록하되 최종 권장 제출은 v3로 유지한다.

---

## 10. v3에서 이월하는 V4 후보 작업

| v3 이월 작업 | v4 처리 | 우선순위 |
|---|---|---:|
| CatBoost Mixed A1.85/A2.25, B0.25/B0.10 | Phase 2 직교 대조 | 높음 |
| LGB Mixed A2.25~2.75, B0.10~0.50 경계 | Phase 2 alpha/beta 분리 | 높음 |
| Cat G3 α=2.75 주변 fine tuning | Phase 2 A2.50/A3.00 bracket | 최우선 |
| XGB target별 alpha | G2 A1.50, G3 A2.50/A3.00 component 대조 | 높음 |
| Cat target별 alpha | G2 A1.85, G1 basic alpha 대조 | 중간 |
| G1 hardening 원인 분리 | 4개 feature-removal block ablation | 진단 |
| OOF residual diversity | objective diversity 최대 1 slot | 중간 |
| Distribution shift risk | 모든 weight/ensemble gate의 필수 audit | 필수 |
| 공격형/안전형 제출 분리 | v4 final 3종 산출물 | 필수 |
| p_stopped power feature | 동일 구현 재시도 금지, 재설계 시만 연구 backlog | 낮음 |
| p_cutout | positive/fold gate 충족 전까지 제외 | 보류 |
| conditional correction | v3와 같은 15개 shift 반복 금지 | 보류 |

### 10.1 p_stopped 재개 조건

v3에서 전체 robust `+0.000128`, G3 robust `-0.003000`으로 gate에 실패했다. 다음 중 하나가 없으면 v4 core에서 재실행하지 않는다.

- label 정의 변경
- probability calibration의 검증 가능한 Brier 개선
- G1/G2에만 target-specific 적용하는 명확한 OOF gain
- power model에 probability를 단순 feature가 아니라 gate/interaction으로 사용하는 새 가설

### 10.2 p_cutout 재개 조건

- 각 outer fold positive ≥ 50
- 유효 fold ≥ 2
- AP lift ≥ 2
- label과 feature가 outer-valid 미래 정보를 사용하지 않음

조건 미충족 시 `EXCLUDED`를 유지한다.

### 10.3 Conditional correction 재개 조건

v3의 동일 condition/shift 조합은 재실행하지 않는다. 다음 조건을 모두 만족할 때만 새 설계를 만든다.

- 신규 diversity candidate가 core와 residual Pearson < 0.95
- 특정 condition의 fold별 winner 방향이 최소 2개 fold에서 일치
- 각 fold official row ≥ 200
- oracle gain ≥ 0.005

---

## 11. OOF·분포·무결성 gate

### 11.1 OOF gate

각 신규 atomic candidate는 다음을 저장한다.

- target/fold official score
- 1-nMAE, FiCR
- robust score = mean - 0.3 × std
- bias, MAE, RMSE
- FiCR class migration: failure ↔ success_3 ↔ success_4
- actual CF bin별 score
- 월별/시간대별 score
- parent와 prediction/residual Pearson·Spearman
- pair blend gain

### 11.2 Fold 방향 gate

- 전체 승격: 9개 target-fold 중 개선 fold 수와 target별 방향을 기록
- target-only 승격: 해당 target 3개 fold 중 최소 2개 같은 방향
- 한 fold의 큰 FiCR jump만으로 mean이 오른 후보는 공격형으로만 유지
- 최근 fold F3 하락이 큰 후보는 actual이 좋아도 private risk flag 유지

### 11.3 Distribution guard

parent 대비 다음을 계산한다.

- 전체/target별 test total movement
- 월별 total movement
- prediction mean/std/P05/P50/P95/P99
- zero/near-zero 비율
- capacity 95% 이상 비율
- upper clipping 비율
- OOF actual CF와 test predicted CF 분포 거리

경고:

- target total movement ≥ 5%
- portfolio total movement ≥ 3%
- P99 movement ≥ capacity의 3%p
- near-capacity frequency 2배 이상

경고는 자동 탈락이 아니라 `aggressive` 분류 조건이다.

### 11.4 Artifact integrity

- 동일 OOF key/fingerprint
- duplicate/missing/unexpected key 0
- actual mismatch 0
- finite prediction
- capacity clipping policy 일치
- candidate config와 model objective 일치
- train-only weight normalization
- validation target으로 train weight threshold/normalization 생성 금지
- source file SHA-256와 manifest 일치

---

## 12. 제출 예산과 active branching

50회 이상 가능하지만 사전 고정된 50개 목록을 만들지 않는다.

| 영역 | 예상 제출 | 최대 제출 | 비고 |
|---|---:|---:|---|
| Phase 1 target 분해 | 5 | 6 | 재학습 없음, 최우선 |
| Cat/XGB alpha bracket | 4~6 | 8 | 결과에 따라 한쪽만 확장 |
| Cat/LGB Mixed 직교 대조 | 4~7 | 10 | 모든 학습 후보를 제출하지 않음 |
| 기존 group alpha·G1 ablation | 1~3 | 5 | 정보량 gate 통과 시만 |
| FiCR-aware | 1~2 | 4 | 최대 2개 actual 검증 |
| Active weight search | 6~9 | 11 | symmetric contrast 중심 |
| Composition/final | 2~4 | 5 | 중복 hash 제출 금지 |
| 예비 | 10 이상 | 제한 없음 | 예상 밖 결과의 대조 실험용 |

권장 총량은 23~36회다. 남은 제출은 가까운 미세 grid가 아니라 예상 밖 결과를 설명할 orthogonal contrast를 위해 보존한다.

---

## 13. 단계별 의사결정 로그

각 phase 완료 시 한국어 decision report를 만든다.

```text
reports/gbdt_v4_phase0_baseline_report_ko.md
reports/gbdt_v4_phase1_target_decomposition_report_ko.md
reports/gbdt_v4_phase2_candidate_contrasts_report_ko.md
reports/gbdt_v4_phase3_ficr_weight_report_ko.md
reports/gbdt_v4_phase4_active_ensemble_report_ko.md
reports/gbdt_weighted_ensemble_v4_report_ko.md
```

각 report는 다음 질문에 답한다.

1. 어떤 가설을 검증했는가?
2. 어떤 factor만 바꿨는가?
3. OOF와 actual의 방향이 일치했는가?
4. total 개선은 1-nMAE와 FiCR 중 무엇에서 왔는가?
5. 어떤 후보를 제거하거나 유지했는가?
6. 다음 제출은 무엇이며 왜 정보량이 높은가?
7. public overfit 또는 distribution risk는 무엇인가?

---

## 14. 향후 구현 파일 계획

이 문서 승인 후 별도 구현 계획에서 정확한 함수와 테스트를 정의한다.

| 파일 | 책임 |
|---|---|
| `weights_gbdt_v4.py` | power generation과 optional FiCR-margin weight |
| `train_gbdt_candidates_v4.py` | Cat/LGB/XGB v4 atomic/target-only candidate 학습 |
| `compose_gbdt_submission_v4.py` | parent에서 target/component 하나만 교체하는 deterministic builder |
| `analyze_gbdt_oof_v4.py` | class migration, bracket, pair, distribution 분석 |
| `record_gbdt_submission_v4.py` | 실제 점수 검산과 registry 갱신 |
| `plan_gbdt_next_submission_v4.py` | 결과 분기와 information gain 순위 생성 |
| `train_gbdt_weighted_ensemble_v4.py` | active weight 결과를 반영한 final/safe/aggressive 생성 |
| `tests/test_weights_gbdt_v4.py` | weight normalization/leakage/edge case |
| `tests/test_compose_gbdt_submission_v4.py` | single-target mutation, hash, source identity |
| `tests/test_record_gbdt_submission_v4.py` | 공식식 검산, duplicate, contrast delta |
| `tests/test_plan_gbdt_next_submission_v4.py` | branch와 information score 결정성 |
| `tests/test_train_gbdt_candidates_v4.py` | candidate config와 OOF schema |
| `tests/test_train_gbdt_weighted_ensemble_v4.py` | final artifact와 promotion gate |

---

## 15. 실행 순서 요약

```text
Phase 0
  기존 실제 점수 + v3 hash/OOF/weight registry 고정

Phase 1
  G1 basic restore
  G2 LGB drop/only contrast
  G3 LGB drop/Cat-only contrast

Phase 2A
  Cat G3 A2.50/A3.00 bracket
  XGB G3 기여가 남을 때만 XGB bracket

Phase 2B
  Cat Mixed sign → beta/alpha 직교 대조
  LGB Mixed alpha/beta 직교 대조
  group alpha와 objective diversity gate

Phase 3
  power generation weight
  성공 시에만 nested FiCR-margin

Phase 4
  family 포함 여부 고정
  target별 symmetric weight contrast
  개선 방향만 0.05 한 번 refinement

Phase 5
  target delta composition check
  final / safe / aggressive 생성
  v3 대비 승격 판정
```

---

## 16. 최종 성공 기준

v4 연구는 다음 상태를 성공으로 본다.

### 모델 성공

- 실제 점수 `>= 0.6296529638`
- 또는 실제 점수 개선이 작더라도 FiCR/1-nMAE trade-off가 명확한 safe/aggressive 두 후보 확보

### 실험 설계 성공

- 실제 제출 run마다 사전 가설과 contrast 존재
- target 하나/factor 하나 원칙 위반 0건, composition check 예외만 허용
- 동일 hash 중복 제출 0건
- 결과가 나온 run마다 decision/interpretation/next run 기록률 100%
- 최종 선택의 각 target 변경을 실제 단일 변경 delta로 설명 가능

### 재현성 성공

- OOF fingerprint 일치
- 모든 source/submit hash 검증 PASS
- 실제 점수 공식 검산 PASS
- final report에서 v3 대비 모델·weight·분포·actual delta를 완전히 복원 가능

---

## 17. 권장 첫 제출 순서

실제 실행을 시작할 때 첫 다섯 제출은 다음 순서를 권장한다.

1. `gbdt_v4_info_g1_basic_restore`
2. `gbdt_v4_info_g2_no_lgb_mixed`
3. `gbdt_v4_info_g2_lgb_mixed_only`
4. `gbdt_v4_info_g3_no_lgb_mixed`
5. `gbdt_v4_info_g3_cat_a275_only`

이 다섯 결과만으로 다음을 결정할 수 있다.

- G1 backbone 확정
- G2 LGB의 atomic 효과와 interaction 방향
- G3 LGB 5%의 필요성
- G3 XGB diversity의 hidden 가치
- Phase 2에서 alpha 탐색보다 family weight 탐색을 먼저 해야 하는 target

따라서 v4의 첫 번째 milestone은 더 높은 점수의 제출 파일이 아니라, 현재 v3의 세 target ensemble이 왜 실제 점수를 만드는지 설명 가능한 상태다.
