# GBDT V6 Phase 3A Family Transfer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** CatBoost/XGBoost G3 incumbent에 ECMWF deterministic/ENFO block을 원자적으로 추가하고 matched-history 및 V3 fixed-slot 이전성을 검증한다.

**Architecture:** Phase 2 feature builder와 rolling-fold 계약을 재사용하되, Phase 3A 전용 catalog loader와 target-only family trainer를 분리한다. 평가기는 family anchor, matched control, V3 ensemble을 동일 OOF key로 결합해 component·feature-only·fixed-slot evidence를 한 번에 산출한다.

**Tech Stack:** Python 3.12, pandas, NumPy, CatBoost, XGBoost, pytest, 기존 GBDT V3/V6 feature·metric·validation 모듈

## Global Constraints

- 주 candidate 6개, 내부 matched sensitivity 4개, 실제 fit artifact 최대 10개.
- `kpx_group_3`만 재학습하고 G1/G2 submission 원문은 family anchor와 동일하게 보존한다.
- family별 objective/backbone/alpha/weighting은 design spec 표에서 변경하지 않는다.
- 결과를 본 뒤 candidate, alpha, feature combination 또는 slot weight를 추가하지 않는다.
- 모든 산출물은 `LOCAL_ONLY / SUBMISSION_BLOCKED`다.

---

### Task 1: Frozen execution catalog and family contract

**Files:**
- Create: `configs/gbdt_v6_phase3a_execution_catalog.json`
- Create: `tests/test_train_gbdt_external_family_v6.py`
- Create: `train_gbdt_external_family_v6.py`

**Interfaces:**
- Consumes: `configs/gbdt_v6_phase3a_execution_catalog.json`, Phase 0 source audit, `Phase2Candidate` feature contracts.
- Produces: `Phase3FamilyCandidate`, `load_phase3a_catalog(path, source_audit)`, `phase3a_family_spec(candidate)`, `phase3a_internal_variants(candidate)`.

- [ ] **Step 1: Write failing catalog tests**

Test exact candidate count, family settings, duplicate IDs, self-hash, source eligibility, and internal matched variant count.

- [ ] **Step 2: Verify tests fail**

Run: `LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_train_gbdt_external_family_v6.py -q`

Expected: import failure because `train_gbdt_external_family_v6.py` does not exist.

- [ ] **Step 3: Implement catalog and spec loader**

Implement immutable dataclass parsing, self-hash validation, frozen family hyperparameter validation, and four `__matched` variants.

- [ ] **Step 4: Verify catalog tests pass**

Run the Task 1 pytest command; expected all tests pass.

### Task 2: Target-only family training

**Files:**
- Modify: `train_gbdt_external_family_v6.py`
- Modify: `tests/test_train_gbdt_external_family_v6.py`

**Interfaces:**
- Consumes: `build_feature_bundle`, `augment_bundle_with_block`, `fit_weighted_model`, `phase2_fit_mask`.
- Produces: `train_phase3a_candidate(...)`, `run_phase3a_batch(...)`, strict-signature model/OOF/fold-metric/submission artifacts.

- [ ] **Step 1: Add failing tests for mask, signature, submission parity, and reuse**
- [ ] **Step 2: Run focused tests and confirm RED**
- [ ] **Step 3: Implement minimal target-only trainer**

Train G3 three rolling folds plus a final model, save family-native model files, validate objective and OOF fingerprint, and preserve G1/G2 anchor text.

- [ ] **Step 4: Run focused tests and confirm GREEN**

### Task 3: Family-transfer evaluator

**Files:**
- Create: `evaluate_gbdt_external_family_v6.py`
- Create: `tests/test_evaluate_gbdt_external_family_v6.py`

**Interfaces:**
- Consumes: Phase 3A artifacts, `component_delta`, `_diversity_diagnostics`, `_hard_cohort_deltas`, V3 ensemble OOF.
- Produces: `family_slot_predictions`, `matched_feature_delta`, `classify_family_transfer`, Phase 3A CSV/JSON/report outputs.

- [ ] **Step 1: Add failing tests for same-slot replacement and decision boundaries**
- [ ] **Step 2: Run focused tests and confirm RED**
- [ ] **Step 3: Implement evaluator with exact OOF-key validation**
- [ ] **Step 4: Run focused tests and confirm GREEN**

### Task 4: Execute Phase 3A training

**Files:**
- Generate: `open/gbdt_v6_{cat,xgb}_g3_ecmwf_*_models/*`
- Generate: `open/gbdt_v6_{cat,xgb}_g3_ecmwf_*_submit.csv`

**Interfaces:**
- Consumes: Tasks 1-2.
- Produces: six primary and four internal matched artifacts.

- [ ] **Step 1: Run CatBoost candidates sequentially**
- [ ] **Step 2: Validate CatBoost artifact signatures and objective**
- [ ] **Step 3: Run XGBoost candidates sequentially**
- [ ] **Step 4: Validate XGBoost artifact signatures and objective**

### Task 5: Evaluate, report, and dashboard

**Files:**
- Generate: `reports/analysis_runs/gbdt_v6_phase3a_family_atomic_metrics.csv`
- Generate: `reports/analysis_runs/gbdt_v6_phase3a_matched_sensitivity.csv`
- Generate: `reports/analysis_runs/gbdt_v6_phase3a_fixed_slot_metrics.csv`
- Generate: `reports/gbdt_v6_phase3a_decisions.json`
- Generate: `reports/gbdt_v6_phase3a_report_ko.md`
- Modify: `report_results.py`
- Modify: V6 dashboard scope tests as needed to reflect the current supported lineage.

**Interfaces:**
- Consumes: Tasks 3-4 outputs.
- Produces: user-facing family-transfer evidence and dashboard cards.

- [ ] **Step 1: Run evaluator and inspect decision reconciliation**
- [ ] **Step 2: Add Phase 3A analysis run to dashboard manifest generation**
- [ ] **Step 3: Rebuild dashboard and keep the frozen size guard**
- [ ] **Step 4: Run focused and full test suites**

### Task 6: Final verification

**Files:**
- Verify all generated artifacts and Git scope.

**Interfaces:**
- Consumes: all prior tasks.
- Produces: reproducible completion evidence.

- [ ] **Step 1: Verify 6 primary + 4 matched model directories**
- [ ] **Step 2: Recompute OOF key fingerprints and untouched-target parity**
- [ ] **Step 3: Run full pytest with the project OpenMP library path**
- [ ] **Step 4: Review `git diff --check` and preserve unrelated user files**
