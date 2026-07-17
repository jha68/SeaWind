# GBDT V6 Phase 4A Paired External-Regime Detector Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** G3 V5-only detector와 V5+ECMWF detector를 forward OOF에서 짝지어 비교하고, Phase 5 진입 여부를 재현 가능한 strong gate로 결정한다.

**Architecture:** 전용 catalog가 block·direction·cap·budget·bootstrap 계약을 동결한다. 평가기는 V5 context/label/model 함수와 V6 external block builder를 재사용하고, 행 단위 operating point와 날짜-block bootstrap을 별도 순수 함수로 구현한다.

**Tech Stack:** Python 3.12, pandas, NumPy, scikit-learn, pytest, 기존 V5 detector 및 V6 external feature 모듈

## Global Constraints

- Branch는 ENFO/deterministic × over/under cap2의 정확히 4개다.
- 평가 split은 `F1 -> F2`, `F1+F2 -> F3`만 허용한다.
- primary operating budget은 10%, bootstrap은 1,000회/seed 20260716이다.
- actual·residual·error/FICR class는 label/평가에만 쓰며 detector feature에 넣지 않는다.
- 결과 확인 후 cap, direction, feature 또는 threshold를 추가하지 않는다.
- 새 forecast model과 제출 파일은 만들지 않는다.
- 모든 실행 명령은 `LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib`를 사용한다.

---

### Task 1: Frozen detector catalog and loader

**Files:**
- Create: `configs/gbdt_v6_phase4a_detector_catalog.json`
- Create: `evaluate_gbdt_external_regime_v6.py`
- Create: `tests/test_evaluate_gbdt_external_regime_v6.py`

**Interfaces:**
- Consumes: Phase 0 source audit and Phase 3A decisions.
- Produces: `PairedDetectorBranch`, `load_phase4a_catalog(path, source_audit, phase3_decisions)`.

- [ ] **Step 1: Write the failing catalog test**

```python
def test_phase4a_catalog_is_exactly_four_frozen_pairs():
    branches = load_phase4a_catalog(CATALOG, SOURCE_AUDIT, PHASE3_DECISIONS)
    assert {(b.block_id, b.direction, b.cap_fraction) for b in branches} == {
        ("ecmwf_enfo_g3", "over", 0.02),
        ("ecmwf_enfo_g3", "under", 0.02),
        ("ecmwf_det_g3", "over", 0.02),
        ("ecmwf_det_g3", "under", 0.02),
    }
    assert all(b.coverage_budget == 0.10 for b in branches)
```

- [ ] **Step 2: Run the focused test and confirm RED**

Run: `LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_evaluate_gbdt_external_regime_v6.py -q`

Expected: FAIL because the module/catalog does not exist.

- [ ] **Step 3: Implement immutable parsing and integrity validation**

Implement a frozen dataclass, catalog self-hash check, exact candidate allowlist, Phase 3A `CONDITIONAL_ONLY` requirement, source `ELIGIBLE_FOR_LOCAL_EXPERIMENT` requirement, and `submission_authorized == false` enforcement.

- [ ] **Step 4: Run the focused test and confirm GREEN**

Run the Task 1 pytest command; expected all catalog tests pass.

### Task 2: Row-level paired operating-point engine

**Files:**
- Modify: `evaluate_gbdt_external_regime_v6.py`
- Modify: `tests/test_evaluate_gbdt_external_regime_v6.py`

**Interfaces:**
- Consumes: `fit_operational_detector`, `make_recoverable_failure_label`, `_recoverable_values`, `_detector_features`.
- Produces: `ranked_operating_point(scores, label, loss_value, budget)`, `evaluate_paired_split(train, valid, base_features, external_features, branch)`.

- [ ] **Step 1: Add failing paired-metric tests**

```python
def test_ranked_operating_point_uses_cap_specific_actual_weighted_loss():
    result = ranked_operating_point(
        scores=np.array([0.9, 0.8, 0.1, 0.0]),
        label=np.array([1, 0, 1, 0], dtype=bool),
        loss_value=np.array([30.0, 0.0, 70.0, 0.0]),
        budget=0.5,
    )
    assert result["loss_capture"] == pytest.approx(0.30)
    assert result["precision"] == pytest.approx(0.50)
```

Also assert Detector A/B use identical validation keys, external availability is required, and forbidden feature tokens are rejected.

- [ ] **Step 2: Run focused tests and confirm RED**

Run the Task 1 pytest command; expected missing-function failures.

- [ ] **Step 3: Implement minimal paired evaluation**

Fit A/B only on outer-train labels, emit fixed row-level scores for outer-valid, and summarize AUC, PR lift, 5%/10% precision/recall/loss capture without reading outer-valid labels during inference.

- [ ] **Step 4: Run focused tests and confirm GREEN**

Run the Task 1 pytest command; expected all paired-metric tests pass.

### Task 3: Paired day-block bootstrap and strong gate

**Files:**
- Modify: `evaluate_gbdt_external_regime_v6.py`
- Modify: `tests/test_evaluate_gbdt_external_regime_v6.py`

**Interfaces:**
- Consumes: held-out row-level A/B scores and cap-specific recoverable loss.
- Produces: `paired_day_block_bootstrap(rows, repetitions, seed, budget)`, `classify_paired_branch(operating_points, bootstrap_summary)`.

- [ ] **Step 1: Add deterministic bootstrap and gate tests**

```python
def test_bootstrap_is_deterministic_and_detects_positive_capture_delta():
    first = paired_day_block_bootstrap(rows, 1000, 20260716, 0.10)
    second = paired_day_block_bootstrap(rows, 1000, 20260716, 0.10)
    assert first == second
    assert first["lower_95"] > 0.0
```

Add tests for insufficient valid samples, one held-out fold with non-positive capture delta, undefined AUC, and exact strong-gate boundary values.

- [ ] **Step 2: Run focused tests and confirm RED**

Run the Task 1 pytest command; expected missing-function failures.

- [ ] **Step 3: Implement bootstrap and gate exactly as the design spec**

Resample `valid_fold + date` blocks with replacement, recompute each detector's top-10% selection per sample, exclude zero-denominator samples, and require at least 900 valid draws.

- [ ] **Step 4: Run focused tests and confirm GREEN**

Run the Task 1 pytest command; expected all bootstrap/gate tests pass.

### Task 4: Execute Phase 4A and persist evidence

**Files:**
- Modify: `evaluate_gbdt_external_regime_v6.py`
- Generate: `reports/analysis_runs/gbdt_v6_phase4a_paired_operating_points.csv`
- Generate: `reports/analysis_runs/gbdt_v6_phase4a_paired_bootstrap.csv`
- Generate: `reports/gbdt_v6_phase4a_decisions.json`
- Generate: `reports/gbdt_v6_phase4a_report_ko.md`

**Interfaces:**
- Consumes: `build_feature_bundle`, `build_phase2_feature_block`, `_phase2_context`, frozen catalog.
- Produces: `evaluate_phase4a(root)` and a CLI `--root` entrypoint.

- [ ] **Step 1: Add failing end-to-end artifact-schema test**

Assert exact CSV columns, four decisions, two held-out folds per detector type, catalog SHA reconciliation, no forbidden feature names, and `submission_authorized == false`.

- [ ] **Step 2: Run focused tests and confirm RED**

Run the Task 1 pytest command.

- [ ] **Step 3: Implement context join and artifact writer**

Build each external block once, merge by `forecast_kst_dtm` with one-to-one OOF validation, evaluate all four branches, write UTF-8-SIG CSV and strict JSON/Markdown summaries.

- [ ] **Step 4: Execute the real Phase 4A evaluation**

Run: `LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/python evaluate_gbdt_external_regime_v6.py --root /config/workspace/SeaWind`

Expected: four branch decisions and no submission artifact.

### Task 5: Dashboard, verification, and conditional Phase 5 handoff

**Files:**
- Modify: `report_results.py`
- Modify: `docs/gbdt_weighted_ensemble_upgrade_plan_v6.md`
- Generate: `reports/report_results_dashboard.html`

**Interfaces:**
- Consumes: Phase 4A decisions.
- Produces: dashboard/main summary and either `OPEN_PHASE5` or `CLOSED_NO_DETECTABLE_REGIME`.

- [ ] **Step 1: Add Phase 4A dashboard scope assertions**

Assert the generated dashboard contains `V6 Phase 4A`, all four branch IDs, paired capture delta, bootstrap CI, decision, provenance block, and Phase 5 status.

- [ ] **Step 2: Rebuild dashboard and run focused tests**

Run: `LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/python report_results.py`

Run: `LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_evaluate_gbdt_external_regime_v6.py tests/test_report_results.py -q`

- [ ] **Step 3: Run full verification**

Run: `LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/python -m pytest -q`

Expected: all tests pass, with only the three known sklearn `OptimizeWarning` messages.

- [ ] **Step 4: Apply the frozen handoff rule**

If at least one decision is `STRONG_PASS`, write and execute a separate Phase 5 forward-nested composition spec/catalog using only the passing branches. Otherwise record `CLOSED_NO_DETECTABLE_REGIME` and do not run Phase 5.
