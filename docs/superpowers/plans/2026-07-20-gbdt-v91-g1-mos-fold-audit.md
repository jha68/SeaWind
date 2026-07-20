# GBDT V9.1 G1 Fold-Safe MOS Increment Audit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** G1 F1/F2에 chronology-safe C6-like MOS LightGBM을 각 1회 학습하고 기존 F3 evidence와 합쳐 MOS 증분의 fold 방향성을 기존 V9.1 보고서에 병합한다.

**Architecture:** Canonical C6와 `augment_with_mos()`는 그대로 보존한다. 별도 diagnostic module이 C5 parent bundle 위에 고정된 fold별 MOS source map을 적용하고 raw model/prediction/ledger는 Git 비추적 artifact에 저장한다. Aggregator는 신규 요약 파일을 만들지 않고 기존 attribution CSV, decision JSON, Markdown, manifest와 dashboard만 갱신한다.

**Tech Stack:** Python 3.12, pandas, NumPy, PyArrow, LightGBM, pytest, existing V9 MOS/V9.1 metric and closeout helpers

## Global Constraints

- 작업 branch: `codex/gbdt-v91-g1-mos-audit`.
- G1 F1의 G3 MOS pair는 `prediction=NaN`, `missing=1`; 어떤 G3 label fit도 허용하지 않는다.
- G1 F2의 G3 MOS는 `G3-F1` outer-training history만 사용한다.
- F1/F2의 MOS feature schema는 `MOS_COLUMNS` 여섯 열과 순서가 exact match해야 한다.
- 신규 fit budget은 MOS auxiliary 20회, G1 generation LightGBM 2회다.
- 기존 C6 authorization ledger, C6 F3 artifacts, P0~P3 composition, P1 selection과 S1 sensitivity를 변경하지 않는다.
- 신규 raw artifacts는 `reports/artifacts/gbdt_v91_g1_mos_fold_audit/`에만 저장하고 Git에 추가하지 않는다.
- 새 summary/result/run card를 만들지 않는다. 결과는 기존 V9.1 attribution, decision, Markdown, manifest, dashboard에 병합한다.
- final refit, test prediction, `_submit.csv` 생성은 금지한다.

---

### Task 1: Freeze the diagnostic contract and chronology map

**Files:**
- Create: `configs/gbdt_v91_g1_mos_audit_contract.json`
- Create: `gbdt_v91_g1_mos_audit.py`
- Create: `tests/test_gbdt_v91_g1_mos_audit.py`

**Interfaces:**
- Produces: `G1MOSAuditContract`, `MOSSourceAssignment`, `load_g1_mos_audit_contract(path)` and `source_assignments(contract, consumer_fold)`.
- Consumes: `MOS_COLUMNS`, `rolling_fold_definitions()` and `canonical_sha256()`.

- [ ] **Step 1: Write the failing contract tests**

```python
def test_contract_freezes_leakage_safe_source_map() -> None:
    contract = load_g1_mos_audit_contract(CONTRACT)
    assert contract.mos_columns == MOS_COLUMNS
    assert contract.mos_fit_budget == 20
    assert contract.generation_fit_budget == 2
    assert source_assignments(contract, "G12-F1")["kpx_group_3"].mode == "missing"
    assert source_assignments(contract, "G12-F2")["kpx_group_3"].fold_id == "G3-F1"
```

- [ ] **Step 2: Run RED test**

```bash
LD_LIBRARY_PATH=/config/workspace/SeaWind/.deps-libgomp.ymv89b/extracted/usr/lib/aarch64-linux-gnu \
  /config/workspace/SeaWind/.venv/bin/pytest tests/test_gbdt_v91_g1_mos_audit.py -q
```

Expected: import/config failure because the diagnostic module does not exist.

- [ ] **Step 3: Implement immutable contract loading**

Reject any contract where F1 has a G3 model, F2 does not map G3 to `G3-F1`, the six columns differ, or budgets differ from 20/2. Validate `config_sha256` with canonical hashing.

- [ ] **Step 4: Run GREEN test and commit**

```bash
LD_LIBRARY_PATH=/config/workspace/SeaWind/.deps-libgomp.ymv89b/extracted/usr/lib/aarch64-linux-gnu \
  /config/workspace/SeaWind/.venv/bin/pytest tests/test_gbdt_v91_g1_mos_audit.py -q
git add configs/gbdt_v91_g1_mos_audit_contract.json gbdt_v91_g1_mos_audit.py tests/test_gbdt_v91_g1_mos_audit.py
git commit -m "feat: freeze G1 MOS fold audit contract"
```

### Task 2: Build the six-column fold-safe MOS matrix

**Files:**
- Modify: `gbdt_v91_g1_mos_audit.py`
- Modify: `tests/test_gbdt_v91_g1_mos_audit.py`

**Interfaces:**
- Produces: `align_mos_pair_for_consumer(bundle, artifact, consumer_fold)` and `build_g1_mos_matrix(bundle, artifacts, consumer_fold, contract)`.
- Consumes: persisted `MOSArtifact`, `predict_outer_mos()` and the contract source assignments.

- [ ] **Step 1: Write failing alignment tests**

```python
def test_f1_g3_pair_is_forced_missing() -> None:
    matrix = build_g1_mos_matrix(bundle, f1_artifacts, G1_F1, contract)
    assert matrix["mos_kpx_group_3_wind_speed_pred"].isna().all()
    assert matrix["mos_kpx_group_3_wind_speed_missing"].eq(1.0).all()

def test_f2_g3_pair_uses_only_g3_f1_history() -> None:
    matrix = build_g1_mos_matrix(bundle, f2_artifacts, G1_F2, contract)
    assert f2_artifacts["kpx_group_3"].outer_fold.fold_id == "G3-F1"
    assert f2_artifacts["kpx_group_3"].outer_fold.train_end <= G1_F2.valid_start
    assert list(matrix.columns) == list(MOS_COLUMNS)
```

- [ ] **Step 2: Run RED test**

Expected: missing alignment functions.

- [ ] **Step 3: Implement generic consumer-fold alignment**

For consumer training rows use only inner-prequential MOS predictions whose timestamp is earlier than the consumer validation start. For consumer validation rows use the source outer-history model only when its `train_end <= consumer.valid_start`. Missing assignments generate a pair of NaN and one without fitting a model.

- [ ] **Step 4: Run tests and commit**

```bash
LD_LIBRARY_PATH=/config/workspace/SeaWind/.deps-libgomp.ymv89b/extracted/usr/lib/aarch64-linux-gnu \
  /config/workspace/SeaWind/.venv/bin/pytest tests/test_gbdt_v91_g1_mos_audit.py -q
git add gbdt_v91_g1_mos_audit.py tests/test_gbdt_v91_g1_mos_audit.py
git commit -m "feat: align fold-safe G1 MOS features"
```

### Task 3: Train exactly two G1 diagnostic candidates

**Files:**
- Modify: `gbdt_v91_g1_mos_audit.py`
- Modify: `tests/test_gbdt_v91_g1_mos_audit.py`

**Interfaces:**
- Produces: `planned_fit_requests(contract) -> Mapping[str, Any]` and `run_g1_mos_fold_audit(root, contract_path, output_root) -> Mapping[str, Any]`.
- Raw outputs: F1/F2 MOS artifacts, two G1 model files, two prediction Parquets and `diagnostic_ledger.json`.

- [ ] **Step 1: Write failing orchestration and budget tests**

```python
def test_orchestrator_requests_only_frozen_20_plus_2_fits() -> None:
    contract = load_g1_mos_audit_contract(CONTRACT)
    result = planned_fit_requests(contract)
    assert result["fit_counts"] == {"mos_auxiliary": 20, "generation": 2}
    assert result["consumer_folds"] == ["G12-F1", "G12-F2"]
    assert result["g3_source_folds"] == {"G12-F1": None, "G12-F2": "G3-F1"}
```

- [ ] **Step 2: Run RED test**

Expected: missing orchestrator.

- [ ] **Step 3: Implement training with canonical V9 helpers**

Build C5 once, fit the MOS artifacts with `build_mos_training_rows()` and `fit_prequential_mos()`, and fit G1 with `_v9_direct_lgb_spec("C6")`, C0 surface masks, mixed A2.25/B0.25 weights, seed 42, early stopping and capacity clipping. Persist raw artifacts atomically. Refuse an existing output root instead of overwriting it.

- [ ] **Step 4: Verify mocked tests and commit**

```bash
LD_LIBRARY_PATH=/config/workspace/SeaWind/.deps-libgomp.ymv89b/extracted/usr/lib/aarch64-linux-gnu \
  /config/workspace/SeaWind/.venv/bin/pytest tests/test_gbdt_v91_g1_mos_audit.py -q
git add gbdt_v91_g1_mos_audit.py tests/test_gbdt_v91_g1_mos_audit.py
git commit -m "feat: train bounded G1 MOS diagnostics"
```

### Task 4: Merge metrics into the existing V9.1 lifecycle

**Files:**
- Create: `merge_gbdt_v91_g1_mos_audit.py`
- Create: `tests/test_merge_gbdt_v91_g1_mos_audit.py`
- Modify: `closeout_gbdt_v91.py`
- Modify: `report_results.py`
- Modify: `tests/test_closeout_gbdt_v91.py`
- Modify: `tests/test_gbdt_v9_dashboard_scope.py`

**Interfaces:**
- Produces: `merge_g1_mos_audit(root, artifact_root) -> Mapping[str, Any]`.
- Mutates only existing V9.1 attribution CSV, decision JSON, report Markdown, closeout Markdown/manifest/sidecar and dashboard artifacts.

- [ ] **Step 1: Write failing merge tests**

```python
def test_merge_adds_diagnostic_without_changing_primary_selection(tmp_path: Path) -> None:
    before = load_existing_v91(tmp_path)
    merge_g1_mos_audit(tmp_path, raw_artifacts)
    after = load_existing_v91(tmp_path)
    assert after.decision["screen"] == before.decision["screen"]
    assert after.decision["g1_mos_fold_audit"]["selection_eligible"] is False
    assert set(after.g1_fold_rows["scope_value"]) == {
        "kpx_group_1:F1", "kpx_group_1:F2", "kpx_group_1:F3"
    }
```

Also assert F3 exact parity with existing C6-minus-C5 G1 F3, no new run ID, no new summary file and the Markdown contains one physical `G1 fold-safe MOS audit` section.

- [ ] **Step 2: Run RED tests**

Expected: missing merger and report/dashboard fields.

- [ ] **Step 3: Implement idempotent merge and rendering**

Replace existing `G1_MOS_MINUS_C5_FOLD_AUDIT` rows before appending, recompute the diagnostic decision using the frozen fold-positive rule, preserve P0~P3/S1 bytes, regenerate closeout manifest and rebuild the existing dashboard card.

- [ ] **Step 4: Run GREEN tests and commit**

```bash
LD_LIBRARY_PATH=/config/workspace/SeaWind/.deps-libgomp.ymv89b/extracted/usr/lib/aarch64-linux-gnu \
  /config/workspace/SeaWind/.venv/bin/pytest tests/test_merge_gbdt_v91_g1_mos_audit.py tests/test_closeout_gbdt_v91.py tests/test_gbdt_v9_dashboard_scope.py -q
git add merge_gbdt_v91_g1_mos_audit.py tests/test_merge_gbdt_v91_g1_mos_audit.py closeout_gbdt_v91.py report_results.py tests/test_closeout_gbdt_v91.py tests/test_gbdt_v9_dashboard_scope.py
git commit -m "feat: merge G1 MOS fold audit into V9.1"
```

### Task 5: Execute the real audit and publish the merged report

**Files:**
- Modify: `reports/analysis_runs/gbdt_v91_attribution_metrics.csv`
- Modify: `reports/analysis_runs/gbdt_v91_decision.json`
- Modify: `reports/analysis_runs/gbdt_v91_closeout.md`
- Modify: `reports/analysis_runs/gbdt_v91_closeout_manifest.json`
- Modify: `reports/analysis_runs/gbdt_v91_closeout_manifest.sha256`
- Modify: `reports/gbdt_v91_composition_repair_report_ko.md`
- Modify: `reports/dashboard.html`
- Modify: `reports/results_manifest.json`

- [ ] **Step 1: Run the bounded real fits**

```bash
LD_LIBRARY_PATH=/config/workspace/SeaWind/.deps-libgomp.ymv89b/extracted/usr/lib/aarch64-linux-gnu \
  /config/workspace/SeaWind/.venv/bin/python gbdt_v91_g1_mos_audit.py \
  --root /config/workspace/SeaWind/.worktrees/gbdt-v91-g1-mos-audit \
  --contract configs/gbdt_v91_g1_mos_audit_contract.json \
  --output-root reports/artifacts/gbdt_v91_g1_mos_fold_audit
```

Expected: MOS 20 fits, generation 2 fits, F1/F2 prediction artifacts only.

- [ ] **Step 2: Merge into V9.1 and rebuild dashboard**

```bash
LD_LIBRARY_PATH=/config/workspace/SeaWind/.deps-libgomp.ymv89b/extracted/usr/lib/aarch64-linux-gnu \
  /config/workspace/SeaWind/.venv/bin/python merge_gbdt_v91_g1_mos_audit.py \
  --root /config/workspace/SeaWind/.worktrees/gbdt-v91-g1-mos-audit \
  --artifact-root reports/artifacts/gbdt_v91_g1_mos_fold_audit
/config/workspace/SeaWind/.venv/bin/python -c "from report_results import build_dashboard; build_dashboard()"
```

- [ ] **Step 3: Run full verification**

```bash
LD_LIBRARY_PATH=/config/workspace/SeaWind/.deps-libgomp.ymv89b/extracted/usr/lib/aarch64-linux-gnu \
  /config/workspace/SeaWind/.venv/bin/pytest tests/test_gbdt_v91_g1_mos_audit.py tests/test_merge_gbdt_v91_g1_mos_audit.py tests/test_gbdt_v91.py tests/test_audit_gbdt_v91.py tests/test_analyze_gbdt_v91.py tests/test_compose_gbdt_v91.py tests/test_closeout_gbdt_v91.py tests/test_gbdt_v9_dashboard_scope.py -q
git diff --check
find reports/artifacts/gbdt_v91_g1_mos_fold_audit -maxdepth 5 -type f
find . -type f -name '*_submit.csv' -newermt '2026-07-20 00:00:00'
```

- [ ] **Step 4: Commit only bounded source-backed summaries**

```bash
git add reports/analysis_runs/gbdt_v91_attribution_metrics.csv reports/analysis_runs/gbdt_v91_decision.json reports/analysis_runs/gbdt_v91_closeout.md reports/analysis_runs/gbdt_v91_closeout_manifest.json reports/analysis_runs/gbdt_v91_closeout_manifest.sha256 reports/gbdt_v91_composition_repair_report_ko.md reports/dashboard.html reports/results_manifest.json
git commit -m "docs: add G1 MOS fold evidence to V9.1"
```

Do not stage `reports/artifacts/gbdt_v91_g1_mos_fold_audit/`.
