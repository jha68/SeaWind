# GBDT V9 Review Remediation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Task 10 resolve the bound C6 Task 7 portfolio terminal and truthfully report audited total-execution lower-bound budget overruns.

**Architecture:** Closeout will load signed Task 7 before evaluating the parent standalone fallback and will use Task 7's recomputed selected-policy standalone gate. A new signed execution-audit artifact will feed V2 budget reconciliation, which separates retained reproducibility counters from actual-execution lower bounds; closeout and dashboard validators will bind both artifacts.

**Tech Stack:** Python 3.12, pytest, pandas, JSON/CSV/Markdown static reports.

## Global Constraints

- Do not train, refit, or submit another model.
- Preserve every model/Parquet artifact and unrelated untracked file.
- Actual execution counts are lower bounds: generation at least 150 and MOS at least 36; partial attempts are excluded.
- Retained reproducibility remains 36/72 generation fits and 12/12 MOS fits.
- Amend the existing `exp: close out V9 multi-NWP fusion` commit.

---

### Task 1: Task7-first terminal lineage

**Files:**
- Modify: `tests/test_closeout_gbdt_v9.py`
- Modify: `closeout_gbdt_v9.py`

**Interfaces:**
- Consumes: `load_signed_task7_evidence(report_dir, root=...)` and its recomputed `decision.standalone_gate`.
- Produces: `load_v9_closeout_evidence(...)` with C6 F3 PASS, C6 portfolio `CLOSED_NO_ENSEMBLE_GAIN`, and `NOT_RUN_UPSTREAM_CLOSED` confirmation.

- [ ] **Step 1: Write the failing regression**

Add a loader test whose forward-selected parent C5 fallback gate is FAIL but whose signed Task 7 selected C6 `decision.standalone_gate` is PASS and portfolio status is `CLOSED_NO_ENSEMBLE_GAIN`. Assert the resolved terminal is `CLOSED_NO_ENSEMBLE_GAIN` and the C6 identity is retained.

- [ ] **Step 2: Verify RED**

Run:

```bash
LD_LIBRARY_PATH=/tmp/libgomp-runtime/usr/lib/aarch64-linux-gnu .venv/bin/pytest -q tests/test_closeout_gbdt_v9.py::test_real_closeout_loader_uses_selected_c6_task7_before_parent_f3_fallback
```

Expected: FAIL because the current loader returns on the parent C5 gate before loading Task 7.

- [ ] **Step 3: Implement the minimal precedence fix**

Load and validate Task 7 immediately after source fusion. Set `f3_confirmation` from `task7["decision"]["standalone_gate"]`, populate portfolio selected identity, and follow the existing confirmation branch. Catch only unavailable Task 7 evidence and then execute the existing parent standalone fallback.

- [ ] **Step 4: Verify GREEN**

Run the new regression plus existing closeout-loader terminal tests and confirm zero failures.

### Task 2: Signed execution audit and V2 budget reconciliation

**Files:**
- Create: `reports/analysis_runs/gbdt_v9_execution_audit.json`
- Modify: `tests/test_closeout_gbdt_v9.py`
- Modify: `closeout_gbdt_v9.py`

**Interfaces:**
- Consumes: self-hashed `gbdt_v9_execution_audit_v1` with retained, discarded-completed, and actual lower-bound counts.
- Produces: self-hashed `gbdt_v9_budget_reconciliation_v2` with `retained_reproducibility`, `actual_execution_lower_bounds`, audit binding, and `FAIL_EXECUTION_BUDGET_OVERRUN`.

- [ ] **Step 1: Write budget RED tests**

Extend the budget fixture with a signed audit. Assert retained reconstructed counts remain separate, actual lower bounds equal retained plus discarded completed, `count_semantics` is `COMPLETED_FIT_LOWER_BOUND`, partials are excluded, caps are exceeded, and status is `FAIL_EXECUTION_BUDGET_OVERRUN`.

- [ ] **Step 2: Verify RED**

Run the focused budget test. Expected: FAIL because V1 has no execution audit or lower-bound fields and reports PASS.

- [ ] **Step 3: Implement and validate V2**

Add strict exact-field/self-hash/path validation for the audit. Reconcile audit retained counts to reconstructed signatures/ledger, compute lower-bound sums, store retained data under `retained_reproducibility`, and derive the status from frozen caps without raising on an audited overrun.

- [ ] **Step 4: Verify GREEN**

Run budget and manifest-validation tests and confirm zero failures.

### Task 3: Canonical closeout and dashboard binding

**Files:**
- Modify: `tests/test_gbdt_v9_dashboard_scope.py`
- Modify: `report_results.py`
- Modify: `reports/analysis_runs/gbdt_v9_closeout.md`
- Modify: `reports/analysis_runs/gbdt_v9_closeout_manifest.json`
- Modify: `reports/analysis_runs/gbdt_v9_confirmation.json` only if recomputation changes bytes.
- Modify: `reports/analysis_runs/gbdt_v9_budget_reconciliation.json`
- Modify: `reports/dashboard.html`
- Modify: `reports/results_manifest.json`
- Modify: `README.md`
- Modify: `.superpowers/sdd/task-10-report.md`

**Interfaces:**
- Consumes: V2 budget and signed audit.
- Produces: static dashboard run with terminal `CLOSED_NO_ENSEMBLE_GAIN`, retained counters, lower bounds, and budget failure status.

- [ ] **Step 1: Write dashboard RED tests**

Require exact V2/audit validation and assert the visible run reports retained 36/12 separately from lower-bound 150/36 and `FAIL_EXECUTION_BUDGET_OVERRUN`.

- [ ] **Step 2: Verify RED**

Run the new dashboard tests. Expected: FAIL because the current loader accepts V1 PASS only and exposes only retained counts.

- [ ] **Step 3: Implement dashboard validation and rendering**

Bind audit path/hash/size, validate lower-bound arithmetic and caps, expose both count groups, and render lower-bound wording. Do not turn budget failure into a different lifecycle terminal.

- [ ] **Step 4: Regenerate canonical outputs**

Remove only regenerable canonical closeout/budget/manifest/dashboard files, rerun confirmation/closeout reporting without model execution, then rebuild the static dashboard and update README/task report.

- [ ] **Step 5: Verify focused GREEN**

Run full closeout and dashboard-scope suites and confirm zero failures.

### Task 4: Full verification and amend

**Files:**
- Verify all modified Task 10 files.

- [ ] **Step 1: Run the clean-state full V9 suite**

Temporarily park retained V9 artifact directories outside the repository, run all nine V9 test files, and restore every directory even if tests fail.

- [ ] **Step 2: Verify repository state**

Run `git diff --check`, inspect canonical hashes/terminal/budget fields, and confirm tracked changes are scoped while unrelated untracked files remain.

- [ ] **Step 3: Amend the existing commit**

Stage only Task 10 remediation files and run `git commit --amend --no-edit`.

- [ ] **Step 4: Verify the amended commit**

Check the final SHA, commit message, clean tracked tree, restored artifacts, and committed dashboard state.
