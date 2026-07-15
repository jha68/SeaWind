# GBDT V4 Core Closeout and V3 Dashboard Recovery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Publish a reproducible V4 core closeout decision and restore all chart data for the V3 champion prediction run.

**Architecture:** Reuse the established prediction aggregation functions in `report_results.py` from the V3 publisher instead of duplicating chart logic. Build a separate immutable closeout analysis run from the Phase 5 gate so the retained V3 recommendation is distinct from a nonexistent V4 prediction run.

**Tech Stack:** Python, pandas, pytest, static HTML/JavaScript dashboard, JSON/CSV artifacts.

## Global Constraints

- Do not create a V4 prediction or submission when no component passed the actual-score direction gate.
- Preserve frozen V3 submission and OOF values; only derive dashboard aggregates from them.
- Keep generated JSON strict and source-backed.
- Preserve unrelated untracked team artifacts in the main checkout.

---

### Task 1: Restore V3 chart data at the publisher boundary

**Files:**
- Modify: `tests/test_train_gbdt_weighted_ensemble_v3.py`
- Modify: `train_gbdt_weighted_ensemble_v3.py`
- Modify: `reports/runs/gbdt_weighted_ensemble_v3.json`

**Interfaces:**
- Consumes: V3 submission CSV and OOF prediction CSV.
- Produces: `refresh_v3_prediction_dashboard_run(output_root: str | Path) -> dict[str, Any]` and populated `monthly`, `hourly`, `validation_deviation` fields.

- [ ] Add assertions that a published V3 run has 12 monthly rows, 24 hourly rows, and available validation deviation with monthly/hourly residual rows.
- [ ] Run `pytest -q tests/test_train_gbdt_weighted_ensemble_v3.py -k dashboard` and confirm the assertions fail because the arrays are empty.
- [ ] Add a focused profile loader that calls `read_prediction`, `summarize_predictions`, and `load_validation_deviation` from `report_results.py`; use it in `write_final_outputs()` and the refresh entry point.
- [ ] Run the targeted V3 tests and regenerate the tracked V3 run from existing artifacts without model training.

### Task 2: Publish the V4 core closeout decision

**Files:**
- Modify: `tests/test_train_gbdt_weighted_ensemble_v4.py`
- Modify: `train_gbdt_weighted_ensemble_v4.py`
- Create: `reports/analysis_runs/gbdt_v4_core_closeout.json`
- Create: `reports/gbdt_v4_core_closeout_report_ko.md`

**Interfaces:**
- Consumes: `build_phase5_gate_state()` output with `V3_RETAINED` and no active weight search.
- Produces: `build_v4_core_closeout_state(phase5_state: dict[str, Any]) -> dict[str, Any]` and a strict closeout analysis artifact.

- [ ] Add tests for `COMPLETE`, `RETAIN_V3`, `SKIPPED_NO_PROMOTED_COMPONENT`, absent final paths, and refusal while actual is pending or weight search is open.
- [ ] Run the closeout tests and confirm failure because the builder does not exist.
- [ ] Implement the minimal closeout validator, state builder, Korean report, and CLI publication path.
- [ ] Run the V4 gate and closeout tests and generate the closeout artifacts.

### Task 3: Render and validate both dashboard fixes

**Files:**
- Modify: `tests/test_v4_dashboard_scope.py`
- Modify: `report_results.py`
- Modify: `reports/results_manifest.json`
- Modify: `reports/dashboard.html`
- Modify: `docs/dashboard_usage.md`

**Interfaces:**
- Consumes: populated V3 prediction run and `gbdt_v4_core_closeout` analysis run.
- Produces: V3 monthly/hourly/residual charts plus a dedicated V4 closeout dashboard view.

- [ ] Add dashboard tests for V3 profile row counts, closeout manifest presence, renderer routing, and retained-V3 status.
- [ ] Run the dashboard tests and confirm failure before adding the closeout renderer and regenerated data.
- [ ] Add `renderGbdtV4CoreCloseout(run)` and route `gbdt_v4_core_closeout` to it; rebuild the dashboard.
- [ ] Run targeted tests, the full test suite, strict JSON checks, final-output guards, and HTTP HTML/API checks.
- [ ] Commit the intended files, fast-forward local `main`, rerun the full suite, and push `origin/main` without staging unrelated files.

