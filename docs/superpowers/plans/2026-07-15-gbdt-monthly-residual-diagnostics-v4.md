# GBDT Monthly Residual Diagnostics V4 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Publish one source-backed diagnostics run that decomposes monthly validation MAE across all compatible GBDT OOF runs by year, fold, generation bin, event concentration, stopped-operation proxy, and weather regime.

**Architecture:** Stream each 48,265-row run through a shared canonical context and aggregate immediately, retaining only a 48,265 × run residual matrix for diversity calculations. Publish full evidence as CSVs and keep the analysis JSON bounded to Core 4 and consensus summaries so the self-contained dashboard remains below 4 MB.

**Tech Stack:** Python 3.12, pandas, NumPy, pytest, existing static HTML/JavaScript dashboard, strict JSON/CSV artifacts.

## Global Constraints

- Do not retrain a model or create a submission CSV.
- Use published run JSON plus canonical OOF as the inventory and validation source of truth.
- Require exact OOF key alignment and actual agreement at `rtol=0`, `atol=1e-9` for consensus inclusion.
- Build SCADA/NWP context once and make unavailable/partial context explicit.
- Keep both `reports/dashboard.html` and `reports/results_manifest.json` below `4,000,000` bytes.
- Preserve frozen source OOF, submission files, and unrelated user artifacts unchanged.

## Shared Test Fixtures

Define these helpers at the top of `tests/test_analyze_gbdt_monthly_residual_diagnostics_v4.py`; later tasks reuse them unchanged.

```python
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analyze_gbdt_monthly_residual_diagnostics_v4 import (
    OOF_KEYS,
    aggregate_run,
    audit_oof,
    build_base_context,
    build_diagnostics,
    build_peak_consensus,
    classify_family,
    cluster_near_duplicates,
    decompose_generation_mix,
    join_optional_context,
    mark_top_error_days,
    normalize_oof,
    publish_diagnostics,
)


def fixture_oof() -> pd.DataFrame:
    return pd.DataFrame({
        "target": ["kpx_group_1"] * 4,
        "fold_id": ["G12-F1"] * 4,
        "forecast_kst_dtm": pd.to_datetime([
            "2023-01-01 00:00:00", "2023-01-01 01:00:00",
            "2023-01-02 00:00:00", "2023-01-02 01:00:00",
        ]),
        "actual": [1000.0, 5000.0, 10000.0, 18000.0],
        "prediction": [1100.0, 4900.0, 10200.0, 17800.0],
    })


def normalized_fixture_oof() -> pd.DataFrame:
    frame = fixture_oof().copy()
    frame["residual"] = frame["prediction"] - frame["actual"]
    frame["abs_error"] = frame["residual"].abs()
    return frame.sort_values(["target", "fold_id", "forecast_kst_dtm"]).reset_index(drop=True)


def diagnostic_fixture() -> pd.DataFrame:
    frame = pd.DataFrame({
        "target": ["kpx_group_1"] * 8,
        "fold_id": ["G12-F1"] * 8,
        "forecast_kst_dtm": pd.to_datetime([
            "2023-11-01 00:00:00", "2023-11-01 01:00:00",
            "2023-11-02 00:00:00", "2023-11-02 01:00:00",
            "2023-12-01 00:00:00", "2023-12-01 01:00:00",
            "2023-12-02 00:00:00", "2023-12-02 01:00:00",
        ]),
        "actual": [1000.0, 5000.0, 10000.0, 18000.0, 1000.0, 5000.0, 10000.0, 18000.0],
        "residual": [50.0, -50.0, 100.0, -100.0, 100.0, -200.0, 300.0, -600.0],
        "stopped_proxy": [0, 0, 0, 0, 1, 0, 0, 0],
        "high_scada_wind": [False, False, False, False, True, False, True, True],
        "high_nwp_disagreement": [False, False, False, False, False, True, True, False],
    })
    frame["prediction"] = frame["actual"] + frame["residual"]
    frame["abs_error"] = frame["residual"].abs()
    return build_base_context(frame).merge(
        frame[[*OOF_KEYS, "prediction", "residual", "abs_error", "stopped_proxy", "high_scada_wind", "high_nwp_disagreement"]],
        on=OOF_KEYS,
        how="left",
        validate="one_to_one",
    )


def generation_mix_fixture() -> pd.DataFrame:
    rows = []
    for year_month, values in {
        "2023-11": [("<10%", 50, 100.0), (">=70%", 50, 300.0)],
        "2023-12": [("<10%", 75, 200.0), (">=70%", 25, 400.0)],
    }.items():
        for generation_bin, count, mae in values:
            rows.append({
                "run_id": "fixture", "family": "ensemble", "target": "kpx_group_1",
                "fold_id": "G12-F1", "year_month": year_month,
                "generation_bin": generation_bin, "rows": count,
                "abs_error_sum": count * mae, "mae": mae,
            })
    return pd.DataFrame(rows)


def consensus_fixture() -> pd.DataFrame:
    rows = []
    for run_id in ["a", "b", "c"]:
        rows.extend([
            {"run_id": run_id, "target": "kpx_group_1", "year": 2023, "year_month": "2023-11", "mae": 100.0},
            {"run_id": run_id, "target": "kpx_group_1", "year": 2023, "year_month": "2023-12", "mae": 200.0},
        ])
    return pd.DataFrame(rows)


def fixture_project(root: Path, *, compatible_runs: int, invalid_actual_runs: int) -> Path:
    canonical = fixture_oof()
    artifact_dir = root / "reports/artifacts/gbdt_weighted_ensemble_v3"
    run_dir = root / "reports/runs"
    artifact_dir.mkdir(parents=True)
    run_dir.mkdir(parents=True)
    canonical_path = artifact_dir / "oof_predictions.csv"
    canonical.to_csv(canonical_path, index=False)
    run_specs: list[tuple[str, pd.DataFrame, Path]] = []
    for index in range(compatible_runs):
        run_id = "gbdt_weighted_ensemble_v3" if index == 0 else f"lgb_fixture_{index}"
        path = canonical_path if index == 0 else root / f"open/{run_id}_models/oof_predictions.csv"
        if index:
            path.parent.mkdir(parents=True, exist_ok=True)
            canonical.assign(prediction=canonical["prediction"] + index).to_csv(path, index=False)
        run_specs.append((run_id, canonical, path))
    for index in range(invalid_actual_runs):
        run_id = f"xgb_invalid_{index}"
        path = root / f"open/{run_id}_models/oof_predictions.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        changed = canonical.copy()
        changed.loc[0, "actual"] += 1.0
        changed.to_csv(path, index=False)
        run_specs.append((run_id, changed, path))
    for run_id, _, path in run_specs:
        payload = {
            "run_id": run_id,
            "run_type": "prediction",
            "validation_predictions_path": path.relative_to(root).as_posix(),
            "validation_deviation": {"available": True},
        }
        (run_dir / f"{run_id}.json").write_text(json.dumps(payload), encoding="utf-8")
    return root
```

---

### Task 1: Implement OOF inventory, validation, and shared context primitives

**Files:**
- Create: `tests/test_analyze_gbdt_monthly_residual_diagnostics_v4.py`
- Create: `analyze_gbdt_monthly_residual_diagnostics_v4.py`

**Interfaces:**
- Consumes: `reports/runs/*.json`, canonical OOF, optional stopped/weather context.
- Produces: `classify_family(run_id: str) -> str`, `normalize_oof(path: Path) -> pd.DataFrame`, `audit_oof(candidate: pd.DataFrame, canonical: pd.DataFrame) -> None`, `build_base_context(canonical: pd.DataFrame) -> pd.DataFrame`, and `join_optional_context(...) -> tuple[pd.DataFrame, dict[str, Any]]`.

- [ ] **Step 1: Write failing schema and family tests**

```python
def test_classify_family_is_deterministic() -> None:
    assert classify_family("cat_spatial_mae_genw_a225_v3") == "catboost"
    assert classify_family("lgb_spatial_l1_mixed_a225_b025_v3") == "lightgbm"
    assert classify_family("xgb_spatial_abs_genw_a225_v3") == "xgboost"
    assert classify_family("gbdt_weighted_ensemble_v3") == "ensemble"


def test_normalize_oof_recomputes_residual_and_rejects_duplicate_keys(tmp_path: Path) -> None:
    frame = fixture_oof()
    path = tmp_path / "oof.csv"
    frame.to_csv(path, index=False)
    normalized = normalize_oof(path)
    assert normalized["residual"].tolist() == [100.0, -100.0, 200.0, -200.0]
    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    duplicated.to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate OOF keys"):
        normalize_oof(path)


def test_audit_oof_rejects_key_and_actual_mismatch() -> None:
    canonical = normalized_fixture_oof()
    with pytest.raises(ValueError, match="OOF keys"):
        audit_oof(canonical.iloc[:-1], canonical)
    changed = canonical.copy()
    changed.loc[0, "actual"] += 1e-6
    with pytest.raises(ValueError, match="actual values"):
        audit_oof(changed, canonical)
```

- [ ] **Step 2: Run the tests and verify RED**

Run: `uv run --with pytest --with pandas pytest -q tests/test_analyze_gbdt_monthly_residual_diagnostics_v4.py`

Expected: collection fails because `analyze_gbdt_monthly_residual_diagnostics_v4` does not exist.

- [ ] **Step 3: Implement strict OOF normalization and audit**

```python
OOF_KEYS = ["target", "fold_id", "forecast_kst_dtm"]
REQUIRED_OOF_COLUMNS = [*OOF_KEYS, "actual", "prediction"]
CAPACITY_KWH = {"kpx_group_1": 21600.0, "kpx_group_2": 21600.0, "kpx_group_3": 21000.0}


def classify_family(run_id: str) -> str:
    if run_id.startswith("cat_"):
        return "catboost"
    if run_id.startswith("lgb_"):
        return "lightgbm"
    if run_id.startswith("xgb_"):
        return "xgboost"
    if "ensemble" in run_id or run_id.startswith("gbdt_"):
        return "ensemble"
    return "other"


def normalize_oof(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    missing = [column for column in REQUIRED_OOF_COLUMNS if column not in frame]
    if missing:
        raise ValueError(f"{path}: missing OOF columns {missing}")
    frame = frame.copy()
    frame["target"] = frame["target"].astype(str)
    frame["fold_id"] = frame["fold_id"].astype(str)
    frame["forecast_kst_dtm"] = pd.to_datetime(frame["forecast_kst_dtm"])
    if frame.duplicated(OOF_KEYS).any():
        raise ValueError(f"{path}: duplicate OOF keys")
    frame["actual"] = pd.to_numeric(frame["actual"], errors="raise")
    frame["prediction"] = pd.to_numeric(frame["prediction"], errors="raise")
    residual = frame["prediction"] - frame["actual"]
    if "residual" in frame and not np.allclose(frame["residual"], residual, rtol=0, atol=1e-9):
        raise ValueError(f"{path}: stored residual mismatch")
    frame["residual"] = residual
    frame["abs_error"] = residual.abs()
    return frame.sort_values(OOF_KEYS).reset_index(drop=True)


def audit_oof(candidate: pd.DataFrame, canonical: pd.DataFrame) -> None:
    if not candidate[OOF_KEYS].equals(canonical[OOF_KEYS]):
        raise ValueError("candidate OOF keys do not match canonical OOF keys")
    if not np.allclose(candidate["actual"], canonical["actual"], rtol=0, atol=1e-9):
        raise ValueError("candidate actual values do not match canonical actual values")
```

- [ ] **Step 4: Add failing context tests**

```python
def test_base_context_assigns_calendar_official_and_generation_bins() -> None:
    context = build_base_context(normalized_fixture_oof())
    assert context["year_month"].tolist()[:2] == ["2023-01", "2023-01"]
    assert set(context["generation_bin"].astype(str)) == {"<10%", "10-30%", "30-50%", ">=70%"}
    assert context["is_official_eval"].equals(context["capacity_factor"].ge(0.10))


def test_partial_optional_context_is_disabled_not_imputed() -> None:
    canonical = build_base_context(normalized_fixture_oof())
    stopped = canonical[OOF_KEYS + ["actual"]].iloc[:-1].rename(columns={"actual": "actual_label"})
    joined, audit = join_optional_context(canonical, stopped=stopped, weather=None)
    assert audit["stopped"]["available"] is False
    assert audit["stopped"]["unmatched_rows"] == 1
    assert joined["stopped_proxy"].isna().all()
```

- [ ] **Step 5: Run context tests and verify RED, then implement context functions**

Run: `uv run --with pytest --with pandas pytest -q tests/test_analyze_gbdt_monthly_residual_diagnostics_v4.py -k context`

Implementation requirements:

```python
GENERATION_LABELS = ["<10%", "10-30%", "30-50%", "50-70%", ">=70%"]


def build_base_context(canonical: pd.DataFrame) -> pd.DataFrame:
    context = canonical[OOF_KEYS + ["actual"]].copy()
    context["year"] = context["forecast_kst_dtm"].dt.year
    context["month"] = context["forecast_kst_dtm"].dt.month
    context["year_month"] = context["forecast_kst_dtm"].dt.strftime("%Y-%m")
    context["date"] = context["forecast_kst_dtm"].dt.strftime("%Y-%m-%d")
    context["capacity_factor"] = context["actual"] / context["target"].map(CAPACITY_KWH)
    context["is_official_eval"] = context["capacity_factor"].ge(0.10)
    context["generation_bin"] = pd.cut(
        context["capacity_factor"], [-np.inf, .10, .30, .50, .70, np.inf],
        labels=GENERATION_LABELS, right=False,
    )
    return context
```

`join_optional_context` must require an exact one-to-one key join whenever a context source exists. Partial sources set their derived columns to `NaN` and report `available=false`, `matched_rows`, and `unmatched_rows`.

- [ ] **Step 6: Run Task 1 tests and commit**

Run: `uv run --with pytest --with pandas pytest -q tests/test_analyze_gbdt_monthly_residual_diagnostics_v4.py`

Commit: `git commit -am 'feat: validate monthly diagnostics sources'` after explicitly staging the new files.

---

### Task 2: Implement event, monthly, mix, consensus, and correlation aggregations

**Files:**
- Modify: `tests/test_analyze_gbdt_monthly_residual_diagnostics_v4.py`
- Modify: `analyze_gbdt_monthly_residual_diagnostics_v4.py`

**Interfaces:**
- Consumes: one normalized run joined to shared context.
- Produces: `mark_top_error_days`, `aggregate_run`, `decompose_generation_mix`, `build_peak_consensus`, `pairwise_residual_correlations`, and `cluster_near_duplicates`.

- [ ] **Step 1: Write failing event precedence and sensitivity tests**

```python
def test_event_precedence_is_stopped_then_top5_then_normal() -> None:
    frame = diagnostic_fixture()
    marked = mark_top_error_days(frame, top_n=1)
    assert marked.loc[marked["stopped_proxy"].eq(1), "event_bucket"].eq("stopped_proxy").all()
    assert marked.loc[marked["is_top_error_day"] & marked["stopped_proxy"].ne(1), "event_bucket"].eq("top5_error_day_nonstopped").all()
    assert set(marked["event_bucket"]) == {"stopped_proxy", "top5_error_day_nonstopped", "normal"}


def test_year_month_metrics_include_event_sensitivity() -> None:
    tables = aggregate_run("fixture", "ensemble", diagnostic_fixture())
    row = tables.year_month.query("year_month == '2023-12'").iloc[0]
    assert row["mae"] == pytest.approx(300.0)
    assert row["mae_excluding_top5_days"] < row["mae"]
    assert row["top5_day_error_contribution"] > 0
```

- [ ] **Step 2: Run tests and verify RED**

Run: `uv run --with pytest --with pandas pytest -q tests/test_analyze_gbdt_monthly_residual_diagnostics_v4.py -k 'event or sensitivity'`

- [ ] **Step 3: Implement event marking and per-run tables**

`aggregate_run` must return a frozen `RunTables` dataclass with `year_month`, `calendar_month`, `generation_bin`, `event`, and `top_days` DataFrames. Daily ranking is computed inside `(run_id, target, year_month)` from summed absolute error, and every aggregation carries `run_id`, `family`, `target`, and the applicable time/fold dimensions.

- [ ] **Step 4: Write the failing exact mix-decomposition test**

```python
def test_generation_mix_decomposition_reconciles_exactly() -> None:
    generation = generation_mix_fixture()
    result = decompose_generation_mix(generation)
    assert np.allclose(
        result["observed_mae_delta"],
        result["composition_effect"] + result["within_bin_effect"],
        rtol=0,
        atol=1e-9,
    )
    assert result["reconciliation_error"].abs().max() <= 1e-9
```

- [ ] **Step 5: Run the mix test RED, then implement the Oaxaca-style identity**

For focus bin shares `p_f`, focus bin MAE `e_f`, baseline shares `p_b`, and baseline bin MAE `e_b`:

```python
composition_effect = ((p_f - p_b) * e_b).sum()
within_bin_effect = (p_f * (e_f - e_b)).sum()
observed_mae_delta = (p_f * e_f).sum() - (p_b * e_b).sum()
reconciliation_error = observed_mae_delta - composition_effect - within_bin_effect
```

Use the other months in the same run/target/fold as the baseline and omit a row only when no baseline month exists.

- [ ] **Step 6: Write failing consensus, correlation, and clustering tests**

```python
def test_peak_consensus_counts_runs_not_rows() -> None:
    consensus = build_peak_consensus(consensus_fixture())
    row = consensus.query("target == 'kpx_group_1' and scope == 'year' and scope_value == '2023'").iloc[0]
    assert row["peak_year_month"] == "2023-12"
    assert row["run_count"] == 3
    assert row["share"] == pytest.approx(1.0)


def test_near_duplicate_cluster_uses_frozen_threshold() -> None:
    pairwise = pd.DataFrame([
        {"target": "kpx_group_1", "run_a": "a", "run_b": "b", "residual_correlation": .999},
        {"target": "kpx_group_1", "run_a": "b", "run_b": "c", "residual_correlation": .994},
    ])
    clusters = cluster_near_duplicates(pairwise, threshold=.995)
    assert clusters.set_index("run_id")["cluster_id"].to_dict()["a"] == clusters.set_index("run_id")["cluster_id"].to_dict()["b"]
    assert clusters.set_index("run_id")["cluster_id"].to_dict()["c"] != clusters.set_index("run_id")["cluster_id"].to_dict()["b"]
```

- [ ] **Step 7: Implement consensus, correlations, union-find clusters, run all Task 2 tests, and commit**

Run: `uv run --with pytest --with pandas pytest -q tests/test_analyze_gbdt_monthly_residual_diagnostics_v4.py`

Commit: `git commit -am 'feat: decompose monthly residual drivers'`.

---

### Task 3: Build the streaming orchestrator and strict publisher

**Files:**
- Modify: `tests/test_analyze_gbdt_monthly_residual_diagnostics_v4.py`
- Modify: `analyze_gbdt_monthly_residual_diagnostics_v4.py`

**Interfaces:**
- Consumes: project root and optional injected context for tests.
- Produces: `build_diagnostics(root: Path, *, include_weather: bool = True) -> DiagnosticsResult`, `publish_diagnostics(result: DiagnosticsResult, root: Path) -> dict[str, Any]`, Korean report, and CLI.

- [ ] **Step 1: Write a failing fixture-level orchestration test**

```python
def test_build_diagnostics_includes_valid_runs_and_records_invalid_runs(tmp_path: Path) -> None:
    project = fixture_project(tmp_path, compatible_runs=2, invalid_actual_runs=1)
    result = build_diagnostics(project, include_weather=False)
    assert result.data_quality["discovered_run_count"] == 3
    assert result.data_quality["compatible_run_count"] == 2
    assert result.data_quality["excluded_run_count"] == 1
    assert result.data_quality["pooled_source_rows"] == 8
    assert result.excluded_runs[0]["reason"] == "actual values do not match canonical actual values"
```

- [ ] **Step 2: Run the orchestration test and verify RED**

Run: `uv run --with pytest --with pandas pytest -q tests/test_analyze_gbdt_monthly_residual_diagnostics_v4.py -k build_diagnostics`

- [ ] **Step 3: Implement streaming orchestration**

The implementation must:

1. Load the canonical OOF and shared context once.
2. Discover run JSONs with `validation_deviation.available=true` and an existing `validation_predictions_path`.
3. For each run, normalize, audit, join context, aggregate immediately, and retain only its residual vector.
4. Concatenate aggregate tables after the loop.
5. Create the residual matrix only after compatible runs are known.
6. Raise when zero compatible runs remain.

- [ ] **Step 4: Write failing strict-publisher assertions**

```python
def test_publish_diagnostics_writes_bounded_strict_artifacts(tmp_path: Path) -> None:
    project = fixture_project(tmp_path, compatible_runs=2, invalid_actual_runs=0)
    result = build_diagnostics(project, include_weather=False)
    run = publish_diagnostics(result, project)
    assert run["run_id"] == "gbdt_monthly_residual_diagnostics_v4"
    assert run["data_quality"]["status"] == "PASS"
    assert len(run["anchor_year_month"]) <= 66
    assert "pooled_residual" not in run
    json.loads((tmp_path / "reports/analysis_runs/gbdt_monthly_residual_diagnostics_v4.json").read_text(), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    assert (tmp_path / "reports/analysis_runs/gbdt_monthly_residual_diagnostics_v4_year_month.csv").exists()
    assert (tmp_path / "reports/gbdt_monthly_residual_diagnostics_v4_report_ko.md").exists()
```

- [ ] **Step 5: Run RED, then implement CSV/JSON/report publication and CLI**

The JSON embeds only data-quality, consensus, V3 anchor, Core 4 summaries, family correlation, cluster representatives, top days, focus mix/event detail, report paths, and artifact paths. Use `report_results.write_strict_json` for finite serialization. The CLI defaults to the current project root and accepts `--skip-weather-context` for controlled diagnostics only.

- [ ] **Step 6: Run Task 3 tests and commit**

Run: `uv run --with pytest --with pandas --with openpyxl pytest -q tests/test_analyze_gbdt_monthly_residual_diagnostics_v4.py`

Commit: `git commit -am 'feat: publish pooled monthly diagnostics'`.

---

### Task 4: Generate and audit the real 60-run artifacts

**Files:**
- Create: the eight CSV/JSON artifacts listed in the design
- Create: `reports/gbdt_monthly_residual_diagnostics_v4_report_ko.md`
- Modify: `tests/test_v4_dashboard_scope.py`

**Interfaces:**
- Consumes: all current real run OOF files and shared train context.
- Produces: source-backed tracked artifacts with 60 compatible runs and 2,895,900 reconciled source rows.

- [ ] **Step 1: Add failing real-artifact scope tests**

```python
def test_monthly_residual_diagnostics_real_artifact_is_complete() -> None:
    run = json.loads((REPORTS / "analysis_runs/gbdt_monthly_residual_diagnostics_v4.json").read_text())
    assert run["data_quality"]["compatible_run_count"] == 60
    assert run["data_quality"]["canonical_oof_rows"] == 48265
    assert run["data_quality"]["pooled_source_rows"] == 2895900
    assert run["data_quality"]["excluded_run_count"] == 0
    assert {row["target"] for row in run["consensus_peak"]} == {"kpx_group_1", "kpx_group_2", "kpx_group_3"}
```

- [ ] **Step 2: Run the scope test and verify RED because the artifact is absent**

Run: `uv run --with pytest pytest -q tests/test_v4_dashboard_scope.py -k monthly_residual`

- [ ] **Step 3: Execute the real publisher**

Run:

```bash
uv run --with pandas --with numpy --with openpyxl python analyze_gbdt_monthly_residual_diagnostics_v4.py
```

Expected audit:

- discovered/compatible runs: `60/60`
- canonical rows: `48,265`
- pooled source rows: `2,895,900`
- excluded runs: `0`
- stopped and weather context join status: `available`

- [ ] **Step 4: Reconcile output tables and run scope tests**

Run strict `jq` checks for run counts, source-row counts, absent non-finite values, and artifact paths. Run `uv run --with pytest pytest -q tests/test_v4_dashboard_scope.py -k monthly_residual` and expect PASS.

- [ ] **Step 5: Commit generated analysis artifacts**

Stage only the new diagnostics artifacts and scope test. Commit: `data: publish monthly residual diagnostics v4`.

---

### Task 5: Add the dedicated dashboard view and repair year-month labels

**Files:**
- Modify: `tests/test_v4_dashboard_scope.py`
- Modify: `report_results.py`
- Modify: `reports/results_manifest.json`
- Modify: `reports/dashboard.html`
- Modify: `docs/dashboard_usage.md`

**Interfaces:**
- Consumes: bounded `gbdt_monthly_residual_diagnostics_v4` JSON.
- Produces: dedicated dashboard route, full `YYYY-MM` prediction/validation labels, and linked detailed CSV artifacts.

- [ ] **Step 1: Write failing dashboard renderer and label tests**

```python
def test_dashboard_has_monthly_residual_diagnostics_view_and_full_period_labels() -> None:
    source = (ROOT / "report_results.py").read_text()
    assert "function renderGbdtMonthlyResidualDiagnosticsV4(run)" in source
    assert "run.analysis_type === 'gbdt_monthly_residual_diagnostics_v4'" in source
    assert ".slice(0, 12)" not in source[source.index("function buildMonthlyCombinedRows"):source.index("function buildHourlyCombinedRows")]
    assert "localeCompare" in source[source.index("function buildMonthlyCombinedRows"):source.index("function buildHourlyCombinedRows")]


def test_dashboard_manifest_includes_bounded_monthly_diagnostics() -> None:
    manifest = json.loads((REPORTS / "results_manifest.json").read_text())
    run = next(row for row in manifest["runs"] if row["run_id"] == "gbdt_monthly_residual_diagnostics_v4")
    assert run["data_quality"]["compatible_run_count"] == 60
    assert (REPORTS / "dashboard.html").stat().st_size < 4_000_000
    assert (REPORTS / "results_manifest.json").stat().st_size < 4_000_000
```

- [ ] **Step 2: Run tests and verify RED**

Run: `uv run --with pytest pytest -q tests/test_v4_dashboard_scope.py -k 'monthly_residual or full_period'`

- [ ] **Step 3: Implement the renderer and route**

`renderGbdtMonthlyResidualDiagnosticsV4` must populate the generic analysis canvas with:

- cards: compatible runs, pooled source rows, excluded runs, context status
- chart 1: consensus peak months by target/year
- chart 2: full V3 `YYYY-MM` MAE profile
- chart 3: V3 raw/exclusion sensitivity
- chart 4: family correlation and cluster summary
- table 1: Core 4 peak and driver comparison
- table 2: top error days plus artifact links

Update `buildMonthlyCombinedRows` to keep the full `YYYY-MM` string, remove both 12-row truncations, and sort with `String(a.month).localeCompare(String(b.month))`.

- [ ] **Step 4: Rebuild dashboard, update usage docs, and run dashboard tests**

Run:

```bash
uv run --with pandas python -c "from report_results import build_dashboard; build_dashboard()"
uv run --with pytest pytest -q tests/test_v4_dashboard_scope.py tests/test_v2_v3_dashboard_scope.py
```

- [ ] **Step 5: Commit dashboard changes**

Commit: `feat: add monthly residual diagnostics dashboard`.

---

### Task 6: Final verification and integration

**Files:**
- Modify: `docs/superpowers/plans/2026-07-15-gbdt-monthly-residual-diagnostics-v4.md` checkboxes only after evidence exists.

**Interfaces:**
- Consumes: completed code, artifacts, dashboard, and tests.
- Produces: verified branch ready for `main` integration.

- [ ] **Step 1: Run strict artifact and source-preservation checks**

Verify all JSON with `allow_nan` rejection, compare SHA-256 of canonical V3 OOF/submission against their pre-run values, assert every detailed CSV has the documented grain/key uniqueness, and run `git diff --check`.

- [ ] **Step 2: Run the full test suite**

Run:

```bash
LD_LIBRARY_PATH=/tmp/seawind-libgomp/root/usr/lib/aarch64-linux-gnu \
uv run --with pytest --with lightgbm --with catboost --with xgboost \
  --with scikit-learn --with openpyxl pytest -q
```

Expected: zero failures.

- [ ] **Step 3: Run HTTP dashboard checks**

Start `PORT=3033 uv run python serve_dashboard.py`, then require root redirect, dashboard `200`, API `200`, the diagnostics run in `/api/results`, and full V3 year-month arrays. Stop the server after checks.

- [ ] **Step 4: Review the diff and integrate only intended files**

Preserve unrelated main-checkout files. Fast-forward local `main`, rerun the full suite on main, push `origin/main` without force, and verify local/remote SHA equality.
