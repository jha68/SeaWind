# G3 External Upgrade Version A Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Attribute the V7 G3 external-data gain to frozen source blocks, transfer only confirmed feature compositions to CatBoost/XGBoost, and evaluate them in the frozen V3 G3 ensemble without reopening alpha or global-weight sweeps.

**Architecture:** Add a G3-only experiment layer on top of the existing V6 external block builders and V3 family trainers. A hashed catalog defines atomic `GFS+LDAPS+external` candidates, forward selection chooses at most one interaction, and same-family slot replacement evaluates ensemble materiality. Existing V6/V7 artifacts are reused only after full lineage and fold-contract reconciliation.

**Tech Stack:** Python 3.12, pandas, NumPy, LightGBM, CatBoost, XGBoost, pytest, existing `FeatureBundle`, V3 official metrics, frozen rolling three-fold OOF.

## Global Constraints

- Target scope is exactly `kpx_group_3`; G1/G2 prediction text must remain unchanged.
- Open-Meteo is forbidden in configs, feature names, provenance, and artifacts.
- Anchor settings remain LGB mixed A2.25/B0.25, Cat generation A2.75, XGB generation A2.75.
- Fold schema remains `rolling_3fold_v3_frozen`.
- Final prediction clipping is `0 <= prediction <= capacity` for training evaluation, composition, and test inference.
- Initial ensemble weights remain Cat `0.60`, XGB `0.35`, LGB `0.05`.
- Candidate scores cannot change catalog membership, thresholds, tie-breaks, or correction scope after the relevant catalog hash is frozen.
- Every phase writes OOF, config, lineage, metrics, and decision artifacts before a later phase consumes it.
- `_submit.csv` creation is blocked until the final composition, provenance, integrity, and distribution gates pass.

---

## File Map

**Create:**

- `configs/gbdt_g3_version_a_catalog.json` — frozen anchors, atomic candidates, thresholds, and budgets.
- `g3_external_version_a.py` — catalog validation, source-scope reconciliation, composable external feature bundles, and schema hashing.
- `train_g3_external_version_a.py` — G3-only LGB/Cat/XGB replay and external candidate training.
- `evaluate_g3_external_version_a.py` — atomic metrics, hard-cohort guards, forward selection, and family gates.
- `compose_g3_external_version_a.py` — frozen-slot and optional nested-weight composition.
- `tests/test_g3_external_version_a.py` — catalog, source scope, block disjointness, and leakage tests.
- `tests/test_train_g3_external_version_a.py` — family spec, replay, clipping, artifact, and reuse tests.
- `tests/test_evaluate_g3_external_version_a.py` — identical-key metrics, forward selection, gates, and migration reconciliation.
- `tests/test_compose_g3_external_version_a.py` — slot replacement, G1/G2 parity, nested-anchor parity, and submission blocking tests.
- `tests/test_g3_version_a_dashboard_scope.py` — report/dashboard visibility contract.

**Modify:**

- `report_results.py` — load and render G3 Version A artifacts.
- `docs/dashboard_usage.md` — document the G3 Version A dashboard section.
- `README.md` — link the design, implementation plan, and final report.
- `scripts/colab_train.py` — add explicit G3 Version A phase commands after local tests pass.

**Generated at runtime:**

- `configs/gbdt_g3_version_a_family_transfer_catalog.json`
- `configs/gbdt_g3_version_a_artifact_manifest.json`
- `reports/artifacts/g3a_*/`
- `reports/analysis_runs/gbdt_g3_version_a_source_scope.csv`
- `reports/analysis_runs/gbdt_g3_version_a_atomic_metrics.csv`
- `reports/analysis_runs/gbdt_g3_version_a_forward_selection.csv`
- `reports/analysis_runs/gbdt_g3_version_a_family_metrics.csv`
- `reports/analysis_runs/gbdt_g3_version_a_composition_metrics.csv`
- `reports/analysis_runs/gbdt_g3_version_a_distribution_audit.csv`
- `reports/analysis_runs/gbdt_g3_version_a_decision.json`
- `reports/gbdt_g3_version_a_report_ko.md`

---

### Task 1: Freeze the catalog and target-level source eligibility

**Files:**

- Create: `configs/gbdt_g3_version_a_catalog.json`
- Create: `g3_external_version_a.py`
- Create: `tests/test_g3_external_version_a.py`

**Interfaces:**

- Consumes: V6 external contract, V7 source selection, V3 anchor registry.
- Produces: `G3ACandidate`, `G3ACatalog`, `load_g3a_catalog(path)`, `reconcile_source_scope(selection, block_catalog)`, `catalog_sha256(payload)`.

- [ ] **Step 1: Write failing catalog and source-scope tests**

```python
from pathlib import Path

import pandas as pd
import pytest

from g3_external_version_a import load_g3a_catalog, reconcile_source_scope


def test_catalog_freezes_exact_atomic_runs() -> None:
    catalog = load_g3a_catalog(Path("configs/gbdt_g3_version_a_catalog.json"))
    assert [row.run_id for row in catalog.atomic_candidates] == [
        "g3a_lgb_both_common_ext",
        "g3a_lgb_both_ecmwf_det",
        "g3a_lgb_both_ecmwf_enfo",
        "g3a_lgb_both_ecmwf_thermo",
        "g3a_lgb_both_full_ext",
    ]
    assert all(row.target == "kpx_group_3" for row in catalog.atomic_candidates)
    assert catalog.slot_weights == {"catboost": 0.60, "xgboost": 0.35, "lightgbm": 0.05}


def test_source_availability_does_not_imply_feature_eligibility() -> None:
    selection = pd.DataFrame([
        {"target": "kpx_group_1", "source_id": "ecmwf_det", "eligible_for_fallback": True},
        {"target": "kpx_group_3", "source_id": "ecmwf_det", "eligible_for_fallback": True},
    ])
    result = reconcile_source_scope(selection, {"ecmwf_det_g3": ("kpx_group_3",)})
    g1 = result.query("target == 'kpx_group_1'").iloc[0]
    g3 = result.query("target == 'kpx_group_3'").iloc[0]
    assert bool(g1["source_available_for_target"])
    assert not bool(g1["feature_implemented_for_target"])
    assert not bool(g1["eligible_for_model"])
    assert bool(g3["eligible_for_model"])


def test_catalog_rejects_open_meteo_and_alpha_changes(tmp_path: Path) -> None:
    payload = Path("configs/gbdt_g3_version_a_catalog.json").read_text()
    poisoned = payload.replace("gefs_mean", "open_meteo_history")
    path = tmp_path / "poisoned.json"
    path.write_text(poisoned)
    with pytest.raises(ValueError):
        load_g3a_catalog(path)
```

- [ ] **Step 2: Run the tests and verify they fail**

Run:

```bash
.venv/bin/pytest tests/test_g3_external_version_a.py -v
```

Expected: collection fails because `g3_external_version_a` does not exist.

- [ ] **Step 3: Add the frozen catalog**

The JSON must contain these exact candidate block lists:

```json
{
  "version": "gbdt_g3_version_a_catalog_v1",
  "target": "kpx_group_3",
  "fold_schema": "rolling_3fold_v3_frozen",
  "anchors": {
    "lightgbm": "lgb_spatial_l1_mixed_a225_b025_v3",
    "catboost": "cat_g3_genw_a275_v3",
    "xgboost": "xgb_g3_genw_a275_v3"
  },
  "slot_weights": {"catboost": 0.60, "xgboost": 0.35, "lightgbm": 0.05},
  "atomic_candidates": [
    {"run_id": "g3a_lgb_both_common_ext", "family": "lightgbm", "blocks": ["gefs_mean", "gefs_spread", "kma_safe"]},
    {"run_id": "g3a_lgb_both_ecmwf_det", "family": "lightgbm", "blocks": ["ecmwf_det_g3"]},
    {"run_id": "g3a_lgb_both_ecmwf_enfo", "family": "lightgbm", "blocks": ["ecmwf_enfo_g3"]},
    {"run_id": "g3a_lgb_both_ecmwf_thermo", "family": "lightgbm", "blocks": ["ecmwf_thermo_g3"]},
    {"run_id": "g3a_lgb_both_full_ext", "family": "lightgbm", "blocks": ["gefs_mean", "gefs_spread", "kma_safe", "ecmwf_det_g3", "ecmwf_enfo_g3", "ecmwf_thermo_g3"]}
  ],
  "thresholds": {
    "replay_prediction_correlation_min": 0.995,
    "replay_score_abs_delta_max": 0.001,
    "component_score_delta_min": 0.001,
    "fixed_slot_score_delta_min": 0.0003,
    "hard_cohort_delta_min": -0.002,
    "volume_shift_abs_max": 0.05
  }
}
```

Compute the hash with the local module before committing, then add it as the top-level `catalog_sha256` value. The stored hash is the SHA-256 of canonical JSON after removing `catalog_sha256`.

- [ ] **Step 4: Implement strict catalog and scope validation**

```python
@dataclass(frozen=True)
class G3ACandidate:
    run_id: str
    family: str
    blocks: tuple[str, ...]
    target: str = "kpx_group_3"


@dataclass(frozen=True)
class G3ACatalog:
    atomic_candidates: tuple[G3ACandidate, ...]
    slot_weights: Mapping[str, float]
    thresholds: Mapping[str, float]

    @property
    def by_run_id(self) -> dict[str, G3ACandidate]:
        return {candidate.run_id: candidate for candidate in self.atomic_candidates}


def reconcile_source_scope(
    selection: pd.DataFrame,
    block_scopes: Mapping[str, Sequence[str]],
) -> pd.DataFrame:
    source_blocks = {
        "gefs": ("gefs_mean", "gefs_spread"),
        "kma_safe": ("kma_safe",),
        "ecmwf_det": ("ecmwf_det_g3",),
        "ecmwf_enfo": ("ecmwf_enfo_g3",),
        "ecmwf_thermo": ("ecmwf_thermo_g3",),
    }
    result = selection.copy()
    result["source_available_for_target"] = result["eligible_for_fallback"].astype(bool)
    result["feature_implemented_for_target"] = [
        any(str(target) in block_scopes[block] for block in source_blocks[str(source)])
        for target, source in zip(result["target"], result["source_id"], strict=True)
    ]
    result["eligible_for_model"] = (
        result["source_available_for_target"]
        & result["feature_implemented_for_target"]
    )
    return result
```

- [ ] **Step 5: Run tests and commit**

```bash
.venv/bin/pytest tests/test_g3_external_version_a.py -v
git add configs/gbdt_g3_version_a_catalog.json g3_external_version_a.py tests/test_g3_external_version_a.py
git commit -m "exp: freeze G3 Version A source catalog"
```

Expected: all Task 1 tests pass.

---

### Task 2: Build composable GFS+LDAPS+external feature bundles

**Files:**

- Modify: `g3_external_version_a.py`
- Modify: `tests/test_g3_external_version_a.py`

**Interfaces:**

- Consumes: `FeatureBundle`, `augment_bundle_with_block`, V6 external contract.
- Produces: `build_g3a_bundle(base_bundle, candidate, contract) -> FeatureBundle`, `feature_lineage_rows(...) -> DataFrame`.

- [ ] **Step 1: Add failing disjointness and intact-source tests**

```python
def test_common_bundle_retains_both_native_sources(base_bundle, contract, catalog) -> None:
    candidate = catalog.by_run_id["g3a_lgb_both_common_ext"]
    result = build_g3a_bundle(base_bundle, candidate, contract)
    columns = set(result.x_train["kpx_group_3"].columns)
    assert any(name.startswith("gfs_") for name in columns)
    assert any(name.startswith("ldaps_") for name in columns)
    assert any(name.startswith("v6_gefs_mean_") for name in columns)
    assert any(name.startswith("v6_kma_safe_") for name in columns)
    assert not any("ecmwf" in name for name in columns)


def test_ecmwf_atomic_blocks_are_disjoint(base_bundle, contract, catalog) -> None:
    enfo = build_g3a_bundle(base_bundle, catalog.by_run_id["g3a_lgb_both_ecmwf_enfo"], contract)
    columns = set(enfo.x_train["kpx_group_3"].columns)
    assert any(name.startswith("v6_ecmwf_enfo_") for name in columns)
    assert not any(name.startswith("v6_ecmwf_det_") for name in columns)
    assert not any(name in {"v6_ecmwf_t2m", "v6_ecmwf_t850", "v6_ecmwf_r850"} for name in columns)
```

- [ ] **Step 2: Verify the new tests fail**

```bash
.venv/bin/pytest tests/test_g3_external_version_a.py -k 'bundle or disjoint' -v
```

Expected: `build_g3a_bundle` is missing.

- [ ] **Step 3: Implement sequential block composition with collision checks**

```python
def build_g3a_bundle(
    base_bundle: FeatureBundle,
    candidate: G3ACandidate,
    contract: Mapping[str, Any],
) -> FeatureBundle:
    if candidate.target != "kpx_group_3":
        raise ValueError("G3 Version A candidates must be G3-only")
    result = base_bundle
    for block_id in candidate.blocks:
        result = augment_bundle_with_block(
            result,
            block_id,
            ("kpx_group_3",),
            contract,
        )
    columns = tuple(result.x_train["kpx_group_3"].columns)
    if not any(name.startswith("gfs_") for name in columns):
        raise ValueError("GFS lineage was removed from a both-source candidate")
    if not any(name.startswith("ldaps_") for name in columns):
        raise ValueError("LDAPS lineage was removed from a both-source candidate")
    return result
```

Also emit source lineage from explicit block metadata; never infer authorization from column-name blacklists.

- [ ] **Step 4: Run feature and legacy regression tests**

```bash
.venv/bin/pytest tests/test_g3_external_version_a.py tests/test_external_features_gbdt_v6.py tests/test_features_gbdt_v7.py -v
```

Expected: all tests pass and V6/V7 schemas remain unchanged.

- [ ] **Step 5: Commit**

```bash
git add g3_external_version_a.py tests/test_g3_external_version_a.py
git commit -m "feat: compose G3 both-source external blocks"
```

---

### Task 3: Train five LightGBM atomic candidates

**Files:**

- Create: `train_g3_external_version_a.py`
- Create: `tests/test_train_g3_external_version_a.py`
- Modify: `scripts/colab_train.py`

**Interfaces:**

- Consumes: `G3ACandidate`, `build_g3a_bundle`, V3 `WeightSweepSpec`, frozen folds.
- Produces: `family_spec(candidate)`, `train_candidate(candidate, ...)`, `write_candidate_artifacts(result, output_root)`, one artifact directory per run.

- [ ] **Step 1: Write failing family-spec and artifact tests**

```python
def test_lgb_spec_reuses_frozen_incumbent_policy(catalog) -> None:
    candidate = catalog.by_run_id["g3a_lgb_both_ecmwf_det"]
    spec = family_spec(candidate)
    assert spec.family == "lightgbm"
    assert spec.objective == "regression_l1"
    assert spec.policy.kind == "mixed"
    assert spec.policy.alpha == 2.25
    assert spec.policy.beta == 0.25


def test_artifact_contract_is_g3_only_and_not_submission(tmp_path, trained_fixture) -> None:
    paths = write_candidate_artifacts(trained_fixture, tmp_path)
    oof = pd.read_parquet(paths["oof"])
    assert set(oof["target"]) == {"kpx_group_3"}
    assert paths["test"].name == "test_predictions.parquet"
    assert not list(tmp_path.rglob("*_submit.csv"))
```

- [ ] **Step 2: Run tests and verify failure**

```bash
.venv/bin/pytest tests/test_train_g3_external_version_a.py -v
```

Expected: module import fails.

- [ ] **Step 3: Implement frozen family specifications and transactional artifacts**

```python
FAMILY_SETTINGS = {
    "lightgbm": {
        "objective": "regression_l1",
        "feature_family": "spatial_full_hardened",
        "max_estimators": 1400,
        "learning_rate": 0.035,
        "policy": WeightPolicy(kind="mixed", alpha=2.25, beta=0.25),
    },
    "catboost": {
        "objective": "MAE",
        "feature_family": "spatial_full",
        "max_estimators": 1400,
        "learning_rate": 0.035,
        "policy": WeightPolicy(kind="generation", alpha=2.75),
    },
    "xgboost": {
        "objective": "reg:absoluteerror",
        "feature_family": "spatial_full",
        "max_estimators": 1400,
        "learning_rate": 0.035,
        "policy": WeightPolicy(kind="generation", alpha=2.75),
    },
}


def family_spec(candidate: G3ACandidate) -> WeightSweepSpec:
    setting = FAMILY_SETTINGS[candidate.family]
    return WeightSweepSpec(
        run_id=candidate.run_id,
        run_name=f"G3 Version A {candidate.family} {'+'.join(candidate.blocks) or 'native'}",
        family=candidate.family,
        objective=setting["objective"],
        feature_family=setting["feature_family"],
        max_estimators=setting["max_estimators"],
        learning_rate=setting["learning_rate"],
        policy=setting["policy"],
    )
```

Write artifacts into a temporary sibling directory, validate OOF keys, clipping, config hash, feature lineage, and model count, then atomically rename it using `Path("reports/artifacts") / candidate.run_id`.

- [ ] **Step 4: Add explicit Colab phase commands**

`scripts/colab_train.py` accepts:

```text
g3a-lgb-atomic
g3a-lgb-interaction
g3a-family-transfer
g3a-confirm
```

Each command must use the hashed catalog and reject an unstaged catalog change.

- [ ] **Step 5: Run unit and trainer regression tests**

```bash
.venv/bin/pytest tests/test_train_g3_external_version_a.py tests/test_train_gbdt_source_experts_v7.py tests/test_colab_training_script.py -v
```

Expected: all tests pass.

- [ ] **Step 6: Train the atomic batch and commit code**

Run locally or on the selected compute checkpoint:

```bash
.venv/bin/python train_g3_external_version_a.py --phase lgb-atomic --catalog configs/gbdt_g3_version_a_catalog.json
```

Expected: exactly five new run directories, each with three fold models, one final model, G3-only OOF, `test_predictions.parquet`, lineage, config, and metrics.

```bash
git add train_g3_external_version_a.py tests/test_train_g3_external_version_a.py scripts/colab_train.py
git commit -m "exp: train G3 external atomic candidates"
```

Do not commit model binaries or local test predictions.

---

### Task 4: Evaluate atomic attribution with forward selection

**Files:**

- Create: `evaluate_g3_external_version_a.py`
- Create: `tests/test_evaluate_g3_external_version_a.py`

**Interfaces:**

- Consumes: five LGB OOF artifacts and the frozen LGB anchor.
- Produces: `component_metrics`, `select_forward_ecmwf`, `component_gate`, atomic and forward-selection CSVs.

- [ ] **Step 1: Write failing identical-key, selection, and gate tests**

```python
def test_forward_selection_never_reads_evaluation_fold() -> None:
    metrics = pd.DataFrame([
        {"candidate": "det", "fold_id": "F1", "official_score_delta": 0.002, "ficr_delta": 0.001, "feature_count": 16, "catalog_order": 0},
        {"candidate": "enfo", "fold_id": "F1", "official_score_delta": 0.001, "ficr_delta": 0.003, "feature_count": 13, "catalog_order": 1},
        {"candidate": "det", "fold_id": "F2", "official_score_delta": -0.100, "ficr_delta": -0.100, "feature_count": 16, "catalog_order": 0},
    ])
    selected = select_forward_ecmwf(metrics, evaluation_fold="F2")
    assert selected == "det"


def test_component_gate_requires_both_confirmatory_folds_nonnegative() -> None:
    row = {
        "pooled_score_delta": 0.003,
        "pooled_ficr_delta": 0.006,
        "f2_score_delta": 0.004,
        "f3_score_delta": -0.0001,
        "worst_hard_cohort_delta": 0.0,
        "volume_shift": 0.0,
    }
    assert component_gate(row) == "FAIL_CONFIRMATORY_DIRECTION"


def test_metric_keys_must_match_exactly(anchor_oof, candidate_oof) -> None:
    poisoned = candidate_oof.iloc[1:].copy()
    with pytest.raises(ValueError):
        component_metrics(poisoned, anchor_oof)
```

- [ ] **Step 2: Verify failure**

```bash
.venv/bin/pytest tests/test_evaluate_g3_external_version_a.py -v
```

Expected: module import fails.

- [ ] **Step 3: Implement metrics and frozen selection order**

```python
def select_forward_ecmwf(metrics: pd.DataFrame, evaluation_fold: str) -> str | None:
    history = {"F2": ("F1",), "F3": ("F1", "F2")}[evaluation_fold]
    eligible = metrics.loc[
        metrics["fold_id"].isin(history)
        & metrics["candidate"].isin(("det", "enfo", "thermo"))
    ]
    pooled = eligible.groupby("candidate", as_index=False).agg(
        official_score_delta=("official_score_delta", "mean"),
        ficr_delta=("ficr_delta", "mean"),
        feature_count=("feature_count", "first"),
        catalog_order=("catalog_order", "first"),
    )
    if pooled.empty or pooled["official_score_delta"].max() <= 0:
        return None
    ordered = pooled.sort_values(
        ["official_score_delta", "ficr_delta", "feature_count", "catalog_order"],
        ascending=[False, False, True, True],
        kind="stable",
    )
    return str(ordered.iloc[0]["candidate"])
```

Calculate official score, 1-nMAE, FiCR, actual-weighted FiCR migration, residual correlation, prediction volume, and G3 `2023-11`/`2024-01` hard-cohort deltas on exactly aligned rows.

- [ ] **Step 4: Add reconciliation tests**

Assert that settlement migration value equals `FiCR_after - FiCR_before` within `1e-12`, and that all clipped predictions remain within capacity.

- [ ] **Step 5: Run evaluation and commit**

```bash
.venv/bin/pytest tests/test_evaluate_g3_external_version_a.py tests/test_evaluate_gbdt_external_candidates_v6.py -v
.venv/bin/python evaluate_g3_external_version_a.py --phase atomic
git add evaluate_g3_external_version_a.py tests/test_evaluate_g3_external_version_a.py
git commit -m "exp: evaluate G3 external source attribution"
```

Expected: atomic metrics and forward F2/F3 selections are written; no family-transfer catalog exists yet.

---

### Task 5: Train the single forward-selected interaction

**Files:**

- Modify: `g3_external_version_a.py`
- Modify: `train_g3_external_version_a.py`
- Modify: `evaluate_g3_external_version_a.py`
- Modify: `tests/test_train_g3_external_version_a.py`
- Modify: `tests/test_evaluate_g3_external_version_a.py`

**Interfaces:**

- Consumes: frozen forward-selection CSV.
- Produces: `g3a_lgb_both_common_plus_selected_ecmwf` with per-fold block and schema metadata.

- [ ] **Step 1: Write a failing fold-specific schema test**

```python
def test_interaction_uses_history_selected_block_per_fold(selection_fixture) -> None:
    selection_fixture.loc[selection_fixture["evaluation_fold"].eq("F2"), "selected_block"] = "ecmwf_det_g3"
    selection_fixture.loc[selection_fixture["evaluation_fold"].eq("F3"), "selected_block"] = "ecmwf_enfo_g3"
    plan = interaction_fold_plan(selection_fixture)
    assert plan["F2"] == ("gefs_mean", "gefs_spread", "kma_safe", "ecmwf_det_g3")
    assert plan["F3"] == ("gefs_mean", "gefs_spread", "kma_safe", "ecmwf_enfo_g3")
```

- [ ] **Step 2: Verify failure**

```bash
.venv/bin/pytest tests/test_train_g3_external_version_a.py -k interaction -v
```

- [ ] **Step 3: Implement the immutable fold plan**

```python
COMMON_BLOCKS = ("gefs_mean", "gefs_spread", "kma_safe")


def interaction_fold_plan(selection: pd.DataFrame) -> dict[str, tuple[str, ...]]:
    result: dict[str, tuple[str, ...]] = {}
    for fold_id in ("F2", "F3", "FINAL"):
        rows = selection.loc[selection["evaluation_fold"].eq(fold_id)]
        if len(rows) != 1:
            raise ValueError(f"{fold_id} must have exactly one frozen interaction selection")
        block = str(rows.iloc[0]["selected_block"])
        result[fold_id] = (*COMMON_BLOCKS, block)
    return result
```

F1 remains discovery-only for this interaction and is not counted as confirmation. Store `fold_id`, selected block, feature list, schema hash, selection-history folds, and selection artifact SHA-256 in the candidate config.

- [ ] **Step 4: Train and evaluate the interaction only when opened**

```bash
.venv/bin/python train_g3_external_version_a.py --phase lgb-interaction --selection reports/analysis_runs/gbdt_g3_version_a_forward_selection.csv
.venv/bin/python evaluate_g3_external_version_a.py --phase interaction
```

Expected: zero runs if no ECMWF atomic survivor exists; otherwise exactly one interaction artifact.

- [ ] **Step 5: Run tests and commit**

```bash
.venv/bin/pytest tests/test_g3_external_version_a.py tests/test_train_g3_external_version_a.py tests/test_evaluate_g3_external_version_a.py -v
git add g3_external_version_a.py train_g3_external_version_a.py evaluate_g3_external_version_a.py tests/test_train_g3_external_version_a.py tests/test_evaluate_g3_external_version_a.py
git commit -m "exp: add forward-selected G3 external interaction"
```

---

### Task 6: Validate native replay and transfer survivors to CatBoost/XGBoost

**Files:**

- Modify: `train_g3_external_version_a.py`
- Modify: `evaluate_g3_external_version_a.py`
- Modify: `tests/test_train_g3_external_version_a.py`
- Modify: `tests/test_evaluate_g3_external_version_a.py`
- Generate: `configs/gbdt_g3_version_a_family_transfer_catalog.json`

**Interfaces:**

- Consumes: direct and optional diversity LGB survivors.
- Produces: `replay_gate(...)`, `build_family_transfer_catalog(...)`, two native replay artifacts, at most four family-transfer artifacts, parity and family metrics.

- [ ] **Step 1: Write failing replay and transfer-catalog tests**

```python
def test_replay_gate_compares_to_actual_anchor() -> None:
    result = replay_gate(prediction_correlation=0.9949, score_delta=0.0, volume_shift=0.0)
    assert result == "FAIL_PREDICTION_CORRELATION"


def test_transfer_catalog_caps_two_survivors_per_family(lgb_survivors) -> None:
    catalog = build_family_transfer_catalog(lgb_survivors)
    assert sum(row.family == "catboost" and row.blocks for row in catalog.candidates) <= 2
    assert sum(row.family == "xgboost" and row.blocks for row in catalog.candidates) <= 2
    assert all(row.target == "kpx_group_3" for row in catalog.candidates)
```

- [ ] **Step 2: Verify failure**

```bash
.venv/bin/pytest tests/test_train_g3_external_version_a.py tests/test_evaluate_g3_external_version_a.py -k 'replay or transfer' -v
```

- [ ] **Step 3: Implement native replay contracts**

Create these exact replay IDs:

```text
g3a_cat_native_replay
g3a_xgb_native_replay
```

They use zero external blocks and the frozen family settings. Compare them to `cat_g3_genw_a275_v3` and `xgb_g3_genw_a275_v3`, respectively. A replay failure blocks that family regardless of external candidate score.

- [ ] **Step 4: Freeze the transfer catalog before fitting external family candidates**

The catalog contains the direct survivor and, only when allowed, one diversity survivor. It records source atomic evidence, block tuple, selection hash, anchor, slot weight, and expected schema hash. Hash the catalog canonically before training.

- [ ] **Step 5: Train and evaluate family candidates**

```bash
.venv/bin/python train_g3_external_version_a.py --phase family-transfer --catalog configs/gbdt_g3_version_a_family_transfer_catalog.json
.venv/bin/python evaluate_g3_external_version_a.py --phase family-transfer
```

Expected: two replay artifacts plus zero to four external transfer artifacts; `gbdt_g3_version_a_family_metrics.csv` records component and fixed-slot deltas against both actual anchor and replay.

- [ ] **Step 6: Run tests and commit**

```bash
.venv/bin/pytest tests/test_train_g3_external_version_a.py tests/test_evaluate_g3_external_version_a.py tests/test_train_gbdt_external_family_v6.py -v
git add train_g3_external_version_a.py evaluate_g3_external_version_a.py tests/test_train_g3_external_version_a.py tests/test_evaluate_g3_external_version_a.py configs/gbdt_g3_version_a_family_transfer_catalog.json
git commit -m "exp: transfer G3 external survivors across GBDT families"
```

---

### Task 7: Compose frozen G3 slots and run nested confirmation

**Files:**

- Create: `compose_g3_external_version_a.py`
- Create: `tests/test_compose_g3_external_version_a.py`

**Interfaces:**

- Consumes: V3 ensemble OOF, family anchor OOF, eligible candidate OOF.
- Produces: `aligned_predictions`, `replace_family_slots`, `forward_nested_weights`, `assert_nested_anchor_parity`, composition metrics, distribution audit, final decision.

- [ ] **Step 1: Write failing exact-composition and parity tests**

```python
def test_single_slot_replacement_uses_frozen_weight(ensemble, cat_anchor, cat_candidate) -> None:
    result = replace_family_slots(
        ensemble,
        anchors={"catboost": cat_anchor},
        candidates={"catboost": cat_candidate},
        weights={"catboost": 0.60, "xgboost": 0.35, "lightgbm": 0.05},
    )
    expected = ensemble["prediction"] + 0.60 * (
        cat_candidate["prediction"] - cat_anchor["prediction"]
    )
    np.testing.assert_allclose(result["prediction"], expected)


def test_composition_preserves_g1_g2_exact_text(full_submission, composed_submission) -> None:
    for target in ("kpx_group_1", "kpx_group_2"):
        assert full_submission[target].map(str).equals(composed_submission[target].map(str))


def test_nested_candidate_and_anchor_use_identical_f2_f3_keys(candidate, anchor) -> None:
    assert_nested_anchor_parity(candidate, anchor, folds=("F2", "F3"))
```

- [ ] **Step 2: Verify failure**

```bash
.venv/bin/pytest tests/test_compose_g3_external_version_a.py -v
```

- [ ] **Step 3: Implement deterministic slot replacement**

```python
def replace_family_slots(
    ensemble_oof: pd.DataFrame,
    anchors: Mapping[str, pd.DataFrame],
    candidates: Mapping[str, pd.DataFrame],
    weights: Mapping[str, float],
) -> pd.DataFrame:
    result = ensemble_oof.copy()
    for family, candidate in candidates.items():
        anchor = anchors[family]
        aligned = aligned_predictions(candidate, anchor, result)
        result["prediction"] += float(weights[family]) * (
            aligned["candidate_prediction"] - aligned["anchor_prediction"]
        )
    capacity = result["target"].map(CAPACITY_BY_TARGET).to_numpy(dtype=float)
    result["prediction"] = np.clip(result["prediction"], 0.0, capacity)
    return result
```

Evaluate LGB-only, Cat-only, XGB-only, Cat+XGB, and conditionally all-three in the frozen order. Do not skip a failed single slot to promote a larger composition.

- [ ] **Step 4: Implement optional nested weights behind the fixed-slot gate**

Use only Cat `{0.55, 0.60, 0.65}`, XGB `{0.30, 0.35, 0.40}`, and LGB remainder in `[0, 0.10]`. Optimize on F1 for F2 and on F1+F2 for F3. Recompute the anchor on the same F2/F3 population.

- [ ] **Step 5: Add distribution and migration guards**

Write target×fold×year_month prediction-volume, predicted-CF quantiles, capacity clipping frequency, and upper-tail frequency. Reconcile actual-weighted FiCR migration to the direct FiCR delta within `1e-12`.

- [ ] **Step 6: Run composition, tests, and commit**

```bash
.venv/bin/pytest tests/test_compose_g3_external_version_a.py tests/test_evaluate_gbdt_routing_v7.py -v
.venv/bin/python compose_g3_external_version_a.py --evaluate
git add compose_g3_external_version_a.py tests/test_compose_g3_external_version_a.py
git commit -m "exp: compose G3 external family slots"
```

Expected: composition metrics, distribution audit, and decision JSON are written; no submission file exists.

---

### Task 8: Confirm, publish, and prepare information-gain submissions

**Files:**

- Modify: `report_results.py`
- Modify: `docs/dashboard_usage.md`
- Modify: `README.md`
- Create: `tests/test_g3_version_a_dashboard_scope.py`
- Generate: `configs/gbdt_g3_version_a_artifact_manifest.json`
- Generate: `reports/gbdt_g3_version_a_report_ko.md`

**Interfaces:**

- Consumes: all Version A metrics and decision artifacts.
- Produces: `write_submission_candidates`, verified manifest, report/dashboard section, and an authorized submission queue without automatic upload.

- [ ] **Step 1: Write failing report and submission-block tests**

```python
def test_dashboard_contains_g3_version_a_sections() -> None:
    text = Path("report_results.py").read_text()
    for token in (
        "G3 Version A",
        "source attribution",
        "family transfer",
        "fixed-slot composition",
        "information submission",
    ):
        assert token in text


def test_submit_generation_requires_final_authorization(tmp_path) -> None:
    decision = {"submission_authorized": False}
    with pytest.raises(PermissionError):
        write_submission_candidates(decision, tmp_path)
```

- [ ] **Step 2: Verify failure**

```bash
.venv/bin/pytest tests/test_g3_version_a_dashboard_scope.py -v
```

- [ ] **Step 3: Implement report and manifest publication**

The Korean report must contain:

1. V7 G3 confounding diagnosis
2. common/ECMWF atomic attribution
3. forward-selected interaction
4. Cat/XGB replay parity
5. component and fixed-slot family transfer
6. final nested composition
7. distribution/provenance/integrity status
8. information-gain submission questions

The manifest stores path, SHA-256, schema version, row count, and role for every required artifact. Validation fails on missing, stale, or untracked config inputs.

- [ ] **Step 4: Run at most two confirmatory fits for the winning composition**

```bash
.venv/bin/python train_g3_external_version_a.py --phase confirm --decision reports/analysis_runs/gbdt_g3_version_a_decision.json
.venv/bin/python compose_g3_external_version_a.py --confirm
```

Expected: zero fits when no composition passes; otherwise at most two confirmatory artifacts.

- [ ] **Step 5: Build the information queue only after authorization**

Queue order:

```text
1. Cat-only replacement
2. XGB-only replacement
3. Cat+XGB replacement
```

If only one family passes, queue only that family. Store each candidate's public question, local total/1-nMAE/FiCR delta, prediction lineage, and changed-target proof. Generate local test predictions first; create sample-submission-formatted CSV only when `submission_authorized=true`.

- [ ] **Step 6: Run the complete verification suite**

```bash
.venv/bin/pytest tests/test_g3_external_version_a.py tests/test_train_g3_external_version_a.py tests/test_evaluate_g3_external_version_a.py tests/test_compose_g3_external_version_a.py tests/test_g3_version_a_dashboard_scope.py -v
.venv/bin/pytest -q
.venv/bin/python report_results.py
git diff --check
```

Expected: all tests pass, dashboard rebuild succeeds, and `git diff --check` returns no output.

- [ ] **Step 7: Commit the closeout artifacts and documentation**

```bash
git add report_results.py docs/dashboard_usage.md README.md tests/test_g3_version_a_dashboard_scope.py configs/gbdt_g3_version_a_artifact_manifest.json reports/gbdt_g3_version_a_report_ko.md reports/analysis_runs/gbdt_g3_version_a_*.csv reports/analysis_runs/gbdt_g3_version_a_decision.json
git commit -m "docs: close out G3 external Version A"
```

Do not add model directories or local `test_predictions.parquet` unless the repository artifact policy explicitly changes.

---

## Review Checkpoints

1. **After Task 2:** verify that every candidate still contains both GFS and LDAPS and that atomic ECMWF blocks are disjoint.
2. **After Task 4:** review source attribution before opening the interaction or family transfer.
3. **After Task 6:** review Cat/XGB replay parity and fixed-slot deltas before composition.
4. **After Task 7:** review final nested evidence and distribution guards before confirmation or submission generation.

## Expected Run Budget

| Work package | New forecast runs |
|---|---:|
| LGB atomic | 5 |
| LGB selected interaction | 0~1 |
| Cat/XGB native replay | 2 |
| Cat/XGB transfer | 0~4 |
| confirmation | 0~2 |
| **Total** | **7~14** |

At three outer folds plus one final refit per run, the maximum is 42 outer-fold fits and 14 final refits. All fits are G3-only.
