# GBDT V9.1 Zero-Fit Attribution and Composition Repair Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 저장된 V3/C5/C6 OOF prediction만으로 external interaction, MOS, portfolio 효과를 분리하고 G2 FiCR regression을 줄이는 네 개의 고정 composition policy를 평가한다.

**Architecture:** Content-addressed artifact resolver가 V9 signed evidence와 raw OOF identity를 먼저 검증한다. 분석기는 C5 all-fold portfolio, C6-vs-C5 F3 increment, actual V9 prequential policy를 별도 contrast로 계산하고 FiCR migration과 inference-safe condition slice를 생성한다. Composer는 P0~P3을 primary catalog로 고정하고, G3 MOS-off는 selection-ineligible sensitivity S1으로만 계산한다. Closeout은 interaction 전이, MOS 전이, G2 repair의 세 판단 축을 독립적으로 기록한다.

**Tech Stack:** Python 3.12, pandas, NumPy, PyArrow, pytest, existing V9 portfolio/metric functions, self-contained HTML dashboard

## Global Constraints

- 기준 설계: `docs/superpowers/specs/2026-07-20-gbdt-v91-composition-repair-design.md`.
- 작업 root: `/config/workspace/SeaWind`.
- Forecast run, generation fit, MOS fit, learned detector fit budget는 모두 0이다.
- V9 portfolio contract hash는 `e817136912bea39f87bede4922013fe8f91b63a5128707b1ee791fd2843c4a71`다.
- C5 diagnostic manifest hash는 `d0f5fd4cfbc70988b7063cccccb7433fb66eae28151457493c848f74847793db`다.
- C6 lineage hash는 `cfbb553ab255e0909da4d638434d9568867f8bb920ea233d1b19f956b863bfbc`다.
- V9.1 contract hash는 `188f946e4eedcbf7a09793efaf30240aa296ef3a2af7ce0dcaf3a6ea3d8b716e`다.
- Portfolio row artifact SHA256는 `8a1c3f65ac33d0d730a732fe85348fc3376f03ac8d110f3c24021fae7266268b`, row count는 48,265다.
- 48,265행은 official filter 전 `rolling_3fold_v3_canonical_oof` 전체 validation population이며 unique key는 `(fold_id, target, forecast_kst_dtm)`다.
- C5 effect는 F1/F2/F3, C6-minus-C5 MOS effect는 F3에서만 계산한다. F1/F2의 C6 metric 생성은 무결성 실패다.
- Actual V9 external policy는 F1/F2 C5, F3 C6다.
- P0~P3 외 primary policy, cap 2%, additional lambda, month hard-code, learned gate는 금지한다. S1은 G3 F3 MOS-off의 post-hoc sensitivity이며 primary screen과 candidate ranking에 참여할 수 없다.
- P3는 G2 LGB-component delta를 ±1%C로 제한하며 G2 LGB slot 0.50 적용 후 effective portfolio cap은 ±0.5%C다.
- P0와 actual V9 prequential reconstruction parity가 모두 PASS하기 전 attribution과 P1~P3 계산을 금지한다.
- 공식 지표는 matched canonical rows를 합친 뒤 다시 계산한다. Fold score 평균은 selection에 사용하지 않는다.
- 모든 prediction은 portfolio reconstruction 후 `[0, capacity]`로 clip한다.
- V9.1 결과는 exploratory이며 final refit, test prediction, submission을 승인할 수 없다.
- KMA provenance state는 predictive result와 독립적으로 `HOLD_KMA_PROVENANCE`다.
- Raw parquet과 row-level diagnostics는 local artifact로 유지하고 bounded summary CSV/JSON/MD만 Git에 추가한다.
- 각 task는 RED → minimal GREEN → focused regression → task 파일만 commit 순서로 끝낸다.

---

## File Map

**Create:**

- `configs/gbdt_v91_contract.json` — source hashes, metrics, slices, screens, zero-fit budget.
- `configs/gbdt_v91_candidate_catalog.json` — P0~P3 exact formulas and ordering.
- `configs/gbdt_v91_artifact_manifest.json` — logical role, content hash, expected row/key/fold coverage.
- `gbdt_v91.py` — frozen contracts, artifact resolver, status and zero-fit guard.
- `audit_gbdt_v91.py` — signed evidence and raw artifact integrity audit.
- `analyze_gbdt_v91.py` — C5/C6 attribution, FiCR migration, condition slices.
- `compose_gbdt_v91.py` — P0~P3 deterministic portfolio composition and screen.
- `closeout_gbdt_v91.py` — three-axis state, signed closeout, detailed report inputs.
- `tests/test_gbdt_v91.py`
- `tests/test_audit_gbdt_v91.py`
- `tests/test_analyze_gbdt_v91.py`
- `tests/test_compose_gbdt_v91.py`
- `tests/test_closeout_gbdt_v91.py`
- `reports/gbdt_v91_composition_repair_report_ko.md` — execution after reader-facing report.

**Modify:**

- `report_results.py` — V9.1 dashboard loader and charts.
- `tests/test_gbdt_v9_dashboard_scope.py` — V9.1 source/report regression.
- `README.md`
- `docs/dashboard_usage.md`

**Generated at runtime:**

- `reports/analysis_runs/gbdt_v91_integrity_audit.json`
- `reports/analysis_runs/gbdt_v91_attribution_metrics.csv`
- `reports/analysis_runs/gbdt_v91_ficr_migration.csv`
- `reports/analysis_runs/gbdt_v91_condition_slices.csv`
- `reports/analysis_runs/gbdt_v91_composition_metrics.csv`
- `reports/analysis_runs/gbdt_v91_sensitivity_metrics.csv`
- `reports/analysis_runs/gbdt_v91_decision.json`
- `reports/analysis_runs/gbdt_v91_closeout.md`
- `reports/analysis_runs/gbdt_v91_closeout_manifest.json`
- `reports/analysis_runs/gbdt_v91_closeout_manifest.sha256`
- `reports/artifacts/gbdt_v91_composition_repair/row_diagnostics.parquet`

---

### Task 1: Freeze contracts and enforce zero-fit execution

**Files:**

- Create: `configs/gbdt_v91_contract.json`
- Create: `configs/gbdt_v91_candidate_catalog.json`
- Create: `configs/gbdt_v91_artifact_manifest.json`
- Create: `gbdt_v91.py`
- Create: `tests/test_gbdt_v91.py`

**Interfaces:**

- `V91Contract`, `V91Candidate`, `ArtifactIdentity`, `V91Status` frozen dataclasses.
- `canonical_sha256(payload: Mapping[str, Any]) -> str`.
- `load_v91_contract(path: Path) -> V91Contract`.
- `load_v91_catalog(path: Path, contract: V91Contract) -> tuple[V91Candidate, ...]`.
- `load_artifact_manifest(path: Path, contract: V91Contract) -> Mapping[str, ArtifactIdentity]`.
- `assert_zero_fit_module(module_path: Path) -> None`.
- `write_analysis_ledger(path: Path, event: Mapping[str, Any]) -> None`.

- [ ] **Step 1: Write failing contract and forbidden-action tests**

```python
def test_candidate_catalog_contains_only_p0_to_p3() -> None:
    catalog = load_v91_catalog(CATALOG_PATH, CONTRACT)
    assert [candidate.candidate_id for candidate in catalog] == ["P0", "P1", "P2", "P3"]
    assert catalog[1].g2_policy == "incumbent"
    assert catalog[2].g2_lambda == 0.25
    assert catalog[3].g2_policy == "cap_lgb_component_delta"
    assert catalog[3].g2_lgb_delta_cap_capacity == 0.01
    assert catalog[3].effective_portfolio_delta_cap_capacity == 0.005


@pytest.mark.parametrize("forbidden", ["lightgbm", "catboost", "xgboost", ".fit("])
def test_v91_modules_forbid_training_tokens(forbidden: str) -> None:
    for path in V91_MODULE_PATHS:
        assert forbidden not in path.read_text(encoding="utf-8").lower()
```

Also test exact source hashes, C6 partitions exactly `{F3}`, C5 partitions exactly `{F1,F2,F3}`, no test/submission path, all fit budgets zero, status enums exact, and unknown config keys rejected. Freeze and test:

- `row_universe.name=rolling_3fold_v3_canonical_oof`, filter-before count 48,265 and exact unique key;
- `condition_slice_reporting.minimum_rows=30`, `minimum_actual_mass_fraction=0.005`, and `eligible_for_routing=false`;
- the complete `c5_safe` routing gate;
- `mos_globally_harmful`과 `mos_target_scope_regression`의 F3-only thresholds 및 `combination=ANY`;
- `chronology_not_applicable.C6_MINUS_C5=[g2_2023_12]`;
- P3's LGB-component and effective portfolio cap fields.

- [ ] **Step 2: Run focused tests and confirm RED**

```bash
.venv/bin/pytest tests/test_gbdt_v91.py -q
```

Expected: missing module/config failures.

- [ ] **Step 3: Implement immutable configs and zero-fit guard**

The catalog stores exact formulas:

```json
[
  {"candidate_id": "P0", "g1_policy": "incumbent", "g2_policy": "incumbent", "g3_policy": "incumbent"},
  {"candidate_id": "P1", "g1_policy": "external_policy", "g2_policy": "incumbent", "g3_policy": "external_policy"},
  {"candidate_id": "P2", "g1_policy": "external_policy", "g2_policy": "shrink_lgb_component", "g2_lambda": 0.25, "g3_policy": "external_policy"},
  {
    "candidate_id": "P3",
    "g1_policy": "external_policy",
    "g2_policy": "cap_lgb_component_delta",
    "g2_lgb_delta_cap_capacity": 0.01,
    "effective_portfolio_delta_cap_capacity": 0.005,
    "g3_policy": "external_policy"
  }
]
```

`assert_zero_fit_module` parses imports and calls with `ast`; string matching is only a defense-in-depth test. The runtime refuses model output directories, `_submit.csv`, training ledgers and any analysis event with `event_type=fit_started`.

- [ ] **Step 4: Run tests and commit**

```bash
.venv/bin/pytest tests/test_gbdt_v91.py -q
git add configs/gbdt_v91_contract.json configs/gbdt_v91_candidate_catalog.json configs/gbdt_v91_artifact_manifest.json gbdt_v91.py tests/test_gbdt_v91.py
git commit -m "feat: freeze V9.1 zero-fit contracts"
```

---

### Task 2: Audit and resolve the frozen V9 artifacts

**Files:**

- Create: `audit_gbdt_v91.py`
- Create: `tests/test_audit_gbdt_v91.py`
- Generate: `reports/analysis_runs/gbdt_v91_integrity_audit.json`

**Interfaces:**

- `resolve_content_addressed_artifact(identity: ArtifactIdentity, roots: Sequence[Path]) -> Path`.
- `audit_prediction_partition(path: Path, expected_target: str, expected_fold: str) -> Mapping[str, Any]`.
- `audit_c5_c6_coverage(resolved: Mapping[str, Path]) -> Mapping[str, Any]`.
- `audit_portfolio_rows(path: Path, contract: V91Contract) -> Mapping[str, Any]`.
- `run_v91_integrity_audit(root: Path, contract_path: Path, manifest_path: Path) -> Mapping[str, Any]`.

- [ ] **Step 1: Write failing content-identity and chronology tests**

Create isolated fixture artifacts and assert:

```python
def test_c5_has_all_targets_on_all_folds_and_c6_has_f3_only(tmp_path: Path) -> None:
    result = run_fixture_audit(tmp_path)
    assert result["c5_partitions"] == ["F1", "F2", "F3"]
    assert result["c6_partitions"] == ["F3"]
    assert result["c6_f1_f2_metric_allowed"] is False


def test_resolver_rejects_same_filename_with_wrong_content(tmp_path: Path) -> None:
    wrong = tmp_path / "portfolio_rows.parquet"
    write_wrong_fixture(wrong)
    with pytest.raises(ArtifactIntegrityError, match="SHA256"):
        resolve_content_addressed_artifact(PORTFOLIO_IDENTITY, [tmp_path])
```

Also test wrong row count, duplicate `(target, fold_id, forecast_kst_dtm)`, missing canonical key, unexpected target/fold, symlink escape, NaN prediction, portfolio row count other than 48,265, contract/lineage hash mismatch and missing artifact. Add multi-match tests:

- zero match → `BLOCKED_MISSING`;
- one expected-hash match → use it;
- multiple expected-hash copies → choose the canonical checkout path and record all copies;
- conflicting hashes within one logical role's allowed patterns → `BLOCKED_AMBIGUOUS_ARTIFACT`.

Missing or ambiguous artifacts must never start a fit.

- [ ] **Step 2: Run focused tests and confirm RED**

```bash
.venv/bin/pytest tests/test_audit_gbdt_v91.py -q
```

Expected: missing audit module failures.

- [ ] **Step 3: Implement content-addressed resolution and signed audit**

Search only the checkout root and `.worktrees/gbdt-v7-sdd`, restricted by each logical role's `expected_basename` and `allowed_relative_patterns`. A physical path is accepted only after content hash, schema, row-key and partition validation. Record all matches and the canonical selected path, but never use the path as identity. Verify:

- portfolio rows SHA and count;
- canonical anchor and prequential row hashes;
- target/fold/timestamp exact joinability;
- V9 contract, C5 manifest and C6 lineage hashes;
- C5 prediction coverage on F1/F2/F3 for G1/G2/G3;
- C6 prediction coverage on F3 for G1/G2/G3 and absence of claimed C6 F1/F2 evidence;
- finite actual, capacity and prediction fields; positive capacity; official-row derivation parity;
- all-row count, official/nonofficial row counts and official-key hash;
- no test or submission artifact is read.

Write a canonical JSON report including every resolved SHA, row count, partition set, key hash and terminal audit state.

- [ ] **Step 4: Execute the audit and inspect the report**

```bash
.venv/bin/python audit_gbdt_v91.py \
  --root . \
  --contract configs/gbdt_v91_contract.json \
  --manifest configs/gbdt_v91_artifact_manifest.json \
  --output reports/analysis_runs/gbdt_v91_integrity_audit.json
.venv/bin/python -m json.tool reports/analysis_runs/gbdt_v91_integrity_audit.json >/dev/null
```

Expected: `integrity_state=PASS`, 48,265 portfolio rows, C5 partitions F1/F2/F3 and C6 partition F3 only. If not, stop the entire V9.1 execution as blocked.

- [ ] **Step 5: Run regression tests and commit**

```bash
.venv/bin/pytest tests/test_gbdt_v91.py tests/test_audit_gbdt_v91.py -q
git add audit_gbdt_v91.py tests/test_audit_gbdt_v91.py reports/analysis_runs/gbdt_v91_integrity_audit.json
git commit -m "feat: audit frozen V9.1 evidence"
```

---

### Task 3: Reconstruct attribution, FiCR migration and G2 loss conditions

**Files:**

- Create: `analyze_gbdt_v91.py`
- Create: `tests/test_analyze_gbdt_v91.py`
- Generate: `reports/analysis_runs/gbdt_v91_attribution_metrics.csv`
- Generate: `reports/analysis_runs/gbdt_v91_ficr_migration.csv`
- Generate: `reports/analysis_runs/gbdt_v91_condition_slices.csv`
- Generate: `reports/artifacts/gbdt_v91_composition_repair/row_diagnostics.parquet`

**Interfaces:**

- `canonical_ficr_classes(actual: ArrayLike, prediction: ArrayLike, capacity: ArrayLike) -> NDArray` — thin wrapper over `metrics_gbdt_v5.ficr_class`.
- `official_metrics(rows: DataFrame, prediction_col: str) -> Mapping[str, float]` — thin adapter over `metrics_gbdt_v5.summarize_official_metrics`.
- `reconstruct_lgb_slot_portfolio(rows: DataFrame, candidate_lgb_col: str) -> Series`.
- `assert_reconstruction_parity(reconstructed: DataFrame, expected: DataFrame, expected_prediction_hash: str) -> Mapping[str, Any]`.
- `build_named_contrasts(rows: DataFrame) -> DataFrame`.
- `ficr_migration(before: DataFrame, after: DataFrame, contrast: str) -> DataFrame`.
- `build_condition_slices(rows: DataFrame, history_rows: DataFrame) -> DataFrame`.

- [ ] **Step 1: Write failing metric and chronology unit tests**

Use tiny hand-computed fixtures for exact settlement classes and portfolio formulas.

```python
def test_ficr_migration_reconciles_direct_delta() -> None:
    migration = ficr_migration(BEFORE_FIXTURE, AFTER_FIXTURE, "fixture")
    direct = official_metrics(AFTER_FIXTURE, "prediction")[
        "official_ficr"
    ] - official_metrics(BEFORE_FIXTURE, "prediction")["official_ficr"]
    assert abs(migration["ficr_delta_contribution"].sum() - direct) <= 1e-12


def test_incremental_mos_contrast_contains_f3_only() -> None:
    contrasts = build_named_contrasts(V9_FIXTURE)
    mos = contrasts.query("contrast == 'C6_MINUS_C5'")
    assert set(mos.fold_id) == {"F3"}
```

Also test all nine `{4,3,0} × {4,3,0}` migration cells, final clipping, exact LGB weights G1=.20/G2=.50/G3=.05, lambda/cap order, pooled-row metric versus arithmetic fold mean, over/under correction directions, and F2 slice thresholds fitted from F1 only / F3 from F1+F2 only.

Import the canonical metric implementation rather than duplicating it. Add real-row and floating-boundary parity tests:

```python
def test_v91_ficr_matches_canonical_metric_on_real_rows() -> None:
    expected_rates = np.abs(REAL_PREDICTION - REAL_ACTUAL) / REAL_CAPACITY
    assert np.array_equal(
        canonical_ficr_classes(REAL_ACTUAL, REAL_PREDICTION, REAL_CAPACITY),
        ficr_class(expected_rates),
    )


@pytest.mark.parametrize(
    ("rate", "expected"),
    [
        (0.06, 4),
        (np.nextafter(0.06, np.inf), 3),
        (0.08, 3),
        (np.nextafter(0.08, np.inf), 0),
    ],
)
def test_ficr_boundaries_match_canonical(rate: float, expected: int) -> None:
    assert int(ficr_class(np.array([rate]))[0]) == expected
```

Also verify `actual == 0.10 * capacity` is included in official rows. Reconstruction tests require exact keys, prediction hash, metric parity, clipping-count parity and `max_abs_prediction_delta <= 1e-12` for both P0 and the stored prequential policy.

- [ ] **Step 2: Run focused tests and confirm RED**

```bash
.venv/bin/pytest tests/test_analyze_gbdt_v91.py -q
```

- [ ] **Step 3: Implement the three non-overlapping attribution contrasts**

First reconstruct and validate:

1. P0 against the stored V3 portfolio and expected anchor row hash;
2. `[F1/F2=C5, F3=C6]` against stored V9 candidate rows and expected prequential row hash.

Both must return `PASS`; otherwise emit `BLOCKED_RECONSTRUCTION_PARITY` and stop. Then build row-aligned portfolio predictions and compute:

1. `C5_MINUS_V3` on F1/F2/F3;
2. `C6_MINUS_C5` on F3 only;
3. `PREQUENTIAL_MINUS_V3`, where F1/F2 use C5 and F3 uses C6.

For each contrast write Total, `1-nMAE`, FiCR and deltas by fold, target, year-month and inherited hard cohort. Pooled metrics concatenate matched rows and recompute the official formula. Fold-delta means are descriptive-only fields named `descriptive_mean_fold_delta`.

- [ ] **Step 4: Implement actual-weighted migration and inference-safe condition slices**

The migration output must contain the nine class pairs with row count, actual generation, settlement numerator delta, FiCR contribution, correction magnitude P50/P90 and correction direction mass. Highlight G2 2023-12 loss/recovery mass:

- harmful: `4→3`, `4→0`, `3→0`;
- beneficial: `3→4`, `0→3`, `0→4`.

For G2 2023-12, summarize the above by frozen correction magnitude, predicted CF, hour, wind, direction, disagreement, C6-minus-C5 MOS delta, availability and lead categories. Actual and error class may be outcome columns but cannot define an inference condition. Require at least 30 rows and 0.5% of parent official actual mass; otherwise label the slice `DESCRIPTIVE_LOW_SUPPORT`. Condition slices are never eligible for routing. Store row-level diagnostics locally in Parquet; do not stage that Parquet in Git.

- [ ] **Step 5: Run analysis and verify reconciliation**

```bash
.venv/bin/python analyze_gbdt_v91.py \
  --root . \
  --contract configs/gbdt_v91_contract.json \
  --audit reports/analysis_runs/gbdt_v91_integrity_audit.json \
  --output-dir reports/analysis_runs \
  --artifact-dir reports/artifacts/gbdt_v91_composition_repair
.venv/bin/pytest tests/test_analyze_gbdt_v91.py -q
```

Inspect that both reconstruction parity gates PASS, `C6_MINUS_C5` contains no F1/F2 row, and every migration group reconciles within `1e-12`.

- [ ] **Step 6: Commit bounded analysis code and summaries**

```bash
git add analyze_gbdt_v91.py tests/test_analyze_gbdt_v91.py \
  reports/analysis_runs/gbdt_v91_attribution_metrics.csv \
  reports/analysis_runs/gbdt_v91_ficr_migration.csv \
  reports/analysis_runs/gbdt_v91_condition_slices.csv
git commit -m "feat: attribute V9 interaction and MOS effects"
```

---

### Task 4: Compose and screen the four frozen repair policies

**Files:**

- Create: `compose_gbdt_v91.py`
- Create: `tests/test_compose_gbdt_v91.py`
- Generate: `reports/analysis_runs/gbdt_v91_composition_metrics.csv`
- Generate: `reports/analysis_runs/gbdt_v91_sensitivity_metrics.csv`
- Generate: `reports/analysis_runs/gbdt_v91_decision.json`

**Interfaces:**

- `external_policy_lgb(rows: DataFrame) -> Series`.
- `compose_candidate(rows: DataFrame, candidate: V91Candidate) -> Series`.
- `evaluate_composition_catalog(rows: DataFrame, catalog: Sequence[V91Candidate]) -> DataFrame`.
- `apply_exploratory_screen(metrics: DataFrame, contract: V91Contract) -> Mapping[str, Any]`.
- `recommend_v92_transfer(attribution: DataFrame, composition: DataFrame) -> str`.

- [ ] **Step 1: Write failing exact-composition tests**

```python
def test_external_policy_uses_c5_on_f1_f2_and_c6_on_f3() -> None:
    prediction = external_policy_lgb(POLICY_FIXTURE)
    assert prediction.loc[POLICY_FIXTURE.fold_id.isin(["F1", "F2"])].equals(
        POLICY_FIXTURE.loc[POLICY_FIXTURE.fold_id.isin(["F1", "F2"]), "c5_lgb"]
    )
    assert prediction.loc[POLICY_FIXTURE.fold_id.eq("F3")].equals(
        POLICY_FIXTURE.loc[POLICY_FIXTURE.fold_id.eq("F3"), "c6_lgb"]
    )


def test_p2_and_p3_modify_g2_lgb_delta_before_slot_weight_and_clip() -> None:
    p2 = compose_candidate(POLICY_FIXTURE, P2)
    p3 = compose_candidate(POLICY_FIXTURE, P3)
    assert_series_equal(p2, HAND_COMPUTED_P2)
    assert_series_equal(p3, HAND_COMPUTED_P3)
```

Also assert P1 leaves every G2 prediction exactly equal to P0, P2 applies exactly 25%, and P3 clips the G2 LGB-component delta at exactly 1% capacity before the 0.50 slot weight. Verify P3's effective portfolio delta is bounded by 0.5% capacity, G1/G3 use the full external policy, all predictions remain within capacity, and no fifth candidate can enter the evaluation.

- [ ] **Step 2: Run focused tests and confirm RED**

```bash
.venv/bin/pytest tests/test_compose_gbdt_v91.py -q
```

- [ ] **Step 3: Implement deterministic P0-P3 composition**

Apply each policy to the identical 48,265 canonical rows. Write metrics for F1, F2, F3, pooled F2+F3, target, target×fold, target pooled confirmatory, year-month and hard cohort. Every result row must include `candidate_id`, `fold_id`, `target`, `external_lgb_source`, and `policy_lineage`; `external_lgb_source` is C5 on F1/F2 and C6 on F3. Recalculate the official metric from pooled rows. Include prediction volume, clipping count, maximum correction and G2 2023-12 migration summaries.

After the primary catalog is fully evaluated, compute S1 with G1/G2 equal to the prequential external policy and G3 F3 reverted from C6 to C5. Store it in the separate sensitivity CSV with `selection_eligible=false` and `state=EXPLORATORY_NEXT_LINEAGE`. S1 cannot change P0~P3 screening or the selected primary candidate.

The exploratory screen uses the already frozen thresholds and may emit only:

- `EXPLORATORY_REPAIR_SURVIVOR`;
- `EXPLORATORY_REPAIR_REJECTED`;
- `BLOCKED_INTEGRITY`;
- `BLOCKED_RECONSTRUCTION_PARITY`.

It must not emit `PROMOTED`, create a test prediction or create `_submit.csv`.

- [ ] **Step 4: Implement three-axis deterministic V9.2 routing**

Use the frozen gates without inventing a cross-period contrast. In particular C6-minus-C5 is F3-only, so `g2_2023_12` is explicitly not applicable to that contrast.

Freeze three independent outputs:

1. `interaction_transfer_state`: use C5 target×fold direction and pooled evidence to identify stable and unstable targets.
2. `mos_transfer_state`: use C6-minus-C5 F3 global and target results; apply the `ANY` global-harm and target-regression guards.
3. `g2_repair_state`: screen P1~P3 with the frozen primary screen. P2/P3 failing the G2 2023-12 guard cannot preserve G2 external correction; P1 may survive by excluding it.

The final recommendation is a structured exploratory transfer statement, not a single model promotion. Store the selected primary candidate, every rejected candidate and failed guard, the chronology-not-applicable map, stable/unstable interaction targets, and MOS safe/regressed targets.

- [ ] **Step 5: Run composition and inspect exact candidate count**

```bash
.venv/bin/python compose_gbdt_v91.py \
  --contract configs/gbdt_v91_contract.json \
  --catalog configs/gbdt_v91_candidate_catalog.json \
  --audit reports/analysis_runs/gbdt_v91_integrity_audit.json \
  --attribution reports/analysis_runs/gbdt_v91_attribution_metrics.csv \
  --row-diagnostics reports/artifacts/gbdt_v91_composition_repair/row_diagnostics.parquet \
  --metrics-output reports/analysis_runs/gbdt_v91_composition_metrics.csv \
  --decision-output reports/analysis_runs/gbdt_v91_decision.json \
  --sensitivity-output reports/analysis_runs/gbdt_v91_sensitivity_metrics.csv
.venv/bin/pytest tests/test_compose_gbdt_v91.py -q
```

Expected: four primary candidate IDs exactly; S1 exists only in the separate sensitivity artifact and is selection-ineligible. Source lineage is explicit on every row; no model fit; no test prediction; no submission file. Report labels must use `prequential external policy`; `C6 all-fold result` and `C6 F2 result` are forbidden.

- [ ] **Step 6: Commit composition evidence**

```bash
git add compose_gbdt_v91.py tests/test_compose_gbdt_v91.py \
  reports/analysis_runs/gbdt_v91_composition_metrics.csv \
  reports/analysis_runs/gbdt_v91_decision.json
git commit -m "feat: evaluate V9.1 fixed composition repairs"
```

---

### Task 5: Close out V9.1 and publish the report/dashboard evidence

**Files:**

- Create: `closeout_gbdt_v91.py`
- Create: `tests/test_closeout_gbdt_v91.py`
- Create after execution: `reports/gbdt_v91_composition_repair_report_ko.md`
- Modify: `report_results.py`
- Modify: `tests/test_gbdt_v9_dashboard_scope.py`
- Modify: `README.md`
- Modify: `docs/dashboard_usage.md`
- Generate: `reports/analysis_runs/gbdt_v91_closeout.md`
- Generate: `reports/analysis_runs/gbdt_v91_closeout_manifest.json`
- Generate: `reports/analysis_runs/gbdt_v91_closeout_manifest.sha256`

**Interfaces:**

- `build_v91_closeout(audit: Mapping, attribution: DataFrame, composition: DataFrame, decision: Mapping) -> Mapping`.
- `render_v91_markdown(closeout: Mapping, output: Path) -> None`.
- `build_v91_dashboard_payload(...) -> Mapping[str, Any]`.
- `validate_v91_closeout_manifest(path: Path) -> None`.

- [ ] **Step 1: Write failing closeout and dashboard tests**

Test:

- three independent states are always present;
- `operational_state=PASS_ZERO_FIT_BUDGET` requires zero forecast/generation/MOS/detector fits;
- provenance is always `HOLD_KMA_PROVENANCE` until a separate provenance approval artifact exists;
- lifecycle is `ANALYSIS_COMPLETE_EXPLORATORY_ONLY` and never promotion-ready;
- every CSV/JSON/MD cited by the report exists and matches its manifest SHA;
- the manifest excludes its own hash and the `.sha256` sidecar equals the computed manifest-file hash;
- dashboard source is the physical Markdown/CSV evidence, not hard-coded result prose;
- charts expose named C5/V3, C6/C5 F3, P0-P3, target×fold, FiCR migration, G2 correction-magnitude and S1 sensitivity series;
- V9.1 loader does not require or expose a submission path;
- README and dashboard docs link the run ID `gbdt_v91_composition_repair`.

- [ ] **Step 2: Run focused tests and confirm RED**

```bash
.venv/bin/pytest tests/test_closeout_gbdt_v91.py tests/test_gbdt_v9_dashboard_scope.py -q
```

- [ ] **Step 3: Implement closeout, Korean report and signed manifest**

The report must lead with:

1. what V9.1 tested and why it was zero-fit;
2. the C5-all-fold / C6-F3-only chronology warning;
3. attribution result: C5 interaction, incremental F3 MOS and actual prequential policy;
4. G2 2023-12 actual-weighted FiCR loss/recovery migration;
5. P0-P3 results, failed guards and selection-ineligible S1 sensitivity;
6. the three independent V9.2 decision axes and transfer recommendation;
7. the exploratory-only and KMA-provenance limitations.

The manifest contains input/output SHA256, row/key hashes, candidate catalog hash, config hash, fit counters and the three status axes. It must not contain its own SHA. Write the manifest file's hash to `gbdt_v91_closeout_manifest.sha256`; the Markdown report cites the manifest path and run ID, not that hash. Raw row diagnostics remain local and are referenced by hash without being added to Git.

- [ ] **Step 4: Add source-backed dashboard views**

Add the V9.1 run card and charts to `report_results.py` using the generated CSV/JSON and Markdown report. At minimum show:

- a three-contrast score/FiCR delta chart;
- P0-P3 pooled, per-fold and target×fold deltas;
- G2 2023-12 harmful versus recovered FiCR mass;
- correction magnitude versus FiCR migration loss;
- the three-axis status and V9.2 recommendation.
- S1 G3 MOS-off sensitivity with an explicit `selection-ineligible` label.

No numeric result should be embedded only in HTML source. If an artifact is absent, show `artifact unavailable` instead of silently substituting hard-coded values.

- [ ] **Step 5: Execute closeout and run focused verification**

```bash
.venv/bin/python closeout_gbdt_v91.py \
  --audit reports/analysis_runs/gbdt_v91_integrity_audit.json \
  --attribution reports/analysis_runs/gbdt_v91_attribution_metrics.csv \
  --migration reports/analysis_runs/gbdt_v91_ficr_migration.csv \
  --conditions reports/analysis_runs/gbdt_v91_condition_slices.csv \
  --composition reports/analysis_runs/gbdt_v91_composition_metrics.csv \
  --decision reports/analysis_runs/gbdt_v91_decision.json \
  --report reports/gbdt_v91_composition_repair_report_ko.md \
  --closeout reports/analysis_runs/gbdt_v91_closeout.md \
  --manifest reports/analysis_runs/gbdt_v91_closeout_manifest.json \
  --manifest-sha256 reports/analysis_runs/gbdt_v91_closeout_manifest.sha256
.venv/bin/pytest tests/test_closeout_gbdt_v91.py tests/test_gbdt_v9_dashboard_scope.py -q
```

- [ ] **Step 6: Run full integrity and size verification**

```bash
.venv/bin/pytest \
  tests/test_gbdt_v91.py \
  tests/test_audit_gbdt_v91.py \
  tests/test_analyze_gbdt_v91.py \
  tests/test_compose_gbdt_v91.py \
  tests/test_closeout_gbdt_v91.py \
  tests/test_gbdt_v9_dashboard_scope.py -q
git diff --check
find reports -type f -size +25M -print
git status --short
```

Expected: tests PASS, no whitespace errors, no new file above 25 MiB intended for Git, and no `_submit.csv` or test prediction generated by V9.1.

- [ ] **Step 7: Commit documentation and dashboard integration**

```bash
git add closeout_gbdt_v91.py tests/test_closeout_gbdt_v91.py \
  report_results.py tests/test_gbdt_v9_dashboard_scope.py README.md docs/dashboard_usage.md \
  reports/gbdt_v91_composition_repair_report_ko.md \
  reports/analysis_runs/gbdt_v91_closeout.md \
  reports/analysis_runs/gbdt_v91_closeout_manifest.json \
  reports/analysis_runs/gbdt_v91_closeout_manifest.sha256
git commit -m "docs: publish V9.1 composition repair evidence"
```

---

## Phase and Run Budget Summary

| Phase | Purpose | Forecast runs | Model fits | Deterministic executions |
|---|---|---:|---:|---:|
| Phase 0 | Freeze config/catalog and audit V9 identities | 0 | 0 | 2 |
| Phase 1 | Reconstruct C5/C6 attribution | 0 | 0 | 1 |
| Phase 2 | FiCR migration and G2 condition diagnosis | 0 | 0 | included in Phase 1 analyzer |
| Phase 3 | Compose and screen P0-P3; compute S1 diagnostic sensitivity | 0 | 0 | 1 |
| Phase 4 | Closeout, report and dashboard | 0 | 0 | 1 |
| **Total** |  | **0** | **0** | **5 scripts** |

`Deterministic executions` are artifact audit/analysis/rendering commands, not forecast runs. P0-P3 and S1 are prediction compositions over the same stored OOF rows and incur no training fit; only P0-P3 are selection eligible.

## Execution Decision Boundary

After Phase 4, do not automatically start V9.2. Use `gbdt_v91_decision.json` to freeze the three independent decision axes and one primary repair candidate without treating the result as promotion evidence. Learned gating, G1 official-only retraining, G3 MOS-scoped transfer and KMA-free ablation require new designs and new user authorization.
