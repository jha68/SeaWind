# GBDT V9 Feature-Level Multi-NWP Fusion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Cutoff-safe KMA·GEFS·ECMWF feature blocks를 기존 GFS+LDAPS LightGBM direct forecast에 누적 결합하고, standalone OOF 및 고정 V3 LightGBM 슬롯 교체 모두에서 재현 가능한 개선인지 검증한다.

**Architecture:** V3 native LightGBM을 새 assembly path에서 먼저 replay하고 official-only fit-row control로 training surface를 F1에서 동결한다. 이후 KMA → GEFS → G3 ECMWF → multi-source interaction을 누적 후보로 학습하며, F2/F3 접근 권한을 forward catalog로 제한한다. MOS는 C4/C5가 사전 gate를 통과할 때만 별도 nested lineage로 열고, 최종 성공 여부는 CatBoost·XGBoost와 V3 슬롯 weight를 그대로 둔 portfolio prediction으로 판정한다.

**Tech Stack:** Python 3.12, pandas, NumPy, LightGBM, scikit-learn, pytest, 기존 V3 rolling OOF/weighting/metric pipeline, V6/V7 cutoff-safe external source artifacts

## Global Constraints

- 기준 설계: `docs/superpowers/specs/2026-07-19-gbdt-v9-feature-level-multi-nwp-fusion-design.md`.
- 작업 디렉터리: `/config/workspace/SeaWind/.worktrees/gbdt-v7-sdd`.
- Python과 pytest는 `.venv/bin/python`, `.venv/bin/pytest`를 사용하고 LightGBM 실행에는 `LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib`를 지정한다.
- OOF schema는 `rolling_3fold_v3_frozen`, native LGB 기준선은 `lgb_spatial_l1_mixed_a225_b025_v3`, full portfolio 기준선은 `gbdt_weighted_ensemble_v3`다.
- C0~C6은 발전량을 직접 예측한다. Residual target, learned mixture, CatBoost/XGBoost 재학습, alpha/beta sweep은 V9 core에 넣지 않는다.
- 운영일 `D`의 모든 dynamic external value는 `availability_kst_dtm < D-1 14:00 Asia/Seoul`을 만족해야 한다. Equal/after cutoff, later-issue substitution, Open-Meteo, target-time SCADA, actual-derived inference feature는 실패다.
- Missing cutoff-safe source는 NaN으로 유지한다. 0 대체 또는 이후 issue 대체는 금지한다.
- KMA ≤96, GEFS ≤48, G3 ECMWF deterministic ≤36, interaction ≤64, MOS model columns exactly 6이다.
- F1은 discovery, F2는 F1에서 고른 단일 policy의 first validation, F3는 pooled F1+F2에서 동결한 단일 policy의 accept/reject다. F3 결과를 읽은 뒤 schema, block, surface, hyperparameter, cap, threshold를 바꾸지 않는다.
- Candidate 간 bundle은 deep-copy 또는 immutable merge로 격리한다. Build 순서가 schema hash나 값을 바꾸면 실패다.
- Fold delta 평균은 selection metric으로 쓰지 않는다. Canonical row를 합친 뒤 official metric을 다시 계산한다.
- 최종 portfolio는 V3 Cat/XGB prediction 및 모든 기존 weight를 유지하고 LGB slot prediction만 교체한다. Weight 재탐색과 implicit renormalization은 금지한다.
- 최대 예산은 artifact run 8개, generation LightGBM outer fit 72회, pre-promotion MOS auxiliary fit 12회다. Final refit은 promotion/provenance gate 전에는 실행하지 않는다.
- Large model과 row-level parquet는 local artifact로 유지하고 Git에 추가하지 않는다. 기존 untracked artifacts와 사용자 변경은 건드리지 않는다.
- 각 task는 RED → minimal GREEN → focused regression → 해당 task 파일만 commit 순서로 끝낸다.

---

## File Map

**Create:**

- `configs/gbdt_v9_contract.json` — folds, cutoff, training surface, metric, gates, budgets, closure states.
- `configs/gbdt_v9_candidate_catalog.json` — C0~C6 cumulative blocks and frozen run IDs.
- `configs/gbdt_v9_feature_manifest.json` — Phase 0에서 label-blind하게 생성하는 self-hashed ordered schema.
- `configs/gbdt_v9_mos_contract.json` — six MOS columns, target, features, chronology, model parameters.
- `configs/gbdt_v9_portfolio_contract.json` — frozen component artifacts and target-specific slot weights.
- `gbdt_v9.py` — immutable contracts, catalog parsing, canonical hashes, stage-access rules.
- `audit_gbdt_v9_sources.py` — point-in-time source audit and feature inventory generation.
- `features_gbdt_v9.py` — compact KMA/GEFS/ECMWF/interaction blocks and immutable cumulative bundles.
- `train_gbdt_v9.py` — C0~C5 direct-forecast outer-fold trainer and strict artifact signatures.
- `evaluate_gbdt_v9.py` — surface decision, pooled metrics, FiCR migration, forward selection.
- `mos_gbdt_v9.py` — conditional nested/prequential MOS builder and C6 augmentation.
- `compose_gbdt_v9.py` — fixed V3 LGB-slot replacement and portfolio evaluation.
- `confirm_gbdt_v9.py` — one frozen perturbation and HOLD thresholds.
- `closeout_gbdt_v9.py` — terminal state, provenance gate, closeout report, submission authorization.
- `tests/test_gbdt_v9.py`
- `tests/test_audit_gbdt_v9_sources.py`
- `tests/test_features_gbdt_v9.py`
- `tests/test_train_gbdt_v9.py`
- `tests/test_evaluate_gbdt_v9.py`
- `tests/test_mos_gbdt_v9.py`
- `tests/test_compose_gbdt_v9.py`
- `tests/test_closeout_gbdt_v9.py`
- `tests/test_gbdt_v9_dashboard_scope.py`

**Modify:**

- `report_results.py` — V9 lifecycle, score, migration, portfolio, terminal state section.
- `README.md` — V9 design/plan/report links and current state.
- `docs/dashboard_usage.md` — V9 artifact source and missing-artifact behavior.
- `scripts/colab_train.py` — explicit V9 phase commands after local tests pass.

**Generated at runtime:**

- `reports/analysis_runs/gbdt_v9_integrity_audit.json`
- `reports/analysis_runs/gbdt_v9_source_inventory.csv`
- `reports/analysis_runs/gbdt_v9_feature_inventory.csv`
- `reports/analysis_runs/gbdt_v9_surface_decision.json`
- `reports/analysis_runs/gbdt_v9_standalone_metrics.csv`
- `reports/analysis_runs/gbdt_v9_ficr_migration.csv`
- `reports/analysis_runs/gbdt_v9_forward_selection.json`
- `reports/analysis_runs/gbdt_v9_portfolio_metrics.csv`
- `reports/analysis_runs/gbdt_v9_confirmation.json`
- `reports/analysis_runs/gbdt_v9_closeout.md`
- `reports/artifacts/gbdt_v9_*/`

---

### Task 1: Freeze V9 contracts, catalog, and stage-access semantics

**Files:**

- Create: `configs/gbdt_v9_contract.json`
- Create: `configs/gbdt_v9_candidate_catalog.json`
- Create: `configs/gbdt_v9_mos_contract.json`
- Create: `configs/gbdt_v9_portfolio_contract.json`
- Create: `gbdt_v9.py`
- Create: `tests/test_gbdt_v9.py`

**Interfaces:**

- `V9Contract`, `V9Candidate`, `V9Catalog`, `StageAccess` frozen dataclasses.
- `canonical_sha256(payload) -> str`.
- `load_v9_contract(path) -> V9Contract`.
- `load_v9_catalog(path, contract) -> V9Catalog`.
- `allowed_metric_partitions(stage, selection) -> frozenset[tuple[str, str]]`.
- `assert_stage_access(candidate_id, fold_id, allowed) -> None`.

- [ ] **Step 1: Write failing contract and catalog tests**

```python
def test_catalog_freezes_exact_cumulative_candidates() -> None:
    contract = load_v9_contract(Path("configs/gbdt_v9_contract.json"))
    catalog = load_v9_catalog(Path("configs/gbdt_v9_candidate_catalog.json"), contract)
    assert [c.run_id for c in catalog.candidates] == [
        "v9_lgb_native_replay",
        "v9_lgb_official_only_control",
        "v9_lgb_kma_compact",
        "v9_lgb_kma_gefs",
        "v9_lgb_full_source",
        "v9_lgb_full_interaction",
        "v9_lgb_full_mos",
    ]
    assert catalog.by_id("v9_lgb_kma_gefs").blocks == ("kma_compact", "gefs")
    assert catalog.by_id("v9_lgb_full_source").target_blocks["kpx_group_3"] == (
        "kma_compact", "gefs", "ecmwf_det"
    )
    assert "ecmwf_det" not in catalog.by_id("v9_lgb_full_source").target_blocks["kpx_group_1"]
```

Also test self-hash rejection, exact thresholds, exact run budget, C6 conditional status, forbidden Open-Meteo token, closure-state exclusivity, and that F3 access is denied for every unselected candidate.

- [ ] **Step 2: Run focused tests and confirm RED**

Run:

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_gbdt_v9.py -q
```

Expected: import/config failure because V9 modules and configs do not exist.

- [ ] **Step 3: Implement immutable loaders and frozen values**

Freeze in `gbdt_v9_contract.json`:

```json
{
  "fold_schema": "rolling_3fold_v3_frozen",
  "cutoff": {"timezone": "Asia/Seoul", "operational_hour": 14, "day_offset": -1, "strict": true},
  "surface_gate": {"total_min": 0.0003, "ficr_min": 0.0, "one_minus_nmae_min": -0.0003, "worst_target_min": -0.001, "volume_abs_max": 0.05},
  "standalone_gate": {"f2_total_min": 0.0, "f3_total_min": 0.0, "pooled_total_min": 0.0005, "pooled_ficr_alternative_min": 0.001, "per_fold_ficr_min": -0.0006, "worst_target_min": -0.001, "volume_abs_max": 0.05},
  "portfolio_gate": {"f2_total_min": 0.0, "f3_total_min": 0.0, "pooled_total_min": 0.0003, "pooled_ficr_min": 0.0, "worst_target_min": -0.0005, "worst_hard_cohort_min": -0.001, "volume_abs_max": 0.05},
  "confirmation_hold": {"portfolio_total_max": -0.0002, "ficr_max": -0.0004, "worst_hard_cohort_max": -0.001},
  "feature_caps": {"kma_compact": 96, "gefs": 48, "ecmwf_det": 36, "interaction": 64, "mos": 6},
  "budgets": {"artifact_runs": 8, "generation_outer_fits": 72, "mos_auxiliary_prepromotion_fits": 12}
}
```

Use canonical JSON excluding the `config_sha256` field to validate each config. Reject unknown keys in threshold and candidate objects so a misspelled guard cannot silently default.

- [ ] **Step 4: Implement stage access as a fail-closed API**

`allowed_metric_partitions` returns all F1 candidate partitions, only the F1-selected candidate for F2, and only the pooled-F1+F2-selected candidate for F3. It must not accept file paths from callers; artifact resolution is performed from catalog run IDs to prevent bypass.

- [ ] **Step 5: Run focused tests and confirm GREEN**

Run the Task 1 command; expected all tests pass.

- [ ] **Step 6: Commit Task 1**

```bash
git add configs/gbdt_v9_contract.json configs/gbdt_v9_candidate_catalog.json configs/gbdt_v9_mos_contract.json configs/gbdt_v9_portfolio_contract.json gbdt_v9.py tests/test_gbdt_v9.py
git commit -m "feat: freeze V9 fusion contracts"
```

---

### Task 2: Implement teacher-blind point-in-time source audit

**Files:**

- Create: `audit_gbdt_v9_sources.py`
- Create: `tests/test_audit_gbdt_v9_sources.py`
- Generate after GREEN: `configs/gbdt_v9_feature_manifest.json`
- Generate after GREEN: `reports/analysis_runs/gbdt_v9_integrity_audit.json`
- Generate after GREEN: `reports/analysis_runs/gbdt_v9_source_inventory.csv`
- Generate after GREEN: `reports/analysis_runs/gbdt_v9_feature_inventory.csv`

**Interfaces:**

- Consumes `configs/gbdt_v6_external_data_contract.json`, V6 external inventories/audits, V9 contracts, external wide headers only.
- `operational_cutoff(forecast_kst_dtm) -> pd.Timestamp`.
- `audit_issue_availability(frame, source_id, contract) -> pd.DataFrame`.
- `build_source_inventory(root, contract) -> pd.DataFrame`.
- `build_feature_manifest(root, inventory, contract, catalog) -> dict`.
- `run_phase0(root, output_dir) -> dict`.

- [ ] **Step 1: Write failing cutoff, metadata, and source-scope tests**

```python
@pytest.mark.parametrize(
    ("availability", "accepted"),
    [
        ("2025-01-12 13:59:59+09:00", True),
        ("2025-01-12 14:00:00+09:00", False),
        ("2025-01-12 14:00:01+09:00", False),
    ],
)
def test_strict_cutoff_boundary(availability: str, accepted: bool) -> None:
    row = point_in_time_row(
        target_time="2025-01-13 10:00:00+09:00",
        operational_day="2025-01-13",
        availability=availability,
    )
    assert row_is_eligible(row) is accepted
```

Also test issue/valid/availability/target fields remain distinct, duplicate conflicts fail, later-issue fallback fails, Open-Meteo strings fail, forbidden metadata never enters the manifest, ECMWF is model-eligible only for G3, and the audit module has no import or read path to train labels/OOF artifacts.

- [ ] **Step 2: Run focused tests and confirm RED**

```bash
.venv/bin/pytest tests/test_audit_gbdt_v9_sources.py -q
```

Expected: missing-module failures.

- [ ] **Step 3: Implement source inventory validation**

For each source, reconcile wide path, inventory path, audit path, availability evidence, expected date range, duplicate keys, finite coverage, strict cutoff margin, and allowed target scope. Record exactly:

```text
source_id, source_family, target, wide_path, row_count, unique_hours,
first_target_time, last_target_time, eligible_rows, missing_rows,
minimum_cutoff_margin_seconds, availability_evidence, provenance_state,
model_scope_state, exclusion_reason
```

The function reads only source files and `open/sample_submission.csv` timestamps. It does not load target columns, actuals, predictions, or metrics.

- [ ] **Step 4: Implement the self-hashed ordered manifest**

Manifest entries contain `feature`, `dtype`, `block_id`, `target_scope`, `source_lineage`, `is_quality_flag`, and `forbidden_reason`. Candidate model schemas may use only entries with empty `forbidden_reason`. Ordering is `native columns` followed by catalog block order and then lexical feature order within a block.

- [ ] **Step 5: Run Phase 0 and freeze its hash before any candidate metric**

```bash
.venv/bin/python audit_gbdt_v9_sources.py --root . --write-config configs/gbdt_v9_feature_manifest.json --report-dir reports/analysis_runs
```

Expected: `status=PASS`, no target/actual file access, and the three Phase 0 reports plus feature manifest are written atomically.

- [ ] **Step 6: Run focused tests and commit**

```bash
.venv/bin/pytest tests/test_audit_gbdt_v9_sources.py -q
git add audit_gbdt_v9_sources.py tests/test_audit_gbdt_v9_sources.py configs/gbdt_v9_feature_manifest.json reports/analysis_runs/gbdt_v9_integrity_audit.json reports/analysis_runs/gbdt_v9_source_inventory.csv reports/analysis_runs/gbdt_v9_feature_inventory.csv
git commit -m "feat: audit V9 external sources"
```

---

### Task 3: Build compact cumulative external feature bundles

**Files:**

- Create: `features_gbdt_v9.py`
- Create: `tests/test_features_gbdt_v9.py`
- Create: `configs/gbdt_v9_final_feature_schema.json`

**Interfaces:**

- Reuses: `features_gbdt_v2.build_feature_bundle`, V6 safe joins, V7 lineage validation.
- `V9FeatureBlock(train, test, lineage, metadata)` frozen dataclass.
- `build_kma_compact(base_bundle, source_frame, target, manifest) -> V9FeatureBlock`.
- `build_gefs_compact(base_bundle, source_frame, target, manifest) -> V9FeatureBlock`.
- `build_ecmwf_det_compact(base_bundle, source_frame, target, manifest) -> V9FeatureBlock`.
- `build_multisource_interactions(native_frame, source_blocks, target, manifest) -> V9FeatureBlock`.
- `build_v9_bundle(base_bundle, candidate, source_frames, manifest) -> FeatureBundle`.
- `write_v9_final_feature_schema(bundles, source_manifest, output_path) -> dict`.

- [ ] **Step 1: Write failing atomic-block tests**

Test exact ordered keys, train/test dtype parity, feature cap, source lineage, native NaN preservation, no forbidden metadata, and G1/G2 ECMWF rejection. KMA tests must cover Samsu/Cheoram U/V, direction sin/cos, speed cubed, station range/difference, and GFS/LDAPS disagreement. GEFS tests must cover target-local mean/spread, 10m/925/850 wind, gust, shear, and disagreement. ECMWF tests must cover G3-only 10m/925/850 wind, shear, alignment, and source distance.

- [ ] **Step 2: Add isolation and order-invariance tests**

```python
def test_candidate_build_does_not_mutate_base_bundle() -> None:
    before = fingerprint_bundle(base_bundle)
    build_v9_bundle(base_bundle, kma_gefs_candidate, frames, manifest)
    assert fingerprint_bundle(base_bundle) == before

def test_build_order_does_not_change_candidate_schema() -> None:
    forward = build_many([kma_candidate, full_candidate])
    reverse = build_many([full_candidate, kma_candidate])
    assert forward["v9_lgb_full_source"].schema_hash == reverse["v9_lgb_full_source"].schema_hash
```

- [ ] **Step 3: Run focused tests and confirm RED**

```bash
.venv/bin/pytest tests/test_features_gbdt_v9.py -q
```

- [ ] **Step 4: Implement compact feature projections**

Use common 10m U/V for primary cross-source direction/speed comparisons, while 925/850 values remain vertical features. Direction differences are wrapped to `[0, 180]` and suppressed when both compared speeds are below `2.0 m/s`. Ratios use a frozen denominator floor of `0.5 m/s`. All quality columns are categorical/boolean/bounded numeric; raw datetimes and paths are dropped before projection.

The interaction builder uses only target-eligible source columns and a manifest-frozen deterministic NWP capacity-factor proxy derived from cutoff-safe wind speed. It never reads labels, OOF predictions, or candidate predictions; model-prediction context is excluded from V9 core so C5 does not create an unbudgeted nested-fit dependency.

- [ ] **Step 5: Implement immutable cumulative assembly**

Deep-copy each target frame, append blocks in catalog order, verify manifest order/dtype/lineage, and recompute `feature_columns`. C0 must have exact native schema; C2⊂C3⊂C4⊂C5 must hold for each eligible target.

- [ ] **Step 6: Freeze the complete candidate schema before metrics**

Write `configs/gbdt_v9_final_feature_schema.json` from the fully materialized C0~C5 train/test bundles before any candidate OOF metric file is opened. The artifact must be a separate canonical self-hashed `FINAL_CANDIDATE_SCHEMA`, reference the immutable Phase 0 `SOURCE_ALLOWLIST_MANIFEST` hash, and contain every candidate×target column name, order, dtype, lineage, and block membership. A changed/missing source hash, unmaterialized interaction, MOS schema mismatch, or later schema mutation must fail closed. Task 4 may train only when this final-schema gate is `PASS`.

- [ ] **Step 7: Run focused and inherited integrity tests**

```bash
.venv/bin/pytest tests/test_features_gbdt_v9.py tests/test_external_features_gbdt_v6.py tests/test_features_gbdt_v7.py -q
```

Expected: all tests pass.

- [ ] **Step 8: Commit Task 3**

```bash
git add features_gbdt_v9.py tests/test_features_gbdt_v9.py configs/gbdt_v9_final_feature_schema.json
git commit -m "feat: build V9 compact fusion features"
```

---

### Task 4: Implement C0/C1 direct-forecast trainer and surface decision

**Files:**

- Create: `train_gbdt_v9.py`
- Create: `tests/test_train_gbdt_v9.py`
- Create: `evaluate_gbdt_v9.py`
- Create: `tests/test_evaluate_gbdt_v9.py`

**Interfaces:**

- Reuses `WeightSweepSpec`, `fit_fold_weights`, `fit_weighted_model`, `rolling_fold_definitions`, and V3 artifact signatures.
- `v9_lgb_spec(candidate, seed=42) -> WeightSweepSpec`.
- `fit_row_masks(labels, fold, target, surface) -> tuple[pd.Series, pd.Series]`.
- `train_v9_fold(candidate, target, fold, bundle, output_root) -> FoldArtifact`.
- `train_v9_candidate(candidate_id, folds, final_refit=False) -> CandidateArtifact`.
- `train_selected_surface_control(surface_decision, folds, root, output_root) -> CandidateArtifact`.
- `replay_parity(anchor_oof, replay_oof, anchor_config, replay_config) -> dict`.
- `select_training_surface(c0_f1, c1_f1, contract) -> dict`.

- [ ] **Step 1: Write failing spec, fit-mask, and replay tests**

Assert C0 inherits `regression_l1`, `spatial_full_hardened`, max estimators `1400`, learning rate `0.035`, mixed alpha `2.25`, beta `0.25`, seed `42`, capacity clipping, and exact selected-column order. C1 changes only `train_mask &= actual >= 0.10*capacity`; validation mask remains the full frozen fold. Verify fold weights use only outer-training labels and mean-normalize to 1.

- [ ] **Step 2: Add replay parity gates**

Require exact key and actual parity, identical fold schema and native feature hash, correlation ≥`0.999`, score absolute delta ≤`0.0005`, mean absolute delta ≤`0.001C`, P99 ≤`0.005C`, max ≤`0.02C`, volume abs shift ≤`0.005`. When exact deterministic parity is available, also report exact thresholds from the incumbent artifact; compatibility PASS is sufficient to continue but is labeled separately.

- [ ] **Step 3: Run focused tests and confirm RED**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_train_gbdt_v9.py tests/test_evaluate_gbdt_v9.py -q
```

- [ ] **Step 4: Implement fold-partitioned artifacts**

Each fold writes `prediction.parquet`, `metrics.json`, `feature_schema.csv`, `model/`, and `artifact_signature.json` under `reports/artifacts/gbdt_v9_<run_id>/<fold_id>/<target>/`. Artifact signature includes config hashes, manifest hash, code hashes, software versions, training-row fingerprint, validation-key fingerprint, selected columns, objective, seed, and clipping policy.

The trainer accepts explicit `--folds F1`, `--folds F2`, or `--folds F3`; it never opens metric files from other folds. `--final-refit` defaults false and is rejected before promotion authorization.

- [ ] **Step 5: Implement pooled F1 surface decision**

Use row-concatenated F1 predictions, not fold means. C1 is selected only when every Section 5.3 gate passes; otherwise write `RETAIN_C0_TRAINING_SURFACE` and continue. Replay failure writes `CLOSED_NATIVE_REPLAY_FAILED` and prevents C2~C6 training.

- [ ] **Step 6: Run focused tests and commit**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_train_gbdt_v9.py tests/test_evaluate_gbdt_v9.py -q
git add train_gbdt_v9.py evaluate_gbdt_v9.py tests/test_train_gbdt_v9.py tests/test_evaluate_gbdt_v9.py
git commit -m "feat: train and select V9 LGB surface"
```

---

### Task 5: Implement C2~C5 cumulative training and forward selection

**Files:**

- Modify: `train_gbdt_v9.py`
- Modify: `evaluate_gbdt_v9.py`
- Modify: `tests/test_train_gbdt_v9.py`
- Modify: `tests/test_evaluate_gbdt_v9.py`

**Interfaces:**

- `train_v9_stage(candidate_ids, fold_ids, selected_surface, root, output_root) -> list[CandidateArtifact]`.
- `pooled_official_delta(anchor_rows, candidate_rows) -> dict[str, float]`.
- `ficr_migration(anchor_rows, candidate_rows) -> pd.DataFrame`.
- `select_f2_candidate(f1_partitions, catalog, contract) -> Selection`.
- `select_f3_candidate(f1_f2_partitions, catalog, contract) -> Selection`.
- `evaluate_standalone_gate(candidate_partitions, control_partitions, contract) -> dict`.

- [ ] **Step 1: Write failing pooled-metric and access-control tests**

Build unequal-size F1/F2 fixtures where averaging fold deltas differs from recomputed pooled score, and assert the evaluator matches `metrics_gbdt_v5.summarize_official_metrics(concat_rows)`. Assert FiCR migration settlement delta reconciles exactly with before/after FiCR. Mutating F2/F3 outcomes must not change F2 selection; mutating F3 must not change F3 selection; loading an unselected F3 partition must raise before file read.

- [ ] **Step 2: Write failing tie-break and gate tests**

Freeze tie-break in order: pooled official total, pooled FiCR, worst-target delta, lower feature count, catalog order. Assert the OR condition is exactly `(pooled_total >= 0.0005) or (pooled_ficr >= 0.0010)` while all per-fold, target, and volume guards remain mandatory.

- [ ] **Step 3: Run focused tests and confirm RED**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_train_gbdt_v9.py tests/test_evaluate_gbdt_v9.py -q
```

- [ ] **Step 4: Implement cumulative candidate training**

C2/C3/C4/C5 all use the selected C0/C1 training surface, identical objective/weight/clipping/folds, and only differ in manifest-approved blocks. Train artifacts may be computed ahead of selection, but evaluator access is mediated by `StageAccess`; unselected F3 results remain sealed until terminal decision.

- [ ] **Step 5: Implement metric outputs**

Write standalone rows by candidate×fold×target plus pooled F2+F3 summaries, actual-weighted FiCR migration, error direction, CF buckets, frozen hard cohorts, volume, ≥0.9C frequency, source availability by target×fold×month, and descriptive block importance.

- [ ] **Step 6: Run focused tests and commit**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_train_gbdt_v9.py tests/test_evaluate_gbdt_v9.py -q
git add train_gbdt_v9.py evaluate_gbdt_v9.py tests/test_train_gbdt_v9.py tests/test_evaluate_gbdt_v9.py
git commit -m "feat: add V9 cumulative source selection"
```

---

### Task 6: Implement conditional nested MOS without reusing blocked V6 MOS

**Files:**

- Create: `mos_gbdt_v9.py`
- Create: `tests/test_mos_gbdt_v9.py`
- Modify: `features_gbdt_v9.py`
- Modify: `train_gbdt_v9.py`

**Interfaces:**

- `MOS_COLUMNS` exact six-column tuple.
- `build_mos_training_rows(native_external_features, scada_wind, outer_fold, contract) -> pd.DataFrame`.
- `fit_prequential_mos(train_rows, target, contract) -> MOSArtifact`.
- `predict_outer_mos(artifact, outer_valid_features) -> pd.DataFrame`.
- `augment_with_mos(bundle, fold_artifacts, contract) -> FeatureBundle`.
- `mos_branch_open(parent_f1_f2, source_audit, contract) -> bool`.

- [ ] **Step 1: Write failing chronology and column-contract tests**

Assert exactly the six design columns exist. For every outer-validation timestamp, MOS training timestamps must belong to the outer-training role and precede the validation role. Train-side MOS values must be inner/prequential predictions; test-side values must come from a full historical refit. A missing fold-safe prediction yields NaN and missing flag 1. Actual generation, target-time SCADA, V6 station residual/bias persistence columns, and `station_mos_compact` tokens must be absent.

- [ ] **Step 2: Write failing branch-opening tests**

C6 opens only when the selected parent is C4/C5 and pooled F1+F2 total ≥`0.0005`, FiCR ≥0, every target ≥`-0.0005`, source availability PASS, and chronology audit PASS. C6 F3 must be compared only with the matched parent F3 partition.

- [ ] **Step 3: Run focused tests and confirm RED**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_mos_gbdt_v9.py -q
```

- [ ] **Step 4: Implement independent V9 MOS lineage**

Use cutoff-safe GFS/LDAPS/KMA features and historical SCADA wind label only. Persist inner split definitions, train/valid key fingerprints, feature hash, model params, and prediction keys. Limit pre-promotion work to 12 auxiliary fits. Do not import the blocked V6 station MOS feature builder.

- [ ] **Step 5: Implement availability ablation**

For the selected candidate, produce a matched F3 diagnostic without allowed availability/lead/fallback quality flags. If score or gate behavior collapses beyond the frozen worst-target/volume guard, mark `PERIOD_IDENTITY_DEPENDENT` and make C6 promotion-ineligible.

- [ ] **Step 6: Run focused and feature regression tests, then commit**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_mos_gbdt_v9.py tests/test_features_gbdt_v9.py tests/test_train_gbdt_v9.py -q
git add mos_gbdt_v9.py features_gbdt_v9.py train_gbdt_v9.py tests/test_mos_gbdt_v9.py
git commit -m "feat: add fold-safe V9 MOS extension"
```

---

### Task 7: Implement frozen V3 LightGBM-slot portfolio composition

**Files:**

- Create: `compose_gbdt_v9.py`
- Create: `tests/test_compose_gbdt_v9.py`

**Interfaces:**

- Reuses `compose_gbdt_submission_v4` normalization and clipping helpers.
- `load_frozen_portfolio_components(contract) -> PortfolioComponents`.
- `replace_lgb_slot_oof(anchor_components, candidate_lgb, contract) -> pd.DataFrame`.
- `replace_lgb_slot_test(anchor_components, candidate_lgb, contract) -> pd.DataFrame`.
- `evaluate_portfolio_gate(anchor, candidate, contract) -> dict`.

- [ ] **Step 1: Write failing component-parity tests**

Assert canonical OOF/submission keys and actuals align. CatBoost/XGBoost arrays must be bitwise unchanged. Target-specific V3 LightGBM slot weights must equal the frozen portfolio contract. The resulting prediction must satisfy:

```python
expected = anchor_full + lgb_weight[target] * (candidate_lgb - incumbent_lgb)
```

No component weight sum, non-LGB weight, or renormalization may change.

- [ ] **Step 2: Write failing portfolio gate tests**

Test F2/F3 nonnegative direction, pooled total `+0.0003`, pooled FiCR nonnegative, worst target `-0.0005`, worst hard cohort `-0.0010`, volume ±5%, clipping, and exact evaluation-key parity. A standalone winner that misses any portfolio guard must close as `CLOSED_NO_ENSEMBLE_GAIN`.

- [ ] **Step 3: Run focused tests and confirm RED**

```bash
.venv/bin/pytest tests/test_compose_gbdt_v9.py -q
```

- [ ] **Step 4: Implement fixed-slot composition and reports**

Write row-level portfolio parquet locally and tracked summary CSV only. Full-history OOF portfolio score is descriptive; selection evidence uses matched F2/F3 rows for both candidate and anchor. Submission-format output remains disabled.

- [ ] **Step 5: Run focused tests and commit**

```bash
.venv/bin/pytest tests/test_compose_gbdt_v9.py tests/test_evaluate_gbdt_v9.py -q
git add compose_gbdt_v9.py tests/test_compose_gbdt_v9.py
git commit -m "feat: compose V9 fixed LGB slot"
```

---

### Task 8: Implement confirmation, provenance, and terminal closeout

**Files:**

- Create: `confirm_gbdt_v9.py`
- Create: `closeout_gbdt_v9.py`
- Create: `tests/test_closeout_gbdt_v9.py`

**Interfaces:**

- `run_confirmation(selected_candidate, perturbation, contract) -> dict`.
- `audit_submission_provenance(source_inventory, artifact_manifest, contract) -> dict`.
- `resolve_v9_terminal_state(evidence, contract) -> str`.
- `write_v9_closeout(evidence, output_path) -> None`.
- `authorize_final_refit(evidence) -> bool`.

- [ ] **Step 1: Write failing confirmation and closure-state tests**

Test seed `20260719` or deterministic day-block equivalent, frozen-policy-only behavior, and HOLD thresholds. Exactly one terminal state must be returned from:

```text
CLOSED_NATIVE_REPLAY_FAILED
CLOSED_NO_SOURCE_FUSION_GAIN
CLOSED_NO_F3_CONFIRMATION
CLOSED_NO_ENSEMBLE_GAIN
HOLD_PROVENANCE
PROMOTE_V9_LGB_SLOT
```

`RETAIN_C0_TRAINING_SURFACE` is nonterminal. Closed/HOLD paths must neither final-refit nor create `_submit.csv`.

- [ ] **Step 2: Write failing provenance tests**

Require source location, collection method, collection timestamp, availability/issue evidence, license/terms evidence, preprocessing code, environment lock, raw or reconstructible files, and deterministic test feature hash. Missing any required field yields `HOLD_PROVENANCE` even when metrics pass.

- [ ] **Step 3: Run focused tests and confirm RED**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_closeout_gbdt_v9.py -q
```

- [ ] **Step 4: Implement confirmation and fail-closed submission authorization**

The perturbation reruns only the frozen selected candidate/policy. If `portfolio_total <= -0.0002`, `FiCR <= -0.0004`, or worst hard-cohort `<= -0.0010`, write HOLD evidence. Only `PROMOTE_V9_LGB_SLOT` plus provenance PASS enables final generation/MOS refits and a separately invoked submission writer.

- [ ] **Step 5: Run focused tests and commit**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_closeout_gbdt_v9.py tests/test_compose_gbdt_v9.py -q
git add confirm_gbdt_v9.py closeout_gbdt_v9.py tests/test_closeout_gbdt_v9.py
git commit -m "feat: close out V9 fusion safely"
```

---

### Task 9: Add dashboard, report, README, and Colab command surface

**Files:**

- Modify: `report_results.py`
- Modify: `README.md`
- Modify: `docs/dashboard_usage.md`
- Modify: `scripts/colab_train.py`
- Create: `tests/test_gbdt_v9_dashboard_scope.py`

**Interfaces:**

- Dashboard consumes only tracked V9 summary JSON/CSV/MD; local model/parquet absence is normal.
- Colab commands expose `v9-phase0`, `v9-controls`, `v9-source`, `v9-interaction`, `v9-mos`, `v9-compose`, and `v9-closeout` without implicit chaining across failed gates.

- [ ] **Step 1: Write failing dashboard-scope tests**

Assert V9 heading, lifecycle status, surface decision, standalone/portfolio table, FiCR migration, run/fit counts, and terminal state appear when artifacts exist. Missing artifacts render `not run` rather than stale V8/G3A values. README must link the approved design, implementation plan, and closeout report.

- [ ] **Step 2: Run focused test and confirm RED**

```bash
.venv/bin/pytest tests/test_gbdt_v9_dashboard_scope.py -q
```

- [ ] **Step 3: Implement reporting and explicit command registration**

Do not add a “run all” path that can bypass replay, surface, F3, or provenance gates. Report candidate access stage so unselected sealed F3 artifacts are not rendered before closeout.

- [ ] **Step 4: Run focused tests and commit**

```bash
.venv/bin/pytest tests/test_gbdt_v9_dashboard_scope.py -q
git add report_results.py README.md docs/dashboard_usage.md scripts/colab_train.py tests/test_gbdt_v9_dashboard_scope.py
git commit -m "docs: expose V9 fusion lifecycle"
```

---

### Task 10: Execute Phase 0~5 in frozen chronological order

**Files generated:**

- Local artifacts under `reports/artifacts/gbdt_v9_*`.
- All `reports/analysis_runs/gbdt_v9_*` outputs listed in the File Map.
- No submission file unless the final state is `PROMOTE_V9_LGB_SLOT` and provenance passes.

- [ ] **Step 1: Run the full non-training verification suite**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest \
  tests/test_gbdt_v9.py \
  tests/test_audit_gbdt_v9_sources.py \
  tests/test_features_gbdt_v9.py \
  tests/test_train_gbdt_v9.py \
  tests/test_evaluate_gbdt_v9.py \
  tests/test_mos_gbdt_v9.py \
  tests/test_compose_gbdt_v9.py \
  tests/test_closeout_gbdt_v9.py \
  tests/test_gbdt_v9_dashboard_scope.py -q
```

Expected: all tests pass before any forecast fit.

- [ ] **Step 2: Execute Phase 0 teacher-blind audit**

```bash
.venv/bin/python audit_gbdt_v9_sources.py --root . --write-config configs/gbdt_v9_feature_manifest.json --report-dir reports/analysis_runs
```

Stop on any cutoff, source-scope, schema, lineage, Open-Meteo, or provenance-integrity failure.

- [ ] **Step 3: Execute Phase 1 C0/C1 F1 and freeze surface**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/python train_gbdt_v9.py --candidates v9_lgb_native_replay v9_lgb_official_only_control --folds F1 --output-root reports/artifacts
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/python evaluate_gbdt_v9.py --stage surface --report-dir reports/analysis_runs
```

Stop only for replay failure. C1 gate failure writes `RETAIN_C0_TRAINING_SURFACE` and continues on C0.

- [ ] **Step 4: Execute C2~C5 F1 discovery and freeze one F2 candidate**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/python train_gbdt_v9.py --candidates v9_lgb_kma_compact v9_lgb_kma_gefs v9_lgb_full_source v9_lgb_full_interaction --folds F1 --surface-from reports/analysis_runs/gbdt_v9_surface_decision.json --output-root reports/artifacts
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/python evaluate_gbdt_v9.py --stage select-f2 --report-dir reports/analysis_runs
```

- [ ] **Step 5: Evaluate only the selected F2 policy and freeze one F3 policy**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/python train_gbdt_v9.py --selection reports/analysis_runs/gbdt_v9_forward_selection.json --folds F2 --output-root reports/artifacts
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/python train_gbdt_v9.py --surface-control-from reports/analysis_runs/gbdt_v9_surface_decision.json --folds F2 --output-root reports/artifacts
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/python evaluate_gbdt_v9.py --stage select-f3 --report-dir reports/analysis_runs
```

- [ ] **Step 6: Run F3 accept/reject and conditional C6 only when open**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/python train_gbdt_v9.py --selection reports/analysis_runs/gbdt_v9_forward_selection.json --folds F3 --output-root reports/artifacts
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/python train_gbdt_v9.py --surface-control-from reports/analysis_runs/gbdt_v9_surface_decision.json --folds F3 --output-root reports/artifacts
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/python evaluate_gbdt_v9.py --stage confirm-f3 --report-dir reports/analysis_runs
```

If `mos_branch_open=true`, run:

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/python mos_gbdt_v9.py --selection reports/analysis_runs/gbdt_v9_forward_selection.json --fold F3 --output-root reports/artifacts
```

- [ ] **Step 7: Compose portfolio, run perturbation, and close out**

```bash
.venv/bin/python compose_gbdt_v9.py --selection reports/analysis_runs/gbdt_v9_forward_selection.json --report-dir reports/analysis_runs
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/python confirm_gbdt_v9.py --seed 20260719 --report-dir reports/analysis_runs
.venv/bin/python closeout_gbdt_v9.py --report-dir reports/analysis_runs
```

- [ ] **Step 8: Reconcile budgets and final evidence**

Assert artifact runs ≤8, generation outer fits ≤72, pre-promotion MOS fits ≤12, Cat/XGB fits exactly 0, all metric rows share canonical keys, migration delta reconciles, and exactly one terminal state is written.

- [ ] **Step 9: Run full regression and inspect Git scope**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest -q
git status --short
git diff --check
```

Expected: all tests pass, no whitespace errors, no large model/parquet/submission artifact staged, and unrelated user artifacts remain untouched.

- [ ] **Step 10: Commit tracked closeout outputs**

```bash
git add reports/analysis_runs/gbdt_v9_*.json reports/analysis_runs/gbdt_v9_*.csv reports/analysis_runs/gbdt_v9_closeout.md README.md
git commit -m "exp: close out V9 multi-NWP fusion"
```

Do not include `reports/artifacts/`, model files, row-level parquet, or any `_submit.csv` in this commit.

---

## Final Verification Checklist

- [ ] Design spec and every frozen config agree on run IDs, fold chronology, feature caps, gates, and budgets.
- [ ] C0 replay is exact or explicitly classified compatibility replay within frozen limits.
- [ ] C1 changes fit-row eligibility only; validation/test coverage remains complete.
- [ ] C2⊂C3⊂C4⊂C5 schemas hold and ECMWF is absent from G1/G2.
- [ ] No candidate build mutates a prior bundle or depends on build order.
- [ ] F2/F3 selection uses only authorized history and unselected F3 partitions remain sealed until decision freeze.
- [ ] C6, if opened, uses six fold-safe MOS columns and no blocked V6 MOS lineage.
- [ ] Official metric and FiCR migration are recomputed from pooled canonical rows.
- [ ] Cat/XGB predictions and weights are unchanged; only the frozen LGB slot changes.
- [ ] Confirmation perturbation evaluates the frozen policy without new selection.
- [ ] Closed/HOLD paths create no final refit or submission file.
- [ ] Dashboard/README reflect the same terminal state as the closeout artifact.
