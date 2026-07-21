# GBDT V9.2 G1 CatBoost·XGBoost External/MOS Transfer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** G1에서 V9 C5 external interaction과 C6 interaction+MOS 패키지가 CatBoost 또는 XGBoost로 이전될 때 생기는 순수 interaction 효과, MOS 증분과 실제 fixed-slot portfolio 이득을 forward-held-out 방식으로 검증한다.

**Architecture:** G1 CatBoost/XGBoost native replay를 attribution 기준으로 만든 뒤 family별 C5와 C6를 같은 fold·objective·weighting으로 학습한다. F1에서 family별 shared lambda를 영구 동결하고 F2에서 C5/C6를 같은 lambda로 비교한 뒤, pooled F1+F2에서는 하나의 `family + package`만 선택한다. F3와 seed 137은 선택 family의 F1-frozen lambda를 그대로 사용해 accept/reject와 deployment-only confirmation만 수행한다. G2/G3 prediction은 V3와 동일하게 유지한다.

**Tech Stack:** Python 3.12, pandas, NumPy, CatBoost, XGBoost, LightGBM MOS helper, scikit-learn, pytest, 기존 V3 rolling OOF/weighting/metric pipeline, V9 cutoff-safe feature builders

## Global Constraints

- 기준 설계: `docs/superpowers/specs/2026-07-20-gbdt-v92-cat-xgb-external-transfer-design.md`.
- 저장소 root: `/config/workspace/SeaWind`.
- `checkout_root`와 large-artifact `data_root`를 분리하며 기본 `data_root`는 `/config/workspace/SeaWind`다. Worktree-local 경로를 암묵적으로 사용하지 않는다.
- Primary target은 `kpx_group_1` 하나이며 G2/G3 candidate generation fit은 금지한다.
- OOF schema는 `rolling_3fold_v3_frozen`, fingerprint는 `62acf769342a531958e093fe9aa7a734e1b5d29e61827a1f10eca3f1ddfbe61d`다.
- Full anchor는 `gbdt_weighted_ensemble_v3`, G1 Cat component는 `cat_g1_hardened_genw_a225_v3`, G1 XGB component는 `xgb_spatial_abs_genw_a225_v3`다.
- V9 external allowlist hash `75764f15ec3ddb83a8626560c1ea30d1107777b200ddec5879e7f6f4a9f83381`, schema hash `0b3dee660dd2b321db829dc274e516252ad1e2d6bcb32c1cd08217eb6323a548`, MOS contract hash `945a59206cbf110ea44d43e2366c61a3b073e0b2f45f71ec899855f7e86cc6a6`를 exact match한다.
- G1 C5는 external 142개, C6는 C5+MOS 6개인 148개를 추가한다. G1에는 ECMWF를 노출하지 않는다.
- Baseline seed는 42, confirm seed는 137이다. Alpha, objective, hyperparameter, backbone, training row, clipping과 validation-weight semantics는 package pair 사이에서 동일하다.
- Lambda grid는 `{0.25, 0.50, 1.00}`이고 Cat/XGB를 동시에 교체하지 않는다.
- F1은 discovery, F2는 first validation, F3는 하나의 frozen policy accept/reject다.
- F2 C5/C6는 family별 동일한 F1-frozen lambda를 사용한다.
- F1 shared lambda는 각 lambda에서 `max(C5, C6)` deployment Total을 primary로 고르며 package 자체는 F1에서 동결하지 않는다.
- F2 이후 lambda 재선택은 금지한다. F3/seed/final policy의 lambda는 선택 family의 F1 selection에서 복사하고 equality를 검사한다.
- F1+F2는 mandatory gate를 먼저 적용한 뒤 `tie_atol=1e-12`의 frozen eight-part tie-break로 family/package만 선택한다. Primary는 deployment portfolio다.
- Compatibility replay 후보는 pooled causal/deployment 각각의 minimum gain과 두 형태 간 delta tolerance를 모두 통과해야 한다.
- G2/G3 predictions와 LGB component는 byte-for-byte 유지한다.
- Fold score 평균을 selection에 사용하지 않고 canonical row를 합쳐 official metric을 재계산한다.
- Paired day-block bootstrap은 seed `92042`, `2,000` samples로 frozen `operational_day`를 fold별 독립 복원추출하고 원시 row official metric을 재계산한다.
- Seed 137 confirmation은 signed incumbent 기준 deployment portfolio만 평가하며 causal portfolio를 생성하지 않는다.
- 최대 executed run ID는 7, generation outer fit은 17, MOS auxiliary fit은 cache 0 또는 rebuild 20이다.
- Promotion 전 final refit, test prediction과 submission은 금지한다.
- KMA provenance 승인 전 `_submit.csv`를 생성하지 않는다.
- Large model, MOS feature store와 row-level Parquet은 `reports/artifacts/` 아래 local-only로 유지한다.
- 각 task는 RED → minimal GREEN → focused regression → 해당 task 파일만 commit 순서로 끝낸다.

---

## File Map

**Create:**

- `configs/gbdt_v92_contract.json` — chronology, gates, hashes, budgets, terminal states.
- `configs/gbdt_v92_candidate_catalog.json` — replay/C5/C6/conditional seed IDs.
- `configs/gbdt_v92_family_manifest.json` — G1 Cat/XGB incumbent identity와 model contract.
- `configs/gbdt_v92_portfolio_contract.json` — V3 components, G1 family weights와 lambda grid.
- `configs/gbdt_v92_artifact_manifest.json` — logical role별 expected basename, allowed relative pattern과 SHA-256.
- `gbdt_v92.py` — immutable contract, stage access와 execution ledger.
- `prepare_gbdt_v92_mos.py` — G1 MOS cache audit/rebuild와 signed feature-store.
- `features_gbdt_v92.py` — family-native + C5/C6 adapter.
- `train_gbdt_v92.py` — G1 replay/C5/C6 fold trainer.
- `evaluate_gbdt_v92.py` — replay, attribution, F1 opening과 F3 policy freeze.
- `compose_gbdt_v92.py` — causal/deployment slot arithmetic와 final gates.
- `confirm_gbdt_v92.py` — selected policy seed confirmation.
- `closeout_gbdt_v92.py` — budget/provenance/terminal reconciliation.
- `tests/test_gbdt_v92.py`
- `tests/test_prepare_gbdt_v92_mos.py`
- `tests/test_features_gbdt_v92.py`
- `tests/test_train_gbdt_v92.py`
- `tests/test_evaluate_gbdt_v92.py`
- `tests/test_compose_gbdt_v92.py`
- `tests/test_closeout_gbdt_v92.py`
- `reports/gbdt_v92_external_family_transfer_report_ko.md`

**Modify:**

- `report_results.py`
- `tests/test_gbdt_v9_dashboard_scope.py`
- `README.md`
- `docs/dashboard_usage.md`
- `scripts/colab_train.py`

**Generated at runtime:**

- `reports/analysis_runs/gbdt_v92_integrity_audit.json`
- `reports/analysis_runs/gbdt_v92_mos_feature_store_audit.json`
- `reports/analysis_runs/gbdt_v92_replay_parity.csv`
- `reports/analysis_runs/gbdt_v92_standalone_metrics.csv`
- `reports/analysis_runs/gbdt_v92_family_selection.json`
- `reports/analysis_runs/gbdt_v92_portfolio_metrics.csv`
- `reports/analysis_runs/gbdt_v92_ficr_migration.csv`
- `reports/analysis_runs/gbdt_v92_confirmation.json`
- `reports/analysis_runs/gbdt_v92_budget_reconciliation.json`
- `reports/analysis_runs/gbdt_v92_closeout.md`
- `reports/analysis_runs/gbdt_v92_closeout_manifest.json`
- `reports/artifacts/gbdt_v92_mos_feature_store/`
- `reports/artifacts/v92_*/`

---

### Task 1: Freeze G1-only contracts and execution ledger

**Files:**

- Create: `configs/gbdt_v92_contract.json`
- Create: `configs/gbdt_v92_candidate_catalog.json`
- Create: `configs/gbdt_v92_family_manifest.json`
- Create: `configs/gbdt_v92_portfolio_contract.json`
- Create: `gbdt_v92.py`
- Create: `tests/test_gbdt_v92.py`

**Interfaces:**

- `V92Contract`, `V92Candidate`, `FamilySpec`, `PortfolioContract` frozen dataclasses.
- `load_v92_contract(path: Path) -> V92Contract`.
- `load_v92_catalog(path: Path, contract: V92Contract) -> tuple[V92Candidate, ...]`.
- `load_family_manifest(path: Path, contract: V92Contract) -> Mapping[str, FamilySpec]`.
- `reserve_fit(ledger: Path, run_id: str, fold_id: str, seed: int) -> str`.
- `complete_fit(ledger: Path, reservation_id: str, artifact_signature: str) -> None`.
- `resolve_signed_artifact(checkout_root: Path, data_root: Path, logical_role: str) -> Path`.

- [ ] **Step 1: Write failing contract tests**

```python
def test_primary_scope_is_g1_only() -> None:
    contract = load_v92_contract(CONTRACT_PATH)
    assert contract.primary_targets == ("kpx_group_1",)
    assert contract.generation_fit_budget == 17
    assert contract.mos_rebuild_fit_budget == 20


def test_catalog_contains_three_way_family_contrasts() -> None:
    run_ids = {row.run_id for row in load_v92_catalog(CATALOG_PATH, CONTRACT)}
    assert {
        "v92_cat_g1_native_replay",
        "v92_xgb_g1_native_replay",
        "v92_cat_g1_c5_interaction",
        "v92_cat_g1_c6_full_mos",
        "v92_xgb_g1_c5_interaction",
        "v92_xgb_g1_c6_full_mos",
    } <= run_ids


def test_seed_ledger_counts_run_id_and_fit_separately() -> None:
    f2 = reserve_fit(LEDGER, "v92_cat_g1_c6_full_mos_seed137", "F2", 137)
    f3 = reserve_fit(LEDGER, "v92_cat_g1_c6_full_mos_seed137", "F3", 137)
    complete_fit(LEDGER, f2, "f2-signature")
    complete_fit(LEDGER, f3, "f3-signature")
    assert seed137_unique_run_ids(LEDGER) == 1
    assert seed137_completed_fits(LEDGER) == 2
```

Also assert the four conditional IDs `v92_cat_g1_c5_interaction_seed137`, `v92_cat_g1_c6_full_mos_seed137`, `v92_xgb_g1_c5_interaction_seed137`, and `v92_xgb_g1_c6_full_mos_seed137`; `seed137 unique run_id <= 1`; `seed137 completed fits <= 2`; duplicate `run_id/fold_id/seed` rejection; a second package seed run rejection; C5/C6 column counts 142/148; exact external hashes; G1 weights Cat `0.70` and XGB `0.10`; lambda grid; bootstrap seed/sample count; result-state axis enums; unknown-key rejection; G2/G3 training rejection; and submission authorization default false. Artifact-resolver tests cover zero matches, one match, duplicate copies with the same hash, conflicting hashes, basename/pattern rejection and canonical `data_root` precedence.

- [ ] **Step 2: Run RED**

```bash
.venv/bin/pytest tests/test_gbdt_v92.py -q
```

Expected: missing module/config failures.

- [ ] **Step 3: Implement immutable loaders and locked ledger**

Config self-hash excludes only `config_sha256`. Ledger reservations use an exclusive file lock, reject duplicate `run_id/fold/seed`, count failed and discarded completed fits, and fail before the 17 generation or 20 MOS rebuild limits are exceeded.

- [ ] **Step 4: Run teacher-blind contract audit**

```bash
.venv/bin/python -m gbdt_v92 audit --root .
```

The audit reads config, artifact metadata and schemas only. Access to target labels, OOF metrics or candidate results raises `V92TeacherBlindViolation`. It also resolves every incumbent, V3 anchor and V9 feature artifact from the signed artifact manifest before any fit reservation.

- [ ] **Step 5: Run GREEN and commit**

```bash
.venv/bin/pytest tests/test_gbdt_v92.py -q
git add configs/gbdt_v92_contract.json configs/gbdt_v92_candidate_catalog.json configs/gbdt_v92_family_manifest.json configs/gbdt_v92_portfolio_contract.json configs/gbdt_v92_artifact_manifest.json gbdt_v92.py tests/test_gbdt_v92.py reports/analysis_runs/gbdt_v92_integrity_audit.json
git commit -m "feat: freeze G1-only V9.2 contracts"
```

---

### Task 2: Materialize one shared fold-safe G1 MOS feature-store

**Files:**

- Create: `prepare_gbdt_v92_mos.py`
- Create: `features_gbdt_v92.py`
- Create: `tests/test_prepare_gbdt_v92_mos.py`
- Create: `tests/test_features_gbdt_v92.py`
- Reuse: `gbdt_v91_g1_mos_audit.py`
- Reuse: `features_gbdt_v9.py`
- Reuse: `mos_gbdt_v9.py`

**Interfaces:**

- `MOSFeatureStore(fold_id: str, frame_path: Path, row_hash: str, schema_hash: str, missing_flag_hash: str, lineage_hash: str, environment_fingerprint: str)`.
- `resolve_or_build_g1_mos_store(root: Path, contract: V92Contract) -> Mapping[str, MOSFeatureStore]`.
- `load_v9_external_segment(root: Path, package: str, fold_id: str) -> pd.DataFrame`.
- `build_v92_bundle(root: Path, family: str, package: str, fold_id: str) -> FeatureBundle`.
- `family_bundle_fingerprint(bundle: FeatureBundle) -> str`.

- [ ] **Step 1: Write failing MOS chronology tests**

```python
def test_g1_f1_forces_g3_mos_missing() -> None:
    store = resolve_or_build_g1_mos_store(ROOT, CONTRACT)["F1"]
    frame = pd.read_parquet(store.frame_path)
    assert frame["mos_kpx_group_3_wind_speed_pred"].isna().all()
    assert frame["mos_kpx_group_3_wind_speed_missing"].eq(1.0).all()


def test_g1_f2_uses_only_g3_f1_history() -> None:
    audit = json.loads(MOS_AUDIT.read_text())
    assert audit["source_map"]["G12-F2"]["kpx_group_3"] == "G3-F1"
```

Also assert CACHE_REUSE and REBUILD have exact schema, ordered row-key, missing-flag and lineage/source-map hashes; per-fold/per-prediction-column MOS `max_abs_delta <= 1e-5` and correlation `>= 0.999999`; signed V9.1 downstream per-fold and pooled Total/1-nMAE/FiCR absolute delta `<= 1e-5`; rebuild consumes exactly 20 fits; F3 matches the signed V9 C6 lineage; six MOS columns are exact; row keys are unique; and Cat/XGB read the same accepted MOS store. Prediction value hash exact is required only when Python/LightGBM/thread/BLAS/OpenMP/serialization environment fingerprints also match exactly.

- [ ] **Step 2: Run RED**

```bash
.venv/bin/pytest tests/test_prepare_gbdt_v92_mos.py tests/test_features_gbdt_v92.py -q
```

- [ ] **Step 3: Implement cache resolver and bounded rebuild**

Check `reports/artifacts/gbdt_v91_g1_mos_fold_audit/diagnostic_ledger.json`, structural hashes and environment fingerprint first. If unavailable, call the frozen G1 MOS builders once, reserve exactly 20 auxiliary fits and write F1/F2/F3 six-column Parquet files plus a signed audit. Separate structural identity from numerical prediction parity and record every tolerance result; do not hash Parquet metadata as prediction identity. Never refit MOS per family.

- [ ] **Step 4: Implement Native/C5/C6 adapter**

Append C5 external columns to a deep copy of each family-native frame. C6 appends the exact six MOS columns after C5. Reject ECMWF, V9 native columns, column collisions, wrong order, silent NaN fill, row multiplication and source lineage outside `{TIME, STATIC, GFS, LDAPS, KMA, GEFS, MOS}`.

- [ ] **Step 5: Run GREEN and commit**

```bash
.venv/bin/pytest tests/test_prepare_gbdt_v92_mos.py tests/test_features_gbdt_v92.py tests/test_features_gbdt_v9.py tests/test_mos_gbdt_v9.py -q
git add prepare_gbdt_v92_mos.py features_gbdt_v92.py tests/test_prepare_gbdt_v92_mos.py tests/test_features_gbdt_v92.py reports/analysis_runs/gbdt_v92_mos_feature_store_audit.json
git commit -m "feat: build shared G1 MOS feature store"
```

---

### Task 3: Train and classify G1 native replays

**Files:**

- Create: `train_gbdt_v92.py`
- Create: `evaluate_gbdt_v92.py`
- Create: `tests/test_train_gbdt_v92.py`
- Create: `tests/test_evaluate_gbdt_v92.py`

**Interfaces:**

- `V92FoldArtifact(run_id, family, package, fold_id, seed, prediction_path, model_path, signature)`.
- `make_v92_model(spec: FamilySpec, seed: int) -> CatBoostRegressor | XGBRegressor`.
- `train_v92_fold(root: Path, run_id: str, fold_id: str, seed: int) -> V92FoldArtifact`.
- `evaluate_replay(root: Path, run_id: str) -> pd.DataFrame`.
- `classify_replay(rows: pd.DataFrame, contract: V92Contract) -> str`.

- [ ] **Step 1: Write failing model/parity tests**

```python
def test_models_inherit_signed_incumbent_contract() -> None:
    manifest = load_family_manifest(FAMILY_MANIFEST, CONTRACT)
    cat = make_v92_model(manifest["catboost"], 42)
    xgb = make_v92_model(manifest["xgboost"], 42)
    assert cat.get_param("loss_function") == "MAE"
    assert xgb.get_xgb_params()["objective"] == "reg:absoluteerror"


def test_compatibility_replay_is_not_exact_replay() -> None:
    result = classify_replay(compatible_but_not_exact_rows(), CONTRACT)
    assert result == "COMPATIBILITY_REPLAY"
```

Also test validation weights reach Cat Pool and XGB eval weights, clipping equality, key uniqueness, training fingerprint exactness, max-local-delta rejection, G2/G3 training rejection and unreserved fit rejection.

- [ ] **Step 2: Run RED**

```bash
.venv/bin/pytest tests/test_train_gbdt_v92.py tests/test_evaluate_gbdt_v92.py -q
```

- [ ] **Step 3: Implement paired G1 trainer and parity evaluator**

Run ID determines family/package. Persist library versions, training-row fingerprint, feature schema, best iteration, prediction/model hashes and fit reservation. Replay output records `EXACT_REPLAY`, `COMPATIBILITY_REPLAY` or `REPLAY_FAILED` for every fold and family aggregate.

- [ ] **Step 4: Execute Phase 1 — two run IDs, six fits**

```bash
.venv/bin/python train_gbdt_v92.py --root . --run-ids v92_cat_g1_native_replay v92_xgb_g1_native_replay --folds F1 F2 F3 --seed 42
.venv/bin/python evaluate_gbdt_v92.py --root . --phase replay
```

- [ ] **Step 5: Run GREEN and commit**

```bash
.venv/bin/pytest tests/test_train_gbdt_v92.py tests/test_evaluate_gbdt_v92.py tests/test_train_gbdt_v9.py -q
git add train_gbdt_v92.py evaluate_gbdt_v92.py tests/test_train_gbdt_v92.py tests/test_evaluate_gbdt_v92.py reports/analysis_runs/gbdt_v92_replay_parity.csv
git commit -m "feat: replay G1 Cat and XGB anchors"
```

---

### Task 4: Train C5/C6 on F1/F2 and freeze one F3 policy

**Files:**

- Modify: `train_gbdt_v92.py`
- Modify: `evaluate_gbdt_v92.py`
- Create: `compose_gbdt_v92.py`
- Modify: `tests/test_train_gbdt_v92.py`
- Modify: `tests/test_evaluate_gbdt_v92.py`
- Create: `tests/test_compose_gbdt_v92.py`
- Generate: `reports/analysis_runs/gbdt_v92_standalone_metrics.csv`
- Generate: `reports/analysis_runs/gbdt_v92_family_selection.json`

**Interfaces:**

- `build_three_way_contrasts(replay: pd.DataFrame, c5: pd.DataFrame, c6: pd.DataFrame) -> pd.DataFrame`.
- `compose_causal_portfolio(anchor: pd.DataFrame, replay: pd.DataFrame, package: pd.DataFrame, family: str, lambda_: float) -> pd.DataFrame`.
- `compose_deployment_portfolio(anchor: pd.DataFrame, incumbent: pd.DataFrame, package: pd.DataFrame, family: str, lambda_: float) -> pd.DataFrame`.
- `select_shared_f2_lambda(family: str, f1_rows: pd.DataFrame, contract: V92Contract) -> float | None`.
- `apply_f1_f2_mandatory_gates(history: pd.DataFrame, contract: V92Contract) -> pd.DataFrame`.
- `rank_f1_f2_candidates(gated: pd.DataFrame, bootstrap: pd.DataFrame, contract: V92Contract) -> pd.DataFrame`.
- `fold_stratified_operational_day_bootstrap(rows: pd.DataFrame, folds: tuple[str, ...], seed: int, samples: int) -> pd.DataFrame`.
- `freeze_f3_policy(history: pd.DataFrame, f1_family_selection: Mapping[str, Any], contract: V92Contract) -> Mapping[str, Any]`.
- `assert_stage_access(run_id: str, fold_id: str, selection: Mapping[str, Any]) -> None`.

- [ ] **Step 1: Write failing chronology and three-way tests**

```python
def test_f2_c5_and_c6_share_f1_selected_lambda() -> None:
    selected = select_shared_f2_lambda("catboost", f1_policy_rows(), CONTRACT)
    assert selected in {0.25, 0.50, 1.00}
    assert f2_policy("catboost", "C5", selected).lambda_ == selected
    assert f2_policy("catboost", "C6", selected).lambda_ == selected


def test_f3_policy_freezes_family_package_and_lambda() -> None:
    f1_selection = f1_family_selection()
    policy = freeze_f3_policy(f1_f2_history(), f1_selection, CONTRACT)
    assert set(policy) >= {"family", "package", "lambda", "history_hash"}
    assert policy["package"] in {"C5", "C6"}
    family = policy["family"]
    assert policy["lambda"] == f1_selection[family]["lambda"]
    assert len(policy["allowed_f3_run_ids"]) == 1
```

Also test C5−replay, C6−C5 and C6−replay reconciliation; F1 opening OR rule; F2 cannot change shared lambda; pooled metrics are recomputed from rows; fold means cannot select; deployment is primary; and nonselected F3 access fails. Build both portfolio forms through `compose_gbdt_v92.py`, not duplicated arithmetic in the evaluator. For a compatibility replay, assert before ranking that pooled F1+F2 causal and deployment Total are each `>= +0.0003`, causal and deployment FiCR are each `>= 0`, `abs(Total_causal - Total_deployment) <= 0.0003`, and `abs(FiCR_causal - FiCR_deployment) <= 0.0006`.

Shared-lambda tests must prove that selection uses the best of C5/C6 at each lambda, freezes only the family-level lambda for F2, and does not silently select the package from F1.

Mandatory gates run before ranking. Among passing Cat C5, Cat C6, XGB C5 and XGB C6 candidates, freeze this exact tie-break: deployment pooled F1+F2 Total; deployment pooled FiCR; causal pooled Total; worst G1 hard-cohort delta; F1/F2 fold-stratified operational-day bootstrap deployment Total 5th percentile; smaller effective portfolio movement; C5 before C6; CatBoost before XGBoost. Numeric keys advance on ties within `1e-12`; NaN fails the gate. Tests force a tie at each earlier key so every later key is exercised. Bootstrap tests prove F1/F2 strata are sampled independently and `00:00` belongs to the preceding frozen operational day.

Add held-out label mutation tests: mutating every F2 label leaves F1 replay/model artifact hashes, F1 lambda, opened families and serialized F1 selection byte-identical; mutating every F3 label leaves selected family/package, F1-frozen lambda, F3 fitted-input schema and authorized seed run ID byte-identical. Reading F3 results must not change candidate identity or conditional seed run ID.

- [ ] **Step 2: Run RED**

```bash
.venv/bin/pytest tests/test_train_gbdt_v92.py tests/test_evaluate_gbdt_v92.py tests/test_compose_gbdt_v92.py -q
```

- [ ] **Step 3: Implement frozen chronology, portfolio arithmetic and selection**

Implement C5/C6 training authorization, shared-lambda freeze, causal/deployment composition, compatibility gates, operational-day bootstrap and the eight-part gated ranking. Persist F1 family selections before opening F2 and make the F3 policy copy its lambda only from that signed F1 record.

- [ ] **Step 4: Execute F1 — four run IDs, four fits**

```bash
.venv/bin/python train_gbdt_v92.py --root . --run-ids v92_cat_g1_c5_interaction v92_cat_g1_c6_full_mos v92_xgb_g1_c5_interaction v92_xgb_g1_c6_full_mos --folds F1 --seed 42
.venv/bin/python evaluate_gbdt_v92.py --root . --phase f1-opening
```

- [ ] **Step 5: Execute opened families on F2 — zero to four fits**

```bash
.venv/bin/python train_gbdt_v92.py --root . --authorized-selection reports/analysis_runs/gbdt_v92_family_selection.json --folds F2 --seed 42
.venv/bin/python evaluate_gbdt_v92.py --root . --phase f2-selection
```

Write one frozen F3 policy chosen from gated pooled F1+F2 candidates. The JSON retains every family’s F1-frozen lambda and copies, rather than reselects, the chosen family’s value into the F3 policy. If no policy passes, write `CLOSED_NO_F2_POLICY` and reserve no F3 fit.

- [ ] **Step 6: Add descriptive diversity evidence**

Record native/C5/C6 residual correlation, Cat/LGB and XGB/LGB correlation change, near-6/near-8 class disagreement, high-wind, source-disagreement top decile and external-missing slices. Mark every slice `selection_eligible=false`. Report standalone C5/C6 component deltas under `family_transferability` and frozen-weight portfolio deltas under `deployment_value`; never rank one as if it were the other.

- [ ] **Step 7: Run GREEN and commit**

```bash
.venv/bin/pytest tests/test_train_gbdt_v92.py tests/test_evaluate_gbdt_v92.py tests/test_compose_gbdt_v92.py -q
git add train_gbdt_v92.py evaluate_gbdt_v92.py compose_gbdt_v92.py tests/test_train_gbdt_v92.py tests/test_evaluate_gbdt_v92.py tests/test_compose_gbdt_v92.py reports/analysis_runs/gbdt_v92_standalone_metrics.csv reports/analysis_runs/gbdt_v92_family_selection.json
git commit -m "feat: freeze V9.2 G1 family package policy"
```

Maximum generation budget after Task 4: `14/17`.

---

### Task 5: Evaluate one F3 policy through causal and deployment portfolios

**Files:**

- Modify: `compose_gbdt_v92.py`
- Modify: `tests/test_compose_gbdt_v92.py`
- Modify: `train_gbdt_v92.py`
- Modify: `evaluate_gbdt_v92.py`
- Generate: `reports/analysis_runs/gbdt_v92_portfolio_metrics.csv`
- Generate: `reports/analysis_runs/gbdt_v92_ficr_migration.csv`

**Interfaces:**

- Reuse and extend: `compose_causal_portfolio(...)`, `compose_deployment_portfolio(...)` from Task 4.
- `evaluate_v92_portfolio(anchor: pd.DataFrame, candidate: pd.DataFrame, contract: V92Contract) -> Mapping[str, Any]`.
- `actual_weighted_migration(anchor: pd.DataFrame, candidate: pd.DataFrame) -> pd.DataFrame`.
- Reuse: `fold_stratified_operational_day_bootstrap(..., folds=("F2", "F3"), ...)` from `evaluate_gbdt_v92.py`.

- [ ] **Step 1: Write failing portfolio and bootstrap tests**

```python
def test_causal_portfolio_uses_replay_delta() -> None:
    result = compose_causal_portfolio(anchor(), replay(), package(), "catboost", 0.5)
    expected = anchor_prediction() + 0.5 * 0.70 * (
        package_prediction() - replay_prediction()
    )
    np.testing.assert_allclose(result["prediction"], expected)


def test_g2_g3_remain_byte_identical() -> None:
    result = compose_causal_portfolio(anchor(), replay(), package(), "xgboost", 1.0)
    pd.testing.assert_series_equal(
        result.loc[result.target.ne("kpx_group_1"), "prediction"],
        anchor().loc[anchor().target.ne("kpx_group_1"), "prediction"],
    )


def test_bootstrap_stratifies_f2_and_f3_operational_days() -> None:
    result = fold_stratified_operational_day_bootstrap(
        prequential_rows(), folds=("F2", "F3"), seed=92042, samples=2000
    )
    assert result.attrs["sampled_day_counts"] == {"F2": f2_day_count(), "F3": f3_day_count()}
    assert result.attrs["block_key"] == "operational_day"
```

Also test exact family weights, clipping after arithmetic, matched keys, causal/deployment parity for exact replay, the compatibility six-part pooled gate, deployment-primary decisions, FiCR migration reconciliation, G1 hard cohorts, and bootstrap metric recomputation from resampled raw rows rather than daily-score averaging. Explicitly reject calendar-date blocks, pooled F2/F3 day sampling and any sample that changes either fold’s sampled day count.

- [ ] **Step 2: Run RED**

```bash
.venv/bin/pytest tests/test_compose_gbdt_v92.py -q
```

- [ ] **Step 3: Implement F3 composition and promotion gates**

Extend the Task 4 composer with F2/F3 prequential evaluation, actual-weighted migration, hard-cohort gates and fold-stratified bootstrap output. Reuse the signed F1 lambda and reject any attempt to derive a new lambda from F2 or F3 rows.

- [ ] **Step 4: Train only the frozen F3 policy — zero or one fit**

```bash
.venv/bin/python train_gbdt_v92.py --root . --authorized-selection reports/analysis_runs/gbdt_v92_family_selection.json --folds F3 --seed 42
```

- [ ] **Step 5: Compose and run final gates**

```bash
.venv/bin/python compose_gbdt_v92.py --root . --selection reports/analysis_runs/gbdt_v92_family_selection.json --write-metrics
```

Write F2, F3 and prequential F2+F3 metrics for causal and deployment forms, with deployment as the promotion primary. Compatibility replay must pass design section 7's six-part guard on prequential rows. The 2,000-sample stability guard resamples F2 operational days and F3 operational days independently, concatenates the paired raw rows, and recomputes official metrics. F3 is accept/reject only. A failed promotion writes one terminal reason and reserves no seed fit.

- [ ] **Step 6: Run GREEN and commit**

```bash
.venv/bin/pytest tests/test_compose_gbdt_v92.py tests/test_evaluate_gbdt_v92.py tests/test_compose_gbdt_v9.py -q
git add compose_gbdt_v92.py train_gbdt_v92.py evaluate_gbdt_v92.py tests/test_compose_gbdt_v92.py reports/analysis_runs/gbdt_v92_portfolio_metrics.csv reports/analysis_runs/gbdt_v92_ficr_migration.csv
git commit -m "feat: evaluate one V9.2 G1 transfer policy"
```

Maximum generation budget after Task 5: `15/17`.

---

### Task 6: Confirm one policy, close out and publish the existing dashboard lineage

**Files:**

- Create: `confirm_gbdt_v92.py`
- Create: `closeout_gbdt_v92.py`
- Create: `tests/test_closeout_gbdt_v92.py`
- Create after evidence: `reports/gbdt_v92_external_family_transfer_report_ko.md`
- Modify: `report_results.py`
- Modify: `tests/test_gbdt_v9_dashboard_scope.py`
- Modify: `README.md`
- Modify: `docs/dashboard_usage.md`
- Modify: `scripts/colab_train.py`
- Generate: `reports/analysis_runs/gbdt_v92_confirmation.json`
- Generate: `reports/analysis_runs/gbdt_v92_budget_reconciliation.json`
- Generate: `reports/analysis_runs/gbdt_v92_closeout.md`
- Generate: `reports/analysis_runs/gbdt_v92_closeout_manifest.json`

**Interfaces:**

- `authorize_seed_run(selection: Mapping[str, Any], run_id: str, seed: int) -> None`.
- `compose_seed_deployment(anchor: pd.DataFrame, incumbent: pd.DataFrame, package_seed137: pd.DataFrame, selection: Mapping[str, Any]) -> pd.DataFrame`.
- `run_seed_confirmation(root: Path, selection_path: Path, seed: int = 137) -> Mapping[str, Any]`.
- `reconcile_v92_budget(root: Path) -> Mapping[str, Any]`.
- `closeout_v92(root: Path) -> Mapping[str, Any]`.
- `load_gbdt_v92_dashboard_run() -> dict[str, Any]`.

- [ ] **Step 1: Write failing confirmation/closeout tests**

```python
def test_seed_run_must_match_frozen_family_and_package() -> None:
    selection = frozen_selection(family="catboost", package="C6")
    authorize_seed_run(selection, "v92_cat_g1_c6_full_mos_seed137", 137)
    with pytest.raises(V92StageAccessError):
        authorize_seed_run(selection, "v92_cat_g1_c5_interaction_seed137", 137)


def test_seed_confirmation_is_deployment_only() -> None:
    selection = frozen_selection(family="catboost", package="C6", lambda_=0.5)
    assert selection["lambda"] == selection["f1_family_selection"]["catboost"]["lambda"]
    result = compose_seed_deployment(anchor(), incumbent(), package_seed137(), selection)
    expected = anchor_prediction() + 0.5 * 0.70 * (
        package_seed137_prediction() - incumbent_prediction()
    )
    np.testing.assert_allclose(result["prediction"], expected)
    assert "causal" not in run_seed_confirmation_payload(result)


def test_closeout_blocks_submission_without_provenance() -> None:
    result = closeout_from_evidence(
        promotion_pass=True,
        confirmation_pass=True,
        budget_pass=True,
        provenance_pass=False,
    )
    assert result["predictive_state"] == "PROMOTION_PASS"
    assert result["operational_state"] == "BUDGET_PASS"
    assert result["provenance_state"] == "HOLD_KMA_PROVENANCE"
    assert result["terminal_state"] == "HOLD_EXTERNAL_PROVENANCE"
    assert result["submission_authorized"] is False
```

Also test the seed ledger permits exactly one conditional run ID with F2/F3 keys, rejects duplicate `run_id/fold_id/seed`, rejects a second package run ID, and enforces `seed137 unique run_id <= 1` plus `seed137 completed fits <= 2`. Confirmation tests compare seed-137 deployment prequential Total, FiCR and worst hard-cohort delta with seed-42 deployment direction/performance and record metric degradation; causal/deployment direction mismatch is not a seed gate.

Dashboard tests require a physical Markdown report, signed manifest, all three result-state axes plus terminal state, G1-only target scope, separate family-transferability/deployment-value sections, C5/C6/MOS charts, and no fallback to V9/V9.1 values when V9.2 artifacts are missing.

- [ ] **Step 2: Run RED**

```bash
.venv/bin/pytest tests/test_closeout_gbdt_v92.py tests/test_gbdt_v9_dashboard_scope.py -q
```

- [ ] **Step 3: Implement deployment-only confirmation and multi-axis closeout**

Implement the signed-incumbent seed composer, one-run/two-fit authorization, seed-42 comparison, budget reconciliation, result-axis mapping and terminal precedence. Confirmation payload schema rejects causal fields and closeout preserves predictive evidence when provenance is on hold.

- [ ] **Step 4: Run one conditional seed confirmation — zero or two fits**

```bash
.venv/bin/python confirm_gbdt_v92.py --root . --selection reports/analysis_runs/gbdt_v92_family_selection.json --folds F2 F3 --seed 137
```

If Task 5 failed, write `NOT_RUN_UPSTREAM_CLOSED` and reserve zero fits.

Use the selected family/package and its F1-frozen lambda. Compose only `P_v3 + lambda * family_weight * (P_package_seed137 - P_signed_incumbent)`; do not subtract the seed-42 native replay and do not emit causal seed metrics. Compare seed-137 deployment direction and performance against the promoted seed-42 deployment evidence.

- [ ] **Step 5: Reconcile execution and write signed closeout**

```bash
.venv/bin/python closeout_gbdt_v92.py --root . --write-report
```

Hash every consumed config and summary, include cache-reused or rebuilt MOS lineage, count discarded fits, and emit `predictive_state`, `operational_state`, `provenance_state`, one detailed `decision_reason` and one precedence-derived `terminal_state`. Keep `submission_authorized=false` by default and reject `_submit.csv` from this lineage. Provenance hold must not hide whether predictive promotion passed.

- [ ] **Step 6: Add dashboard and Colab commands**

`scripts/colab_train.py` exposes only `v92-mos`, `v92-replay`, `v92-f1-packages`, `v92-opened-f2`, `v92-selected-f3`, `v92-confirm`. `report_results.py` loads bounded V9.2 JSON/CSV/MD only after manifest verification. The Korean closeout report separates standalone family transferability from frozen-weight deployment value and always leaves `V9.3: G3 XGBoost native replay vs G3 XGBoost + C5 interaction, MOS off` in the follow-up queue; a V9.2 failure is not described as failure of all external family transfer.

```bash
.venv/bin/python report_results.py --dashboard-only
```

- [ ] **Step 7: Run full verification**

```bash
.venv/bin/pytest -q \
  tests/test_gbdt_v92.py \
  tests/test_prepare_gbdt_v92_mos.py \
  tests/test_features_gbdt_v92.py \
  tests/test_train_gbdt_v92.py \
  tests/test_evaluate_gbdt_v92.py \
  tests/test_compose_gbdt_v92.py \
  tests/test_closeout_gbdt_v92.py \
  tests/test_gbdt_v9_dashboard_scope.py \
  tests/test_repository_artifact_policy.py
git diff --check
test "$(wc -c < reports/dashboard.html)" -lt 4000000
test "$(wc -c < reports/results_manifest.json)" -lt 4000000
```

- [ ] **Step 8: Commit bounded closeout evidence**

```bash
git add confirm_gbdt_v92.py closeout_gbdt_v92.py tests/test_closeout_gbdt_v92.py report_results.py tests/test_gbdt_v9_dashboard_scope.py README.md docs/dashboard_usage.md scripts/colab_train.py reports/gbdt_v92_external_family_transfer_report_ko.md reports/analysis_runs/gbdt_v92_confirmation.json reports/analysis_runs/gbdt_v92_budget_reconciliation.json reports/analysis_runs/gbdt_v92_closeout.md reports/analysis_runs/gbdt_v92_closeout_manifest.json reports/dashboard.html reports/results_manifest.json
git commit -m "feat: close out G1-only V9.2 transfer"
```

---

## Phase and run briefing

| Phase | 목적 | Max run IDs | Generation fits | MOS fits |
|---|---|---:|---:|---:|
| Phase 0 | 계약·MOS store·feature identity 감사 | 0 | 0 | cache 0 / rebuild 20 |
| Phase 1 | G1 Cat/XGB native replay | 2 | 6 | 0 |
| Phase 2 | Cat/XGB C5/C6 F1 | 4 | 4 | 0 |
| Phase 3 | Open family C5/C6 F2 및 F3 freeze | 0 | 0–4 | 0 |
| Phase 4 | 선택 family/package F3 | 0 | 0–1 | 0 |
| Phase 5 | 선택 policy seed 137 F2/F3 | 0–1 | 0–2 | 0 |
| Phase 6 | Closeout·report·dashboard | 0 | 0 | 0 |
| **전체 최대** |  | **7** | **17** | **cache 0 / rebuild 20** |

실행 순서는 Phase 0 → Phase 1 → Phase 2 F1 → opening gate → Phase 3 F2 → F3 policy freeze → Phase 4 F3 → promotion gate → Phase 5 seed → Phase 6 closeout이다. 중간 gate가 닫히면 이후 model fit을 예약하지 않고 closeout만 실행한다.
