# GBDT V8 Selective External Rescue Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** G3의 GFS+LDAPS hard failure 중 외부 예보가 matched base-only residual correction보다 실제로 더 잘 복구하는 행을 fold-safe하게 찾고, 그 행에만 제한 보정을 적용해 V3 anchor 대비 official score를 개선한다.

**Architecture:** 기존 G3 Version A의 inference-safe external block과 V3 OOF를 재사용한다. 먼저 direct external forecast는 F1 discovery에만 사용하고, 동일 구조의 base-only/external residual pair로 deployment label을 다시 만든다. Native-only gate와 external-aware gate를 분리한 A/B/C/D arm을 forward-nested F2/F3에서 평가하고, F3에는 F1+F2로 동결한 단일 policy만 투입한다. 최종 refit과 제출 파일 생성은 robustness, distribution, provenance gate 통과 후에만 허용한다.

**Tech Stack:** Python 3.12, pandas, NumPy, scikit-learn, LightGBM, pytest, 기존 V3 official metric, `rolling_3fold_v3_frozen`, G3 Version A feature lineage 및 closeout infrastructure.

## Global Constraints

- Core target은 `kpx_group_3` 하나이며 G1/G2 prediction은 V3와 byte-equivalent value parity를 유지한다.
- Open-Meteo, target-time observation, 실제 SCADA 상태, actual-derived inference feature는 금지한다.
- Phase 1A의 direct external label은 discovery 전용이며 detector target으로 사용할 수 없다.
- Deployment detector의 primary target은 matched external residual이 matched base-only residual보다 FiCR class를 개선하는 행이다.
- FiCR help는 unit-price migration 자체로 정의하며 `0.005` threshold를 붙이지 않는다. `0.005`는 nMAE material label에만 쓴다.
- Arm B의 gate와 residual model은 모두 external-free여야 한다.
- F1은 direct discovery only다. F2 matched-residual evidence의 frozen chronological detector split으로 F3 policy 하나를 동결하고, F3는 accept/reject에만 사용한다.
- 모든 metric은 fold delta 평균이 아니라 동일 row key를 합친 뒤 공식식으로 재계산한다.
- 모든 prediction과 oracle/policy 계산은 `clip(prediction, 0, capacity)`를 동일하게 적용한다.
- Forecast artifact run 최대 6개, detector artifact run 최대 8개, local policy 최대 30개, 실제 제출 최대 3개다.
- 제출용 provenance 승인 전에는 `_submit.csv` suffix 파일을 만들 수 없다.
- 모든 LightGBM 실행은 `LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib`를 사용한다.

### Chronology amendment after Phase 0/1A audit

G3 anchor·family OOF가 `2023-07-01` F1 validation부터만 존재하므로 pre-F1 matched residual training label을 leakage-safe하게 만들 수 없다. 따라서 이후 Task 3~7은 다음 계약을 원 계획의 `F1 inner-OOF` 문구보다 우선한다.

```text
F1: direct external discovery only
F2: fit residual pair on F1 OOF -> first matched-residual discovery/selection
F3: fit residual pair on F1+F2 -> one F2-frozen policy accept/reject
```

Residual exact feature·model·weight·artifact·fit contract는 `configs/gbdt_v8_residual_contract.json`에 동결한다. V3 base-family nested refit과 old stopped-v2 probability는 금지한다. Phase 0~4 budget은 residual artifact `5개`, fixed LightGBM fit `10회`다.

---

## File Map

**Create:**

- `configs/gbdt_v8_hard_row_contract.json` — metric, label, run budget, gate, tie-break, robustness 수치 동결.
- `configs/gbdt_v8_external_candidate_catalog.json` — direct discovery block과 residual pair catalog.
- `v8_selective_external_rescue.py` — 공통 contract, FiCR price, labels, lineage, aligned metrics.
- `evaluate_gbdt_v8_oracle.py` — Phase 0 integrity와 Phase 1A/1B oracle·paired audit.
- `train_gbdt_v8_residual_pairs.py` — matched base-only/external residual OOF와 final refit.
- `train_gbdt_v8_detectors.py` — native hard detector, external-help detector, availability ablation.
- `compose_gbdt_v8_policies.py` — A/B/C/D arm, bounded correction, forward single-policy selection.
- `confirm_gbdt_v8_policy.py` — paired bootstrap, seed/resampling robustness, promotion gate.
- `closeout_gbdt_v8.py` — final portfolio, distribution guard, manifest, submission authorization.
- `tests/test_v8_selective_external_rescue.py`
- `tests/test_evaluate_gbdt_v8_oracle.py`
- `tests/test_train_gbdt_v8_residual_pairs.py`
- `tests/test_train_gbdt_v8_detectors.py`
- `tests/test_compose_gbdt_v8_policies.py`
- `tests/test_confirm_gbdt_v8_policy.py`
- `tests/test_closeout_gbdt_v8.py`
- `tests/test_v8_dashboard_scope.py`

**Modify:**

- `report_results.py` — V8 lifecycle, metrics, decision, report를 dashboard에 로드.
- `README.md` — V8 설계·구현 계획·결과 링크와 현재 상태.
- `docs/dashboard_usage.md` — V8 dashboard source contract.
- `scripts/colab_train.py` — local test 통과 후 명시적 V8 phase command 등록.

**Generated at runtime:**

- `configs/gbdt_v8_phase2_survivors.json`
- `configs/gbdt_v8_detector_catalog.json`
- `configs/gbdt_v8_f2_policy_catalog.json`
- `configs/gbdt_v8_f3_policy_catalog.json`
- `configs/gbdt_v8_artifact_manifest.json`
- `configs/gbdt_v8_publication_manifest.json`
- `reports/artifacts/gbdt_v8_*/`
- `reports/analysis_runs/gbdt_v8_*.csv`
- `reports/analysis_runs/gbdt_v8_*.json`
- `reports/gbdt_v8_selective_external_rescue_report_ko.md`

---

### Task 1: Freeze the V8 contract and implement label semantics

**Files:**

- Create: `configs/gbdt_v8_hard_row_contract.json`
- Create: `configs/gbdt_v8_external_candidate_catalog.json`
- Create: `v8_selective_external_rescue.py`
- Create: `tests/test_v8_selective_external_rescue.py`

**Interfaces:**

- `load_v8_contract(path: Path) -> V8Contract`
- `ficr_unit_price(error_rate: pd.Series) -> pd.Series`
- `build_discovery_help_labels(frame: pd.DataFrame) -> pd.DataFrame`
- `build_incremental_residual_help_labels(frame: pd.DataFrame) -> pd.DataFrame`
- `assert_valid_detector_target(label_name: str, source: str) -> None`
- `official_metrics_on_aligned_rows(frame: pd.DataFrame, prediction_column: str) -> dict[str, float]`

- [ ] **Step 1: Write failing boundary, namespace, and causal-label tests**

```python
def test_ficr_help_does_not_require_half_percent_error_gain() -> None:
    frame = residual_label_frame(anchor_error=0.082, base_error=0.082, external_error=0.079)
    labels = build_incremental_residual_help_labels(frame)
    assert bool(labels.loc[0, "incremental_external_help_vs_base_only_ficr_any"])
    assert not bool(labels.loc[0, "incremental_external_help_vs_base_only_nmae_material"])


def test_external_better_than_anchor_but_worse_than_base_is_not_incremental_help() -> None:
    frame = residual_label_frame(anchor_error=0.12, base_error=0.06, external_error=0.07)
    labels = build_incremental_residual_help_labels(frame)
    assert not bool(labels.loc[0, "incremental_external_help_vs_base_only_ficr_any"])
    assert not bool(labels.loc[0, "incremental_external_help_vs_base_only_nmae_material"])


def test_direct_discovery_label_cannot_be_detector_target() -> None:
    with pytest.raises(ValueError, match="discovery label"):
        assert_valid_detector_target(
            "discovery_help_vs_anchor_ficr_any",
            "direct_external_forecast",
        )
```

- [ ] **Step 2: Run RED tests**

Run:

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_v8_selective_external_rescue.py -q
```

Expected: collection fails because `v8_selective_external_rescue` and the frozen contract do not exist.

- [ ] **Step 3: Add the frozen JSON contract**

The contract must encode these exact values:

```json
{
  "version": "gbdt_v8_contract_v1",
  "target": "kpx_group_3",
  "fold_schema": "rolling_3fold_v3_frozen",
  "official_cf_min": 0.10,
  "ficr_boundaries": {"full": 0.06, "partial": 0.08},
  "nmae_material_gain": 0.005,
  "strong_error_gain": 0.010,
  "discovery_min_rows": 100,
  "discovery_min_days": 20,
  "discovery_oracle_gain_min": 0.0003,
  "deployment_gain_min": 0.0003,
  "external_incremental_gain_min": 0.0002,
  "availability_capture_drop_block": 0.10,
  "material_opposite": {
    "portfolio": -0.0002,
    "ficr": -0.0004,
    "hard_cohort": -0.0010
  },
  "policy": {
    "weights": [0.05, 0.10, 0.15, 0.20],
    "caps": [0.10, 0.15, 0.20],
    "coverage": [0.05, 0.10, 0.20],
    "fixed_control": {"weight": 0.10, "cap": 0.15, "coverage": 0.10},
    "f3_policy_count": 1
  },
  "bootstrap": {"repetitions": 1000, "seed": 20260718}
}
```

Candidate catalog direct blocks are exactly `gefs_mean`, `gefs_spread`, `kma_safe`, `ecmwf_det`, `ecmwf_enfo`, and `ecmwf_det_enfo`; survivor count is capped at two. Store and verify the canonical SHA-256 of each JSON payload.

- [ ] **Step 4: Implement label and metric functions**

Use strict `error_rate > 0.08` for `hard_primary`; FiCR unit prices are 4, 3, 0. Incremental labels compare matched residual predictions, and every output row stores `help_label_source="matched_external_residual"`. Reject detector targets whose source is `direct_external_forecast`.

- [ ] **Step 5: Run GREEN tests and commit**

Run the Task 1 pytest command; expected all tests pass.

```bash
git add configs/gbdt_v8_hard_row_contract.json configs/gbdt_v8_external_candidate_catalog.json v8_selective_external_rescue.py tests/test_v8_selective_external_rescue.py
git commit -m "feat: freeze V8 rescue contract"
```

---

### Task 2: Build Phase 0 integrity and Phase 1A direct discovery audit

**Files:**

- Create: `evaluate_gbdt_v8_oracle.py`
- Create: `tests/test_evaluate_gbdt_v8_oracle.py`

**Interfaces:**

- `canonical_g3_oof(frame: pd.DataFrame, label: str) -> pd.DataFrame`
- `audit_candidate_inventory(root: Path, catalog: V8CandidateCatalog) -> pd.DataFrame`
- `screen_direct_candidates(anchor: pd.DataFrame, candidates: Mapping[str, pd.DataFrame], contract: V8Contract) -> tuple[pd.DataFrame, pd.DataFrame]`
- `select_f1_survivors(metrics: pd.DataFrame, contract: V8Contract) -> dict[str, object]`

- [ ] **Step 1: Write failing integrity and F1-only selection tests**

Test exact OOF keys, timestamp uniqueness, clipping, native replay compatibility, Open-Meteo rejection, and that changing F2/F3 labels cannot change the selected Phase 1A survivors. Add a test that fewer than 100 positives with oracle gain `>=0.0003` returns `INSUFFICIENT_FREQUENCY_HIGH_VALUE` without promotion.

- [ ] **Step 2: Run RED tests**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_evaluate_gbdt_v8_oracle.py -q
```

Expected: collection fails because `evaluate_gbdt_v8_oracle` does not exist.

- [ ] **Step 3: Reuse frozen G3 Version A artifacts without retraining**

Read native and direct external OOF from `reports/artifacts/g3a_*`. Align on `target`, `fold_id`, and `forecast_kst_dtm`; use only F1 for discovery metrics and labels. Compute `improved_any_rate`, material gain/harm, P10/median/mean gain, FiCR migrations, actual-weighted gain, and oracle portfolio-equivalent gain.

- [ ] **Step 4: Persist Phase 0/1A evidence**

Write:

```text
reports/analysis_runs/gbdt_v8_integrity_audit.json
reports/analysis_runs/gbdt_v8_candidate_inventory.csv
reports/analysis_runs/gbdt_v8_hard_row_oracle_metrics.csv
reports/analysis_runs/gbdt_v8_hard_row_oracle_migration.csv
reports/analysis_runs/gbdt_v8_discovery_help_labels.parquet
```

The discovery label artifact must declare `help_label_source=direct_external_forecast` and `detector_target_eligible=false`.

- [ ] **Step 5: Run GREEN tests and commit**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_evaluate_gbdt_v8_oracle.py -q
git add evaluate_gbdt_v8_oracle.py tests/test_evaluate_gbdt_v8_oracle.py
git commit -m "feat: add V8 direct external oracle audit"
```

---

### Task 3: Train matched base-only and external residual pairs

**Files:**

- Create: `configs/gbdt_v8_residual_contract.json`
- Create: `train_gbdt_v8_residual_pairs.py`
- Create: `tests/test_train_gbdt_v8_residual_pairs.py`

**Interfaces:**

- `ResidualCandidate(run_id: str, external_blocks: tuple[str, ...])`
- `residual_feature_columns(bundle: FeatureBundle, external_blocks: tuple[str, ...]) -> tuple[str, ...]`
- `train_residual_candidate(candidate: ResidualCandidate, stage: str, root: Path) -> dict[str, Path]`
- `run_residual_batch(root: Path, survivors_path: Path) -> list[dict[str, object]]`

- [ ] **Step 1: Freeze the residual contract, then write failing schema-parity and chronology tests**

Use the exact contract in `.superpowers/sdd/task-3-context-audit.md`: 41 ordered native/time features, 11 ordered prediction-context features, physical ECMWF lineage delta with availability excluded, fixed 200-tree deterministic L1 LightGBM, mixed A2.25/B0.25 weighting, and 3 artifact runs/6 fits. Assert base-only lineage is limited to `GFS`, `LDAPS`, `PREDICTION_CONTEXT`, `TIME`, and `STATIC`; external candidates add only their frozen block. Assert identical row keys, objective, hyperparameters, seed, weighting, clipping, and feature order for matched pairs. F1 must return `UNAVAILABLE_NO_PRE_F1_OOF_CONTEXT` with zero prediction rows. Mutating F2/F3 validation actual cannot alter the corresponding prediction.

- [ ] **Step 2: Run RED tests**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_train_gbdt_v8_residual_pairs.py -q
```

Expected: collection fails because the residual training module does not exist.

- [ ] **Step 3: Implement the matched training path**

Train target `actual - anchor_prediction` with one frozen shallow LightGBM architecture. Produce:

```text
F1: no matched residual prediction
F2: fit 4,416 aligned F1 OOF rows, predict 4,368 F2 rows
F3: fit 8,784 aligned F1+F2 OOF rows, predict 4,410 F3 rows
FINAL: disabled until Phase 4 promotion
```

Artifact runs are one base-only run plus the two approved external survivors. Training label is `(actual - anchor_prediction) / 21000`; do not reuse the repository signed residual column. Store raw residual CF prediction, clipped corrected prediction, training-row fingerprint, feature lineage, schema hash, environment fingerprint, exact weight fingerprint, and model files. Do not use stopped-v2 probability.

- [ ] **Step 4: Add the Colab phase command only after local parity tests pass**

Register `v8-residual-pairs` in `scripts/colab_train.py`. The command must consume committed contract/catalog hashes and refuse a dirty catalog.

- [ ] **Step 5: Run GREEN tests and commit**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_train_gbdt_v8_residual_pairs.py -q
git add train_gbdt_v8_residual_pairs.py tests/test_train_gbdt_v8_residual_pairs.py scripts/colab_train.py
git commit -m "feat: train V8 matched residual pairs"
```

---

### Task 4: Rebuild deployment labels and select Phase 2 survivors

**Files:**

- Modify: `evaluate_gbdt_v8_oracle.py`
- Modify: `tests/test_evaluate_gbdt_v8_oracle.py`

**Interfaces:**

- `evaluate_matched_residual_pairs(anchor, base_only, external, contract) -> tuple[pd.DataFrame, pd.DataFrame]`
- `select_phase2_survivors(f1_metrics: pd.DataFrame, f2_metrics: pd.DataFrame, contract: V8Contract) -> dict[str, object]`

- [ ] **Step 1: Add failing matched-label and pooled-metric tests**

Test `help_label_source=matched_external_residual`, FiCR-any versus nMAE-material separation, and exact incremental FiCR gain mass. F1 direct label may not enter this artifact. Verify F2 and F3 are scored separately on aligned rows; pooled F2+F3 is descriptive only.

- [ ] **Step 2: Run the focused test and confirm RED**

Run the Task 2 pytest command; expected missing matched-evaluation functions.

- [ ] **Step 3: Implement Phase 1B evaluation**

Write `gbdt_v8_incremental_residual_help_labels.parquet` and `gbdt_v8_paired_residual_metrics.csv`. Labels contain F2/F3 matched predictions only and mark F2 as selection, F3 as held-out. Phase 2 opens only when F2 external-minus-base score is nonnegative, actual-weighted error gain is positive, FiCR migration net value is positive, and material-help mass favors external. Store exactly one F2-selected survivor for F3 in `configs/gbdt_v8_phase2_survivors.json`; a second candidate is descriptive next-lineage only.

- [ ] **Step 4: Run GREEN tests and commit**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_evaluate_gbdt_v8_oracle.py -q
git add evaluate_gbdt_v8_oracle.py tests/test_evaluate_gbdt_v8_oracle.py
git commit -m "feat: evaluate V8 incremental residual benefit"
```

---

### Task 5: Train native and external-aware detectors

**Files:**

- Create: `train_gbdt_v8_detectors.py`
- Create: `tests/test_train_gbdt_v8_detectors.py`

**Interfaces:**

- `native_detector_features(columns: Sequence[str]) -> tuple[str, ...]`
- `external_detector_features(columns: Sequence[str], include_availability: bool) -> tuple[str, ...]`
- `fit_factorized_gate(train: pd.DataFrame, valid: pd.DataFrame, spec: DetectorSpec) -> pd.DataFrame`
- `fit_joint_gate(train: pd.DataFrame, valid: pd.DataFrame, spec: DetectorSpec) -> pd.DataFrame`
- `score_detector_operating_points(rows: pd.DataFrame, budgets: Sequence[float]) -> pd.DataFrame`
- `availability_dependence_decision(primary: Mapping[str, float], ablation: Mapping[str, float]) -> str`

- [ ] **Step 1: Write failing feature-lineage and operating-point tests**

Reject actual, residual, error, FiCR class, raw issue datetime, raw availability datetime, absolute calendar lead, and collection timestamp. Native feature schema must contain no external lineage. Primary external-aware detector excludes availability flags; secondary ablation may include only `external_available_flag`, `fallback_cycle_flag`, and bounded lead category.

- [ ] **Step 2: Add failing detector target tests**

Factorized help and joint gate must use F2 `incremental_external_help_vs_base_only_ficr_any`. Freeze detector selection split to train `2024-01-01..2024-04-30 23:00` and validate `2024-05-01..2024-06-30 23:00`. Test top-10% actual-weighted `incremental_ficr_gain_mass` capture and the exact `0.10` availability capture-drop block.

- [ ] **Step 3: Run RED tests**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_train_gbdt_v8_detectors.py -q
```

Expected: collection fails because detector functions do not exist.

- [ ] **Step 4: Implement five-run detector catalog**

Implement `factorized_logistic`, `factorized_shallow_lgb`, `joint_logistic`, `joint_shallow_lgb`, and conditional `predicted_hard_control`. Compare candidates only on the frozen F2 detector train/valid chronology, select one, refit it on all F2 matched labels, and predict F3 once. Evaluate AUC/PR lift for diagnostics, but gate on top-budget gain capture, precision lift, calibration, and minimum positive row/day evidence. Do not use F3 to select detector family.

- [ ] **Step 5: Persist detector artifacts and run GREEN**

Write the detector catalog, row scores, operating points, calibration, common-condition slices, availability ablation, and decision artifacts listed in the V8 spec.

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_train_gbdt_v8_detectors.py -q
git add train_gbdt_v8_detectors.py tests/test_train_gbdt_v8_detectors.py
git commit -m "feat: add V8 external-help detectors"
```

---

### Task 6: Compose A/B/C/D policies with strict forward selection

**Files:**

- Create: `compose_gbdt_v8_policies.py`
- Create: `tests/test_compose_gbdt_v8_policies.py`

**Interfaces:**

- `compose_policy_arms(frame: pd.DataFrame, policy: PolicySpec) -> pd.DataFrame`
- `select_single_policy(history: pd.DataFrame, catalog: Sequence[PolicySpec], contract: V8Contract) -> PolicySpec`
- `freeze_stage_catalog(stage: str, history_folds: tuple[str, ...], policy: PolicySpec, output: Path) -> Path`
- `paired_arm_metrics(rows: pd.DataFrame) -> pd.DataFrame`

- [ ] **Step 1: Write failing arm-attribution tests**

Arm B must use native-only gate plus base-only residual; C external-aware gate plus base-only residual; D external-aware gate plus external residual. Assert no external lineage in B. Assert `C-B`, `D-C`, `D-B`, and `D-A` reconcile with direct official score and FiCR differences on identical keys. F2 detector-valid rows select one F3 policy; F3 does not select anything.

- [ ] **Step 2: Write failing bounded-correction and F3-freeze tests**

Test shift clipping before capacity clipping, weights `{0.05,0.10,0.15,0.20}`, caps `{0.10,0.15,0.20}`, and coverage budgets `{0.05,0.10,0.20}`. F3 catalog may use only frozen F2 detector-validation evidence and must contain exactly one policy. Mutating any F3 actual or metric after catalog creation must not change the policy hash.

- [ ] **Step 3: Run RED tests**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_compose_gbdt_v8_policies.py -q
```

Expected: collection fails because the policy module does not exist.

- [ ] **Step 4: Implement deterministic policy evaluation**

Screen the fixed control first. F2 detector-valid evidence selects exactly one F3 policy using the frozen tie-break: higher D-B total, higher D-A total, higher FiCR migration value, lower correction magnitude, lower external coverage, lexical policy id. Any second candidate is recorded as `EXPLORATORY_NEXT_LINEAGE` and cannot enter F3 competition.

- [ ] **Step 5: Run GREEN tests and commit**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_compose_gbdt_v8_policies.py -q
git add compose_gbdt_v8_policies.py tests/test_compose_gbdt_v8_policies.py
git commit -m "feat: compose V8 causal policy arms"
```

---

### Task 7: Confirm the frozen F3 policy

**Files:**

- Create: `confirm_gbdt_v8_policy.py`
- Create: `tests/test_confirm_gbdt_v8_policy.py`

**Interfaces:**

- `paired_day_block_bootstrap(rows: pd.DataFrame, repetitions: int, seed: int) -> pd.DataFrame`
- `material_opposite(metrics: Mapping[str, float], contract: V8Contract) -> bool`
- `confirmation_decision(metrics: pd.DataFrame, bootstrap: pd.DataFrame, contract: V8Contract) -> dict[str, object]`

- [ ] **Step 1: Write failing bootstrap and exact-threshold tests**

Bootstrap 1,000 day blocks with seed `20260718`, require D-B 95% lower bound `>0`, and keep positive-rate descriptive only. Test exact material-opposite boundaries: D-B portfolio `<=-0.0002`, D-B FiCR `<=-0.0004`, or worst hard cohort `<=-0.0010` returns `HOLD_UNSTABLE_CONFIRMATION`.

- [ ] **Step 2: Run RED tests**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_confirm_gbdt_v8_policy.py -q
```

Expected: collection fails because the confirmation module does not exist.

- [ ] **Step 3: Implement frozen-policy robustness**

Retrain only the selected base-only and external residual pair with seed `20260718`; run matching detector perturbation or deterministic day-block resampling. Do not select a new block, detector, weight, cap, or coverage. Apply the Phase 4 gate on F3 held-out rows only. Pooled F2+F3 is descriptive and cannot authorize promotion.

- [ ] **Step 4: Run GREEN tests and commit**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_confirm_gbdt_v8_policy.py -q
git add confirm_gbdt_v8_policy.py tests/test_confirm_gbdt_v8_policy.py
git commit -m "feat: confirm frozen V8 rescue policy"
```

---

### Task 8: Final refit, distribution guard, and submission authorization

**Files:**

- Create: `closeout_gbdt_v8.py`
- Create: `tests/test_closeout_gbdt_v8.py`

**Interfaces:**

- `coverage_shift_guard(oof: pd.DataFrame, test: pd.DataFrame, contract: V8Contract) -> dict[str, object]`
- `compose_v8_portfolio(anchor: pd.DataFrame, g3_prediction: pd.DataFrame) -> pd.DataFrame`
- `derive_submission_authorization(evidence: Mapping[str, object]) -> str`
- `build_information_gain_queue(arms: Mapping[str, pd.DataFrame], authorization: str) -> list[dict[str, object]]`

- [ ] **Step 1: Write failing integrity, coverage, and authorization tests**

Assert G1/G2 exact parity, G3 concrete change, clipping, no NaN/Inf, row/column order, and `prediction == kpx_group_3`. Test warning/block OR logic using target×fold×year_month coverage: for median `>=0.01`, warning at `max(0.02,2*IQR)` or ratio outside `[0.5,2]`, block at `max(0.05,3*IQR)` or ratio outside `[1/3,3]`; low-base median uses absolute `0.02/0.05`.

- [ ] **Step 2: Write failing provenance and information-queue tests**

Without submission-grade GEFS/KMA/ECMWF provenance, local `test_predictions.parquet` is allowed but `_submit.csv` creation must fail. Authorized queue order is D primary, B external-free control, C gate-contribution control.

- [ ] **Step 3: Run RED tests**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_closeout_gbdt_v8.py -q
```

Expected: collection fails because the closeout module does not exist.

- [ ] **Step 4: Implement final refit and fail-closed closeout**

Run one final external residual refit plus one final detector refit only after Phase 4 PASS. Build artifact/publication manifests with file hashes, schema fingerprints, source lineage, environment, contract hashes, and authorization. Generate local predictions first; submission candidates only after provenance and distribution gates pass.

- [ ] **Step 5: Run GREEN tests and commit**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_closeout_gbdt_v8.py -q
git add closeout_gbdt_v8.py tests/test_closeout_gbdt_v8.py
git commit -m "feat: close out V8 selective rescue"
```

---

### Task 9: Publish V8 lifecycle and evidence to dashboard and main docs

**Files:**

- Modify: `report_results.py`
- Create: `tests/test_v8_dashboard_scope.py`
- Modify: `README.md`
- Modify: `docs/dashboard_usage.md`

**Interfaces:**

- `load_v8_dashboard_run() -> dict[str, object]`
- Dashboard section shows lifecycle, budgets, oracle, paired residual, detector, A/B/C/D, confirmation, distribution, authorization, and report link.

- [ ] **Step 1: Write failing dashboard source tests**

Test that dashboard data is loaded only when manifest hashes and closeout schema validate; stale or missing artifacts show a blocked lifecycle instead of silently using partial results. Assert README links the V8 design, implementation plan, and final Korean report.

- [ ] **Step 2: Run RED tests**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_v8_dashboard_scope.py -q
```

Expected: tests fail because V8 dashboard loading does not exist.

- [ ] **Step 3: Implement dashboard and docs integration**

Reuse the validated G3 Version A loader pattern in `report_results.py`. Never scan unmanifested artifact directories. Display D-B and D-A separately, label F2 as selection evidence and F3 as held-out evidence, and show pooled F2+F3 as descriptive only.

- [ ] **Step 4: Run GREEN tests and commit**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest tests/test_v8_dashboard_scope.py -q
git add report_results.py tests/test_v8_dashboard_scope.py README.md docs/dashboard_usage.md
git commit -m "feat: publish V8 rescue evidence"
```

---

### Task 10: End-to-end verification and execution handoff

**Files:**

- Verify: all files above
- Generate after execution: `reports/gbdt_v8_selective_external_rescue_report_ko.md`

- [ ] **Step 1: Run the focused V8 suite**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest \
  tests/test_v8_selective_external_rescue.py \
  tests/test_evaluate_gbdt_v8_oracle.py \
  tests/test_train_gbdt_v8_residual_pairs.py \
  tests/test_train_gbdt_v8_detectors.py \
  tests/test_compose_gbdt_v8_policies.py \
  tests/test_confirm_gbdt_v8_policy.py \
  tests/test_closeout_gbdt_v8.py \
  tests/test_v8_dashboard_scope.py -q
```

Expected: all V8 tests pass.

- [ ] **Step 2: Run affected regression tests**

```bash
LD_LIBRARY_PATH=/config/workspace/.tools/seawind-lgbm/lib .venv/bin/pytest \
  tests/test_evaluate_gbdt_regime_detectability_v5.py \
  tests/test_evaluate_gbdt_external_regime_v6.py \
  tests/test_evaluate_gbdt_routing_v7.py \
  tests/test_g3_external_version_a.py \
  tests/test_g3_version_a_dashboard_scope.py -q
```

Expected: all affected lineage tests pass.

- [ ] **Step 3: Verify formatting, forbidden tokens, and worktree scope**

```bash
git diff --check
rg -n -i 'open.?meteo' configs/gbdt_v8_* v8_selective_external_rescue.py evaluate_gbdt_v8_oracle.py train_gbdt_v8_residual_pairs.py train_gbdt_v8_detectors.py compose_gbdt_v8_policies.py confirm_gbdt_v8_policy.py closeout_gbdt_v8.py
git status --short
```

Expected: `git diff --check` is clean; Open-Meteo appears only in explicit forbidden-contract validation; unrelated untracked artifacts remain unstaged.

- [ ] **Step 4: Review implementation against the frozen questions**

Confirm all three are answered separately:

1. D-A: full V8 deployment improves the V3 anchor.
2. D-B: external data adds value beyond fully external-free conditional residual correction.
3. C-B and D-C: external value comes from gate, residual forecast, or both.

- [ ] **Step 5: Commit the verified handoff**

```bash
git add reports/gbdt_v8_selective_external_rescue_report_ko.md
git commit -m "docs: report V8 selective external rescue"
```

Do not create or upload submission CSVs unless closeout status is `READY_FOR_INFORMATION_SUBMISSION`.
