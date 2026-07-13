# GBDT V3 Phase 1 Weight Sweep Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Spatial backbone과 모델 hyperparameter를 고정한 채 LightGBM, CatBoost, XGBoost의 sample-weight 정책을 rolling OOF로 비교하고 Phase 1 결과를 대시보드와 Git main에 게시한다.

**Architecture:** `weights_gbdt_v3.py`가 leakage-safe weight policy 계산을 담당하고, `train_gbdt_weight_sweep_v3.py`가 후보 catalog, 학습/cache, coarse/fine gate, 분포 감사, 한국어 report 및 dashboard 등록을 담당한다. 기존 `train_gbdt_backbone_v3.py`와 alpha=1.85 artifact는 수정하지 않고 fingerprint를 검증한 reference로 재사용한다.

**Tech Stack:** Python 3.11, NumPy, pandas, LightGBM, CatBoost, XGBoost, unittest, 기존 SeaWind report/dashboard pipeline.

## Global Constraints

- 검증 schema는 `rolling_3fold_v3_frozen`과 동일한 OOF key를 사용한다.
- LightGBM backbone은 `spatial_full_hardened`, CatBoost/XGBoost backbone은 `spatial_full`로 고정한다.
- model family, objective, feature, hyperparameter를 weighting과 동시에 바꾸지 않는다.
- model selection은 unweighted official score의 `mean - 0.3 * std`를 사용한다.
- validation target은 weighted early stopping metric에만 사용하고 train normalization 통계에는 사용하지 않는다.
- report는 한국어 Markdown 하나만 생성한다.
- 기존 v2 및 Phase 0/0.5 artifact를 덮어쓰지 않는다.

---

### Task 1: Leakage-safe Weight Policies

**Files:**
- Create: `weights_gbdt_v3.py`
- Create: `tests/test_weights_gbdt_v3.py`

**Interfaces:**
- Produces: `WeightPolicy(kind: str, alpha: float | None, beta: float | None)`
- Produces: `FittedWeightPolicy(policy: WeightPolicy, normalization_mean: float)`
- Produces: `fit_weight_policy(actual, target, policy) -> FittedWeightPolicy`
- Produces: `FittedWeightPolicy.transform(actual, target) -> np.ndarray`

- [x] **Step 1: Write failing tests** for generation, official-focus, mixed multiplication, fold-train-only normalization, and invalid parameters.
- [x] **Step 2: Run red test** with `python -m unittest tests.test_weights_gbdt_v3 -v`; expect import failure because `weights_gbdt_v3` does not exist.
- [x] **Step 3: Implement minimal immutable policy objects** and raw/normalized weight calculations using the target capacity and official threshold `0.10 * capacity`.
- [x] **Step 4: Run green test** with `python -m unittest tests.test_weights_gbdt_v3 -v`; expect all tests to pass.

### Task 2: Candidate Catalog, Training, and Cache

**Files:**
- Create: `train_gbdt_weight_sweep_v3.py`
- Create: `tests/test_train_gbdt_weight_sweep_v3.py`

**Interfaces:**
- Consumes: `WeightPolicy`, `fit_weight_policy`, Phase 0 backbone helpers, `build_feature_bundle()`.
- Produces: `WeightSweepSpec`, `coarse_candidate_specs()`, `fine_generation_specs()`, `train_candidate()`.
- Produces per candidate: submit CSV, OOF, fold metrics, validation metrics, raw test predictions, feature schema, config fingerprint, and dashboard prediction run.

- [x] **Step 1: Write failing catalog/signature tests** asserting exact family backbones, coarse alpha/beta grids, run-id uniqueness, and reference alpha=1.85 mapping.
- [x] **Step 2: Run red test** with `python -m unittest tests.test_train_gbdt_weight_sweep_v3 -v`; expect import failure.
- [x] **Step 3: Implement the catalog and trainer** using fitted fold-train normalization for fit/validation weights, unweighted official metrics for selection, strict artifact signatures, and explicit weighted eval MAE storage.
- [x] **Step 4: Run green unit tests** and compile the new modules.

### Task 3: Gates, Distribution Audit, and Phase Report

**Files:**
- Modify: `train_gbdt_weight_sweep_v3.py`
- Modify: `tests/test_train_gbdt_weight_sweep_v3.py`

**Interfaces:**
- Produces: `select_generation_winners()`, `build_distribution_audit()`, `create_weight_sweep_summary()`.
- Produces: `reports/analysis_runs/gbdt_v3_weight_sweep_summary.csv`, `reports/analysis_runs/gbdt_v3_weight_distribution_audit.csv`, `reports/analysis_runs/gbdt_v3_weight_sweep.json`, and `reports/gbdt_v3_weight_sweep_report_ko.md`.

- [x] **Step 1: Write failing pure-function tests** for robust score, LightGBM fine-sweep gate, family winner selection, and 5% volume warning.
- [x] **Step 2: Run red tests** and confirm failures are caused by missing functions.
- [x] **Step 3: Implement gate/report functions and CLI** supporting `--stage coarse`, `--stage fine`, `--stage all`, `--summary-only`, and explicit candidate selection.
- [x] **Step 4: Run all unit tests and compilation checks**.

### Task 4: Execute Full Phase 1 and Verify Artifacts

**Files:**
- Create/update: `open/*_v3_models/`, `open/*_v3_submit.csv`
- Create/update: `reports/runs/*`, `reports/analysis_runs/*`, `reports/gbdt_v3_weight_sweep_report_ko.md`, `reports/results_manifest.json`, `reports/dashboard.html`
- Modify: `docs/gbdt_weighted_ensemble_upgrade_plan_v3.md`

**Interfaces:**
- Consumes: local competition data and installed GBDT libraries.
- Produces: family별 best generation alpha, LightGBM official/mixed comparison, OOF-aligned artifacts, prediction-distribution audit, dashboard run.

- [x] **Step 1: Run coarse sweep**, reusing validated alpha=1.85 artifacts.
- [x] **Step 2: Apply the predeclared fine-sweep gate** and run only eligible neighboring alpha candidates.
- [x] **Step 3: Rebuild summary/dashboard** and record Phase 1 results in the v3 plan.
- [x] **Step 4: Verify OOF fingerprints, duplicate/missing keys, candidate metrics, distribution warnings, dashboard manifest registration, and submission constraints**.

### Task 5: Publish to Main

**Files:**
- Stage only Phase 0/0.5 and Phase 1 code, documentation, reports, dashboard artifacts, and approved model/result artifacts.

**Interfaces:**
- Produces: commits on local `main` and `origin/main` updated to the verified commit.

- [ ] **Step 1: Inspect status, diff, and artifact sizes**; exclude raw train/test data and unrelated files.
- [ ] **Step 2: Run fresh full verification** immediately before commit.
- [ ] **Step 3: Commit with concise messages** and push with `git push origin main`.
- [ ] **Step 4: Verify local HEAD equals `origin/main`** and report the commit plus dashboard contents.
