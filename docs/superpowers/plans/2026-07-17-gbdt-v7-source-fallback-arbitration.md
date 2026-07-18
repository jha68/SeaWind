# GBDT V7 Source Fallback and Arbitration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 기존 V3 ensemble의 정상 예측을 보존하면서, 원시 LDAPS/GFS 결측에는 동일 LightGBM slot의 deterministic fallback을 적용하고, 두 source가 물리적으로 크게 충돌할 때에만 독립 외부예보 합의로 bounded source arbitration을 수행한다.

**Architecture:** Phase 0A는 label을 전혀 로드하지 않는 별도 process로 원시 가용성·10m 물리 gap·source 독립성·feature lineage 계약을 hash로 동결한다. Phase 0B는 그 hash를 변경하지 않은 채 official coverage만 계산한다. Phase 1은 V3와 같은 fold/objective/weighting을 쓰는 LightGBM source expert 5개와 masked replay control 1개를 만든다. Phase 2~4는 신규 학습 없이 V3의 LightGBM slot에만 deterministic delta를 적용하고 forward-nested F2/F3 증거로 승격을 판정한다.

**Tech Stack:** Python 3.12, pandas, NumPy, LightGBM, joblib, pytest, 기존 V3 validation/weighting/metric/dashboard pipeline

## Global Constraints

- 기준 명세: docs/superpowers/specs/2026-07-17-gbdt-v7-source-fallback-arbitration-design.md
- 선행 조건: docs/superpowers/plans/2026-07-17-gbdt-v6-core-closeout.md 완료
- 작업 디렉터리: /config/workspace/SeaWind
- Python/pytest는 반드시 .venv/bin/python, .venv/bin/pytest를 사용한다.
- 사용자 소유 변경인 reports/analysis_runs/gbdt_v4_candidate_diagnostics.json, data/processed/api_checks/external_data/, logs/는 수정·삭제·커밋하지 않는다.
- Open-Meteo path·column·artifact는 load, join, feature, vote, fallback에 모두 금지한다.
- 운영일 D는 D 01:00~D+1 00:00; cutoff는 D-1 14:00 KST; forecast availability는 엄격히 cutoff보다 빨라야 한다.
- Phase 0A는 open/train/train_labels.csv, open/sample_submission.csv, OOF prediction, residual, official metric artifact를 import/load할 수 없다.
- 결측 상태는 imputation 전 raw cell/grid availability로만 판정한다.
- primary arbitration vector는 common 10m U/V만 사용한다. 50/80/100m는 expert feature 또는 diagnostic일 수 있지만 consensus median에는 넣지 않는다.
- full ensemble과 single-family expert를 직접 convex blend하지 않는다. 항상 P_anchor + s_lgb × (P_routed_lgb − P_both_lgb)를 사용한다.
- CatBoost/XGBoost prediction은 변경하지 않는다. LGB slot weight는 G1 0.20, G2 0.50, G3 0.05로 동결한다.
- Phase 1까지 최대 6 artifact run, 54 outer-fold fit, 15 final refit이다. Phase 5는 이 계획에서 구현·실행하지 않는다.
- test prediction은 test_predictions.parquet만 허용한다. provenance 및 Phase 4 승격 전 _submit.csv/submission.csv를 생성하면 테스트 실패다.
- 결과를 본 뒤 availability threshold, gap formula, routing catalog를 수정하지 않는다. 변경 시 새 exploratory catalog와 새 hash를 사용하고 기존 confirmatory evidence와 합치지 않는다.
- 각 task 완료 후 해당 task의 파일만 stage/commit한다.

---

## Frozen Phase 0A Contract

구현 전에 다음 값을 configs/gbdt_v7_source_quality_contract_seed.json으로 고정한다. 실행 결과값을 넣는 파일이 아니라 teacher-blind builder 입력이다.

~~~json
{
  "version": "gbdt_v7_source_quality_contract_seed_v1",
  "operational_cutoff": "D-1 14:00 Asia/Seoul",
  "strict_cutoff": true,
  "target_local_grid_count": 4,
  "availability_thresholds": {
    "usable_min_fraction": 0.75,
    "degraded_min_fraction": 0.25
  },
  "required_vector_sets": {
    "GFS": [
      ["heightAboveGround_10_10u", "heightAboveGround_10_10v"],
      ["heightAboveGround_100_100u", "heightAboveGround_100_100v"]
    ],
    "LDAPS": [
      ["heightAboveGround_10_10u", "heightAboveGround_10_10v"],
      [
        "heightAboveGround_50_50MUmax",
        "heightAboveGround_50_50MUmin",
        "heightAboveGround_50_50MVmax",
        "heightAboveGround_50_50MVmin"
      ]
    ]
  },
  "physical_gap": {
    "q": 0.75,
    "high_gap_quantile": 0.90,
    "weights": {"uv": 0.50, "speed": 0.20, "direction": 0.15, "dispersion": 0.15},
    "scale_floor": {"uv_mps": 1.0, "speed_mps": 0.5, "dispersion_mps": 0.5},
    "direction_min_wind_mps": 2.0,
    "absolute_floor": {
      "uv_mps": 3.0,
      "speed_mps": 2.0,
      "direction_deg": 60.0,
      "direction_min_wind_mps": 4.0
    }
  },
  "independence_families": {
    "NOAA_GFS_FAMILY": ["gfs", "gefs"],
    "KMA_FAMILY": ["ldaps", "kma_safe"],
    "ECMWF_FAMILY": ["ecmwf_det", "ecmwf_enfo", "ecmwf_thermo"]
  },
  "allowed_external_fallback_sources": [
    "gefs",
    "kma_safe",
    "ecmwf_det",
    "ecmwf_enfo",
    "ecmwf_thermo"
  ],
  "forbidden_v7_sources": [
    "station_d2",
    "station_mos",
    "open_meteo_history"
  ],
  "consensus": {
    "minimum_independent_family_votes": 2,
    "excluded_primary_vote_families": ["NOAA_GFS_FAMILY", "KMA_FAMILY"],
    "canonical_height": "10m_uv"
  },
  "lgb_slot_weights": {
    "kpx_group_1": 0.20,
    "kpx_group_2": 0.50,
    "kpx_group_3": 0.05
  },
  "final_delta_cap_capacity_fraction": 0.03,
  "open_meteo_forbidden": true
}
~~~

가용성은 target 최근접 4개 grid에서 required vector set별 완전한 cell 비율을 계산한 뒤 모든 vector set 중 최소 비율로 분류한다.

~~~text
minimum fraction >= 0.75          -> usable
0.25 <= minimum fraction < 0.75   -> degraded
minimum fraction < 0.25           -> unusable
cutoff alignment failure          -> unusable
~~~

---

## Task 1: Phase 0A forecast-only loader와 raw availability contract 구현

**Files:**

- Create: configs/gbdt_v7_source_quality_contract_seed.json
- Create: source_quality_gbdt_v7.py
- Create: tests/test_source_quality_gbdt_v7.py
- Reuse: features_gbdt_v2.py의 load_turbine_info, grid_distance_table
- Reuse: validation_gbdt_v3.py의 canonical_sha256

- [ ] **Step 1: seed config를 위 Frozen Contract와 동일한 JSON 의미로 추가한다.**

Hash는 seed 본문에 넣지 않는다. builder가 자기 필드를 제외한 canonical JSON hash를 최종 contract에 기록한다.

- [ ] **Step 2: teacher-blind loader와 availability 테스트를 먼저 작성한다.**

필수 테스트:

~~~python
def test_phase0a_loader_reads_forecasts_but_not_targets(monkeypatch, tmp_path):
    forbidden = {"train_labels.csv", "sample_submission.csv"}
    original = pd.read_csv

    def guarded_read_csv(path, *args, **kwargs):
        assert Path(path).name not in forbidden
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", guarded_read_csv)
    inputs = load_forecast_only_inputs(tmp_path / "open")
    assert set(inputs.train) == {"GFS", "LDAPS"}
    assert set(inputs.test) == {"GFS", "LDAPS"}


@pytest.mark.parametrize(
    ("fractions", "expected"),
    [
        ([1.0, 0.75], "usable"),
        ([1.0, 0.50], "degraded"),
        ([1.0, 0.00], "unusable"),
    ],
)
def test_source_state_uses_worst_required_vector_set(fractions, expected):
    assert classify_source_state(fractions, cutoff_ok=True) == expected
~~~

추가 테스트:

- 최근접 4개 grid 중 3개 완전은 usable, 2개 완전은 degraded, 0개는 unusable
- required vector component 하나만 NaN이어도 해당 grid incomplete
- data_available_kst_dtm이 cutoff와 같으면 strict cutoff 실패
- 연속 missing hour가 날짜 경계에서도 올바르게 계산
- raw mask 복원 불가 시 BLOCKED_RAW_MASK_UNAVAILABLE
- imputation 이후 값으로 raw source state를 다시 계산하지 않음

- [ ] **Step 3: 테스트가 예상대로 실패하는지 확인한다.**

~~~bash
.venv/bin/pytest tests/test_source_quality_gbdt_v7.py -v
~~~

Expected: source_quality_gbdt_v7 import failure.

- [ ] **Step 4: forecast-only data model과 public API를 구현한다.**

Data classes:

~~~python
@dataclass(frozen=True)
class ForecastOnlyInputs:
    train: dict[str, pd.DataFrame]
    test: dict[str, pd.DataFrame]
    turbine_info: pd.DataFrame


@dataclass(frozen=True)
class AvailabilityResult:
    rows: pd.DataFrame
    target_grid_map: pd.DataFrame
    audit: dict[str, object]
~~~

Public API:

~~~text
load_forecast_only_inputs(data_dir: Path) -> ForecastOnlyInputs
operational_cutoff(forecast_kst_dtm: Series) -> Series
target_local_grid_map(weather, source, turbine_info, top_n=4) -> DataFrame
raw_source_availability(weather, source, target_grid_map, contract) -> DataFrame
classify_source_state(required_set_fractions, cutoff_ok) -> str
consecutive_unusable_hours(state_series) -> Series
~~~

Loader가 읽을 수 있는 파일은 다음 다섯 종류뿐이다.

~~~text
open/train/gfs_train.csv
open/train/ldaps_train.csv
open/test/gfs_test.csv
open/test/ldaps_test.csv
open/info.xlsx
~~~

Timestamp는 KST-naive 입력을 Asia/Seoul timezone-aware로 정규화한 뒤 비교한다. 원본 row order와 raw NaN mask를 보존한다.

- [ ] **Step 5: 테스트를 통과시킨다.**

~~~bash
.venv/bin/pytest tests/test_source_quality_gbdt_v7.py -k "loader or source_state or raw or cutoff or consecutive" -v
~~~

- [ ] **Step 6: Task 1을 커밋한다.**

~~~bash
git add configs/gbdt_v7_source_quality_contract_seed.json source_quality_gbdt_v7.py tests/test_source_quality_gbdt_v7.py
git commit -m "feat: freeze V7 raw source availability contract"
~~~

---

## Task 2: 10m physical gap, stage-history scaler, external source independence 구현

**Files:**

- Modify: source_quality_gbdt_v7.py
- Modify: tests/test_source_quality_gbdt_v7.py
- Create at runtime: configs/gbdt_v7_source_quality_contract.json
- Create at runtime: reports/analysis_runs/gbdt_v7_external_source_selection.csv
- Create at runtime: reports/analysis_runs/gbdt_v7_source_availability.csv
- Create at runtime: reports/analysis_runs/gbdt_v7_physical_gap_audit.csv

- [ ] **Step 1: gap component와 source family 테스트를 먼저 추가한다.**

~~~python
def test_wrapped_direction_and_low_wind_gate():
    assert wrapped_angle_difference_deg(350.0, 10.0) == pytest.approx(20.0)
    low = physical_gap_components(
        u_gfs=1.0, v_gfs=0.0, u_ldaps=0.0, v_ldaps=1.0,
        sd_gfs=0.2, sd_ldaps=0.3,
    )
    assert low["direction_on"] is False
    assert low["direction_term"] == 0.0


def test_stage_history_scalers_do_not_see_evaluation_fold(gap_rows):
    f2 = fit_stage_gap_contract(gap_rows, history_folds=("F1",), evaluation_fold="F2")
    f3 = fit_stage_gap_contract(gap_rows, history_folds=("F1", "F2"), evaluation_fold="F3")
    assert set(f2["fit_folds"]) == {"F1"}
    assert set(f3["fit_folds"]) == {"F1", "F2"}


def test_independence_family_deduplicates_products():
    rows = pd.DataFrame({
        "source_id": ["ecmwf_det", "ecmwf_enfo"],
        "u10": [2.0, 4.0],
        "v10": [1.0, 3.0],
    })
    votes = build_family_votes(rows, SOURCE_FAMILIES)
    assert len(votes) == 1
    assert votes.iloc[0]["independence_family"] == "ECMWF_FAMILY"
~~~

추가 테스트:

- component missing 시 남은 fixed weight 재정규화
- U/V와 speed가 모두 없으면 gap unavailable
- high-gap은 stage q90과 material absolute floor를 모두 통과
- F2는 F1 history, F3는 F1+F2, test는 full OOF history
- GEFS와 KMA는 primary arbitration vote 제외
- 독립 family 2개 미만이면 INDEPENDENT_CONSENSUS_UNAVAILABLE
- source selection CSV 필수 field 및 Open-Meteo 부재

- [ ] **Step 2: 테스트가 실패하는지 확인한다.**

~~~bash
.venv/bin/pytest tests/test_source_quality_gbdt_v7.py -k "gap or direction or stage or independence or consensus" -v
~~~

- [ ] **Step 3: exact gap formula를 구현한다.**

Public API:

~~~text
target_local_u10_v10(weather, source, target_grid_map) -> DataFrame
physical_gap_components(u_gfs, v_gfs, u_ldaps, v_ldaps, sd_gfs, sd_ldaps) -> dict
fit_stage_gap_contract(rows, history_folds, evaluation_fold) -> dict
score_physical_gap(rows, stage_contract) -> DataFrame
material_physical_gap(rows) -> Series
~~~

수식과 floor는 seed config를 그대로 사용한다. 각 scaled component는 0~5로 clip한다. Predicted CF, month, hour, lead time은 score에 넣지 않는다.

- [ ] **Step 4: source selection과 Phase 0A writer를 구현한다.**

Public API:

~~~text
select_external_sources(v6_source_audit, seed_contract) -> DataFrame
build_family_votes(rows, source_families) -> DataFrame
build_phase0a_contract(seed, availability, gap_rows, source_selection) -> dict
write_phase0a_artifacts(root, contract, availability, gap_rows, source_selection) -> dict[str, Path]
~~~

Source selection schema:

~~~text
target, source_id, provider, independence_family, canonical_height,
eligible_for_fallback, eligible_for_consensus, exclusion_reason,
cutoff_state, coverage_state
~~~

기존 reports/analysis_runs/gbdt_v6_external_source_audit.csv의 local_state와 cutoff evidence는 재사용하되 target metric은 읽지 않는다. V7은 forecast fallback 연구이므로 station observation/residual 및 terrain block을 자동 포함하지 않는다. Seed allowlist에 없는 source는 NOT_FORECAST_SOURCE_V7로 제외한다. 최종 contract는 stage별 scaler/q90, source-selection SHA256, availability SHA256, config SHA256을 포함한다.

- [ ] **Step 5: Phase 0A CLI와 teacher-blind guard를 구현한다.**

~~~bash
.venv/bin/python source_quality_gbdt_v7.py phase0a \
  --seed configs/gbdt_v7_source_quality_contract_seed.json \
  --data-dir open \
  --v6-source-audit reports/analysis_runs/gbdt_v6_external_source_audit.csv
~~~

CLI import graph에서도 metrics_gbdt_v5, train label, OOF prediction을 로드하지 않는다.

- [ ] **Step 6: 테스트를 통과시키고 커밋한다.**

~~~bash
.venv/bin/pytest tests/test_source_quality_gbdt_v7.py -v
git add source_quality_gbdt_v7.py tests/test_source_quality_gbdt_v7.py
git commit -m "feat: implement V7 physical gap and source independence"
~~~

---

## Task 3: Phase 0B label-based coverage audit를 별도 process로 구현

**Files:**

- Create: evaluate_source_quality_gbdt_v7.py
- Create: tests/test_evaluate_source_quality_gbdt_v7.py
- Create at runtime: reports/analysis_runs/gbdt_v7_evaluation_coverage.csv
- Create at runtime: reports/analysis_runs/gbdt_v7_phase0_decision.json
- Create at runtime: reports/gbdt_v7_phase0_report_ko.md

- [ ] **Step 1: contract immutability와 evidence classification 테스트를 작성한다.**

~~~python
def test_phase0b_does_not_mutate_phase0a_contract(v7_contract, labels_path):
    before = file_sha256(v7_contract)
    build_phase0b_coverage(v7_contract, labels_path)
    assert file_sha256(v7_contract) == before


def test_confirmatory_fold_minimum_is_required():
    summary = {
        "total_days": 30,
        "total_rows": 200,
        "F2": {"days": 9, "rows": 60, "actual_mass_fraction": 0.005},
        "F3": {"days": 10, "rows": 60, "actual_mass_fraction": 0.005},
    }
    assert classify_missingness_evidence(summary) == (
        "SAFETY_ONLY_INSUFFICIENT_CONFIRMATORY_EVIDENCE"
    )
~~~

추가 테스트:

- official row는 actual >= 0.1 × capacity
- 전체 minimum은 30 distinct day와 200 official row
- F2/F3 각각 10 day, 60 row, target-fold official actual mass 0.5%
- Phase 0A hash mismatch 즉시 실패
- Phase 0A config를 변경하거나 label field를 추가하지 않음
- target별 G12-F2/F3와 G3-F2/F3 mapping 정확성

- [ ] **Step 2: 테스트가 실패하는지 확인한다.**

~~~bash
.venv/bin/pytest tests/test_evaluate_source_quality_gbdt_v7.py -v
~~~

- [ ] **Step 3: evaluator와 CLI를 구현한다.**

Public API:

~~~text
load_frozen_phase0a_contract(path) -> dict
attach_oof_fold_roles(rows, fold_definitions) -> DataFrame
official_coverage(rows, labels, capacities) -> DataFrame
classify_missingness_evidence(summary) -> str
build_phase0b_coverage(contract_path, labels_path) -> tuple[DataFrame, dict]
write_phase0b_artifacts(coverage, decision, report_path) -> dict[str, Path]
~~~

Run:

~~~bash
.venv/bin/python evaluate_source_quality_gbdt_v7.py \
  --contract configs/gbdt_v7_source_quality_contract.json \
  --labels open/train/train_labels.csv
~~~

Decision에는 target×route evidence status, natural missing total, F2/F3 minimum, arbitration readiness, Phase 1 허용 role과 exact fit budget을 기록한다.

- [ ] **Step 4: 테스트를 통과시키고 커밋한다.**

~~~bash
.venv/bin/pytest tests/test_evaluate_source_quality_gbdt_v7.py -v
git add evaluate_source_quality_gbdt_v7.py tests/test_evaluate_source_quality_gbdt_v7.py
git commit -m "feat: audit V7 evaluation coverage after contract freeze"
~~~

---

## Task 4: Source-pure feature bundles와 explicit lineage manifest 구현

**Files:**

- Create: features_gbdt_v7.py
- Create: tests/test_features_gbdt_v7.py
- Reuse: features_gbdt_v2.py의 prepare_weather, aggregate_weather_global_from_prepared, aggregate_weather_spatial_from_prepared, calendar_features
- Reuse: external_features_gbdt_v6.py의 join_external_blocks
- Create at runtime: reports/analysis_runs/gbdt_v7_feature_lineage_manifest.csv

- [ ] **Step 1: source contamination 차단 테스트를 먼저 작성한다.**

~~~python
def test_gfs_bundle_has_no_ldaps_or_cross_source_lineage(v7_feature_bundle):
    selected = v7_feature_bundle.roles["P_gfs_lgb"].columns
    assert all(
        v7_feature_bundle.lineage[column].issubset({"GFS", "TIME", "STATIC"})
        for column in selected
    )


def test_cross_source_feature_is_rejected_by_metadata_not_name():
    lineage = {"innocent_name": frozenset({"GFS", "LDAPS"})}
    with pytest.raises(ValueError, match="source lineage"):
        validate_role_allowlist(
            ["innocent_name"], lineage, {"GFS", "TIME", "STATIC"}
        )
~~~

추가 테스트:

- ext-only bundle에 GFS/LDAPS 없음
- train/test schema와 column order 동일
- source-only bundle은 raw source 하나에서 독립 생성
- external feature의 source_id와 independence_family lineage 보존
- ECMWF는 G3 role만 허용
- Open-Meteo token/path/column 즉시 실패
- column order가 바뀌면 schema hash 변경

- [ ] **Step 2: 테스트가 실패하는지 확인한다.**

~~~bash
.venv/bin/pytest tests/test_features_gbdt_v7.py -v
~~~

- [ ] **Step 3: lineage-aware bundle을 구현한다.**

Data classes:

~~~python
@dataclass(frozen=True)
class RoleFeatureFrames:
    train: dict[str, pd.DataFrame]
    test: dict[str, pd.DataFrame]
    columns: dict[str, tuple[str, ...]]
    schema_hash: dict[str, str]


@dataclass(frozen=True)
class V7FeatureBundle:
    labels: pd.DataFrame
    sample_keys: pd.DataFrame
    roles: dict[str, RoleFeatureFrames]
    lineage: dict[str, frozenset[str]]
    lineage_manifest: pd.DataFrame
~~~

Public API:

~~~text
build_source_frame(raw_source, source, turbine_info, target) -> DataFrame
build_external_frame(contract, target) -> tuple[DataFrame, lineage]
combine_role_frames(role, target, source_frames, external_frame, calendar, static) -> DataFrame
validate_role_allowlist(columns, lineage, allowed_lineages) -> None
build_v7_feature_bundle(data_dir, external_contract, source_selection) -> V7FeatureBundle
write_feature_lineage_manifest(bundle, path) -> None
~~~

GFS/LDAPS source frame은 기존 완성된 양-source bundle에서 column을 빼는 방식이 아니라 raw source별로 독립 생성한다.

- [ ] **Step 4: role allowlist를 구현한다.**

~~~python
ROLE_ALLOWLISTS = {
    "P_gfs_lgb": frozenset({"GFS", "TIME", "STATIC"}),
    "P_ldaps_lgb": frozenset({"LDAPS", "TIME", "STATIC"}),
    "P_gfs_ext_lgb": frozenset({"GFS", "EXTERNAL", "TIME", "STATIC"}),
    "P_ldaps_ext_lgb": frozenset({"LDAPS", "EXTERNAL", "TIME", "STATIC"}),
    "P_ext_only_lgb": frozenset({"EXTERNAL", "TIME", "STATIC"}),
}
~~~

External column에는 EXTERNAL과 EXTERNAL:source_id를 함께 기록하고 target별 eligible source 목록도 검사한다.

- [ ] **Step 5: lineage materialization CLI를 구현한다.**

~~~bash
.venv/bin/python features_gbdt_v7.py \
  --contract configs/gbdt_v7_source_quality_contract.json \
  --source-selection reports/analysis_runs/gbdt_v7_external_source_selection.csv \
  --output reports/analysis_runs/gbdt_v7_feature_lineage_manifest.csv \
  --validate-only
~~~

validate-only도 train/test schema를 실제로 구성·검증하지만 model fit이나 feature matrix 전체 저장은 하지 않는다. 출력 manifest에는 role, target, feature, sorted source_lineage, dtype, train/test missing rate, schema_hash를 기록한다.

- [ ] **Step 6: 테스트를 통과시키고 커밋한다.**

~~~bash
.venv/bin/pytest tests/test_features_gbdt_v7.py -v
git add features_gbdt_v7.py tests/test_features_gbdt_v7.py
git commit -m "feat: build source-pure V7 feature lineages"
~~~

---

## Task 5: Expert catalog와 5개 LightGBM source expert 학습 pipeline 구현

**Files:**

- Create: configs/gbdt_v7_expert_catalog_seed.json
- Create: train_gbdt_source_experts_v7.py
- Create: tests/test_train_gbdt_source_experts_v7.py
- Reuse: train_gbdt_weight_sweep_v3.py의 WeightSweepSpec, fit_fold_weights, fit_weighted_model
- Reuse: validation_gbdt_v3.py의 rolling_fold_definitions, assert_oof_keys

- [ ] **Step 1: expert catalog seed를 추가한다.**

~~~json
{
  "version": "gbdt_v7_expert_catalog_seed_v1",
  "anchor_lgb_run_id": "lgb_spatial_l1_mixed_a225_b025_v3",
  "fold_schema": "rolling_3fold_v3_frozen",
  "family": "lightgbm",
  "objective": "regression_l1",
  "max_estimators": 1400,
  "learning_rate": 0.035,
  "weight_policy": {"kind": "mixed", "alpha": 2.25, "beta": 0.25},
  "roles": [
    {"run_id": "gbdt_v7_gfs_lgb", "role": "P_gfs_lgb"},
    {"run_id": "gbdt_v7_ldaps_lgb", "role": "P_ldaps_lgb"},
    {"run_id": "gbdt_v7_gfs_ext_lgb", "role": "P_gfs_ext_lgb"},
    {"run_id": "gbdt_v7_ldaps_ext_lgb", "role": "P_ldaps_ext_lgb"},
    {"run_id": "gbdt_v7_ext_only_lgb", "role": "P_ext_only_lgb"}
  ],
  "local_test_artifact_name": "test_predictions.parquet",
  "submission_output_allowed": false
}
~~~

Phase 0 결과에서 source가 부족한 target-role은 BLOCKED_SOURCE_UNAVAILABLE로 기록하고 budget에서 제외한다.

- [ ] **Step 2: 먼저 catalog/training integrity 테스트를 작성한다.**

검증 항목:

- 모든 candidate는 LightGBM regression_l1 mixed A2.25/B0.25
- OOF key fingerprint가 V3와 동일
- role feature schema hash가 lineage manifest와 동일
- P_both_lgb는 신규 candidate 목록에 없음
- output에 _submit.csv와 submission.csv 없음
- test_predictions.parquet에는 actual 없음
- ECMWF scope는 G3뿐
- artifact run/outer fit/final refit budget 정확성

- [ ] **Step 3: 테스트가 실패하는지 확인한다.**

~~~bash
.venv/bin/pytest tests/test_train_gbdt_source_experts_v7.py -v
~~~

- [ ] **Step 4: catalog finalizer와 trainer를 구현한다.**

Public API:

~~~text
load_expert_catalog_seed(path) -> dict
finalize_expert_catalog(seed, phase0_decision, source_selection, feature_manifest) -> dict
source_expert_spec(catalog_row) -> WeightSweepSpec
train_source_expert(catalog_row, feature_bundle, output_root) -> dict
write_local_test_predictions(frame, path) -> None
~~~

각 run directory와 파일명 계약:

~~~python
run_dir = Path("reports/artifacts") / catalog_row["run_id"]
artifact_paths = {
    "oof": run_dir / "oof_predictions.parquet",
    "metrics": run_dir / "fold_metrics.csv",
    "lineage": run_dir / "feature_lineage.csv",
    "config": run_dir / "candidate_config.json",
    "test": run_dir / "test_predictions.parquet",
    "models": run_dir / "models",
}
~~~

Fold model은 models/{target}_{fold_id}.txt, final model은 models/{target}_final.txt naming function으로만 생성한다.

OOF schema는 target, fold_id, forecast_kst_dtm, actual, prediction, capacity다. Local test schema는 forecast_kst_dtm과 세 target column이다.

- [ ] **Step 5: dry-run과 테스트를 수행하고 커밋한다.**

~~~bash
.venv/bin/python train_gbdt_source_experts_v7.py \
  --phase0-decision reports/analysis_runs/gbdt_v7_phase0_decision.json \
  --feature-lineage reports/analysis_runs/gbdt_v7_feature_lineage_manifest.csv \
  --catalog-seed configs/gbdt_v7_expert_catalog_seed.json \
  --output-catalog configs/gbdt_v7_expert_catalog.json \
  --dry-run
.venv/bin/pytest tests/test_train_gbdt_source_experts_v7.py -v
git add configs/gbdt_v7_expert_catalog_seed.json train_gbdt_source_experts_v7.py tests/test_train_gbdt_source_experts_v7.py
git commit -m "feat: train V7 LightGBM source experts"
~~~

---

## Task 6: V3 LightGBM masked replay control 구현

**Files:**

- Create: replay_gbdt_lgb_masking_v7.py
- Create: tests/test_replay_gbdt_lgb_masking_v7.py
- Read only: open/lgb_spatial_l1_mixed_a225_b025_v3_models/candidate_config.json
- Read only: open/lgb_spatial_l1_mixed_a225_b025_v3_models/oof_predictions.csv

- [ ] **Step 1: unmasked parity와 masked baseline 분리 테스트를 작성한다.**

검증 항목:

- unmasked replay OOF key와 prediction이 anchor에 1e-9 kWh 이내
- objective/feature schema/weight policy가 anchor config와 일치
- mask는 outer-validation raw input에만 적용
- natural outage block length/grid pattern 보존
- parity 실패 fold는 synthetic result 생성 금지
- replay는 9 outer fit, final refit 0
- masked baseline은 LightGBM slot만 바꿈

~~~python
def test_masked_baseline_replaces_only_lgb_slot(
    anchor_ensemble, anchor_lgb, masked_lgb
):
    result = lgb_slot_prediction(anchor_ensemble, anchor_lgb, masked_lgb)
    expected = (
        anchor_ensemble["prediction"]
        + anchor_ensemble["target"].map(LGB_SLOT_WEIGHTS)
        * (masked_lgb["prediction"] - anchor_lgb["prediction"])
    )
    np.testing.assert_allclose(
        result["prediction"],
        expected.clip(0, result["capacity"]),
        atol=1e-12,
    )
~~~

- [ ] **Step 2: 테스트가 실패하는지 확인한다.**

~~~bash
.venv/bin/pytest tests/test_replay_gbdt_lgb_masking_v7.py -v
~~~

- [ ] **Step 3: replay API를 구현한다.**

~~~text
load_frozen_lgb_spec(candidate_config_path) -> WeightSweepSpec
derive_mask_blocks(natural_availability_rows, history_folds) -> DataFrame
apply_source_mask(raw_validation, mask_blocks, source) -> DataFrame
train_unmasked_replay(fold, target, frozen_spec, feature_builder) -> DataFrame
assert_replay_parity(anchor_oof, replay_oof, atol_kwh=1e-9) -> None
build_masked_slot_baseline(anchor_ensemble, anchor_lgb, masked_replay) -> DataFrame
~~~

Artifact는 reports/artifacts/gbdt_v7_lgb_masked_replay/에 parity, mask block, masked prediction을 분리 저장한다.

- [ ] **Step 4: 테스트를 통과시키고 커밋한다.**

~~~bash
.venv/bin/pytest tests/test_replay_gbdt_lgb_masking_v7.py -v
git add replay_gbdt_lgb_masking_v7.py tests/test_replay_gbdt_lgb_masking_v7.py
git commit -m "feat: add V7 LightGBM masked replay control"
~~~

---

## Task 7: Phase 2 deterministic missingness router 구현

**Files:**

- Create: route_gbdt_sources_v7.py
- Create: tests/test_route_gbdt_sources_v7.py
- Reuse: evaluate_gbdt_external_candidates_v6.py의 fixed_slot_predictions

- [ ] **Step 1: exhaustive state table과 parity 테스트를 작성한다.**

~~~python
@pytest.mark.parametrize(
    ("ldaps", "gfs", "external", "expected"),
    [
        ("usable", "usable", True, "P_both_lgb"),
        ("degraded", "usable", True, "P_both_lgb"),
        ("unusable", "usable", True, "P_gfs_ext_lgb"),
        ("usable", "unusable", True, "P_ldaps_ext_lgb"),
        ("unusable", "unusable", True, "P_ext_only_lgb"),
        ("unusable", "usable", False, "P_gfs_lgb"),
        ("usable", "unusable", False, "P_ldaps_lgb"),
        ("unusable", "unusable", False, "P_both_lgb"),
    ],
)
def test_missingness_route_table(ldaps, gfs, external, expected):
    assert missingness_route(ldaps, gfs, external) == expected
~~~

추가 테스트:

- 정상 final prediction과 V3 anchor 1e-9 kWh 이내
- unknown state는 exception
- full ensemble과 single LGB direct blend 차단
- slot delta 후 capacity clipping
- full prediction delta cap ±3% capacity
- natural과 synthetic artifact 분리

- [ ] **Step 2: 테스트가 실패하는지 확인한다.**

~~~bash
.venv/bin/pytest tests/test_route_gbdt_sources_v7.py -k "missingness or parity or slot" -v
~~~

- [ ] **Step 3: pure router를 구현한다.**

Public API:

~~~text
missingness_route(ldaps_state, gfs_state, external_fallback_usable) -> str
select_role_prediction(route_roles, expert_predictions) -> Series
lgb_slot_prediction(anchor_ensemble, anchor_lgb, routed_lgb, cap_fraction=0.03) -> DataFrame
build_natural_fallback_rows(availability, expert_predictions, anchors) -> DataFrame
build_synthetic_fallback_rows(mask_blocks, expert_predictions, replay_predictions, anchors) -> DataFrame
~~~

lgb_slot_prediction은 LGB component delta를 slot weight로 축소하고, full prediction delta를 ±0.03 × capacity로 clip한 뒤 0~capacity clip한다.

- [ ] **Step 4: 테스트를 통과시키고 커밋한다.**

~~~bash
.venv/bin/pytest tests/test_route_gbdt_sources_v7.py -k "missingness or parity or slot" -v
git add route_gbdt_sources_v7.py tests/test_route_gbdt_sources_v7.py
git commit -m "feat: route V7 missingness fallbacks deterministically"
~~~

---

## Task 8: Phase 3 external-consensus arbitration과 frozen routing catalog 구현

**Files:**

- Create: configs/gbdt_v7_routing_catalog.json
- Modify: route_gbdt_sources_v7.py
- Modify: tests/test_route_gbdt_sources_v7.py

- [ ] **Step 1: routing catalog를 결과 확인 전에 추가한다.**

~~~json
{
  "version": "gbdt_v7_routing_catalog_v1",
  "selection_objective": "official_total_score",
  "tie_break": [
    "ficr_gain",
    "migration_net",
    "worst_fold",
    "lower_coverage",
    "smaller_delta"
  ],
  "high_gap": {"quantile": 0.90, "requires_material_absolute_floor": true},
  "temperature_grid": [0.5, 1.0, 2.0],
  "intervention_fraction_grid": [0.25, 0.50, 0.75, 1.0],
  "r_max": {
    "kpx_group_1": 1.0,
    "kpx_group_2": 0.8,
    "kpx_group_3": 1.0
  },
  "final_delta_cap_capacity_fraction": 0.03,
  "policy_families": {
    "SOURCE_ONLY_ARBITRATION": {"promotion_eligible": true},
    "EXTERNAL_ASSISTED_ARBITRATION": {
      "promotion_eligible": true,
      "direct_ext_only_weight": 0.0
    },
    "FIXED_EXTERNAL_BLEND_CONTROL": {
      "promotion_eligible": true,
      "alpha_grid": [0.05, 0.10]
    },
    "NEAREST_SOURCE_HARD_SWITCH": {
      "promotion_eligible": false,
      "submission_eligible": false
    }
  }
}
~~~

- [ ] **Step 2: consensus, weight, no-op 테스트를 추가한다.**

검증 항목:

- 독립 family vote 2개 미만, low confidence, gap-small은 모두 no-op
- support와 component weight는 nonnegative이고 합 1
- G2 r은 0.8 이하, G1/G3는 1.0 이하
- full-ensemble anchor retention은 G1/G3 0.80/0.95 이상, G2 0.60 이상
- external-assisted에서 ext-only direct weight 0
- fixed external blend에는 source expert weight 없음
- hard switch는 promotion/submission false
- consensus는 10m U/V만 사용

- [ ] **Step 3: arbitration API를 구현한다.**

~~~text
external_family_consensus(external_rows, contract) -> DataFrame
source_distance_to_consensus(source_rows, consensus, stage_contract) -> DataFrame
softmax_source_support(d_ldaps, d_gfs, temperature) -> tuple[float, float]
arbitrated_lgb_prediction(policy, predictions, support, intervention_fraction) -> Series
apply_arbitration(rows, catalog_option, anchors, experts) -> DataFrame
~~~

Family 내부 robust median 후 family vote 간 robust median 순서로 consensus를 만든다. Row artifact에는 LGB component weights와 final full-ensemble effective weights를 모두 저장한다.

- [ ] **Step 4: 테스트를 통과시키고 커밋한다.**

~~~bash
.venv/bin/pytest tests/test_route_gbdt_sources_v7.py -v
git add configs/gbdt_v7_routing_catalog.json route_gbdt_sources_v7.py tests/test_route_gbdt_sources_v7.py
git commit -m "feat: arbitrate V7 source experts with external consensus"
~~~

---

## Task 9: Phase 2~4 evaluator와 forward-nested selection 구현

**Files:**

- Create: evaluate_gbdt_routing_v7.py
- Create: tests/test_evaluate_gbdt_routing_v7.py
- Reuse: metrics_gbdt_v5.py의 summarize_official_metrics
- Create at runtime: reports/analysis_runs/gbdt_v7_natural_fallback_evaluation.csv
- Create at runtime: reports/analysis_runs/gbdt_v7_synthetic_fallback_evaluation.csv
- Create at runtime: reports/analysis_runs/gbdt_v7_arbitration_row_audit.parquet
- Create at runtime: reports/analysis_runs/gbdt_v7_forward_nested_decisions.json

- [ ] **Step 1: reconciliation과 forward selection 테스트를 작성한다.**

~~~python
def test_forward_nested_selection_uses_history_only(policy_metrics):
    f2 = select_policy(
        policy_metrics, history_folds=("F1",), evaluation_fold="F2"
    )
    f3 = select_policy(
        policy_metrics, history_folds=("F1", "F2"), evaluation_fold="F3"
    )
    assert set(f2["selection_folds"]) == {"F1"}
    assert set(f3["selection_folds"]) == {"F1", "F2"}


def test_migration_delta_reconciles_ficr(before, after):
    matrix = actual_weighted_ficr_migration(before, after)
    assert matrix["settlement_delta"].sum() == pytest.approx(
        official_ficr(after) - official_ficr(before), abs=1e-12
    )
~~~

추가 테스트:

- candidate-anchor F2/F3 exact key parity
- F1 descriptive-only
- missingness F2/F3 delta 각각 nonnegative
- pooled threshold total +0.0003 또는 FiCR +0.0006
- arbitration worst target −0.001 이상, hard cohort FiCR −0.002 이상
- absolute volume shift 0.05 이하
- normal/low-gap parity
- target×route×fold×year_month coverage reference
- warning과 block은 absolute OR relative shift
- OOF median coverage 1% 미만이면 ratio 참고만
- natural/synthetic score file 분리

- [ ] **Step 2: 테스트가 실패하는지 확인한다.**

~~~bash
.venv/bin/pytest tests/test_evaluate_gbdt_routing_v7.py -v
~~~

- [ ] **Step 3: metric/migration evaluator를 구현한다.**

~~~text
assert_same_evaluation_keys(candidate, anchor, folds) -> None
official_metrics_on_keys(frame, keys) -> dict
pooled_confirmatory_delta(candidate, anchor, folds=("F2", "F3")) -> dict
actual_weighted_ficr_migration(before, after) -> DataFrame
prediction_volume_delta(candidate, anchor) -> float
hard_cohort_guard(candidate, anchor) -> dict
~~~

FiCR class는 오차율 6% 이하 4, 6~8% 3, 8% 초과 0으로 고정하고 actual generation weight를 쓴다.

- [ ] **Step 4: forward selector와 gate를 구현한다.**

~~~text
select_policy(metrics, history_folds, evaluation_fold) -> dict
evaluate_selected_policy(selected, evaluation_fold, rows, anchor) -> dict
coverage_shift_guard(oof_coverage, test_coverage) -> DataFrame
missingness_promotion_decision(stage_results, coverage_decision) -> dict
arbitration_promotion_decision(stage_results, guards) -> dict
build_forward_nested_decision(all_results, catalog_hash, contract_hash) -> dict
~~~

- [ ] **Step 5: evaluator CLI를 구현한다.**

~~~bash
.venv/bin/python evaluate_gbdt_routing_v7.py \
  --contract configs/gbdt_v7_source_quality_contract.json \
  --expert-catalog configs/gbdt_v7_expert_catalog.json \
  --routing-catalog configs/gbdt_v7_routing_catalog.json \
  --anchor-ensemble reports/artifacts/gbdt_weighted_ensemble_v3/oof_predictions.csv \
  --anchor-lgb open/lgb_spatial_l1_mixed_a225_b025_v3_models/oof_predictions.csv
~~~

자연 결측 표본 부족은 SAFETY_ONLY, consensus 부족은 INDEPENDENT_CONSENSUS_UNAVAILABLE로 정상 종료한다.

- [ ] **Step 6: 테스트를 통과시키고 커밋한다.**

~~~bash
.venv/bin/pytest tests/test_evaluate_gbdt_routing_v7.py -v
git add evaluate_gbdt_routing_v7.py tests/test_evaluate_gbdt_routing_v7.py
git commit -m "feat: validate V7 routing with forward-nested evidence"
~~~

---

## Task 10: Manifest, 한국어 보고서, dashboard analysis runs 구현

**Files:**

- Modify: evaluate_gbdt_routing_v7.py
- Modify: report_results.py
- Create: tests/test_gbdt_v7_dashboard_scope.py
- Create at runtime: configs/gbdt_v7_artifact_manifest.json
- Create at runtime: reports/gbdt_v7_phase0_report_ko.md
- Create at runtime: reports/gbdt_v7_phase1_report_ko.md
- Create at runtime: reports/gbdt_v7_phase2_4_report_ko.md
- Create at runtime: reports/analysis_runs/gbdt_v7_phase0_review.json
- Create at runtime: reports/analysis_runs/gbdt_v7_phase1_review.json
- Create at runtime: reports/analysis_runs/gbdt_v7_routing_review.json

- [ ] **Step 1: manifest/dashboard 테스트를 작성한다.**

Manifest는 source-selection과 feature-lineage의 path, SHA256, schema version이 없으면 실패한다. Dashboard는 다음 analysis type과 전용 renderer를 요구한다.

~~~text
gbdt_v7_source_quality  -> renderGbdtV7SourceQuality
gbdt_v7_source_experts  -> renderGbdtV7SourceExperts
gbdt_v7_routing_decision -> renderGbdtV7RoutingDecision
~~~

Review JSON은 prediction run 목록에 나타나지 않는다.

- [ ] **Step 2: manifest/report writer를 구현한다.**

Minimum schema:

~~~json
{
  "version": "gbdt_v7_artifact_manifest_v1",
  "phase0a": {},
  "phase0b": {},
  "phase1": {},
  "phase2": {},
  "phase3": {},
  "phase4": {},
  "submission": {
    "eligible": false,
    "reason": "BLOCKED_PROVENANCE_OR_NO_PROMOTED_BRANCH",
    "path": null
  }
}
~~~

각 artifact entry는 path, sha256, schema_version을 가진다. Actual/residual/FiCR class는 evaluation artifact에만 둔다.

- [ ] **Step 3: dashboard renderer를 구현한다.**

표시 항목:

- fallback usable와 consensus ready 구분
- raw missing/degraded coverage와 F2/F3 표본
- exact artifact/model fit budget
- role별 descriptive metric과 route-specific metric
- natural fallback과 synthetic stress 분리
- arbitration unavailable/low-confidence/no-op 이유
- F2/F3 selected policy와 pooled delta
- promotion guard, coverage shift, provenance
- 최종 RETAIN_V3, SAFETY_ONLY, PROMOTE_LOCAL_ONLY, PROMOTE_SUBMISSION_ELIGIBLE 중 하나

- [ ] **Step 4: 테스트를 통과시키고 커밋한다.**

~~~bash
.venv/bin/pytest tests/test_gbdt_v7_dashboard_scope.py -v
git add evaluate_gbdt_routing_v7.py report_results.py tests/test_gbdt_v7_dashboard_scope.py
git commit -m "feat: publish V7 source routing decisions"
~~~

---

## Task 11: Gate-aware 실행

- [ ] **Step 1: Phase 0A를 실행한다.**

~~~bash
.venv/bin/python source_quality_gbdt_v7.py phase0a \
  --seed configs/gbdt_v7_source_quality_contract_seed.json \
  --data-dir open \
  --v6-source-audit reports/analysis_runs/gbdt_v6_external_source_audit.csv
~~~

- [ ] **Step 2: Phase 0B 전후 contract SHA가 같은지 확인한다.**

~~~bash
before=$(sha256sum configs/gbdt_v7_source_quality_contract.json | cut -d' ' -f1)
.venv/bin/python evaluate_source_quality_gbdt_v7.py \
  --contract configs/gbdt_v7_source_quality_contract.json \
  --labels open/train/train_labels.csv
after=$(sha256sum configs/gbdt_v7_source_quality_contract.json | cut -d' ' -f1)
test "$before" = "$after"
~~~

- [ ] **Step 3: source-pure schema와 lineage manifest를 materialize한다.**

~~~bash
.venv/bin/python features_gbdt_v7.py \
  --contract configs/gbdt_v7_source_quality_contract.json \
  --source-selection reports/analysis_runs/gbdt_v7_external_source_selection.csv \
  --output reports/analysis_runs/gbdt_v7_feature_lineage_manifest.csv \
  --validate-only
~~~

- [ ] **Step 4: finalized expert catalog dry-run을 검토한다.**

~~~bash
.venv/bin/python train_gbdt_source_experts_v7.py \
  --phase0-decision reports/analysis_runs/gbdt_v7_phase0_decision.json \
  --feature-lineage reports/analysis_runs/gbdt_v7_feature_lineage_manifest.csv \
  --catalog-seed configs/gbdt_v7_expert_catalog_seed.json \
  --output-catalog configs/gbdt_v7_expert_catalog.json \
  --dry-run
~~~

모든 fallback source가 막히면 CLOSED_NO_USABLE_FALLBACK_SOURCE로 종료하고 학습하지 않는다.

- [ ] **Step 5: Phase 1 expert와 replay를 실행한다.**

~~~bash
.venv/bin/python train_gbdt_source_experts_v7.py \
  --phase0-decision reports/analysis_runs/gbdt_v7_phase0_decision.json \
  --feature-lineage reports/analysis_runs/gbdt_v7_feature_lineage_manifest.csv \
  --catalog configs/gbdt_v7_expert_catalog.json
.venv/bin/python replay_gbdt_lgb_masking_v7.py \
  --anchor-config open/lgb_spatial_l1_mixed_a225_b025_v3_models/candidate_config.json \
  --anchor-oof open/lgb_spatial_l1_mixed_a225_b025_v3_models/oof_predictions.csv
~~~

- [ ] **Step 6: Phase 2~4와 dashboard를 실행한다.**

~~~bash
.venv/bin/python evaluate_gbdt_routing_v7.py \
  --contract configs/gbdt_v7_source_quality_contract.json \
  --expert-catalog configs/gbdt_v7_expert_catalog.json \
  --routing-catalog configs/gbdt_v7_routing_catalog.json \
  --anchor-ensemble reports/artifacts/gbdt_weighted_ensemble_v3/oof_predictions.csv \
  --anchor-lgb open/lgb_spatial_l1_mixed_a225_b025_v3_models/oof_predictions.csv
.venv/bin/python report_results.py
~~~

Consensus unavailable이면 Phase 3 no-op로 기록하고 Phase 2 safety evaluation만 완결한다. Phase 4 strong branch가 없어도 정상 종료다.

---

## Task 12: 전체 검증과 canonical artifact 커밋

- [ ] **Step 1: targeted test suite를 실행한다.**

~~~bash
.venv/bin/pytest \
  tests/test_source_quality_gbdt_v7.py \
  tests/test_evaluate_source_quality_gbdt_v7.py \
  tests/test_features_gbdt_v7.py \
  tests/test_train_gbdt_source_experts_v7.py \
  tests/test_replay_gbdt_lgb_masking_v7.py \
  tests/test_route_gbdt_sources_v7.py \
  tests/test_evaluate_gbdt_routing_v7.py \
  tests/test_gbdt_v7_dashboard_scope.py \
  -v
~~~

- [ ] **Step 2: 전체 regression suite를 실행한다.**

~~~bash
.venv/bin/pytest -q
~~~

- [ ] **Step 3: integrity reconciliation을 실행한다.**

~~~bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path

manifest = json.loads(
    Path("configs/gbdt_v7_artifact_manifest.json").read_text(encoding="utf-8")
)
assert manifest["submission"]["path"] is None
assert not list(Path("open").glob("gbdt_v7*_submit.csv"))
assert not Path("submission.csv").exists()

contract = json.loads(
    Path("configs/gbdt_v7_source_quality_contract.json").read_text(encoding="utf-8")
)
assert contract["open_meteo_forbidden"] is True
assert "open_meteo_history" in contract["forbidden_v7_sources"]
for artifact in (
    "reports/analysis_runs/gbdt_v7_external_source_selection.csv",
    "reports/analysis_runs/gbdt_v7_feature_lineage_manifest.csv",
    "configs/gbdt_v7_expert_catalog.json",
):
    serialized = Path(artifact).read_text(encoding="utf-8").lower()
    assert "open_meteo" not in serialized
    assert "open-meteo" not in serialized

decision = json.loads(
    Path("reports/analysis_runs/gbdt_v7_forward_nested_decisions.json").read_text(
        encoding="utf-8"
    )
)
assert decision["contract_sha256"] == contract["config_sha256"]
assert decision["final_submission_path"] is None
PY
~~~

- [ ] **Step 4: fit budget과 artifact hash를 reconcile한다.**

Finalized catalog의 artifact_run_count, outer_fold_fit_count, final_refit_count와 실제 실행 수가 같아야 한다. Phase 1 상한은 6, 54, 15다. Manifest의 source-selection, feature-lineage, expert OOF, routing decision SHA256을 다시 계산한다.

- [ ] **Step 5: 사용자 변경을 제외한 V7 canonical artifact만 커밋한다.**

~~~bash
git status --short
git add \
  configs/gbdt_v7_source_quality_contract.json \
  configs/gbdt_v7_expert_catalog.json \
  configs/gbdt_v7_artifact_manifest.json \
  reports/analysis_runs/gbdt_v7_external_source_selection.csv \
  reports/analysis_runs/gbdt_v7_feature_lineage_manifest.csv \
  reports/analysis_runs/gbdt_v7_source_availability.csv \
  reports/analysis_runs/gbdt_v7_physical_gap_audit.csv \
  reports/analysis_runs/gbdt_v7_evaluation_coverage.csv \
  reports/analysis_runs/gbdt_v7_phase0_decision.json \
  reports/analysis_runs/gbdt_v7_forward_nested_decisions.json \
  reports/gbdt_v7_phase0_report_ko.md \
  reports/gbdt_v7_phase1_report_ko.md \
  reports/gbdt_v7_phase2_4_report_ko.md \
  reports/results_manifest.json \
  reports/dashboard.html
git commit -m "exp: evaluate V7 source fallback and arbitration"
~~~

대용량 model/Parquet은 repository의 기존 추적 정책을 확인한 뒤 stage한다. gitignore 대상이면 manifest에 path/SHA256을 남기되 강제로 add하지 않는다.

---

## Completion Decision Matrix

| 조건 | V7 종료 상태 | 다음 행동 |
|---|---|---|
| Raw mask 복원 불가 | BLOCKED_RAW_MASK_UNAVAILABLE | post-imputation proxy로 대체하지 않음 |
| 자연 결측 표본 부족 | SAFETY_ONLY_INSUFFICIENT_* | fallback 구현은 유지, leaderboard gain 주장 금지 |
| 독립 consensus family 부족 | INDEPENDENT_CONSENSUS_UNAVAILABLE | Phase 3 no-op, Phase 2만 평가 |
| Phase 4 strong branch 없음 | COMPLETE_RETAIN_V3 | V3 유지, Phase 5 미개방 |
| strong branch 있으나 provenance 미승인 | PROMOTE_LOCAL_ONLY_SUBMISSION_BLOCKED | local artifact만 유지 |
| strong branch와 provenance 모두 통과 | PROMOTE_SUBMISSION_ELIGIBLE | 별도 정보획득형 제출 계획 작성 |
| strong branch 후 oracle loss 0.0006 이상 잔존 | Phase 5 설계 검토 가능 | 이 계획에서 자동 실행하지 않음 |
