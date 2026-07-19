# GBDT V9 Feature-Level Multi-NWP Fusion Design

작성일: 2026-07-19

상태: 사용자 설계 승인 완료, 구현 전

주 대상: `kpx_group_1`, `kpx_group_2`, `kpx_group_3`

기준선:

- LightGBM component: `lgb_spatial_l1_mixed_a225_b025_v3`
- Full portfolio: `gbdt_weighted_ensemble_v3`
- Public reference: total `0.6291529638`, `1-nMAE=0.8698336600`, `FiCR=0.3884722676`
- OOF schema: `rolling_3fold_v3_frozen`

## 1. Decision and goal

V9의 목표는 GFS·LDAPS·KMA·GEFS·ECMWF를 하나의 LightGBM feature surface에서 결합해 상황별 NWP 신뢰도를 tree가 직접 학습하도록 만드는 것이다. Standalone LightGBM 개선은 1차 gate다. 최종 성공은 CatBoost·XGBoost prediction과 weight를 고정한 채 기존 V3 LightGBM 슬롯 prediction만 V9 후보로 교체했을 때 full portfolio official score가 개선되는 것이다.

V9는 팀원의 구현을 복제하지 않는다. 다음 핵심 가설만 가져온다.

```text
여러 NWP source의 raw state, spread, vertical wind, and disagreement를
동일 direct-forecast LightGBM에 함께 노출하면
고정 mixture나 residual correction보다 안정적으로 source trust를 학습할 수 있다.
```

## 2. Why V9 is distinct

| Lineage | External role | Target scope | Result relevant to V9 |
|---|---|---|---|
| V6 | atomic feature block | G1/G2/G3 | 작은 standalone block은 material promotion 실패 |
| V7 | fallback/arbitration | G1/G2/G3 | 자연 결측과 independent consensus evidence 부족 |
| G3 Version A | global external feature transfer | G3 중심 | point gain이 composition/seed에서 안정적으로 재현되지 않음 |
| V8 | selective residual rescue | G3 only | external signal은 있었으나 deployable detector evidence 부족 |
| **V9** | compact cumulative feature-level fusion | G1/G2/G3 | direct forecast와 frozen LGB-slot replacement를 검증 |

V8의 실패는 V9의 가설을 검증하지 않았다. V8은 G3 residual correction만 다뤘고 G1/G2 direct multi-NWP fusion, compact KMA interaction, and nested MOS를 검증하지 않았다.

## 3. Non-goals

- 팀원의 1,342-column base schema나 460 KMA columns를 그대로 복제하지 않는다.
- CatBoost·XGBoost를 V9 core에서 재학습하지 않는다.
- V3 ensemble weight를 V9 core에서 최적화하지 않는다.
- External feature와 alpha/beta sweep을 결합하지 않는다.
- Fixed or conditional mixture를 V9 primary branch로 열지 않는다.
- Open-Meteo, reanalysis, target-time observation, future SCADA, or post-cutoff forecast를 사용하지 않는다.
- F3 결과를 보고 feature, training surface, MOS topology, or threshold를 변경하지 않는다.

## 4. Architecture

### 4.1 Portfolio boundary

```text
V3 full portfolio
├── CatBoost component predictions and weights: byte-for-byte frozen
├── XGBoost component predictions and weights: byte-for-byte frozen
└── LightGBM component prediction: replaced by one V9 candidate
```

Replacement uses the exact target-specific V3 LightGBM slot weights. Non-LightGBM weights are not renormalized or searched. A candidate that helps standalone but fails the fixed-slot portfolio gate is not a V9 success.

### 4.2 Direct forecast boundary

Every V9 forecast model predicts generation directly. No candidate trains on residual as its target.

```text
prediction = LGBMRegressor(native_features + allowed_external_features)
prediction = clip(prediction, 0, target_capacity)
```

Objective, native feature backbone, deterministic settings, fold keys, capacity clipping, and incumbent mixed-weight implementation are inherited from the native replay contract unless the candidate is the separately named official-only control.

### 4.3 Candidate catalog

| ID | Run ID | Added surface | Purpose |
|---|---|---|---|
| C0 | `v9_lgb_native_replay` | none | New builder exact/compatibility replay |
| C1 | `v9_lgb_official_only_control` | none | Isolate official-only training-row effect |
| C2 | `v9_lgb_kma_compact` | KMA compact | Local forecast incremental value |
| C3 | `v9_lgb_kma_gefs` | KMA compact + GEFS | Domestic plus ensemble fusion |
| C4 | `v9_lgb_full_source` | C3 + G3 ECMWF | Target-scoped full source package |
| C5 | `v9_lgb_full_interaction` | C4 + multi-source interactions | Nonlinear source arbitration |
| C6 | `v9_lgb_full_mos` | selected C4/C5 + nested MOS | Conditional final extension |

C0 through C5 are cataloged before reading their candidate metrics. C6 is a predeclared conditional branch and can open only from F1+F2 evidence under Section 10.

## 5. Training surface control

### 5.1 C0 incumbent surface

C0 reproduces the incumbent `regression_l1`, `spatial_full_hardened`, mixed `alpha=2.25`, `beta=0.25` LightGBM contract. Exact hyperparameters and feature order are read from the frozen incumbent artifact/config; V9 does not replace them with the teammate's 250-tree settings.

### 5.2 C1 official-only surface

C1 changes only fit-row eligibility.

```text
fit_eligible = actual >= 0.10 * capacity
```

Within eligible rows, incumbent mixed weights are recomputed using outer-training labels only and normalized to mean 1. Validation and test prediction still cover every row. No actual-based inference gate exists.

### 5.3 Surface selection

Later candidates use exactly one surface chosen from C0 and C1 using F1 only. C1 replaces C0 only when all are true on pooled F1 official rows:

```text
official_total_delta >= +0.0003
FiCR_delta >= 0
1-nMAE_delta >= -0.0003
abs(prediction_volume_ratio - 1) <= 0.05
all target official-score deltas >= -0.0010
```

Otherwise C0 remains the selected training surface. The selected surface is frozen for C2 through C6; F2 or F3 results cannot switch it.

## 6. Point-in-time and source contracts

### 6.1 Operational cutoff

For operational day `D`, every dynamic external value must satisfy:

```text
availability_kst_dtm < D-1 14:00 KST
```

Strict `<` is required. `issue_time`, `valid_time`, `availability_time`, and `forecast_kst_dtm` are distinct fields. Source selection is performed before model feature projection.

### 6.2 Join contract

- Dynamic model join key is unique `forecast_kst_dtm`.
- Join is one-to-one and preserves base row count, order, target, and timestamp.
- Duplicate source rows with conflicting values fail the build.
- Later issue substitution is forbidden.
- Missing cutoff-safe data stays native NaN.
- NaN is not converted to zero.
- Prediction and final score paths use the same capacity clipping contract.

### 6.3 Forbidden model columns

- raw issue/availability datetime
- provider path, bucket, key, URL, or filename
- Last-Modified text
- raw object or file hash
- absolute collection-window identity
- target-time SCADA observation
- actual generation or any derivative outside fit-only weighting

### 6.4 Allowed quality columns

- `external_available_flag`
- bounded forecast-lead category
- usable source/grid count
- fallback-cycle flag
- missing-source count

Availability ablation is mandatory. Removing allowed quality flags must not collapse F3 score or gate behavior; otherwise the candidate is flagged as period-identity dependent.

## 7. Feature contracts

All final column names, order, dtype, source lineage, and block membership are frozen in a self-hashed manifest before candidate OOF metrics are read. Caps are hard maximums, not targets to fill.

### 7.1 KMA compact — maximum 96 columns

Target scope: G1/G2/G3.

Allowed families:

- Samsu `95_119` and Cheoram `96_118` wind speed/direction
- derived U/V, direction sine/cosine, and wind-speed cubed
- temperature, humidity, precipitation state/value when cutoff-safe
- station mean/min/max/range and pairwise differences
- KMA versus GFS/LDAPS speed difference and bounded ratio
- U/V vector distance
- direction alignment and cross product
- bounded lead category, usable-variable count, fallback/missing flags

Malformed, sentinel, duplicate-conflict, and known bad-day rows are rejected or left NaN under a frozen rule; they are never filled from a later issue.

### 7.2 GEFS — maximum 48 columns

Target scope: G1/G2/G3.

Allowed families:

- four-grid target-centroid IDW
- provider ensemble mean and spread
- 10m, 925hPa, and 850hPa U/V and wind speed
- surface gust
- vertical speed shear
- vertical direction alignment
- GEFS versus GFS/LDAPS/KMA speed, vector, and direction differences

GEFS spread is an input dispersion proxy, not a calibrated uncertainty estimate.

### 7.3 ECMWF deterministic — maximum 36 columns

Target scope: G3 only.

Allowed families:

- 10m, 925hPa, and 850hPa U/V and wind speed
- direction sine/cosine
- vertical speed shear and direction alignment
- ECMWF versus GFS/LDAPS/GEFS speed, vector, and direction differences

ECMWF absence before its operational archive start and any cutoff-safe gaps remain NaN. ECMWF columns in G1/G2 are an integrity failure.

### 7.4 Multi-source interaction — maximum 64 columns

Target scope: G1/G2/G3, using only sources eligible for that target.

Allowed families:

- source speed min/max/mean/median/range/std
- source U/V consensus and distance to consensus
- direction consensus and agreement count
- pairwise agreement count within frozen speed/vector thresholds
- vertical-wind consensus
- predicted capacity factor crossed with disagreement/spread
- high-wind proxy crossed with disagreement/spread

Raw issue, availability, path, and period identity may not enter an interaction.

### 7.5 MOS — exactly six model columns

```text
mos_kpx_group_1_wind_speed_pred
mos_kpx_group_1_wind_speed_missing
mos_kpx_group_2_wind_speed_pred
mos_kpx_group_2_wind_speed_missing
mos_kpx_group_3_wind_speed_pred
mos_kpx_group_3_wind_speed_missing
```

MOS input is cutoff-safe GFS/LDAPS/KMA only. Historical SCADA wind is a training label, never an inference feature.

For every outer validation row:

```text
MOS fit data = only timestamps in the outer-training role
MOS prediction = generated without the row's SCADA label or later history
```

Train-side MOS features are inner/prequential OOF predictions. Test-side MOS features come from a full historical refit. Any row without a fold-safe MOS prediction receives NaN plus its missing flag. Historical bias-persistence features from the blocked V6 `station_mos_compact` lineage are not reused.

## 8. Evaluation definitions

```text
official = actual >= 0.10 * capacity
official_score = 0.5 * (1-nMAE) + 0.5 * FiCR
FiCR unit price:
  error_rate <= 0.06 -> 4
  error_rate <= 0.08 -> 3
  error_rate > 0.08  -> 0
```

All fold combinations concatenate canonical row-level predictions and recompute the official metric. Fold-score arithmetic means are descriptive only.

Each candidate records:

- official total, 1-nMAE, FiCR
- target and fold deltas
- actual-weighted FiCR migration matrix
- error direction and capacity-factor buckets
- hard cohorts inherited from V5/V8
- prediction volume and capacity-factor distribution
- upper-tail `prediction >= 0.90 * capacity` frequency
- external missing/availability coverage by target×fold×month
- feature gain/split importance by source block, descriptive only

## 9. Forward selection chronology

### 9.1 F1 discovery

- Select C0 or C1 training surface using Section 5.3.
- Rank C2 through C5 using pooled F1 official rows.
- F1 cannot authorize promotion or submission.

### 9.2 F2 first validation

The F2 evaluation candidate is selected from F1 only under the frozen catalog and tie-break. Candidate feature schema, training surface, and hyperparameters are fixed before F2 outcomes are read.

### 9.3 F3 confirmation

The single F3 candidate is selected using pooled F1+F2 rows. F3 evaluation reads only that candidate and matched controls. Unselected candidate F3 outcomes are not loaded for selection or reporting until the V9 decision is frozen; later full-OOF tables are descriptive.

F3 is accept/reject only. No feature, source, target scope, weight, hyperparameter, or threshold changes are permitted after reading it.

## 10. Candidate and MOS gates

### 10.1 Standalone LightGBM gate

A candidate can enter fixed-slot portfolio evaluation only if:

```text
F2 official total delta >= 0
F3 official total delta >= 0
pooled F2+F3 total delta >= +0.0005
  OR pooled F2+F3 FiCR delta >= +0.0010
each F2/F3 FiCR delta >= -0.0006
each target official-score delta >= -0.0010
abs(candidate_volume / control_volume - 1) <= 0.05
```

The comparison control is the selected training-surface model with identical rows, folds, weighting, objective, clipping, and native feature schema.

### 10.2 MOS branch opening

C6 can be trained for F3 only if the selected C4/C5 lineage, evaluated on pooled F1+F2 rows, satisfies:

```text
standalone official total delta >= +0.0005
FiCR delta >= 0
all target deltas >= -0.0005
source availability PASS
MOS train/validation key and chronology audit PASS
```

The MOS model family, features, missing behavior, and hyperparameters are frozen before F3 actual is accessed. C6 competes only against its matched non-MOS parent on F3.

## 11. Fixed-slot portfolio gate

V9 replaces the V3 LightGBM component prediction while preserving every V3 component weight and all CatBoost/XGBoost predictions.

Promotion requires:

```text
F2 portfolio total delta >= 0
F3 portfolio total delta >= 0
pooled F2+F3 portfolio total delta >= +0.0003
pooled F2+F3 FiCR delta >= 0
worst target official-score delta >= -0.0005
worst frozen hard-cohort delta >= -0.0010
abs(candidate_volume / V3_volume - 1) <= 0.05
no integrity, chronology, provenance, or clipping failure
```

No LGB slot weight search is allowed in V9 core. A later V9.x lineage may open bounded weight search only after fixed-slot promotion.

## 12. Confirmation perturbation

One selected candidate may receive a confirmatory perturbation after its F3 policy is frozen:

- stochastic LightGBM: seed `20260719`
- deterministic path: equivalent temporal-window or day-block resampling perturbation

This is robustness evidence, not a second blind fold. Promotion is held when the perturbation produces either:

```text
portfolio total delta <= -0.0002
FiCR delta <= -0.0004
worst hard-cohort delta <= -0.0010
```

## 13. Run and fit budget

| Phase | Scope | Artifact runs | Maximum outer fits |
|---|---|---:|---:|
| 0 | contract, inventory, cutoff audit | 0 | 0 |
| 1 | C0 and C1 controls | 2 | 18 |
| 2 | C2, C3, C4 source fusion | 3 | 27 |
| 3 | C5 interactions | 1 | 9 |
| 4 | C6 MOS | conditional 1 | 9 |
| 5 | selected-candidate perturbation | conditional 1 | 9 |
| **Maximum** | | **8** | **72** |

The 72-fit ceiling counts primary generation LightGBM fits. If C6 opens, MOS is limited to three targets × three prequential inner fits plus three outer-history refits, for a maximum of 12 auxiliary MOS fits before promotion. Three final MOS refits are allowed only after promotion. Final generation refit is not counted as an outer fit and is forbidden until the portfolio gate and provenance gate pass. CatBoost/XGBoost fits are zero.

## 14. Integrity and provenance gates

### 14.1 Local experiment gate

Required before training:

- source row uniqueness
- target/timestamp join parity
- strict cutoff proof on sampled and worst-margin rows
- train/test schema parity
- source-lineage allowlist
- Open-Meteo absence
- exact feature cap and schema hash
- native replay compatibility

### 14.2 Submission gate

Local OOF improvement does not authorize a submission. Submission requires:

- raw or reconstructible external files
- source URL/bucket and collection method
- collection and availability timestamps
- issue-selection and fallback code
- license/terms evidence
- preprocessing and environment lock
- deterministic test feature reproduction
- all test external columns finite or explicitly allowed NaN under the frozen contract

Until all pass, status is `HOLD_PROVENANCE`; no `_submit.csv` is produced.

## 15. Artifacts

### 15.1 Frozen configs

```text
configs/gbdt_v9_contract.json
configs/gbdt_v9_candidate_catalog.json
configs/gbdt_v9_feature_manifest.json
configs/gbdt_v9_mos_contract.json
configs/gbdt_v9_portfolio_contract.json
```

### 15.2 Analysis outputs

```text
reports/analysis_runs/gbdt_v9_integrity_audit.json
reports/analysis_runs/gbdt_v9_source_inventory.csv
reports/analysis_runs/gbdt_v9_feature_inventory.csv
reports/analysis_runs/gbdt_v9_surface_decision.json
reports/analysis_runs/gbdt_v9_standalone_metrics.csv
reports/analysis_runs/gbdt_v9_ficr_migration.csv
reports/analysis_runs/gbdt_v9_forward_selection.json
reports/analysis_runs/gbdt_v9_portfolio_metrics.csv
reports/analysis_runs/gbdt_v9_confirmation.json
reports/analysis_runs/gbdt_v9_closeout.md
```

Large models and row-level prediction Parquet files remain local artifact outputs and are not added to Git.

## 16. Test strategy

Mandatory tests include:

- native replay exact/compatibility parity
- strict cutoff boundary: one second before accepted, equal/after rejected
- issue/valid/availability/target timestamp separation
- duplicate and row-order join failure
- candidate build does not mutate the base bundle
- candidate build order does not change schema hash
- target-source scope: ECMWF rejected for G1/G2
- feature caps and source-lineage allowlists
- forbidden metadata and Open-Meteo rejection
- later-issue fallback rejection
- native NaN preservation
- C1 fit-row filter cannot affect validation eligibility
- weighting fitted from outer-training labels only
- F2 selection invariant to F2/F3 outcome mutation
- F3 selection invariant to F3 outcome mutation
- unselected F3 candidate partitions are not read
- pooled row metric reconciliation
- FiCR migration delta reconciliation
- full-portfolio key parity and unchanged Cat/XGB predictions
- fixed LGB-slot weights and no implicit renormalization
- MOS inner/outer chronology and label isolation
- MOS test refit contains no test SCADA input
- prediction clipping and volume guards
- closed path generates no submission artifact

## 17. Closure states

Exactly one terminal state is recorded:

- `CLOSED_NATIVE_REPLAY_FAILED`
- `CLOSED_NO_SOURCE_FUSION_GAIN`
- `CLOSED_NO_F3_CONFIRMATION`
- `CLOSED_NO_ENSEMBLE_GAIN`
- `HOLD_PROVENANCE`
- `PROMOTE_V9_LGB_SLOT`

Training-surface selection has a separate nonterminal status. If C1 fails Section 5.3, the status is `RETAIN_C0_TRAINING_SURFACE` and external candidates continue on C0. V9 fully closes only when a terminal state above is reached.

## 18. Decision summary

V9 adopts compact staged feature-level fusion, not replication, mixture, or residual correction. It separates training-surface gain from external-feature gain, uses cumulative KMA→GEFS→G3 ECMWF→interaction packages, keeps MOS conditional and fully nested, and requires both standalone LightGBM and frozen V3 LGB-slot portfolio improvement. The maximum budget is eight artifact runs and 72 outer fits. No public submission is created without both performance and provenance promotion.
