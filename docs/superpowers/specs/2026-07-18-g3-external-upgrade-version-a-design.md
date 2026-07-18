# G3 External Upgrade Version A Design

## 1. Objective

V7에서 관찰된 G3 LightGBM 개선이 어떤 외부 source block에서 발생했는지 분리하고, 재현된 최적 구성을 CatBoost와 XGBoost의 현재 G3 incumbent에 이전한 뒤 frozen V3 ensemble에서 실제 조합 이득을 검증한다.

Version A는 새 alpha, objective, global family weight를 탐색하지 않는다. 바뀌는 것은 G3의 inference-safe forecast feature composition뿐이다.

## 2. Why this design is required

V7 external-assisted expert의 실제 외부 feature 수는 다음과 달랐다.

| Target | External feature composition | Count |
|---|---|---:|
| G1 | GEFS 29 + KMA-safe 24 | 53 |
| G2 | GEFS 29 + KMA-safe 24 | 53 |
| G3 | GEFS 29 + KMA-safe 24 + ECMWF det 16 + ENFO 13 + thermo 5 | 87 |

따라서 V7의 G3 개선 `+0.00479~+0.00513`은 다음 효과가 혼재되어 있다.

1. GEFS+KMA 공통 외부 forecast 효과
2. ECMWF deterministic 효과
3. ECMWF ENFO 효과
4. ECMWF thermo 효과
5. 여러 block의 interaction
6. GFS 또는 LDAPS 하나를 제거한 source-ablation 효과

Version A는 먼저 기존 GFS+LDAPS를 모두 유지한 상태에서 외부 block을 원자적으로 추가한다. 그 뒤에만 source replacement 결과를 보조 evidence로 사용한다.

## 3. Frozen anchors

| Family | G3 component anchor | Frozen setting | V3 G3 slot |
|---|---|---|---:|
| LightGBM | `lgb_spatial_l1_mixed_a225_b025_v3` | L1, mixed A2.25/B0.25 | 0.05 |
| CatBoost | `cat_g3_genw_a275_v3` | MAE, generation A2.75 | 0.60 |
| XGBoost | `xgb_g3_genw_a275_v3` | absolute error, generation A2.75 | 0.35 |

Common constraints:

- target: `kpx_group_3` only
- OOF: `rolling_3fold_v3_frozen`
- final clipping: `0 <= prediction <= capacity`
- Open-Meteo: forbidden
- G2 Cat alpha and G3 XGB alpha closed-by-actual decisions remain closed
- Cat/XGB/LGB family objectives, tree parameters, sample weights, and native feature backbones remain frozen
- G1/G2 predictions must remain byte-identical in every composed artifact

## 4. Source eligibility contract

Data availability, routing eligibility, and model feature eligibility are separate fields.

- `source_available_for_target`: `coverage_state=PASS`, `cutoff_state=PASS`, `provenance_state=PASS`, and the target coordinate is supported.
- `feature_implemented_for_target`: the frozen preprocessing pipeline exposes target-local predictor columns.
- `eligible_for_model`: both fields are true and the block is explicitly allowed by the Version A catalog.

V7의 `eligible_for_fallback`은 routing 상태이며 위 세 값의 대체값으로 사용하지 않는다. Version A catalog에 없는 station·terrain·unknown source는 예외를 내지 않고 `eligible_for_model=false`, `exclusion_reason=SOURCE_NOT_IN_G3A_MODEL_CATALOG`로 기록한다.

For Version A:

| Source block | G3 availability | G3 feature implementation | Usage |
|---|---|---|---|
| GEFS mean+spread | PASS | PASS | common external control |
| KMA-safe | PASS | PASS | common external control |
| ECMWF deterministic | PASS | PASS | atomic candidate |
| ECMWF ENFO compact | PASS | PASS | atomic candidate |
| ECMWF thermo | PASS | PASS | atomic candidate |

ECMWF det, ENFO, and thermo belong to one `ECMWF_FAMILY`; they are three feature blocks, not three independent providers. Their direct model features may coexist, but arbitration or independence counts collapse them to one family.

## 5. Candidate topology

### Phase A0 — contract, anchor audit, and LightGBM replay

One G3-only forecast fit:

`g3a_lgb_native_replay`

- Reconcile V7 source-selection eligibility with actual G3 feature implementation.
- Verify all anchor OOF keys, objective, weight policy, clipping, and slot weights.
- Freeze thresholds and candidate catalog before reading new candidate scores.
- Record the existing V7 `GFS+external` and `LDAPS+external` G3 results as source-replacement controls only.
- Rebuild the intact GFS+LDAPS LightGBM through the Version A assembly path with zero external blocks.
- If replay is neither exact nor compatibility-pass, block all atomic attribution runs.

### Phase A1 — LightGBM atomic source attribution

Six G3-only atomic candidates, all retaining both GFS and LDAPS:

| Run ID | Added external block | Question |
|---|---|---|
| `g3a_lgb_both_gefs_mean` | GEFS mean | Does the ensemble mean add signal? |
| `g3a_lgb_both_gefs_spread` | GEFS spread | Does the uncertainty proxy add signal? |
| `g3a_lgb_both_kma_safe` | KMA-safe | Does the domestic local forecast add signal? |
| `g3a_lgb_both_ecmwf_det` | ECMWF deterministic | Does vertical wind add signal? |
| `g3a_lgb_both_ecmwf_enfo` | ECMWF ENFO compact | Does member diversity add signal? |
| `g3a_lgb_both_ecmwf_thermo` | ECMWF thermo | Does density/stability context add signal? |

Each atomic block is disjoint. Availability flags and timestamp keys may be shared, but det columns cannot appear in ENFO/thermo atomic runs and vice versa.

V6 atomic artifacts may be reused only after exact anchor, fold fingerprint, feature schema, training mask, library contract, and clipping reconciliation. Reuse 실패 시 해당 Version A run을 새로 학습한다.

### Phase A2 — predefined package controls and one forward-selected interaction

Three predefined LightGBM runs:

| Run ID | Blocks | Role |
|---|---|---|
| `g3a_lgb_both_common_external_package_control` | GEFS mean+spread + KMA-safe | common package interaction control |
| `g3a_lgb_both_ecmwf_det_enfo` | ECMWF det + ENFO | physics+uncertainty interaction hypothesis |
| `g3a_lgb_both_full_ext` | common + det + ENFO + thermo | complete V7 package control |

The common package and full package are not called atomic candidates.

At most one additional forward-selected LightGBM run:

`g3a_lgb_both_common_plus_selected_ecmwf`

- F2 component is selected using F1 history only.
- F3 component is selected using pooled F1+F2 history only.
- final-test component is selected using full OOF history only.
- Selection objective: official total score recomputed after concatenating the history OOF rows; tie-breaks are pooled-row FiCR, fewer features, then catalog order `det -> ENFO -> thermo`.
- If no ECMWF atomic block passes the frozen component gate, this run is not created.

Fold-delta averages are descriptive only. The fold-specific selected block and schema hash are stored explicitly. A full-OOF refit using one retrospectively selected block is descriptive only and cannot replace forward evidence.

### Phase A3 — family transfer

CatBoost and XGBoost first receive one native replay run each. Replay validates the new feature assembly path without external columns.

If parity passes, transfer at most two nested LGB survivors:

1. best direct survivor by forward confirmatory evidence
2. one diversity survivor only if its residual correlation is at least `0.005` lower than the direct survivor and its pooled score delta is nonnegative

Survivor mapping is fold-specific and frozen before Cat/XGB fitting:

```json
{
  "F2": ["blocks selected from LGB F1 only"],
  "F3": ["blocks selected from pooled LGB F1+F2 rows"],
  "FINAL": ["blocks selected from pooled LGB full OOF rows"]
}
```

Cat/XGB F2 평가에는 LGB F2/F3 결과로 고른 block을 사용할 수 없고, Cat/XGB F3 평가에는 LGB F3 결과로 고른 block을 사용할 수 없다. Direct와 diversity survivor 모두 같은 규칙을 따른다.

Maximum family-transfer forecast runs:

- CatBoost native replay: 1
- XGBoost native replay: 1
- CatBoost external transfers: at most 2
- XGBoost external transfers: at most 2

Existing V6 Cat/XGB ECMWF det/ENFO artifacts may be reused only if target, fold fingerprint, anchor component, objective, weight policy, feature schema hash, training mask, and clipping contract all match Version A exactly.

### Phase A4 — frozen-slot composition

No forecast fitting. Replace only the same-family G3 slot:

```text
P_G3 = 0.60 * P_cat + 0.35 * P_xgb + 0.05 * P_lgb
```

Evaluation order is also forward-nested:

1. LGB-only replacement control
2. Cat-only replacement
3. XGB-only replacement
4. Cat+XGB replacement
5. Cat+XGB+LGB replacement

F2에서 branch를 열지는 F1 fixed-slot history만 사용하고, F3에서는 pooled F1+F2 fixed-slot history만 사용한다. FINAL branch는 full OOF history로 동결한다. 같은 F2/F3 결과를 보고 branch를 연 뒤 같은 행에서 평가하지 않는다.

Initial weights remain `0.60/0.35/0.05`. Weight-search branch opening itself도 forward-nested다. F2 opening은 F1 fixed-slot 결과, F3 opening은 pooled F1+F2 fixed-slot 결과, FINAL opening은 full OOF history만 사용한다. If opened, the only allowed nested grid is:

```text
Cat: 0.55, 0.60, 0.65
XGB: 0.30, 0.35, 0.40
LGB: remainder, constrained to [0.00, 0.10]
```

Weights are optimized on F1 and evaluated on F2, then optimized on F1+F2 and evaluated on F3. Candidate and anchor are recomputed on the same nested F2/F3 keys.

### Phase A5 — confirmation and information submissions

At most two confirmatory forecast runs:

- stochastic model: second seed
- deterministic-equivalent policy: shifted temporal window or day-block bootstrap

No submission CSV is created until provenance, integrity, distribution, and final-composition gates pass. Eligible public submissions are chosen for information gain:

1. Cat-only slot replacement
2. XGB-only slot replacement
3. Cat+XGB combined replacement

If only one family passes, only that single-slot candidate is queued. LGB-only may be queued when Cat/XGB fail but the LGB full-ensemble delta is material.

## 6. Frozen gates

### Integrity gate

- OOF key fingerprint exact match
- no duplicate `(target, fold_id, forecast_kst_dtm)`
- target is G3 only for changed rows
- G1/G2 text and predictions exact match
- source lineage allowlist exact match
- Open-Meteo token count zero
- same final clipping contract for all metrics and predictions
- candidate build does not mutate the shared base bundle
- candidate schema hash is invariant to build order
- all forward selection and promotion metrics are recomputed from concatenated OOF rows; fold-delta means are descriptive only

### Native replay parity

- OOF key, feature schema hash, feature order, dtype roster, training-row fingerprint, clipping count, objective, weight policy, seed, thread contract, and library version are exact matches.
- `EXACT_REPLAY`: prediction correlation `>= 0.999999`, mean absolute prediction delta `<= 1e-6 kWh`, P99 `<= 1e-5 kWh`, max `<= 1e-4 kWh`, official-score absolute delta `<= 1e-12`, and volume absolute delta `<= 1e-9`.
- `COMPATIBILITY_REPLAY`: prediction correlation `>= 0.999`, mean absolute delta `<= 0.001 * capacity`, P99 `<= 0.005 * capacity`, max `<= 0.02 * capacity`, official-score absolute delta `<= 0.0005`, and absolute prediction-volume shift `<= 0.01`.

LightGBM exact replay opens strong source-attribution claims. Compatibility replay permits exploratory paired comparison only; each external candidate must beat both replay and actual anchor, and the result is labeled `COMPATIBILITY_ONLY`. If LightGBM replay fails both levels, all atomic attribution is blocked. Cat/XGB replay failure blocks that family transfer. External candidates cannot use a better replay score to redefine the actual incumbent.

### LGB atomic component gate

On pooled confirmatory F2+F3 rows, after concatenating predictions and recomputing the official metrics:

- official-score delta `>= +0.0010`
- FiCR delta `> 0`
- F2 delta `>= 0`
- F3 delta `>= 0`
- worst hard-cohort delta `>= -0.0020`
- absolute prediction-volume shift `<= 0.05`

Hard cohorts are frozen before candidate scores are read:

- G3 `2023-11`
- G3 `2024-01`
- G3 `2024-12` as the F3 representative high-mass month
- anchor predicted-CF high-output cohort
- GFS-LDAPS physical disagreement top 10%, with the threshold fit on permitted history only

Zero-output rows are reported descriptively but are not a primary official-score hard guard because `actual < 0.1 * capacity` is outside the official evaluation population.

### Family transfer gate

- candidate beats both actual family anchor and native replay on the identical confirmatory keys
- pooled G3 official-score delta vs actual anchor `>= +0.0010`
- pooled fixed-slot full-ensemble delta meets the family threshold: CatBoost `>= +0.0003`, XGBoost `>= +0.0003`, LightGBM `>= +0.0001`
- pooled FiCR delta `>= 0`
- F2 and F3 fixed-slot deltas `>= 0`
- worst hard-cohort delta `>= -0.0020`
- absolute G3 prediction-volume shift `<= 0.05`

### Final composition gate

- pooled nested full-ensemble official-score delta `>= +0.0003`
- pooled nested FiCR delta `>= 0`
- F2 delta `>= 0` and F3 delta `>= 0`
- G1/G2 exact parity
- no G3 hard-cohort deterioration below `-0.0020`
- test prediction volume and upper-tail frequency remain within the historical fold-month guard

## 7. Run budget

| Phase | New forecast artifacts | Outer-fold fits | Final refits |
|---|---:|---:|---:|
| A0 | 1 | 3 | 1 |
| A1 | 0~6 after reuse audit | 0~18 | 0~6 |
| A2 | 3~4 | 9~12 | 3~4 |
| A3 | 2~6 | 6~18 | 2~6 |
| A4 | 0 | 0 | 0 |
| A5 | 0~2 | 0~6 | 0~2 |
| Total new fits | 6~19 | 18~57 | 6~19 |

All forecast runs are G3-only. Six atomic candidates are always evaluated, but exact V6 artifact reuse can reduce their new fit count to zero. Reused V6/V7 artifacts do not consume new fit budget and must pass the same integrity audit.

## 8. Required artifacts

- `configs/gbdt_g3_version_a_catalog.json`
- `reports/analysis_runs/gbdt_g3_version_a_source_scope.csv`
- `reports/analysis_runs/gbdt_g3_version_a_replay_metrics.csv`
- `reports/analysis_runs/gbdt_g3_version_a_atomic_metrics.csv`
- `reports/analysis_runs/gbdt_g3_version_a_forward_selection.csv`
- `reports/analysis_runs/gbdt_g3_version_a_family_metrics.csv`
- `reports/analysis_runs/gbdt_g3_version_a_composition_metrics.csv`
- `reports/analysis_runs/gbdt_g3_version_a_distribution_audit.csv`
- `reports/analysis_runs/gbdt_g3_version_a_decision.json`
- `reports/gbdt_g3_version_a_report_ko.md`

Every run directory contains OOF predictions, fold metrics, candidate config, feature lineage, model files, and local `test_predictions.parquet`. `_submit.csv` is forbidden before final authorization.

## 9. Interpretation contract

- A G3 full-package improvement is not attributed to “external data” generally unless the atomic table identifies its source contribution.
- GEFS and GFS share NOAA lineage; GEFS is a forecast feature and uncertainty proxy, not an independent arbitration vote against GFS.
- ECMWF det/ENFO/thermo are one provider family and cannot be counted as three independent confirmations.
- Component improvement does not imply ensemble promotion. The frozen-slot and final-composition gates are mandatory.
- Public leaderboard results are direction evidence only and cannot reopen a locally failed integrity or nested gate.
