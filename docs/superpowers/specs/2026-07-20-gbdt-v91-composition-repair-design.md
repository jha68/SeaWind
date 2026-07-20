# GBDT V9.1 Zero-Fit Attribution and Composition Repair Design

작성일: 2026-07-20

상태: 사용자 방향 승인 완료, 구현 전

기준선:

- Full portfolio: `gbdt_weighted_ensemble_v3`
- LGB incumbent: `lgb_spatial_l1_mixed_a225_b025_v3`
- C5: `v9_lgb_full_interaction`
- C6: `v9_lgb_full_mos`
- OOF schema: `rolling_3fold_v3_frozen`

## 1. 결정과 목표

V9.1은 새로운 forecast model이나 MOS model을 학습하지 않는다. 저장된 V3, C5, C6 OOF prediction을 동일한 portfolio 조건에서 재조합해 다음 질문에 답한다.

1. G2 2023-12 FiCR 악화는 C5 external interaction부터 존재했는가?
2. C5는 안전하고 C6 MOS가 악화를 추가했는가?
3. 악화가 큰 correction에 집중되어 target exclusion, shrinkage 또는 cap으로 복구 가능한가?
4. 어떤 V9 feature package와 target scope를 V9.2 CatBoost/XGBoost transfer에 넘겨야 하는가?

V9.1의 성공은 새 champion을 확정하는 것이 아니다. 원인을 분리하고 V9.2 입력 계약을 좁힐 만큼 재현 가능한 exploratory evidence를 만드는 것이다.

## 2. 검토한 접근

### A. V9.2를 즉시 학습 — 보류

C6를 CatBoost/XGBoost에 곧바로 이전하면 C6의 G2 regression 원인이 MOS인지 interaction인지 알 수 없다. 결함이 있는 package를 더 큰 family slot에 전파할 위험이 있어 V9.1 뒤로 미룬다.

### B. Learned bounded gate — 보류

Inference-safe gate가 장기적으로 유망하지만 이미 확인한 F3와 G2 2023-12에 맞춰 classifier와 threshold를 설계하면 자유도가 커진다. 네 개의 deterministic policy가 실패한 뒤 별도 lineage에서만 연다.

### C. Zero-fit attribution and fixed repair — 선택

C5/C6/V3 prediction을 동일 key와 weight로 재구성하고 네 개의 사전 정의 policy만 계산한다. 신규 fit 없이 원인과 repairability를 가장 빠르게 확인할 수 있어 이 안을 선택한다.

## 3. 중요한 C5/C6 chronology 제약

기존 V9 C6 portfolio는 모든 fold에 독립 C6가 존재하는 구조가 아니다.

```text
F1/F2 candidate source = C5 full interaction
F3 candidate source    = C6 full MOS
policy                 = C6_F3_WITH_MATCHED_PARENT_F1_F2
```

실제 C6 prediction artifact는 F3의 세 target에만 존재한다. 따라서 attribution은 다음처럼 정의한다.

```text
External interaction effect:
    C5 portfolio - V3 portfolio
    partitions = F1, F2, F3

Incremental MOS effect:
    C6 portfolio - C5 portfolio
    partition = F3 only

Actual V9 prequential policy effect:
    [C5 on F1/F2, C6 on F3] - V3 portfolio
```

C6-C5를 F1/F2에 표시하거나 C6 F2 score라고 부르는 것은 금지한다. F2+F3 결과는 `prequential_policy_effect`로만 명명한다.

## 4. Frozen source identities

V9.1은 다음 identity를 exact match해야 한다.

- V9 portfolio contract hash: `e817136912bea39f87bede4922013fe8f91b63a5128707b1ee791fd2843c4a71`
- C5 diagnostic manifest hash: `d0f5fd4cfbc70988b7063cccccb7433fb66eae28151457493c848f74847793db`
- C6 candidate lineage hash: `cfbb553ab255e0909da4d638434d9568867f8bb920ea233d1b19f956b863bfbc`
- portfolio row artifact SHA256: `8a1c3f65ac33d0d730a732fe85348fc3376f03ac8d110f3c24021fae7266268b`
- portfolio row count: `48,265`
- canonical anchor rows hash: `a30d6d71b324cd7a785037a1a52f8b74a8ad946be34b95b65ab506a34d6dee65`
- existing prequential candidate rows hash: `17cc34e306e278f0b4e9bd3b05f29fa58e9764733b935785a05fba6c332b0577`

Artifact resolver may locate local artifacts under the current checkout or `.worktrees/gbdt-v7-sdd`, but content identity rather than physical path grants access. Missing or mismatched artifacts produce `BLOCKED_MISSING_OR_MISMATCHED_V9_ARTIFACT`; they never trigger retraining.

The 48,265 rows are the complete `rolling_3fold_v3_canonical_oof` validation population before the official-row filter. The unique key is `(fold_id, target, forecast_kst_dtm)`. The audit derives official rows using `actual >= 0.10 * capacity` and records `all_row_count`, `official_row_count`, `nonofficial_row_count`, and `official_key_hash`.

Resolver search is restricted by the logical role's allowed relative-path patterns. Its multi-match policy is:

```text
0 matches                         -> BLOCKED_MISSING
1 expected-hash match             -> accept
2+ copies with the expected hash  -> prefer canonical checkout path and record all copies
2+ role candidates with conflicts -> BLOCKED_AMBIGUOUS_ARTIFACT
```

Every manifest role therefore stores `expected_sha256`, `expected_basename`, and `allowed_relative_patterns`; a repository-wide unrestricted recursive match is forbidden.

## 5. Portfolio reconstruction contract

Every portfolio prediction uses the frozen V9/V3 formula.

```text
P_candidate
  = P_v3
  + w_lgb(target) * (P_candidate_lgb - P_incumbent_lgb)

w_lgb(G1) = 0.20
w_lgb(G2) = 0.50
w_lgb(G3) = 0.05
```

CatBoost, XGBoost and all other components remain byte-for-byte fixed. Weight renormalization is forbidden. Final prediction is clipped to `[0, capacity]` using the same contract as V9. Lambda and cap are applied to the LGB component delta before portfolio weight and final clipping.

Before any attribution or P1-P3 calculation, two reconstruction parity gates must pass:

```text
P0_RECONSTRUCTION_PARITY:
    reconstructed P0 == stored V3 portfolio rows

PREQUENTIAL_RECONSTRUCTION_PARITY:
    reconstructed [F1/F2=C5, F3=C6] == stored V9 candidate rows
```

Each gate requires canonical-key equality, prediction hash equality, `max_abs_prediction_delta <= 1e-12`, official-metric equality within `1e-12`, and equal clipping counts. The frozen anchor and prequential row hashes are expected output identities as well as input evidence. Failure sets `BLOCKED_RECONSTRUCTION_PARITY` and prevents all downstream composition.

## 6. Attribution outputs

For V3, C5 and available C6 F3 rows, record:

- Total, `1-nMAE`, FiCR
- candidate-minus-control delta
- F1/F2/F3, target and year-month
- six inherited hard cohorts
- prediction volume and clipping frequency
- correction direction and `abs(delta)/capacity`
- actual-weighted FiCR migration

The three named contrasts are:

| Contrast | Rows | Meaning |
|---|---|---|
| `C5_MINUS_V3` | F1/F2/F3 | external source + interaction package effect |
| `C6_MINUS_C5` | F3 | incremental MOS effect |
| `PREQUENTIAL_MINUS_V3` | F1/F2/F3 | actual V9 stage policy effect |

## 7. FiCR migration contract

Official rows satisfy `actual >= 0.10 * capacity`. Unit price is:

```text
normalized error <= 0.06 -> 4
normalized error <= 0.08 -> 3
normalized error > 0.08  -> 0
```

V9.1 reuses the public `metrics_gbdt_v5.ficr_class`, `metrics_gbdt_v5.official_mask`, and `metrics_gbdt_v5.summarize_official_metrics` functions as the canonical implementation. A local adapter may normalize column names or dispatch `official_mask` by target but may not reimplement settlement boundaries. Parity tests cover exact 6%, the next floating value above 6%, exact 8%, the next floating value above 8%, and exact 10%-capacity official eligibility.

For every before/after class pair in `{4, 3, 0} × {4, 3, 0}`, calculate:

- row count
- actual generation sum
- settlement numerator delta `sum(actual * (after_price - before_price))`
- FiCR delta contribution
- mean and P90 `abs(candidate-anchor)/capacity`
- overprediction/underprediction row and actual-mass share

The migration numerator sum must reconcile with direct FiCR delta within `1e-12`. Reports highlight `4→0`, `3→0`, `0→4`, and `0→3` actual mass.

## 8. Inference-safe loss-condition audit

G2 2023-12 rows are grouped by features known at inference time only.

- incumbent prediction CF and candidate prediction CF
- signed/absolute candidate-minus-incumbent correction
- hour and frozen direction sector
- NWP wind-speed bins
- LDAPS-GFS disagreement
- GEFS-GFS and KMA-native disagreement
- F3 C6-minus-C5 incremental MOS effect
- source availability/missing flags
- bounded lead category
- high-wind and low-wind proxies

Actual generation and settlement class may define the diagnostic outcome but never a condition intended for inference. Disagreement quantile thresholds for F2 are fitted on F1; F3 thresholds are fitted on pooled F1+F2. Physical wind bins and correction-magnitude bins are frozen before candidate metrics:

```text
abs correction / capacity:
  [0, 0.005), [0.005, 0.010), [0.010, 0.020), [0.020, inf)

predicted CF:
  [0, .10), [.10, .30), [.30, .50), [.50, .70), [.70, 1.00]
```

The primary chart is `abs correction/capacity` versus actual-weighted FiCR migration loss.

Condition slices require at least 30 rows and at least 0.5% of the parent slice's actual official mass. Smaller slices are labeled `DESCRIPTIVE_LOW_SUPPORT`. All condition slices are descriptive V9.2 hypothesis evidence and are ineligible for P0-P3 screening or routing decisions.

## 9. Fixed composition catalog

Define `P_ext_policy` as C5 on F1/F2 and C6 on F3. Four policies are frozen before their metrics are read.

| ID | G1 | G2 | G3 |
|---|---|---|---|
| P0 | incumbent | incumbent | incumbent |
| P1 | external policy | incumbent | external policy |
| P2 | external policy | 25% external delta | external policy |
| P3 | external policy | LGB-component delta capped at ±1% capacity | external policy |

Exact formulas for G2 are:

```text
P2_lgb_g2 = P_incumbent_lgb + 0.25 * (P_ext_policy_lgb - P_incumbent_lgb)

P3_lgb_g2 = P_incumbent_lgb + clip(
    P_ext_policy_lgb - P_incumbent_lgb,
    -0.01 * capacity,
    +0.01 * capacity,
)
```

Because the frozen G2 LGB slot weight is 0.50, P3's effective final portfolio correction is at most ±0.5% of capacity before final boundary clipping. The catalog and report must use the explicit fields:

```json
{
  "g2_policy": "cap_lgb_component_delta",
  "g2_lgb_delta_cap_capacity": 0.01,
  "effective_portfolio_delta_cap_capacity": 0.005
}
```

The phrase `G2 1% portfolio cap` is forbidden. V9.1 intentionally does not add a ±2% LGB-component cap that would create an effective ±1% portfolio cap.

No 2% cap, extra lambda, target-specific month rule, learned gate or policy discovered after reading P1-P3 metrics may enter V9.1.

## 10. Exploratory repair screen

Because P1-P3 were designed after observing F3 and G2 2023-12, this is not a promotion gate. A policy is marked `EXPLORATORY_REPAIR_SURVIVOR` only when all are true:

```text
F2 total delta >= 0
F3 total delta >= 0
pooled F2+F3 total delta >= +0.0003
pooled FiCR delta >= 0
pooled 1-nMAE delta >= -0.0003
all target score deltas >= -0.0005
worst inherited hard-cohort score delta >= -0.0010
g2_2023_12 score delta >= -0.0005
g2_2023_12 FiCR delta >= -0.0010
abs(prediction volume ratio - 1) <= 0.05
```

Candidate ranking is pooled Total, FiCR, smaller maximum correction, then policy ID. Even the top survivor remains exploratory and cannot authorize final refit or submission.

## 11. Evidence interpretation and V9.2 routing

V9.1 does not collapse distinct causal questions into one route. It freezes three independent exploratory decision axes without training anything.

1. `interaction_transfer_state`: C5-minus-V3 target×fold evidence identifies targets where the external interaction transfers stably.
2. `mos_transfer_state`: C6-minus-C5 is evaluated on F3 only, globally and per target. `g2_2023_12` is chronology-not-applicable because C6 does not exist in F1/F2.
3. `g2_repair_state`: P1~P3 are screened using the fixed policy guard. A policy that preserves a G2 correction must also pass the inherited G2 2023-12 guard.

MOS thresholds are frozen before execution:

```text
MOS_GLOBALLY_HARMFUL is true when any:
    F3 C6-minus-C5 Total <= -0.0003
    F3 C6-minus-C5 FiCR <= -0.0006

MOS_TARGET_SCOPE_REGRESSION is true when any target has:
    F3 C6-minus-C5 Total <= -0.0005
    F3 C6-minus-C5 FiCR <= -0.0010
```

The output stores stable/unstable interaction targets, MOS safe/regressed targets, P1~P3 survivors and failed guards, the selected primary repair candidate, and a structured transfer recommendation. It remains exploratory: no combination of these axes can authorize a final refit or submission.

G3 MOS-off sensitivity S1 may be calculated only after the P0~P3 catalog is complete. It is stored separately with `selection_eligible=false` and `state=EXPLORATORY_NEXT_LINEAGE`; it cannot alter primary ranking or retrospective screen thresholds. Learned gate, G1 official-only surface, target-scoped MOS transfer and KMA-free retraining remain separate future branches.

## 12. Three-axis status

V9.1 never compresses predictive, operational and provenance evidence into one ambiguous state.

```json
{
  "predictive_state": "EXPLORATORY_REPAIR_FOUND | NO_REPAIR_FOUND | BLOCKED_MISSING_ARTIFACT | BLOCKED_RECONSTRUCTION_PARITY",
  "operational_state": "PASS_ZERO_FIT_BUDGET | FAIL_UNAUTHORIZED_FIT",
  "provenance_state": "HOLD_KMA_PROVENANCE"
}
```

Terminal lifecycle state is `ANALYSIS_COMPLETE_EXPLORATORY_ONLY` when artifacts and zero-fit integrity pass.

## 13. Budget and forbidden actions

| Item | Maximum |
|---|---:|
| New forecast run | 0 |
| Generation model fit | 0 |
| MOS fit | 0 |
| Learned detector fit | 0 |
| Deterministic composition policies | 4 including P0 |
| Diagnostic sensitivities | 1, selection-ineligible |

V9.1 modules must not import LightGBM, CatBoost or XGBoost. Any invocation of a model `.fit()` path or creation of a new model artifact sets `operational_state=FAIL_UNAUTHORIZED_FIT`.

## 14. Submission and confirmation boundary

- V9.1 does not generate test prediction or submission CSV.
- P1-P3 results are `exploratory repair evidence`, not independent F3 confirmation.
- Formal use requires a new untouched temporal holdout, a separately frozen validation, or an information-purpose competition submission authorized by the user.
- KMA provenance remains blocked independently of predictive evidence.

## 15. Required artifacts

- `configs/gbdt_v91_contract.json`
- `configs/gbdt_v91_candidate_catalog.json`
- `configs/gbdt_v91_artifact_manifest.json`
- `reports/analysis_runs/gbdt_v91_integrity_audit.json`
- `reports/analysis_runs/gbdt_v91_attribution_metrics.csv`
- `reports/analysis_runs/gbdt_v91_ficr_migration.csv`
- `reports/analysis_runs/gbdt_v91_condition_slices.csv`
- `reports/analysis_runs/gbdt_v91_composition_metrics.csv`
- `reports/analysis_runs/gbdt_v91_decision.json`
- `reports/analysis_runs/gbdt_v91_closeout.md`
- `reports/analysis_runs/gbdt_v91_closeout_manifest.json`
- `reports/analysis_runs/gbdt_v91_closeout_manifest.sha256`
- `reports/gbdt_v91_composition_repair_report_ko.md`

Dashboard run ID is `gbdt_v91_composition_repair`.

Every result row includes `candidate_id`, `fold_id`, `target`, `external_lgb_source`, and `policy_lineage`. `external_lgb_source` is C5 for F1/F2 and C6 for F3. Reports may say `P2 prequential external policy`; `P2 C6 all-fold result` and `C6 F2 result` are forbidden.

The closeout manifest contains hashes for every input and output except itself. Its own SHA256 is written to the sidecar `gbdt_v91_closeout_manifest.sha256`; the report cites the manifest path and run ID, not the manifest hash, to avoid a self-reference cycle.
