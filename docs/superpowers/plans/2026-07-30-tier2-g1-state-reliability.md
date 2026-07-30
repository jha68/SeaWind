# Tier 2 G1 State Reliability Implementation Plan

**Goal:** Retain the artifact-independent G1 residual gain while suppressing
locally harmful corrections with one inference-state reliability classifier.

**Architecture:** Cycle 4 keeps the unchanged reconstructed parent. The local
Cycle 2 R2 correction remains a label-free component. One predeclared logistic
classifier estimates whether applying the full bounded correction is more
accurate than identity. Its probability is converted to
`q = clip(2p - 1, 0, 1)` and the candidate applies `q × correction`.

## Frozen contract

- Hypothesis: `T2_F_G1_STATE_RELIABILITY`
- Lineage: `G1_STATE_RELIABILITY_LOGISTIC_V1`
- Target: G1 only; G2/G3 exact identity
- Team artifact dependency: forbidden
- No cap, weight, month, subset, seed, or model-family grid
- Model: median imputation, population standardization, deterministic L2
  logistic regression
- Benefit label:

```text
beneficial_i =
  abs(actual_cf_i - (parent_cf_i + base_correction_cf_i))
  < abs(actual_cf_i - parent_cf_i) - numeric_score_tolerance
```

- Reliability: `q_i = clip(2 × P(beneficial_i) - 1, 0, 1)`
- Features are inference-available parent state, calendar, NWP disagreement,
  base correction, and five frozen correction interactions.
- At least 336 official rows, 14 operational days, and both benefit classes
  are required; otherwise exact identity.
- F1 is daily strictly-prior walk-forward.
- F2 uses F1 OOF evidence only.
- F3 uses F1+F2 OOF evidence only after the F2 batch barrier.
- Canonical/Recent are post-freeze stability guards, not independent holdouts.
- Full refit and submission require a pre-leaderboard Stage 4 role.

## Execution

1. Freeze the Cycle 4 hypothesis, feature order, model, support, and parent.
2. Run and seal F1 before exposing any F1 metrics.
3. Stop if F1 is not eligible; otherwise run F2, F3, and dual stability in
   nested order.
4. Independently replay predictions and FiCR migration.
5. Seal Stage 4 and only then authorize any full refit or submission.
