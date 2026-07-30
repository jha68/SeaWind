# Tier 2 G1 Seasonal Reliability Shrinkage Implementation Plan

**Goal:** Preserve the artifact-independent G1 residual signal found in Cycle 2
while reducing correction volume and seasonal regressions through one
predeclared, strictly-prior reliability shrinkage policy.

**Architecture:** Cycle 3 retains the unchanged frozen parent. The rejected
Cycle 2 `R2_BAYESIAN_RIDGE` prediction is a label-free component, not the new
parent. A four-season scalar reliability is learned from prior OOF component
corrections and labels, clipped to `[0, 1]`, and multiplied into the frozen
bounded correction. No cap, season definition, prior, subset, or formula is
selected with F2/F3.

## Frozen contract

- Hypothesis: `T2_E_G1_SEASONAL_RELIABILITY_SHRINKAGE`
- Lineage: `G1_SEASONAL_RELIABILITY_SHRINKAGE_V1`
- Target: G1 only; G2/G3 exact identity
- Team artifact dependency: forbidden
- Base component: local Cycle 2 `R2_BAYESIAN_RIDGE`, cap `0.025 CF`
- Seasons: DJF, MAM, JJA, SON
- Reliability formula:

```text
c_i = cycle2_bounded_correction_i / capacity_i
r_i = actual_cf_i - parent_cf_i
lambda = 168 * 0.025^2
q_s = clip(
  (sum(c_i*r_i) + lambda*0.5)
  / (sum(c_i^2) + lambda),
  0,
  1
)
```

- A season needs at least 168 official rows and 7 operational days.
- Insufficient seasonal support means exact identity (`q=0`), never fold
  exclusion.
- F1 uses daily strictly-prior component predictions and labels.
- F2 uses F1 OOF component evidence only.
- F3 uses F1+F2 OOF component evidence only after F2 batch release.
- Canonical/Recent use nested OOF component evidence strictly before each
  frozen protocol cutoff and remain stability guards only.
- Stage 4 uses the same calibration, cohort, volume, replay, and label embargo
  contracts as Cycle 2.

## Execution

1. Freeze Cycle 3 contract and initialize its unchanged parent.
2. Build the F1 shrunk candidate from the sealed Cycle 2 component and release
   one stage-level P0/P1 batch.
3. If F1 discovery passes, run F2, release it, then issue F3 access and run F3.
4. Run Canonical/Recent only with the F3-frozen policy.
5. Independently replay corrections, reconstruct FiCR transitions, calculate
   hard cohorts and volume, and seal Stage 4 before any leaderboard action.
6. Full-refit and submission are conditional on the sealed Stage 4 role.
