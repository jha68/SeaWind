# GBDT V9.1 Zero-Fit Composition Repair 결과 보고서

## 결론

- Primary exploratory survivor: `P1`
- Predictive state: `EXPLORATORY_REPAIR_FOUND`
- Operational state: `PASS_ZERO_FIT_BUDGET`
- Provenance state: `HOLD_KMA_PROVENANCE`
- Submission/test prediction: 생성 및 승격 불가

## Chronology 계약

C5는 F1/F2/F3에 존재하지만 C6는 F3에만 존재합니다. 따라서 G2 2023-12는 C5 interaction 문제이며 C6 MOS의 증거가 아닙니다.

## Attribution

| Contrast | Total Δ | 1-nMAE Δ | FiCR Δ |
|---|---:|---:|---:|
| C5_MINUS_V3 | +0.000524 | +0.000570 | +0.000477 |
| C6_MINUS_C5 | +0.003601 | +0.000290 | +0.006912 |
| PREQUENTIAL_MINUS_V3 | +0.002107 | +0.000697 | +0.003518 |

## C5 target×fold interaction

| Target×fold | Total Δ | 1-nMAE Δ | FiCR Δ |
|---|---:|---:|---:|
| kpx_group_1:F1 | -0.003156 | +0.000360 | -0.006672 |
| kpx_group_1:F2 | +0.004473 | +0.001071 | +0.007874 |
| kpx_group_1:F3 | -0.003205 | +0.000130 | -0.006541 |
| kpx_group_2:F1 | +0.003450 | +0.001382 | +0.005517 |
| kpx_group_2:F2 | -0.001367 | +0.001391 | -0.004125 |
| kpx_group_2:F3 | +0.003251 | +0.000275 | +0.006227 |
| kpx_group_3:F1 | +0.000512 | +0.000341 | +0.000683 |
| kpx_group_3:F2 | +0.001188 | +0.000369 | +0.002007 |
| kpx_group_3:F3 | +0.000518 | +0.000335 | +0.000701 |

## P0–P3 고정 composition

| Candidate | All Total Δ | F2+F3 Total Δ | F2+F3 FiCR Δ | G2 2023-12 Total Δ |
|---|---:|---:|---:|---:|
| P0 | +0.000000 | +0.000000 | +0.000000 | +0.000000 |
| P1 | +0.001045 | +0.001875 | +0.003290 | +0.000000 |
| P2 | +0.001447 | +0.002358 | +0.004102 | -0.002943 |
| P3 | +0.001455 | +0.002260 | +0.003961 | -0.002733 |

## G1 fold-safe MOS audit

G1에 동일한 C6 MOS 6개 컬럼을 fold-safe하게 추가한 진단입니다. F1은 G3 history가 없어 G3 MOS를 결측 처리했고, F2는 G3 F1 history를 사용했습니다.

| Target×fold | Total Δ | 1-nMAE Δ | FiCR Δ |
|---|---:|---:|---:|
| kpx_group_1:F1 | +0.002366 | -0.000049 | +0.004781 |
| kpx_group_1:F2 | +0.000115 | -0.000262 | +0.000492 |
| kpx_group_1:F3 | +0.007801 | +0.000794 | +0.014809 |

- Diagnostic state: `G1_MOS_TRANSFER_CANDIDATE`
- Positive folds: `3/3` (F1, F2, F3)
- Selection eligible: `false`; 기존 P0–P3 선택과 P1 결론은 변경하지 않음

P1만 모든 frozen guard를 통과했습니다. P2/P3는 전체 pooled 이득은 더 컸지만 G2 2023-12 FiCR 및 hard-cohort guard를 통과하지 못했습니다.

## G2 2023-12 FiCR migration

- Harmful migration contribution: `-0.037120`
- Recovery migration contribution: `+0.029933`
- Harmful actual mass: `505617.539`
- Recovered actual mass: `451944.758`

## Inference-safe G2 condition diagnostics

| Condition | Value | Rows | Actual mass share | Total Δ | FiCR Δ |
|---|---|---:|---:|---:|---:|
| correction_sign | down | 224 | 0.3893 | -0.023004 | -0.044794 |
| gefs_gfs_speed_gap | q1 | 143 | 0.2238 | -0.020223 | -0.038025 |
| ldaps_gfs_speed_gap | q3 | 177 | 0.3146 | -0.018373 | -0.036147 |
| kma_native_speed_gap | q2 | 117 | 0.1868 | -0.016023 | -0.031783 |
| kma_native_speed_gap | q1 | 120 | 0.1896 | -0.013187 | -0.027475 |
| physical_disagreement | q1 | 56 | 0.0462 | -0.012959 | -0.022869 |
| correction_magnitude | 1-2% | 150 | 0.2486 | -0.011753 | -0.022474 |
| physical_disagreement | q3 | 186 | 0.3269 | -0.009359 | -0.018488 |

## S1 G3 MOS-off sensitivity

- Full population vs prequential external: `+0.000047`
- G3 F3 vs prequential external: `+0.000613`
- 상태: `EXPLORATORY_NEXT_LINEAGE`; P0–P3 selection에는 참여하지 않음

## V9.2 decision axes

- Interaction: `TARGET_FOLD_HETEROGENEOUS`
- MOS: `F3_GLOBAL_PASS_TARGET_SCOPED`
- G2 repair: `G2_EXTERNAL_EXCLUDED`
- Recommendation: `TRANSFER_BY_INDEPENDENT_INTERACTION_MOS_REPAIR_AXES_EXPLORATORY`

## 한계

- 이 결과는 F3를 이미 본 뒤 설계한 exploratory repair evidence입니다.
- 독립 confirmation, final refit, test prediction 또는 submission 승격 근거가 아닙니다.
- 외부데이터 provenance는 `HOLD_KMA_PROVENANCE`입니다.
- Closeout manifest: `reports/analysis_runs/gbdt_v91_closeout_manifest.json`
