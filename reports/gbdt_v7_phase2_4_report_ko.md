# V7 Phase 2~4 라우팅 결정 보고서

Natural fallback과 synthetic stress를 분리하고 F2/F3 forward-nested 선택, pooled delta, promotion guard, coverage shift와 provenance를 검토했습니다.

## Natural evidence

```json
[
  {
    "F2_actual_mass": 0.0,
    "F2_days": 0,
    "F2_rows": 0,
    "F3_actual_mass": 0.0,
    "F3_days": 0,
    "F3_rows": 0,
    "route": "LDAPS_UNAVAILABLE",
    "status": "SAFETY_ONLY_INSUFFICIENT_NATURAL_EVIDENCE",
    "target": "kpx_group_1",
    "total_actual_mass": 0.0,
    "total_days": 0,
    "total_rows": 0
  },
  {
    "F2_actual_mass": 0.0,
    "F2_days": 0,
    "F2_rows": 0,
    "F3_actual_mass": 0.0,
    "F3_days": 0,
    "F3_rows": 0,
    "route": "GFS_UNAVAILABLE",
    "status": "SAFETY_ONLY_INSUFFICIENT_NATURAL_EVIDENCE",
    "target": "kpx_group_1",
    "total_actual_mass": 0.0,
    "total_days": 0,
    "total_rows": 0
  },
  {
    "F2_actual_mass": 0.0,
    "F2_days": 0,
    "F2_rows": 0,
    "F3_actual_mass": 0.0,
    "F3_days": 0,
    "F3_rows": 0,
    "route": "BOTH_UNAVAILABLE",
    "status": "SAFETY_ONLY_INSUFFICIENT_NATURAL_EVIDENCE",
    "target": "kpx_group_1",
    "total_actual_mass": 0.0,
    "total_days": 0,
    "total_rows": 0
  },
  {
    "F2_actual_mass": 0.0,
    "F2_days": 0,
    "F2_rows": 0,
    "F3_actual_mass": 0.0,
    "F3_days": 0,
    "F3_rows": 0,
    "route": "LDAPS_UNAVAILABLE",
    "status": "SAFETY_ONLY_INSUFFICIENT_NATURAL_EVIDENCE",
    "target": "kpx_group_2",
    "total_actual_mass": 0.0,
    "total_days": 0,
    "total_rows": 0
  },
  {
    "F2_actual_mass": 0.0,
    "F2_days": 0,
    "F2_rows": 0,
    "F3_actual_mass": 0.0,
    "F3_days": 0,
    "F3_rows": 0,
    "route": "GFS_UNAVAILABLE",
    "status": "SAFETY_ONLY_INSUFFICIENT_NATURAL_EVIDENCE",
    "target": "kpx_group_2",
    "total_actual_mass": 0.0,
    "total_days": 0,
    "total_rows": 0
  },
  {
    "F2_actual_mass": 0.0,
    "F2_days": 0,
    "F2_rows": 0,
    "F3_actual_mass": 0.0,
    "F3_days": 0,
    "F3_rows": 0,
    "route": "BOTH_UNAVAILABLE",
    "status": "SAFETY_ONLY_INSUFFICIENT_NATURAL_EVIDENCE",
    "target": "kpx_group_2",
    "total_actual_mass": 0.0,
    "total_days": 0,
    "total_rows": 0
  },
  {
    "F2_actual_mass": 0.0,
    "F2_days": 0,
    "F2_rows": 0,
    "F3_actual_mass": 0.0,
    "F3_days": 0,
    "F3_rows": 0,
    "route": "LDAPS_UNAVAILABLE",
    "status": "SAFETY_ONLY_INSUFFICIENT_NATURAL_EVIDENCE",
    "target": "kpx_group_3",
    "total_actual_mass": 0.0,
    "total_days": 0,
    "total_rows": 0
  },
  {
    "F2_actual_mass": 0.0,
    "F2_days": 0,
    "F2_rows": 0,
    "F3_actual_mass": 0.0,
    "F3_days": 0,
    "F3_rows": 0,
    "route": "GFS_UNAVAILABLE",
    "status": "SAFETY_ONLY_INSUFFICIENT_NATURAL_EVIDENCE",
    "target": "kpx_group_3",
    "total_actual_mass": 0.0,
    "total_days": 0,
    "total_rows": 0
  },
  {
    "F2_actual_mass": 0.0,
    "F2_days": 0,
    "F2_rows": 0,
    "F3_actual_mass": 0.0,
    "F3_days": 0,
    "F3_rows": 0,
    "route": "BOTH_UNAVAILABLE",
    "status": "SAFETY_ONLY_INSUFFICIENT_NATURAL_EVIDENCE",
    "target": "kpx_group_3",
    "total_actual_mass": 0.0,
    "total_days": 0,
    "total_rows": 0
  }
]
```

## Synthetic evidence

```json
[
  {
    "reason": "NO_TEACHER_BLIND_OUTAGE_PROTOTYPE",
    "status": "SYNTHETIC_BASELINE_UNAVAILABLE"
  }
]
```

## Forward-nested 결정

```json
{
  "arbitration": {
    "status": "INDEPENDENT_CONSENSUS_UNAVAILABLE"
  },
  "arbitration_row_audit": "reports/analysis_runs/gbdt_v7_arbitration_row_audit.parquet",
  "catalog_hash": "518924817f8f9f1d1bab37a23d347198c51e607bdea4d4f862db4d46e4b3667d",
  "contract_file_sha256": "94548936a4b567b9faa1df3e8d62c0f31992cf514f4e3f3e38c2e5009b500975",
  "contract_hash": "a97b31354cf04476f235c47b086cbdf27d75039482707ce66ffab6e1208a092d",
  "contract_sha256": "a97b31354cf04476f235c47b086cbdf27d75039482707ce66ffab6e1208a092d",
  "final_submission_path": null,
  "natural": {
    "route_count": 9,
    "status": "SAFETY_ONLY"
  },
  "routing_catalog_sha256": "518924817f8f9f1d1bab37a23d347198c51e607bdea4d4f862db4d46e4b3667d",
  "score_files": {
    "natural": "reports/analysis_runs/gbdt_v7_natural_fallback_evaluation.csv",
    "synthetic": "reports/analysis_runs/gbdt_v7_synthetic_fallback_evaluation.csv"
  },
  "selection_contract": {
    "F1": "descriptive_only",
    "F2": [
      "F1"
    ],
    "F3": [
      "F1",
      "F2"
    ]
  },
  "synthetic": {
    "reason": "NO_TEACHER_BLIND_OUTAGE_PROTOTYPE",
    "status": "SYNTHETIC_BASELINE_UNAVAILABLE"
  },
  "version": "gbdt_v7_forward_nested_decision_v1"
}
```

최종 결정: **SAFETY_ONLY**

제출 상태: **BLOCKED**.
