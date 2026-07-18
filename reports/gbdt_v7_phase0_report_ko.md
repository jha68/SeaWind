# V7 Phase 0 소스 품질 보고서

Fallback usable과 consensus ready는 독립 상태로 검토했습니다. F2/F3 자연 결측 표본은 Phase 0 결정에 고정됩니다.

## 외부 소스 선택

```json
[
  {
    "canonical_height": "10m_uv",
    "coverage_state": "PASS",
    "cutoff_state": "PASS",
    "eligible_for_consensus": true,
    "eligible_for_fallback": true,
    "exclusion_reason": null,
    "independence_family": "ECMWF_FAMILY",
    "provider": "ECMWF",
    "source_id": "ecmwf_det",
    "target": "kpx_group_1"
  },
  {
    "canonical_height": "10m_uv",
    "coverage_state": "PASS",
    "cutoff_state": "PASS",
    "eligible_for_consensus": true,
    "eligible_for_fallback": true,
    "exclusion_reason": null,
    "independence_family": "ECMWF_FAMILY",
    "provider": "ECMWF",
    "source_id": "ecmwf_enfo",
    "target": "kpx_group_1"
  },
  {
    "canonical_height": "10m_uv",
    "coverage_state": "PASS",
    "cutoff_state": "PASS",
    "eligible_for_consensus": true,
    "eligible_for_fallback": true,
    "exclusion_reason": null,
    "independence_family": "ECMWF_FAMILY",
    "provider": "ECMWF",
    "source_id": "ecmwf_thermo",
    "target": "kpx_group_1"
  },
  {
    "canonical_height": "10m_uv",
    "coverage_state": "PASS",
    "cutoff_state": "PASS",
    "eligible_for_consensus": false,
    "eligible_for_fallback": true,
    "exclusion_reason": "PRIMARY_VOTE_FAMILY_EXCLUDED",
    "independence_family": "NOAA_GFS_FAMILY",
    "provider": "NOAA",
    "source_id": "gefs",
    "target": "kpx_group_1"
  },
  {
    "canonical_height": "10m_uv",
    "coverage_state": "PASS",
    "cutoff_state": "PASS",
    "eligible_for_consensus": false,
    "eligible_for_fallback": true,
    "exclusion_reason": "PRIMARY_VOTE_FAMILY_EXCLUDED",
    "independence_family": "KMA_FAMILY",
    "provider": "KMA",
    "source_id": "kma_safe",
    "target": "kpx_group_1"
  },
  {
    "canonical_height": "10m_uv",
    "coverage_state": "PASS",
    "cutoff_state": "PASS",
    "eligible_for_consensus": false,
    "eligible_for_fallback": false,
    "exclusion_reason": "NOT_FORECAST_SOURCE_V7",
    "independence_family": "UNMAPPED_FAMILY",
    "provider": "STATION",
    "source_id": "station_d2",
    "target": "kpx_group_1"
  },
  {
    "canonical_height": "10m_uv",
    "coverage_state": "PASS",
    "cutoff_state": "PASS",
    "eligible_for_consensus": false,
    "eligible_for_fallback": false,
    "exclusion_reason": "NOT_FORECAST_SOURCE_V7",
    "independence_family": "UNMAPPED_FAMILY",
    "provider": "STATION",
    "source_id": "station_mos",
    "target": "kpx_group_1"
  },
  {
    "canonical_height": "10m_uv",
    "coverage_state": "PASS",
    "cutoff_state": "PASS",
    "eligible_for_consensus": false,
    "eligible_for_fallback": false,
    "exclusion_reason": "NOT_FORECAST_SOURCE_V7",
    "independence_family": "UNMAPPED_FAMILY",
    "provider": "TERRAIN",
    "source_id": "terrain",
    "target": "kpx_group_1"
  },
  {
    "canonical_height": "10m_uv",
    "coverage_state": "PASS",
    "cutoff_state": "PASS",
    "eligible_for_consensus": true,
    "eligible_for_fallback": true,
    "exclusion_reason": null,
    "independence_family": "ECMWF_FAMILY",
    "provider": "ECMWF",
    "source_id": "ecmwf_det",
    "target": "kpx_group_2"
  },
  {
    "canonical_height": "10m_uv",
    "coverage_state": "PASS",
    "cutoff_state": "PASS",
    "eligible_for_consensus": true,
    "eligible_for_fallback": true,
    "exclusion_reason": null,
    "independence_family": "ECMWF_FAMILY",
    "provider": "ECMWF",
    "source_id": "ecmwf_enfo",
    "target": "kpx_group_2"
  },
  {
    "canonical_height": "10m_uv",
    "coverage_state": "PASS",
    "cutoff_state": "PASS",
    "eligible_for_consensus": true,
    "eligible_for_fallback": true,
    "exclusion_reason": null,
    "independence_family": "ECMWF_FAMILY",
    "provider": "ECMWF",
    "source_id": "ecmwf_thermo",
    "target": "kpx_group_2"
  },
  {
    "canonical_height": "10m_uv",
    "coverage_state": "PASS",
    "cutoff_state": "PASS",
    "eligible_for_consensus": false,
    "eligible_for_fallback": true,
    "exclusion_reason": "PRIMARY_VOTE_FAMILY_EXCLUDED",
    "independence_family": "NOAA_GFS_FAMILY",
    "provider": "NOAA",
    "source_id": "gefs",
    "target": "kpx_group_2"
  },
  {
    "canonical_height": "10m_uv",
    "coverage_state": "PASS",
    "cutoff_state": "PASS",
    "eligible_for_consensus": false,
    "eligible_for_fallback": true,
    "exclusion_reason": "PRIMARY_VOTE_FAMILY_EXCLUDED",
    "independence_family": "KMA_FAMILY",
    "provider": "KMA",
    "source_id": "kma_safe",
    "target": "kpx_group_2"
  },
  {
    "canonical_height": "10m_uv",
    "coverage_state": "PASS",
    "cutoff_state": "PASS",
    "eligible_for_consensus": false,
    "eligible_for_fallback": false,
    "exclusion_reason": "NOT_FORECAST_SOURCE_V7",
    "independence_family": "UNMAPPED_FAMILY",
    "provider": "STATION",
    "source_id": "station_d2",
    "target": "kpx_group_2"
  },
  {
    "canonical_height": "10m_uv",
    "coverage_state": "PASS",
    "cutoff_state": "PASS",
    "eligible_for_consensus": false,
    "eligible_for_fallback": false,
    "exclusion_reason": "NOT_FORECAST_SOURCE_V7",
    "independence_family": "UNMAPPED_FAMILY",
    "provider": "STATION",
    "source_id": "station_mos",
    "target": "kpx_group_2"
  },
  {
    "canonical_height": "10m_uv",
    "coverage_state": "PASS",
    "cutoff_state": "PASS",
    "eligible_for_consensus": false,
    "eligible_for_fallback": false,
    "exclusion_reason": "NOT_FORECAST_SOURCE_V7",
    "independence_family": "UNMAPPED_FAMILY",
    "provider": "TERRAIN",
    "source_id": "terrain",
    "target": "kpx_group_2"
  },
  {
    "canonical_height": "10m_uv",
    "coverage_state": "PASS",
    "cutoff_state": "PASS",
    "eligible_for_consensus": true,
    "eligible_for_fallback": true,
    "exclusion_reason": null,
    "independence_family": "ECMWF_FAMILY",
    "provider": "ECMWF",
    "source_id": "ecmwf_det",
    "target": "kpx_group_3"
  },
  {
    "canonical_height": "10m_uv",
    "coverage_state": "PASS",
    "cutoff_state": "PASS",
    "eligible_for_consensus": true,
    "eligible_for_fallback": true,
    "exclusion_reason": null,
    "independence_family": "ECMWF_FAMILY",
    "provider": "ECMWF",
    "source_id": "ecmwf_enfo",
    "target": "kpx_group_3"
  },
  {
    "canonical_height": "10m_uv",
    "coverage_state": "PASS",
    "cutoff_state": "PASS",
    "eligible_for_consensus": true,
    "eligible_for_fallback": true,
    "exclusion_reason": null,
    "independence_family": "ECMWF_FAMILY",
    "provider": "ECMWF",
    "source_id": "ecmwf_thermo",
    "target": "kpx_group_3"
  },
  {
    "canonical_height": "10m_uv",
    "coverage_state": "PASS",
    "cutoff_state": "PASS",
    "eligible_for_consensus": false,
    "eligible_for_fallback": true,
    "exclusion_reason": "PRIMARY_VOTE_FAMILY_EXCLUDED",
    "independence_family": "NOAA_GFS_FAMILY",
    "provider": "NOAA",
    "source_id": "gefs",
    "target": "kpx_group_3"
  },
  {
    "canonical_height": "10m_uv",
    "coverage_state": "PASS",
    "cutoff_state": "PASS",
    "eligible_for_consensus": false,
    "eligible_for_fallback": true,
    "exclusion_reason": "PRIMARY_VOTE_FAMILY_EXCLUDED",
    "independence_family": "KMA_FAMILY",
    "provider": "KMA",
    "source_id": "kma_safe",
    "target": "kpx_group_3"
  },
  {
    "canonical_height": "10m_uv",
    "coverage_state": "PASS",
    "cutoff_state": "PASS",
    "eligible_for_consensus": false,
    "eligible_for_fallback": false,
    "exclusion_reason": "NOT_FORECAST_SOURCE_V7",
    "independence_family": "UNMAPPED_FAMILY",
    "provider": "STATION",
    "source_id": "station_d2",
    "target": "kpx_group_3"
  },
  {
    "canonical_height": "10m_uv",
    "coverage_state": "PASS",
    "cutoff_state": "PASS",
    "eligible_for_consensus": false,
    "eligible_for_fallback": false,
    "exclusion_reason": "NOT_FORECAST_SOURCE_V7",
    "independence_family": "UNMAPPED_FAMILY",
    "provider": "STATION",
    "source_id": "station_mos",
    "target": "kpx_group_3"
  },
  {
    "canonical_height": "10m_uv",
    "coverage_state": "PASS",
    "cutoff_state": "PASS",
    "eligible_for_consensus": false,
    "eligible_for_fallback": false,
    "exclusion_reason": "NOT_FORECAST_SOURCE_V7",
    "independence_family": "UNMAPPED_FAMILY",
    "provider": "TERRAIN",
    "source_id": "terrain",
    "target": "kpx_group_3"
  }
]
```

## Target-route evidence

```json
[
  {
    "F2": {
      "actual_mass": 0.0,
      "actual_mass_fraction": 0.0,
      "days": 0,
      "rows": 0,
      "target_fold_actual_mass": 0.0
    },
    "F3": {
      "actual_mass": 0.0,
      "actual_mass_fraction": 0.0,
      "days": 0,
      "rows": 0,
      "target_fold_actual_mass": 0.0
    },
    "route": "LDAPS_UNAVAILABLE",
    "status": "SAFETY_ONLY_INSUFFICIENT_NATURAL_EVIDENCE",
    "target": "kpx_group_1",
    "total_actual_mass": 0.0,
    "total_days": 0,
    "total_rows": 0
  },
  {
    "F2": {
      "actual_mass": 0.0,
      "actual_mass_fraction": 0.0,
      "days": 0,
      "rows": 0,
      "target_fold_actual_mass": 0.0
    },
    "F3": {
      "actual_mass": 0.0,
      "actual_mass_fraction": 0.0,
      "days": 0,
      "rows": 0,
      "target_fold_actual_mass": 0.0
    },
    "route": "GFS_UNAVAILABLE",
    "status": "SAFETY_ONLY_INSUFFICIENT_NATURAL_EVIDENCE",
    "target": "kpx_group_1",
    "total_actual_mass": 0.0,
    "total_days": 0,
    "total_rows": 0
  },
  {
    "F2": {
      "actual_mass": 0.0,
      "actual_mass_fraction": 0.0,
      "days": 0,
      "rows": 0,
      "target_fold_actual_mass": 0.0
    },
    "F3": {
      "actual_mass": 0.0,
      "actual_mass_fraction": 0.0,
      "days": 0,
      "rows": 0,
      "target_fold_actual_mass": 0.0
    },
    "route": "BOTH_UNAVAILABLE",
    "status": "SAFETY_ONLY_INSUFFICIENT_NATURAL_EVIDENCE",
    "target": "kpx_group_1",
    "total_actual_mass": 0.0,
    "total_days": 0,
    "total_rows": 0
  },
  {
    "F2": {
      "actual_mass": 0.0,
      "actual_mass_fraction": 0.0,
      "days": 0,
      "rows": 0,
      "target_fold_actual_mass": 0.0
    },
    "F3": {
      "actual_mass": 0.0,
      "actual_mass_fraction": 0.0,
      "days": 0,
      "rows": 0,
      "target_fold_actual_mass": 0.0
    },
    "route": "LDAPS_UNAVAILABLE",
    "status": "SAFETY_ONLY_INSUFFICIENT_NATURAL_EVIDENCE",
    "target": "kpx_group_2",
    "total_actual_mass": 0.0,
    "total_days": 0,
    "total_rows": 0
  },
  {
    "F2": {
      "actual_mass": 0.0,
      "actual_mass_fraction": 0.0,
      "days": 0,
      "rows": 0,
      "target_fold_actual_mass": 0.0
    },
    "F3": {
      "actual_mass": 0.0,
      "actual_mass_fraction": 0.0,
      "days": 0,
      "rows": 0,
      "target_fold_actual_mass": 0.0
    },
    "route": "GFS_UNAVAILABLE",
    "status": "SAFETY_ONLY_INSUFFICIENT_NATURAL_EVIDENCE",
    "target": "kpx_group_2",
    "total_actual_mass": 0.0,
    "total_days": 0,
    "total_rows": 0
  },
  {
    "F2": {
      "actual_mass": 0.0,
      "actual_mass_fraction": 0.0,
      "days": 0,
      "rows": 0,
      "target_fold_actual_mass": 0.0
    },
    "F3": {
      "actual_mass": 0.0,
      "actual_mass_fraction": 0.0,
      "days": 0,
      "rows": 0,
      "target_fold_actual_mass": 0.0
    },
    "route": "BOTH_UNAVAILABLE",
    "status": "SAFETY_ONLY_INSUFFICIENT_NATURAL_EVIDENCE",
    "target": "kpx_group_2",
    "total_actual_mass": 0.0,
    "total_days": 0,
    "total_rows": 0
  },
  {
    "F2": {
      "actual_mass": 0.0,
      "actual_mass_fraction": 0.0,
      "days": 0,
      "rows": 0,
      "target_fold_actual_mass": 0.0
    },
    "F3": {
      "actual_mass": 0.0,
      "actual_mass_fraction": 0.0,
      "days": 0,
      "rows": 0,
      "target_fold_actual_mass": 0.0
    },
    "route": "LDAPS_UNAVAILABLE",
    "status": "SAFETY_ONLY_INSUFFICIENT_NATURAL_EVIDENCE",
    "target": "kpx_group_3",
    "total_actual_mass": 0.0,
    "total_days": 0,
    "total_rows": 0
  },
  {
    "F2": {
      "actual_mass": 0.0,
      "actual_mass_fraction": 0.0,
      "days": 0,
      "rows": 0,
      "target_fold_actual_mass": 0.0
    },
    "F3": {
      "actual_mass": 0.0,
      "actual_mass_fraction": 0.0,
      "days": 0,
      "rows": 0,
      "target_fold_actual_mass": 0.0
    },
    "route": "GFS_UNAVAILABLE",
    "status": "SAFETY_ONLY_INSUFFICIENT_NATURAL_EVIDENCE",
    "target": "kpx_group_3",
    "total_actual_mass": 0.0,
    "total_days": 0,
    "total_rows": 0
  },
  {
    "F2": {
      "actual_mass": 0.0,
      "actual_mass_fraction": 0.0,
      "days": 0,
      "rows": 0,
      "target_fold_actual_mass": 0.0
    },
    "F3": {
      "actual_mass": 0.0,
      "actual_mass_fraction": 0.0,
      "days": 0,
      "rows": 0,
      "target_fold_actual_mass": 0.0
    },
    "route": "BOTH_UNAVAILABLE",
    "status": "SAFETY_ONLY_INSUFFICIENT_NATURAL_EVIDENCE",
    "target": "kpx_group_3",
    "total_actual_mass": 0.0,
    "total_days": 0,
    "total_rows": 0
  }
]
```

## Raw source availability

```json
[
  {
    "row_count": 8760,
    "source": "GFS",
    "source_state": "usable",
    "split": "test",
    "target": "kpx_group_1"
  },
  {
    "row_count": 8760,
    "source": "GFS",
    "source_state": "usable",
    "split": "test",
    "target": "kpx_group_2"
  },
  {
    "row_count": 8760,
    "source": "GFS",
    "source_state": "usable",
    "split": "test",
    "target": "kpx_group_3"
  },
  {
    "row_count": 26304,
    "source": "GFS",
    "source_state": "usable",
    "split": "train",
    "target": "kpx_group_1"
  },
  {
    "row_count": 26304,
    "source": "GFS",
    "source_state": "usable",
    "split": "train",
    "target": "kpx_group_2"
  },
  {
    "row_count": 26304,
    "source": "GFS",
    "source_state": "usable",
    "split": "train",
    "target": "kpx_group_3"
  },
  {
    "row_count": 3,
    "source": "LDAPS",
    "source_state": "unusable",
    "split": "test",
    "target": "kpx_group_1"
  },
  {
    "row_count": 3,
    "source": "LDAPS",
    "source_state": "unusable",
    "split": "test",
    "target": "kpx_group_2"
  },
  {
    "row_count": 3,
    "source": "LDAPS",
    "source_state": "unusable",
    "split": "test",
    "target": "kpx_group_3"
  },
  {
    "row_count": 8757,
    "source": "LDAPS",
    "source_state": "usable",
    "split": "test",
    "target": "kpx_group_1"
  },
  {
    "row_count": 8757,
    "source": "LDAPS",
    "source_state": "usable",
    "split": "test",
    "target": "kpx_group_2"
  },
  {
    "row_count": 8757,
    "source": "LDAPS",
    "source_state": "usable",
    "split": "test",
    "target": "kpx_group_3"
  },
  {
    "row_count": 26304,
    "source": "LDAPS",
    "source_state": "usable",
    "split": "train",
    "target": "kpx_group_1"
  },
  {
    "row_count": 26304,
    "source": "LDAPS",
    "source_state": "usable",
    "split": "train",
    "target": "kpx_group_2"
  },
  {
    "row_count": 26304,
    "source": "LDAPS",
    "source_state": "usable",
    "split": "train",
    "target": "kpx_group_3"
  }
]
```

## Official evaluation coverage

```json
[
  {
    "actual_mass": 8558212.104,
    "actual_mass_fraction": 0.274132052,
    "distinct_days": 30,
    "fold": "F1",
    "official_rows": 639,
    "route": "BOTH_USABLE",
    "target": "kpx_group_1",
    "target_fold_actual_mass": 31219304.858,
    "year_month": "2023-01"
  },
  {
    "actual_mass": 4243447.139,
    "actual_mass_fraction": 0.1359238189,
    "distinct_days": 26,
    "fold": "F1",
    "official_rows": 378,
    "route": "BOTH_USABLE",
    "target": "kpx_group_1",
    "target_fold_actual_mass": 31219304.858,
    "year_month": "2023-02"
  },
  {
    "actual_mass": 5051243.44,
    "actual_mass_fraction": 0.161798716,
    "distinct_days": 31,
    "fold": "F1",
    "official_rows": 485,
    "route": "BOTH_USABLE",
    "target": "kpx_group_1",
    "target_fold_actual_mass": 31219304.858,
    "year_month": "2023-03"
  },
  {
    "actual_mass": 6018698.531,
    "actual_mass_fraction": 0.1927877177,
    "distinct_days": 29,
    "fold": "F1",
    "official_rows": 516,
    "route": "BOTH_USABLE",
    "target": "kpx_group_1",
    "target_fold_actual_mass": 31219304.858,
    "year_month": "2023-04"
  },
  {
    "actual_mass": 4026875.808,
    "actual_mass_fraction": 0.1289867224,
    "distinct_days": 30,
    "fold": "F1",
    "official_rows": 441,
    "route": "BOTH_USABLE",
    "target": "kpx_group_1",
    "target_fold_actual_mass": 31219304.858,
    "year_month": "2023-05"
  },
  {
    "actual_mass": 3320827.836,
    "actual_mass_fraction": 0.1063709731,
    "distinct_days": 27,
    "fold": "F1",
    "official_rows": 398,
    "route": "BOTH_USABLE",
    "target": "kpx_group_1",
    "target_fold_actual_mass": 31219304.858,
    "year_month": "2023-06"
  },
  {
    "actual_mass": 4085538.385,
    "actual_mass_fraction": 0.1446249535,
    "distinct_days": 27,
    "fold": "F2",
    "official_rows": 409,
    "route": "BOTH_USABLE",
    "target": "kpx_group_1",
    "target_fold_actual_mass": 28249194.115,
    "year_month": "2023-07"
  },
  {
    "actual_mass": 2238419.55,
    "actual_mass_fraction": 0.0792383507,
    "distinct_days": 21,
    "fold": "F2",
    "official_rows": 295,
    "route": "BOTH_USABLE",
    "target": "kpx_group_1",
    "target_fold_actual_mass": 28249194.115,
    "year_month": "2023-08"
  },
  {
    "actual_mass": 1771274.022,
    "actual_mass_fraction": 0.0627017541,
    "distinct_days": 26,
    "fold": "F2",
    "official_rows": 283,
    "route": "BOTH_USABLE",
    "target": "kpx_group_1",
    "target_fold_actual_mass": 28249194.115,
    "year_month": "2023-09"
  },
  {
    "actual_mass": 4238312.711,
    "actual_mass_fraction": 0.1500330485,
    "distinct_days": 31,
    "fold": "F2",
    "official_rows": 440,
    "route": "BOTH_USABLE",
    "target": "kpx_group_1",
    "target_fold_actual_mass": 28249194.115,
    "year_month": "2023-10"
  },
  {
    "actual_mass": 8420045.56,
    "actual_mass_fraction": 0.2980632129,
    "distinct_days": 30,
    "fold": "F2",
    "official_rows": 617,
    "route": "BOTH_USABLE",
    "target": "kpx_group_1",
    "target_fold_actual_mass": 28249194.115,
    "year_month": "2023-11"
  },
  {
    "actual_mass": 7495603.887,
    "actual_mass_fraction": 0.2653386803,
    "distinct_days": 31,
    "fold": "F2",
    "official_rows": 608,
    "route": "BOTH_USABLE",
    "target": "kpx_group_1",
    "target_fold_actual_mass": 28249194.115,
    "year_month": "2023-12"
  },
  {
    "actual_mass": 6202496.323,
    "actual_mass_fraction": 0.1157391699,
    "distinct_days": 26,
    "fold": "F3",
    "official_rows": 469,
    "route": "BOTH_USABLE",
    "target": "kpx_group_1",
    "target_fold_actual_mass": 53590295.549,
    "year_month": "2024-01"
  },
  {
    "actual_mass": 3256076.278,
    "actual_mass_fraction": 0.0607586923,
    "distinct_days": 14,
    "fold": "F3",
    "official_rows": 254,
    "route": "BOTH_USABLE",
    "target": "kpx_group_1",
    "target_fold_actual_mass": 53590295.549,
    "year_month": "2024-02"
  },
  {
    "actual_mass": 5817964.361,
    "actual_mass_fraction": 0.108563767,
    "distinct_days": 31,
    "fold": "F3",
    "official_rows": 556,
    "route": "BOTH_USABLE",
    "target": "kpx_group_1",
    "target_fold_actual_mass": 53590295.549,
    "year_month": "2024-03"
  },
  {
    "actual_mass": 3157958.204,
    "actual_mass_fraction": 0.0589277997,
    "distinct_days": 30,
    "fold": "F3",
    "official_rows": 403,
    "route": "BOTH_USABLE",
    "target": "kpx_group_1",
    "target_fold_actual_mass": 53590295.549,
    "year_month": "2024-04"
  },
  {
    "actual_mass": 5727699.784,
    "actual_mass_fraction": 0.1068794215,
    "distinct_days": 30,
    "fold": "F3",
    "official_rows": 534,
    "route": "BOTH_USABLE",
    "target": "kpx_group_1",
    "target_fold_actual_mass": 53590295.549,
    "year_month": "2024-05"
  },
  {
    "actual_mass": 2580805.897,
    "actual_mass_fraction": 0.0481580829,
    "distinct_days": 30,
    "fold": "F3",
    "official_rows": 330,
    "route": "BOTH_USABLE",
    "target": "kpx_group_1",
    "target_fold_actual_mass": 53590295.549,
    "year_month": "2024-06"
  },
  {
    "actual_mass": 6681646.294,
    "actual_mass_fraction": 0.1246801539,
    "distinct_days": 28,
    "fold": "F3",
    "official_rows": 536,
    "route": "BOTH_USABLE",
    "target": "kpx_group_1",
    "target_fold_actual_mass": 53590295.549,
    "year_month": "2024-07"
  },
  {
    "actual_mass": 2070082.863,
    "actual_mass_fraction": 0.0386279426,
    "distinct_days": 19,
    "fold": "F3",
    "official_rows": 251,
    "route": "BOTH_USABLE",
    "target": "kpx_group_1",
    "target_fold_actual_mass": 53590295.549,
    "year_month": "2024-08"
  },
  {
    "actual_mass": 1696051.134,
    "actual_mass_fraction": 0.0316484751,
    "distinct_days": 26,
    "fold": "F3",
    "official_rows": 285,
    "route": "BOTH_USABLE",
    "target": "kpx_group_1",
    "target_fold_actual_mass": 53590295.549,
    "year_month": "2024-09"
  },
  {
    "actual_mass": 2722588.23,
    "actual_mass_fraction": 0.0508037547,
    "distinct_days": 29,
    "fold": "F3",
    "official_rows": 339,
    "route": "BOTH_USABLE",
    "target": "kpx_group_1",
    "target_fold_actual_mass": 53590295.549,
    "year_month": "2024-10"
  },
  {
    "actual_mass": 4009129.521,
    "actual_mass_fraction": 0.0748107373,
    "distinct_days": 28,
    "fold": "F3",
    "official_rows": 342,
    "route": "BOTH_USABLE",
    "target": "kpx_group_1",
    "target_fold_actual_mass": 53590295.549,
    "year_month": "2024-11"
  },
  {
    "actual_mass": 9667796.66,
    "actual_mass_fraction": 0.180402003,
    "distinct_days": 31,
    "fold": "F3",
    "official_rows": 690,
    "route": "BOTH_USABLE",
    "target": "kpx_group_1",
    "target_fold_actual_mass": 53590295.549,
    "year_month": "2024-12"
  },
  {
    "actual_mass": 8773799.949,
    "actual_mass_fraction": 0.2731802987,
    "distinct_days": 30,
    "fold": "F1",
    "official_rows": 640,
    "route": "BOTH_USABLE",
    "target": "kpx_group_2",
    "target_fold_actual_mass": 32117249.997,
    "year_month": "2023-01"
  },
  {
    "actual_mass": 4012875.46,
    "actual_mass_fraction": 0.1249445535,
    "distinct_days": 26,
    "fold": "F1",
    "official_rows": 359,
    "route": "BOTH_USABLE",
    "target": "kpx_group_2",
    "target_fold_actual_mass": 32117249.997,
    "year_month": "2023-02"
  },
  {
    "actual_mass": 5253987.976,
    "actual_mass_fraction": 0.1635877286,
    "distinct_days": 31,
    "fold": "F1",
    "official_rows": 472,
    "route": "BOTH_USABLE",
    "target": "kpx_group_2",
    "target_fold_actual_mass": 32117249.997,
    "year_month": "2023-03"
  },
  {
    "actual_mass": 6389490.507,
    "actual_mass_fraction": 0.1989426401,
    "distinct_days": 29,
    "fold": "F1",
    "official_rows": 514,
    "route": "BOTH_USABLE",
    "target": "kpx_group_2",
    "target_fold_actual_mass": 32117249.997,
    "year_month": "2023-04"
  },
  {
    "actual_mass": 4199696.085,
    "actual_mass_fraction": 0.1307613848,
    "distinct_days": 31,
    "fold": "F1",
    "official_rows": 433,
    "route": "BOTH_USABLE",
    "target": "kpx_group_2",
    "target_fold_actual_mass": 32117249.997,
    "year_month": "2023-05"
  },
  {
    "actual_mass": 3487400.02,
    "actual_mass_fraction": 0.1085833943,
    "distinct_days": 27,
    "fold": "F1",
    "official_rows": 393,
    "route": "BOTH_USABLE",
    "target": "kpx_group_2",
    "target_fold_actual_mass": 32117249.997,
    "year_month": "2023-06"
  },
  {
    "actual_mass": 4633142.462,
    "actual_mass_fraction": 0.1580698309,
    "distinct_days": 27,
    "fold": "F2",
    "official_rows": 428,
    "route": "BOTH_USABLE",
    "target": "kpx_group_2",
    "target_fold_actual_mass": 29310732.076,
    "year_month": "2023-07"
  },
  {
    "actual_mass": 2456451.667,
    "actual_mass_fraction": 0.0838072437,
    "distinct_days": 22,
    "fold": "F2",
    "official_rows": 311,
    "route": "BOTH_USABLE",
    "target": "kpx_group_2",
    "target_fold_actual_mass": 29310732.076,
    "year_month": "2023-08"
  },
  {
    "actual_mass": 1936992.884,
    "actual_mass_fraction": 0.0660847665,
    "distinct_days": 27,
    "fold": "F2",
    "official_rows": 291,
    "route": "BOTH_USABLE",
    "target": "kpx_group_2",
    "target_fold_actual_mass": 29310732.076,
    "year_month": "2023-09"
  },
  {
    "actual_mass": 4362146.284,
    "actual_mass_fraction": 0.1488242011,
    "distinct_days": 30,
    "fold": "F2",
    "official_rows": 432,
    "route": "BOTH_USABLE",
    "target": "kpx_group_2",
    "target_fold_actual_mass": 29310732.076,
    "year_month": "2023-10"
  },
  {
    "actual_mass": 8198701.4,
    "actual_mass_fraction": 0.2797167051,
    "distinct_days": 30,
    "fold": "F2",
    "official_rows": 607,
    "route": "BOTH_USABLE",
    "target": "kpx_group_2",
    "target_fold_actual_mass": 29310732.076,
    "year_month": "2023-11"
  },
  {
    "actual_mass": 7723297.379,
    "actual_mass_fraction": 0.2634972528,
    "distinct_days": 31,
    "fold": "F2",
    "official_rows": 594,
    "route": "BOTH_USABLE",
    "target": "kpx_group_2",
    "target_fold_actual_mass": 29310732.076,
    "year_month": "2023-12"
  },
  {
    "actual_mass": 5939975.568,
    "actual_mass_fraction": 0.1076671246,
    "distinct_days": 28,
    "fold": "F3",
    "official_rows": 504,
    "route": "BOTH_USABLE",
    "target": "kpx_group_2",
    "target_fold_actual_mass": 55169817.069,
    "year_month": "2024-01"
  },
  {
    "actual_mass": 3449347.452,
    "actual_mass_fraction": 0.0625223652,
    "distinct_days": 13,
    "fold": "F3",
    "official_rows": 262,
    "route": "BOTH_USABLE",
    "target": "kpx_group_2",
    "target_fold_actual_mass": 55169817.069,
    "year_month": "2024-02"
  },
  {
    "actual_mass": 5614308.64,
    "actual_mass_fraction": 0.1017641337,
    "distinct_days": 31,
    "fold": "F3",
    "official_rows": 535,
    "route": "BOTH_USABLE",
    "target": "kpx_group_2",
    "target_fold_actual_mass": 55169817.069,
    "year_month": "2024-03"
  },
  {
    "actual_mass": 3276180.069,
    "actual_mass_fraction": 0.0593835587,
    "distinct_days": 30,
    "fold": "F3",
    "official_rows": 407,
    "route": "BOTH_USABLE",
    "target": "kpx_group_2",
    "target_fold_actual_mass": 55169817.069,
    "year_month": "2024-04"
  },
  {
    "actual_mass": 5745229.132,
    "actual_mass_fraction": 0.1041371793,
    "distinct_days": 30,
    "fold": "F3",
    "official_rows": 526,
    "route": "BOTH_USABLE",
    "target": "kpx_group_2",
    "target_fold_actual_mass": 55169817.069,
    "year_month": "2024-05"
  },
  {
    "actual_mass": 2763099.543,
    "actual_mass_fraction": 0.0500835364,
    "distinct_days": 29,
    "fold": "F3",
    "official_rows": 345,
    "route": "BOTH_USABLE",
    "target": "kpx_group_2",
    "target_fold_actual_mass": 55169817.069,
    "year_month": "2024-06"
  },
  {
    "actual_mass": 7075362.38,
    "actual_mass_fraction": 0.1282469792,
    "distinct_days": 27,
    "fold": "F3",
    "official_rows": 526,
    "route": "BOTH_USABLE",
    "target": "kpx_group_2",
    "target_fold_actual_mass": 55169817.069,
    "year_month": "2024-07"
  },
  {
    "actual_mass": 2178223.892,
    "actual_mass_fraction": 0.0394821663,
    "distinct_days": 18,
    "fold": "F3",
    "official_rows": 239,
    "route": "BOTH_USABLE",
    "target": "kpx_group_2",
    "target_fold_actual_mass": 55169817.069,
    "year_month": "2024-08"
  },
  {
    "actual_mass": 2003913.911,
    "actual_mass_fraction": 0.0363226492,
    "distinct_days": 26,
    "fold": "F3",
    "official_rows": 303,
    "route": "BOTH_USABLE",
    "target": "kpx_group_2",
    "target_fold_actual_mass": 55169817.069,
    "year_month": "2024-09"
  },
  {
    "actual_mass": 2679820.677,
    "actual_mass_fraction": 0.0485740359,
    "distinct_days": 26,
    "fold": "F3",
    "official_rows": 315,
    "route": "BOTH_USABLE",
    "target": "kpx_group_2",
    "target_fold_actual_mass": 55169817.069,
    "year_month": "2024-10"
  },
  {
    "actual_mass": 4077352.241,
    "actual_mass_fraction": 0.0739054878,
    "distinct_days": 27,
    "fold": "F3",
    "official_rows": 328,
    "route": "BOTH_USABLE",
    "target": "kpx_group_2",
    "target_fold_actual_mass": 55169817.069,
    "year_month": "2024-11"
  },
  {
    "actual_mass": 10367003.564,
    "actual_mass_fraction": 0.1879107837,
    "distinct_days": 31,
    "fold": "F3",
    "official_rows": 686,
    "route": "BOTH_USABLE",
    "target": "kpx_group_2",
    "target_fold_actual_mass": 55169817.069,
    "year_month": "2024-12"
  },
  {
    "actual_mass": 3963223.454,
    "actual_mass_fraction": 0.1725461998,
    "distinct_days": 24,
    "fold": "F1",
    "official_rows": 389,
    "route": "BOTH_USABLE",
    "target": "kpx_group_3",
    "target_fold_actual_mass": 22969056.746,
    "year_month": "2023-07"
  },
  {
    "actual_mass": 1718729.365,
    "actual_mass_fraction": 0.0748280343,
    "distinct_days": 16,
    "fold": "F1",
    "official_rows": 229,
    "route": "BOTH_USABLE",
    "target": "kpx_group_3",
    "target_fold_actual_mass": 22969056.746,
    "year_month": "2023-08"
  },
  {
    "actual_mass": 1238075.244,
    "actual_mass_fraction": 0.0539018758,
    "distinct_days": 23,
    "fold": "F1",
    "official_rows": 221,
    "route": "BOTH_USABLE",
    "target": "kpx_group_3",
    "target_fold_actual_mass": 22969056.746,
    "year_month": "2023-09"
  },
  {
    "actual_mass": 2422318.604,
    "actual_mass_fraction": 0.1054600818,
    "distinct_days": 27,
    "fold": "F1",
    "official_rows": 354,
    "route": "BOTH_USABLE",
    "target": "kpx_group_3",
    "target_fold_actual_mass": 22969056.746,
    "year_month": "2023-10"
  },
  {
    "actual_mass": 7123958.584,
    "actual_mass_fraction": 0.310154599,
    "distinct_days": 30,
    "fold": "F1",
    "official_rows": 573,
    "route": "BOTH_USABLE",
    "target": "kpx_group_3",
    "target_fold_actual_mass": 22969056.746,
    "year_month": "2023-11"
  },
  {
    "actual_mass": 6502751.495,
    "actual_mass_fraction": 0.2831092094,
    "distinct_days": 30,
    "fold": "F1",
    "official_rows": 545,
    "route": "BOTH_USABLE",
    "target": "kpx_group_3",
    "target_fold_actual_mass": 22969056.746,
    "year_month": "2023-12"
  },
  {
    "actual_mass": 5844634.423,
    "actual_mass_fraction": 0.247267759,
    "distinct_days": 28,
    "fold": "F2",
    "official_rows": 519,
    "route": "BOTH_USABLE",
    "target": "kpx_group_3",
    "target_fold_actual_mass": 23636864.131,
    "year_month": "2024-01"
  },
  {
    "actual_mass": 2940171.977,
    "actual_mass_fraction": 0.1243892574,
    "distinct_days": 15,
    "fold": "F2",
    "official_rows": 256,
    "route": "BOTH_USABLE",
    "target": "kpx_group_3",
    "target_fold_actual_mass": 23636864.131,
    "year_month": "2024-02"
  },
  {
    "actual_mass": 5214243.206,
    "actual_mass_fraction": 0.2205979261,
    "distinct_days": 30,
    "fold": "F2",
    "official_rows": 496,
    "route": "BOTH_USABLE",
    "target": "kpx_group_3",
    "target_fold_actual_mass": 23636864.131,
    "year_month": "2024-03"
  },
  {
    "actual_mass": 2698608.321,
    "actual_mass_fraction": 0.114169473,
    "distinct_days": 29,
    "fold": "F2",
    "official_rows": 356,
    "route": "BOTH_USABLE",
    "target": "kpx_group_3",
    "target_fold_actual_mass": 23636864.131,
    "year_month": "2024-04"
  },
  {
    "actual_mass": 4718229.223,
    "actual_mass_fraction": 0.1996131634,
    "distinct_days": 29,
    "fold": "F2",
    "official_rows": 485,
    "route": "BOTH_USABLE",
    "target": "kpx_group_3",
    "target_fold_actual_mass": 23636864.131,
    "year_month": "2024-05"
  },
  {
    "actual_mass": 2220976.981,
    "actual_mass_fraction": 0.0939624211,
    "distinct_days": 28,
    "fold": "F2",
    "official_rows": 295,
    "route": "BOTH_USABLE",
    "target": "kpx_group_3",
    "target_fold_actual_mass": 23636864.131,
    "year_month": "2024-06"
  },
  {
    "actual_mass": 6954161.115,
    "actual_mass_fraction": 0.3045181924,
    "distinct_days": 26,
    "fold": "F3",
    "official_rows": 515,
    "route": "BOTH_USABLE",
    "target": "kpx_group_3",
    "target_fold_actual_mass": 22836603.157,
    "year_month": "2024-07"
  },
  {
    "actual_mass": 1643781.287,
    "actual_mass_fraction": 0.0719801135,
    "distinct_days": 15,
    "fold": "F3",
    "official_rows": 199,
    "route": "BOTH_USABLE",
    "target": "kpx_group_3",
    "target_fold_actual_mass": 22836603.157,
    "year_month": "2024-08"
  },
  {
    "actual_mass": 1319401.577,
    "actual_mass_fraction": 0.057775737,
    "distinct_days": 24,
    "fold": "F3",
    "official_rows": 249,
    "route": "BOTH_USABLE",
    "target": "kpx_group_3",
    "target_fold_actual_mass": 22836603.157,
    "year_month": "2024-09"
  },
  {
    "actual_mass": 1925017.395,
    "actual_mass_fraction": 0.0842952598,
    "distinct_days": 26,
    "fold": "F3",
    "official_rows": 241,
    "route": "BOTH_USABLE",
    "target": "kpx_group_3",
    "target_fold_actual_mass": 22836603.157,
    "year_month": "2024-10"
  },
  {
    "actual_mass": 3578633.619,
    "actual_mass_fraction": 0.1567060387,
    "distinct_days": 24,
    "fold": "F3",
    "official_rows": 293,
    "route": "BOTH_USABLE",
    "target": "kpx_group_3",
    "target_fold_actual_mass": 22836603.157,
    "year_month": "2024-11"
  },
  {
    "actual_mass": 7415608.164,
    "actual_mass_fraction": 0.3247246586,
    "distinct_days": 31,
    "fold": "F3",
    "official_rows": 662,
    "route": "BOTH_USABLE",
    "target": "kpx_group_3",
    "target_fold_actual_mass": 22836603.157,
    "year_month": "2024-12"
  }
]
```

## Arbitration readiness

```json
{
  "kpx_group_1": {
    "independent_family_vote_count": 1,
    "state": "INDEPENDENT_CONSENSUS_UNAVAILABLE"
  },
  "kpx_group_2": {
    "independent_family_vote_count": 1,
    "state": "INDEPENDENT_CONSENSUS_UNAVAILABLE"
  },
  "kpx_group_3": {
    "independent_family_vote_count": 1,
    "state": "INDEPENDENT_CONSENSUS_UNAVAILABLE"
  }
}
```

제출 상태: **BLOCKED** — provenance 또는 승격 branch가 완결되지 않았습니다.
