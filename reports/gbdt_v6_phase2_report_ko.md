# GBDT V6 Phase 2 결과

- 생성 시각(UTC): `2026-07-17T02:54:47.340924+00:00`
- 평가 promotion key: **21개**
- 원자 block 직접 승격: **0개**
- F3 신규 탐색 lineage: **1개**
- Stage mapping: **F2 9개 / F3 4개**
- Submission authorization: **BLOCKED**

## F3 상위 후보

| Candidate | Target | F3 total Δ | F3 FiCR Δ | Fixed-slot Δ | Decision |
|---|---|---:|---:|---:|---|
| `gbdt_v6_lgb_g3_ecmwf_enfo` | kpx_group_3 | +0.017395 | +0.033685 | -0.000627 | STOP |
| `gbdt_v6_lgb_g3_ecmwf_det` | kpx_group_3 | +0.010162 | +0.017338 | -0.000089 | STOP |
| `gbdt_v6_lgb_kma_safe` | kpx_group_3 | +0.006468 | +0.012310 | -0.000992 | STOP |
| `gbdt_v6_lgb_gefs_cross_source` | kpx_group_3 | +0.006294 | +0.011115 | -0.001303 | STOP |
| `gbdt_v6_lgb_g3_ecmwf_thermo` | kpx_group_3 | +0.004643 | +0.009022 | -0.000369 | STOP |
| `gbdt_v6_lgb_kma_safe` | kpx_group_2 | +0.003186 | +0.005592 | +0.003841 | STOP |
| `gbdt_v6_lgb_terrain_direction` | kpx_group_2 | +0.003064 | +0.005892 | +0.001137 | STOP |
| `gbdt_v6_lgb_gefs_mean` | kpx_group_1 | +0.002431 | +0.004085 | +0.000334 | WARN_SENSITIVE_LOCAL_ONLY |

## F3 신규 탐색 lineage

F1에서 F2 대상으로 선택되지 않았지만 F1+F2 history에서 F3 대상으로 처음 선택된 후보다. 독립 block confirmation으로 간주하지 않고 다음 lineage의 탐색 근거로만 보관한다.

| Candidate | Target | F3 total Δ | F3 FiCR Δ |
|---|---|---:|---:|
| `gbdt_v6_lgb_g3_ecmwf_enfo` | kpx_group_3 | +0.017395 | +0.033685 |

## ECMWF matched-training sensitivity

동일 ECMWF 가용 training row의 base control과 비교한 결과다.

| Candidate | Min fold total Δ | Mean total Δ | Mean FiCR Δ | All folds positive |
|---|---:|---:|---:|---|
| `gbdt_v6_lgb_g3_ecmwf_det` | +0.001996 | +0.004212 | +0.004536 | YES |
| `gbdt_v6_lgb_g3_ecmwf_thermo` | -0.005991 | +0.000095 | -0.000319 | NO |
| `gbdt_v6_lgb_g3_ecmwf_enfo` | +0.002739 | +0.007057 | +0.011395 | YES |

`WARN_SENSITIVE_LOCAL_ONLY`와 모든 기타 외부 후보는 provenance gate가 해제되기 전까지 제출할 수 없다.
