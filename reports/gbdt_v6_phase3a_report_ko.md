# GBDT V6 Phase 3A Family Transfer 결과

- 생성 시각(UTC): `2026-07-17T04:25:15.674130+00:00`
- 주 후보: **4개**
- Family transfer confirmed: **0개**
- Conditional only: **2개**
- Submission authorization: **BLOCKED**

## 후보별 판정

| Candidate | Matched F2 Δ | Matched F3 Δ | Matched F3 FiCR Δ | F3 slot Δ | Worst hard cohort Δ | Decision |
|---|---:|---:|---:|---:|---:|---|
| `gbdt_v6_cat_g3_ecmwf_det` | +0.000478 | +0.006216 | +0.008918 | -0.003512 | -0.024553 | STOP_DIRECT_MODEL_ROUTE |
| `gbdt_v6_xgb_g3_ecmwf_det` | +0.003525 | +0.005628 | +0.008239 | -0.001735 | -0.008937 | CONDITIONAL_ONLY |
| `gbdt_v6_cat_g3_ecmwf_enfo` | +0.004067 | +0.010255 | +0.017208 | -0.003167 | -0.020576 | STOP_DIRECT_MODEL_ROUTE |
| `gbdt_v6_xgb_g3_ecmwf_enfo` | +0.006200 | +0.011352 | +0.020019 | -0.000062 | -0.006220 | CONDITIONAL_ONLY |

## 핵심 인사이트

1. ECMWF feature-only 신호는 family를 넘어 재현됐다. 네 후보 모두 matched-control 대비 F2/F3 total delta가 양수였고, 특히 ENFO F3는 CatBoost +0.010255, XGBoost +0.011352였다.
2. CatBoost는 가용기간 밖 결측 regime과 test distribution에 민감했다. matched에서는 좋아졌지만 full F3가 deterministic -0.006326, ENFO -0.009753로 모두 악화했고 test volume도 약 -7% 이동했다. Cat direct route는 닫는다.
3. XGBoost는 full standalone까지 살아남았다. deterministic/ENFO F3는 각각 +0.001640/+0.004245였지만, 같은 slot 교체는 -0.001735/-0.000062로 음수였다.
4. XGB ENFO는 slot delta가 사실상 중립에 가깝지만 G3 2023-11/2024-01 hard-cohort guard가 실패했다. 따라서 전역 교체가 아니라 외부 regime detector로 발화 구간을 제한해야 한다.

## 다음 단계

- Phase 4 primary: `xgb_g3_ecmwf_enfo`를 이용한 paired external-regime detector와 capped conditional blend.
- Phase 4 secondary: `xgb_g3_ecmwf_det` detector. ENFO와 별도 가설로 유지하고 조합은 아직 열지 않는다.
- CatBoost external direct-model branch와 모든 fixed global slot replacement는 종료한다.
- Phase 4에서도 provenance gate는 계속 BLOCKED이며 제출 파일을 만들지 않는다.

## 해석 계약

- matched delta는 같은 family·같은 ECMWF 가용 training row control 대비 feature-only evidence다.
- fixed-slot delta는 V3 ensemble에서 기존 family G3 slot을 같은 weight로 교체한 결과다.
- 모든 후보는 provenance gate가 해제되기 전까지 local-only이며 제출할 수 없다.
