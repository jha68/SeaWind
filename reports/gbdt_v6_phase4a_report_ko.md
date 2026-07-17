# GBDT V6 Phase 4A Paired External-Regime Detector 결과

- 생성 시각(UTC): `2026-07-17T04:58:32.827379+00:00`
- Strong pass: **0 / 4**
- Phase 5 status: **CLOSED_NO_DETECTABLE_REGIME**
- Submission authorization: **BLOCKED**

## Branch별 판정

| Branch | Ext mean AUC | Δ AUC | F2 Δ capture | F3 Δ capture | Bootstrap 95% CI | Decision |
|---|---:|---:|---:|---:|---:|---|
| `g3_enfo_over_cap2` | 0.4681 | +0.0238 | -0.0026 | +0.0202 | [-0.0480, +0.0186] | CLOSED |
| `g3_enfo_under_cap2` | 0.5866 | -0.0207 | -0.0193 | +0.0157 | [-0.0308, +0.0135] | CLOSED |
| `g3_det_over_cap2` | 0.5333 | +0.0889 | -0.0216 | +0.0729 | [-0.0838, +0.0215] | CLOSED |
| `g3_det_under_cap2` | 0.6049 | -0.0024 | -0.0334 | -0.0022 | [-0.0402, -0.0022] | CLOSED |

## 해석

- ECMWF feature를 추가한 detector가 frozen strong gate를 통과하지 못했다.
- 결과를 본 뒤 cap·label·feature를 추가하지 않고 Phase 5를 닫는다.
- 모든 결과는 외부데이터 provenance 승인 전까지 local-only다.
