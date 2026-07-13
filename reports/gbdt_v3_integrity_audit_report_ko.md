# GBDT V3 Phase 0 무결성 감사

## 결론
- 전체 gate: `PASS`
- fold schema: `rolling_3fold_v3_frozen`
- expected OOF rows: `48265`
- legacy 6개 후보 OOF key 일치: `PASS`
- feature hardening checks: `PASS`
- LightGBM objective 경로와 corrected Huber 분리: `PASS`
- L2/default Huber 최대 prediction 차이: `0.0000000000`
- L2/Huber alpha=0.20 최대 prediction 차이: `0.1235147511`

## Objective 감사
| candidate | expected | parameters | actual | match | prediction hash | tree hash | best iteration |
|---|---|---|---|---|---|---|---:|
| lgb_spatial_l2_audit_v3 | regression | default | regression | True | 2fcfe1c81f74 | c29f90ed716e | 201 |
| lgb_spatial_huber_default_audit_v3 | huber | default | huber | True | 2fcfe1c81f74 | 6a8cd8465c83 | 201 |
| lgb_spatial_huber_a020_audit_v3 | huber | alpha=0.20 | huber | True | 4e8cd22c8669 | 724d77354f0c | 266 |

## 해석
- 기존 v2 L2/default Huber가 동일한 원인은 capacity-factor residual 범위에서 기본 Huber alpha=0.9가 L2처럼 동작했기 때문입니다.
- alpha=0.20 Huber가 L2와 다른 prediction을 생성하는지 확인해 objective 전달 경로를 검증했습니다.
- 기존 default Huber artifact는 diversity 후보로 재사용하지 않습니다.
- 모든 신규 후보는 동일 OOF key fingerprint와 strict artifact signature를 만족해야 재사용됩니다.
- 보고서의 검증 설명은 candidate config에서 생성하며 단일 2024 holdout 고정 문구를 사용하지 않습니다.
