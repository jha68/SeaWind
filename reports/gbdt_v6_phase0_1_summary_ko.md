# GBDT V6 Phase 0~1 실행 요약

작성일: 2026-07-17

## 결론

- `phase0_local_gate`: **PASS**
- `phase0_submission_gate`: **BLOCKED**
- `phase1_control_gate`: **PASS**
- `phase2_authorized`: **True — local experiment only**

Phase 0의 외부 데이터 무결성·cutoff 감사와 Phase 1의 기존 LGB atomic anchor 재현이 모두 로컬 실험 기준을 통과했다. 따라서 Phase 2의 standalone 외부 feature screening은 진행할 수 있다. 다만 모든 외부 source의 수집·전처리 script, raw/source extract, license evidence가 완성되기 전까지 외부 데이터를 사용한 대회 제출은 금지한다.

## Phase 0 — 외부 데이터 감사

로컬 실험 적격 source는 7개다.

```text
gefs
kma_safe
station_d2
ecmwf_det
ecmwf_thermo
ecmwf_enfo
terrain
```

`station_mos`는 historical valid time 자체의 operational cutoff를 만족하는 NWP issue를 입증하지 못해 `BLOCKED_MOS_CAUSALITY`로 제외했다. GEFS `cutoff - 1h` earlier-issue 재선택은 원본 재구성 code가 없어 `WARN_SENSITIVE` 상태이며, primary/final candidate로 자동 승격하지 않는다.

모든 source는 현재 provenance package가 불완전하므로 submission state가 `BLOCKED_PROVENANCE`다. Phase 2 성능이 좋아도 이 상태를 통과하기 전에는 제출 후보가 아니다.

## Phase 1 — strict control replay

Control run:

```text
gbdt_v6_lgb_external_control
```

Atomic anchor:

```text
lgb_spatial_l1_mixed_a225_b025_v3
```

외부 feature를 0개 노출한 상태로 기존 objective, sample weighting, backbone과 OOF split을 재현했다.

- parity check: **17/17 PASS**
- metric tolerance: `1e-12`
- OOF/submission prediction tolerance: `1e-9 kWh`
- maximum raw prediction delta: `1.5643308870494366e-10 kWh`
- failed checks: `none`

공식 fold metric은 delta `0`, feature schema/hash와 objective, OOF fingerprint, submission key는 동일했다. 남은 raw prediction 차이는 anchor의 NumPy/Pandas runtime과 현재 runtime 사이의 serialization·floating-point noise로 판단하며, 설비용량 대비 약 `7.5e-15` 이하라 모델 변화로 취급하지 않는다.

## 산출물

```text
open/gbdt_v6_lgb_external_control_models/
open/gbdt_v6_lgb_external_control_submit.csv
reports/analysis_runs/gbdt_v6_phase0_decision.json
reports/analysis_runs/gbdt_v6_phase1_control_parity.csv
reports/analysis_runs/gbdt_v6_phase1_control_decision.json
reports/gbdt_v6_phase0_report_ko.md
reports/gbdt_v6_phase1_control_report_ko.md
```

Phase 1 submit CSV는 재현성 검사용 control artifact이며 새 정보를 얻기 위한 실제 제출 후보가 아니다.

## 다음 단계 허가 범위

Phase 2는 로컬 standalone LGB atomic screening만 허가한다. 후보 승격과 이후 composition은 frozen target×block catalog, forward-nested selection, matched anchor comparison을 따라야 한다. Public submission은 별도 provenance gate가 해제될 때까지 계속 차단한다.
