# SeaWind

2026 풍력발전량 예측 대회의 GBDT V2/V3 실험 저장소입니다.

## 현재 모델 계보

- V2 후보 학습: `train_gbdt_candidates_v2.py`
- V2 weighted ensemble: `train_gbdt_weighted_ensemble_v2.py`
- V2 insight ensemble: `train_gbdt_weighted_ensemble_v2_insight.py`
- V3 backbone 검정: `train_gbdt_backbone_v3.py`
- V3 Phase 1 sample weighting: `train_gbdt_weight_sweep_v3.py`
- V3 Phase 1 최고 후보: `cat_spatial_mae_genw_a225_v3`
- TabM V1 실험: `train_tabm_v1.py` (`PROMISING_ENSEMBLE_COMPONENT / HOLD_NO_PROMOTION`)
- TabM V1.1 bounded 평가: `evaluate_tabm_v11_bounded.py`
- TabM V2 epoch selector: `train_tabm_v2.py`
- TabICLv2 V1 compact primary: `train_tabicl_v1.py` (`CLOSED_NO_PROMOTION_NO_SUBMISSION`)

업그레이드 기준과 결과는 `docs/gbdt_weighted_ensemble_upgrade_plan_v2.md` 및 `docs/gbdt_weighted_ensemble_upgrade_plan_v3.md`에 기록합니다.

## 대시보드

```bash
PORT=3000 python serve_dashboard.py
```

루트 URL은 `reports/dashboard.html`로 이동합니다. V3 Phase 1 분석 run 제목은 `GBDT V3 Phase 1 Sample Weighting 최적화`이고 run ID는 `gbdt_v3_weight_sweep`입니다.

대시보드 생성과 Coolify 설정은 `docs/dashboard_usage.md`를 참고합니다.

G3 External Upgrade Version A의 실행 전·진행 중·완료 상태와 source
attribution 표도 같은 대시보드에서 확인할 수 있습니다. 실험 계약은
[`G3 Version A design`](docs/superpowers/specs/2026-07-18-g3-external-upgrade-version-a-design.md),
상태와 artifact 표 설명은 [`dashboard_usage.md`](docs/dashboard_usage.md#g3-external-upgrade-version-a)에서 확인합니다.

### TabM V1 Spatial Full 3-fold 검증 (2026-07-21)

- G1의 V3 anchor에 TabM을 30% 섞은 동결 blend를 F1~F3에서 검증했습니다.
- fold delta는 `+0.012050`, `+0.001784`, `-0.000321`이며 robust score는
  `0.586244 → 0.591753`입니다.
- pooled MAE는 `2236.34 → 2217.61 kWh`로 개선됐지만 F3 score가 소폭 음수라
  V3를 incumbent로 유지하고 submission은 생성하지 않았습니다.
- 대시보드 Run ID는 `tabm_v1_integrity_review`입니다. 상세 결과는
  [`TabM V1 report`](reports/tabm_v1_smoke_report_ko.md)와
  [`fold metrics`](reports/tabm_v1_integrity_fold_metrics.csv)에 있습니다.

### TabM V1.1/V2 Bounded Portfolio Closeout (2026-07-22)

- 저장된 G1 OOF만 zero-fit 재조합해 primary `λ=.30, c=.08`과 shadow
  `λ=.30, c=.06`을 평가했습니다.
- G1 primary robust delta는 `+0.003851`, positive fold는 `3/3`이었지만 frozen G2에서
  robust delta `-0.001238`, positive `1/3`, worst fold `-0.004158`로 확인에 실패했습니다.
- S1 selector, alpha 1.5, 425-feature compact family는 모두 미승격입니다. Seed
  42/43/44 평균은 worst fold를 `+0.001305`로 개선했지만 robust가 seed42보다 낮아
  stability shadow로만 보존합니다.
- V3를 incumbent로 유지하며 submission은 생성하지 않았습니다. Calibration은 보류하고
  residual TabM은 forward V3 OOF가 필요한 V2.5 연구로 분리합니다.
- 대시보드 Run ID는 `tabm_v11_bounded_review`입니다. 상세 결과는
  [`V1.1 report`](reports/tabm_v11_bounded_report_ko.md),
  [`fold metrics`](reports/tabm_v11_bounded_fold_metrics.csv), 실행 계약과 closeout은
  [`TabM V2 plan`](docs/tabm_v2_execution_plan.md)에 있습니다.

### TabICLv2 V1 Compact Primary Pilot (2026-07-22)

- 사전 동결한 126-feature `tabicl_compact_v1`을 primary로, 1,315-feature
  `spatial_full`을 `diagnostic_only` shadow로 실행했습니다.
- Mean bounded correction `λ=.30, c=.08`의 V3 대비 score delta는 G1-F1
  `-0.006957`, 독립 G3-F1 `-0.001846`으로 모두 음수였습니다.
- Full shadow의 estimator 1 scale smoke는 peak CUDA reserved `61.63 GiB`였고,
  estimator 8 pilot으로 승격하지 않았습니다.
- 상태는 `CLOSED_NO_PROMOTION_NO_SUBMISSION`입니다. V3를 incumbent로 유지하며 test
  prediction, full-history refit, submission을 생성하지 않았습니다.
- 대시보드 Run ID는 `tabicl_v1_pilot`입니다. 상세 계약·재현성·Correction/FiCR 진단은
  [`TabICLv2 V1 report`](reports/tabicl_v1_pilot_report_ko.md)에 있습니다.

GBDT V9 Feature-Level Multi-NWP Fusion lifecycle도 같은 정적 대시보드에서
확인할 수 있습니다. 이번 실행은 `CLOSED_NO_ENSEMBLE_GAIN`으로 완료되었으며,
생성되지 않은 V9 요약은 `not run`으로 표시하고 V8 또는 G3 Version A 결과로
대체하지 않습니다. 대시보드는 working tree, Git index, `HEAD`의
bytes가 모두 같은 canonical summary만 읽고 JSON self-hash, CSV schema/content hash,
candidate lineage를 검증합니다. terminal `COMPLETE`는 upstream hash와 Markdown hash를
묶은 `gbdt_v9_closeout_manifest.json`까지 검증된 경우에만 게시합니다. retained
reproducibility 수와 전체 실행 lower bound는 signed execution audit에 연결된 budget
reconciliation에서만 가져옵니다. 기준 문서는
[`V9 approved design`](docs/superpowers/specs/2026-07-19-gbdt-v9-feature-level-multi-nwp-fusion-design.md),
[`V9 implementation plan`](docs/superpowers/plans/2026-07-19-gbdt-v9-feature-level-multi-nwp-fusion.md),
실행 후 단일 terminal state는
[`V9 closeout evidence`](reports/analysis_runs/gbdt_v9_closeout.md)에 고정되어 있고,
reader-facing 분석 결과는
[`V9 detailed report`](reports/gbdt_v9_fusion_report_ko.md)에 기록합니다.

### GBDT V9 실행 결과 (2026-07-20)

- teacher-blind Phase 0 audit와 native replay는 `PASS`였고, C0를 training surface로
  유지했습니다.
- F1 discovery와 pooled F1+F2 selection은 C5 `v9_lgb_full_interaction`을 선택했습니다.
- 조건부 C6 `v9_lgb_full_mos`와 availability ablation은 실행되어 `PASS_STABLE`이었고,
  signed Task 7 decision에서 C6 standalone gate가 `PASS`했습니다.
- C6 portfolio는 hard cohort `g2_2023_12`의 `-0.003061` 때문에
  `CLOSED_NO_ENSEMBLE_GAIN`으로 닫혔습니다. 따라서 final refit과 submission은 모두
  생성하지 않았습니다.
- retained reproducibility는 artifact run `7/8`, generation outer fit `36/72`, MOS
  auxiliary fit `12/12`입니다. 하지만 discarded completed work를 포함한 실제 실행
  lower bound는 generation `150/72`, MOS `36/12`이며 partial attempt는 제외되어
  budget 상태는 `FAIL_EXECUTION_BUDGET_OVERRUN`입니다.

### GBDT V9.1 zero-fit composition repair (2026-07-20)

- Run ID는 `gbdt_v91_composition_repair`이며, 저장된 V3/C5/C6 OOF 48,265행만
  재조합해 신규 forecast·generation·MOS·detector fit을 모두 0회로 유지했습니다.
- C5 external interaction은 target×fold 방향이 이질적이었습니다. G3는 세 fold 모두
  양수였지만 G1/G2는 fold별 부호가 바뀌어 target-scoped transfer가 필요합니다.
- F3의 C6-minus-C5 MOS 증분은 전체적으로 양수였고 G1/G2도 양수였으나 G3는
  `-0.000613`이었습니다. 따라서 MOS는 전체 폐기보다 target-scoped 판단이 맞습니다.
- primary P0~P3 중 P1(G1/G3 external, G2 incumbent)만 모든 frozen guard를
  통과했습니다. pooled F2+F3 total delta는 `+0.001875`, FiCR delta는
  `+0.003290`입니다. P2/P3는 G2 2023-12 FiCR guard를 통과하지 못했습니다.
- S1 G3 MOS-off는 full prequential external 대비 G3 F3에서 `+0.000613`을 보였지만
  결과를 본 뒤 추가한 sensitivity이므로 `EXPLORATORY_NEXT_LINEAGE`이며 primary
  선택에 참여하지 않습니다.
- 최종 상태는 `EXPLORATORY_REPAIR_FOUND / PASS_ZERO_FIT_BUDGET /
  HOLD_KMA_PROVENANCE`입니다. final refit, test prediction, submission은 만들지
  않았습니다. 상세 근거는
  [`V9.1 report`](reports/gbdt_v91_composition_repair_report_ko.md)와
  [`V9.1 closeout`](reports/analysis_runs/gbdt_v91_closeout.md)에 기록합니다.

### G3 Version A A0–A2 결과 (2026-07-18)

- A0 native replay는 실제 Version A zero-block 경로로 재학습했으며 V3 LGB
  anchor와 수치적으로 동일했습니다(OOF score delta `0.000000`, 최대 예측 차이
  `2.0e-11 kWh`). 다만 V3 artifact에 seed/thread·dtype 계약이 없고 실행 환경의
  NumPy/Pandas 버전도 달라 상태는 보수적으로 `COMPATIBILITY_REPLAY`입니다.
- A1의 6개 source attribution 후보 중 `ECMWF ENFO`만 confirmatory gate를
  통과했습니다(F2+F3 pooled score `+0.012269`, FiCR `+0.022566`).
- ECMWF 3개 후보는 Colab CPU와 로컬 CPU에서 독립 재학습했고 OOF key·schema·
  dtype·training-row fingerprint가 일치했으며 최대 예측 차이는 `2.0e-11 kWh`
  이하였습니다.
- A2에서는 full external package가 package gate를 통과했습니다(score
  `+0.008909`, FiCR `+0.014128`). 다만 ENFO atomic보다 score가
  `-0.003359` 낮아 새 component champion으로 승격하지 않습니다.
- F2=DET, F3/FINAL=ENFO를 사용한 forward-nested interaction은 score
  `+0.005289`였지만 native-gap hard-cohort guard를 통과하지 못했습니다.
- 모든 외부 source는 현재 `local experiment only`이며 provenance가 승인되기
  전까지 submission 생성은 차단됩니다.

### G3 Version A A3 결과 (2026-07-18)

- CatBoost native replay는 실제 GPU anchor와 수치적으로 동일했고
  `COMPATIBILITY_REPLAY`를 통과했습니다.
- Cat direct 전이는 pooled fixed-slot `+0.000507`이었지만 F2가 `-0.001256`으로
  악화되어 `FAIL_CONFIRMATORY_DIRECTION`으로 탈락했습니다.
- Cat diversity 전이는 F1·F2를 native no-op으로 유지하고 F3부터 full external
  package를 적용해 component `+0.006471`, frozen 60% slot `+0.002195`, FiCR
  `+0.003447`로 A3 gate를 통과했습니다.
- XGBoost native replay는 correlation/clipping 계약을 통과하지 못해 외부 전이를
  실행하지 않았고 direct/diversity branch를 `BLOCKED_REPLAY`로 닫았습니다.
- A4 조합에는 A1의 LGB ENFO와 A3의 Cat diversity를 모두 넘깁니다. 상세 결과는
  [`G3 Version A 결과 보고서`](reports/gbdt_g3_version_a_report_ko.md)에 기록합니다.

### G3 Version A A4 결과 (2026-07-18)

- LGB ENFO 단독 5% slot 교체는 portfolio score `-0.000002`, FiCR
  `-0.000032`로 승격되지 않았습니다.
- Cat diversity 단독 60% slot 교체는 portfolio score `+0.000485`, FiCR
  `+0.000753`, 1-nMAE `+0.000217`로 최종 composition gate를 통과했습니다.
- Cat+LGB는 F3에서 개선됐지만 F2 branch가 닫혔고 full-history FINAL branch도
  열리지 않아 `FAIL_FINAL_BRANCH_CLOSED`로 종료했습니다.
- Optional weight search는 F2/F3/FINAL 모두 opening 조건을 충족하지 못해
  실행되지 않았습니다.
- A4 로컬 선택은 `cat_only`이며, test G3 volume shift `+0.6075%`와 upper-tail
  shift `+0.3653%p`는 distribution guard를 통과했습니다. 외부 provenance 승인
  전 제출 생성은 계속 차단합니다.

### G3 Version A A5 확인 결과 (2026-07-18)

- 동일한 현재 NumPy/Pandas 환경에서 CatBoost seed 42 대조군과 seed 20260718
  확인군을 재학습했지만 portfolio score delta가 각각 `-0.000134`, `-0.000028`로
  모두 음수였습니다.
- 두 run 모두 1-nMAE는 소폭 개선됐으나 FiCR이 `-0.000443`, `-0.000262`
  악화됐고, 1,000회 paired day-block bootstrap의 총점 양수율도 `36.6%`,
  `48.8%`에 그쳤습니다.
- Aggregate test volume은 약 `-3.9%`였지만 월별 fold-month envelope에서는
  각각 6개, 5개 월이 이탈해 distribution guard도 실패했습니다.
- A4 `cat_only`의 양수 point estimate는 실행 환경과 seed 변화에서 재현되지 않아
  A5 최종 결정은 `HOLD_LOCAL_ONLY`입니다. 제출 후보나 information queue는
  생성하지 않습니다.

### G3 Version A A6 closeout (2026-07-18)

- 33개 항목의 analytical manifest와 G3-only changed-target proof를 생성했습니다.
  G1/G2 test prediction은 exact parity이고, G3만 8,520행 변경됐습니다.
- 최종 gate는 provenance `BLOCKED_PROVENANCE`, integrity `PASS`, distribution
  `FAIL_A5_CONFIRMATION_DISTRIBUTION`, confirmation `HOLD_LOCAL_ONLY`입니다.
- lifecycle은 `COMPLETE`로 닫았지만 최종 결정은 `HOLD_LOCAL_ONLY`이며 information
  queue는 0개입니다. 제출 CSV와 자동 업로드는 생성하지 않았습니다.
- Dashboard는 A6 closeout·authorization·queue·changed-target proof의 SHA-256을
  publication manifest로 재검증한 경우에만 terminal 상태를 표시합니다.
- Closeout 감사에서 A4 test artifact의 `prediction`과 `kpx_group_3` 열 동기화
  결함을 발견해 수정하고 A4 산출물을 재생성했습니다. OOF 점수에는 영향이 없지만
  실제 제출 열 무결성에는 필수 수정입니다.

## 학습 실행

```bash
python scripts/run_training.py --backend local-cpu -- \
  python train_gbdt_backbone_v3.py --skip-integrity-audit
```

로컬 CPU 실행은 `docs/training_backend_switch.md`, BARAM 대회 GPU 서버의 안전한
배포·실행·복구 절차는 `docs/baram_gpu_runner_usage.md`를 참고합니다.

## 산출물 정책

- 원본 대회 데이터 `open/train/`, `open/test/`는 Git에 넣지 않습니다.
- 모델·OOF·raw prediction이 들어 있는 `open/*_models/`는 로컬 또는 외부 artifact storage에 보관하며 Git에 넣지 않습니다.
- V2/V3 제출 CSV와 집계된 `reports/` JSON/CSV/Markdown/HTML만 현재 Git tree에 유지합니다.
- 과거 파일은 Git 이력에서 복구할 수 있습니다.
