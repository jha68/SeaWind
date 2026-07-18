# SeaWind

2026 풍력발전량 예측 대회의 GBDT V2/V3 실험 저장소입니다.

## 현재 모델 계보

- V2 후보 학습: `train_gbdt_candidates_v2.py`
- V2 weighted ensemble: `train_gbdt_weighted_ensemble_v2.py`
- V2 insight ensemble: `train_gbdt_weighted_ensemble_v2_insight.py`
- V3 backbone 검정: `train_gbdt_backbone_v3.py`
- V3 Phase 1 sample weighting: `train_gbdt_weight_sweep_v3.py`
- V3 Phase 1 최고 후보: `cat_spatial_mae_genw_a225_v3`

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

## 학습 실행

```bash
python scripts/run_training.py --backend local-cpu -- \
  python train_gbdt_backbone_v3.py --skip-integrity-audit
```

Colab 실행은 `docs/colab_cli_training.md`, backend 전환은 `docs/training_backend_switch.md`를 참고합니다.

## 산출물 정책

- 원본 대회 데이터 `open/train/`, `open/test/`는 Git에 넣지 않습니다.
- 모델·OOF·raw prediction이 들어 있는 `open/*_models/`는 로컬 또는 외부 artifact storage에 보관하며 Git에 넣지 않습니다.
- V2/V3 제출 CSV와 집계된 `reports/` JSON/CSV/Markdown/HTML만 현재 Git tree에 유지합니다.
- 과거 파일은 Git 이력에서 복구할 수 있습니다.
