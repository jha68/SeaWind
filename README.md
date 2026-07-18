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
