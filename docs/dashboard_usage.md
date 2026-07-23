# SeaWind V2–V7 and G3 Version A Dashboard Usage Guide

## 범위

대시보드는 V2/V3/V4 prediction run과 V5/V5.1 analysis run을 표시합니다. V1 standalone 실험은 현재 tree와 selector에서 제거되어 있으며 과거 Git 이력에서만 조회합니다.

현재 핵심 analysis run은 다음과 같습니다.

- 제목: `GBDT V3 Phase 1 Sample Weighting 최적화`
- Run ID: `gbdt_v3_weight_sweep`
- 후보 수: 19
- 최고 후보: `cat_spatial_mae_genw_a225_v3`

V4의 최신 의사결정 화면은 다음과 같습니다.

- 제목: `GBDT V4 Phase 4 Confirmatory`
- Run ID: `gbdt_v4_phase4_confirmatory`
- 평가 후보: 3개
- Submit-ready: `gbdt_v4_confirm_g1_lgb_b010` 1개
- source: `reports/analysis_runs/gbdt_v4_phase4_confirmatory.json`

Phase 5 승격 화면은 Phase 4 READY run의 실제 제출 결과를 감시합니다.

- Run ID: `gbdt_v4_phase5_gate`
- 현재 상태: `V3_RETAINED`
- G1 B0.10 actual delta: `+0.0001916288` (`STOP_REFINEMENT`)
- weight search/final submission: `CLOSED`
- source: `reports/analysis_runs/gbdt_v4_phase5_gate.json`

V4 core의 최종 종료 결정은 별도 analysis run으로 고정되어 있습니다.

- Run ID: `gbdt_v4_core_closeout`
- Core 상태: `COMPLETE`
- 승격 결정: `RETAIN_V3`
- 권장 run: `gbdt_weighted_ensemble_v3`
- Composition: `SKIPPED_NO_PROMOTED_COMPONENT`
- V4 prediction/submission: `NOT_CREATED_BY_GATE`
- source: `reports/analysis_runs/gbdt_v4_core_closeout.json`

월별 validation MAE 원인 진단은 전체 호환 GBDT OOF run을 하나의 analysis 화면으로 통합합니다.

- Run ID: `gbdt_monthly_residual_diagnostics_v4`
- 호환 run: 60개
- canonical OOF: 48,265행
- pooled source: 2,895,900행
- 화면 범위: 연도별 peak consensus, V3 전체 `YYYY-MM` MAE, 상위 5일/stopped 제외 민감도, 발전량 mix 분해, family residual correlation
- 상세 source: `reports/analysis_runs/gbdt_monthly_residual_diagnostics_v4_*.csv`
- 한국어 보고서: `reports/gbdt_monthly_residual_diagnostics_v4_report_ko.md`

이 화면은 모델을 재학습하거나 제출 파일을 생성하지 않습니다. 월을 연도 없이 합치면 2023년과 2024년의 서로 다른 이벤트가 섞이므로 원인 해석은 `YYYY-MM` 차트를 기준으로 합니다.

`gbdt_weighted_ensemble_v3` prediction run은 제출 예측의 월별·시간대별 프로필과 OOF 검증 편차 프로필을 함께 게시합니다. 기존 source JSON에 비어 있던 차트 배열은 이미 생성된 submission/OOF artifact로 복구되며 재학습은 필요하지 않습니다.

V5 Phase 0~2 review는 신규 발전량 forecast 모델을 학습하지 않고 기존 OOF를 official FiCR 기준으로 재진단한 결과입니다.

- Run ID: `gbdt_v5_phase0_2_review`
- 상태: `PHASE_0_2_COMPLETE_NO_PHASE3_CANDIDATE`
- raw OOF 호환: 58/60 run (`WARN`; control 2개 raw artifact 누락)
- 주요 결론: all-row peak와 official peak가 G2/G3에서 달라지며, 경계 detector correction branch는 동결 기준을 통과하지 못함
- high-wind proxy: 세 그룹 모두 `strong_pass`이나 원인 탐지용 `diagnostic_only`
- Phase 3 허용 학습 run: 0개
- public registry: 11건 중 traceable/effective lineage 3개, `warning_only`
- 팀 최고 benchmark: 파일 부재로 `metadata_only`; prediction diversity 계산 금지
- source: `reports/analysis_runs/gbdt_v5_phase0_2_review.json`
- 상세 집계: `reports/analysis_runs/gbdt_v5_*.csv`
- 가설 동결: `reports/analysis_runs/gbdt_v5_hypothesis_freeze.json`
- 한국어 보고서: `reports/gbdt_official_ficr_diagnostics_v5_report_ko.md`

대시보드의 3% cap migration과 oracle gain은 실제 제출 가능한 성능이 아니라 residual 방향을 아는 상한입니다. 후보 승격 판단은 cross-fitted feasible gain과 detectability gate를 따릅니다.

V5.1 Phase 2B review는 V5의 high-wind `strong_pass`를 실제 correction actionability로 재검증한 후 별도 freeze로 종료합니다.

- Run ID: `gbdt_v51_phase2b_review`
- 공식 peak catalog: nMAE 최대, FiCR 최소, total-score 최소 월을 target×year별로 독립 선정
- action cohort: total-score peak를 primary, 서로 다른 FiCR peak를 secondary로 사용(7개)
- nested evaluation: `F1→F2`, `F1+F2→F3`; inner detector/policy 선택 후 outer validation 고정 평가
- matched controls: no correction, global constant, 동일 coverage의 deterministic random budget
- 결론: 3개 target 모두 `diagnostic_only`; Phase 3 허가 slot 0개
- 원인: G1은 global constant보다 낮고 action-cohort guard 위반, G2/G3는 materiality·migration·global-control gate 실패
- forecast 학습/제출 CSV/public 제출: 0건
- source: `reports/analysis_runs/gbdt_v51_phase2b_review.json`
- 상세 집계: `reports/analysis_runs/gbdt_v51_*.csv`
- 별도 동결: `reports/analysis_runs/gbdt_v51_hypothesis_freeze.json`
- 한국어 보고서: `reports/gbdt_v51_phase2b_report_ko.md`

V5.1 freeze는 기존 `gbdt_v5_hypothesis_freeze.json`을 수정하지 않고 SHA256으로 parent를 참조합니다. 따라서 detector가 강하다는 이유만으로 Phase 3 candidate를 생성하지 않습니다.

## G3 External Upgrade Version A

G3 Version A 화면은 `report_results.py`가 원본 집계 artifact를 읽어 메모리에서
구성하며, 상태 표시를 위해 가짜 metrics·decision 파일을 생성하지 않습니다.

- Run ID: `gbdt_g3_version_a`
- Analysis type: `gbdt_g3_version_a`
- `PLANNED`: catalog와 result artifact가 아직 없음
- `RUNNING`: `configs/gbdt_g3_version_a_catalog.json`이 동결됐거나 일부 result artifact가 존재함
- `COMPLETE`: decision artifact가 완료 상태를 선언함
- 설계 계약: [`2026-07-18-g3-external-upgrade-version-a-design.md`](superpowers/specs/2026-07-18-g3-external-upgrade-version-a-design.md)

화면은 artifact가 도착하는 순서대로 다음 source-backed 표를 채웁니다.

- source eligibility: `reports/analysis_runs/gbdt_g3_version_a_source_scope.csv`
- native replay: `reports/analysis_runs/gbdt_g3_version_a_replay_metrics.csv`
- source attribution: `reports/analysis_runs/gbdt_g3_version_a_atomic_metrics.csv`
- package controls: `reports/analysis_runs/gbdt_g3_version_a_package_metrics.csv`
- forward-nested interaction: `reports/analysis_runs/gbdt_g3_version_a_interaction_metrics.csv`
- Colab/local 재현성 감사: `reports/analysis_runs/gbdt_g3_version_a_colab_local_parity.csv`
- forward selection: `reports/analysis_runs/gbdt_g3_version_a_forward_selection.csv`
- family transfer: `reports/analysis_runs/gbdt_g3_version_a_family_metrics.csv`
- fixed-slot composition: `reports/analysis_runs/gbdt_g3_version_a_composition_metrics.csv`
- distribution guard: `reports/analysis_runs/gbdt_g3_version_a_distribution_audit.csv`
- A5 동일 환경 확인: `reports/analysis_runs/gbdt_g3_version_a_confirmation_metrics.csv`
- A5 paired bootstrap: `reports/analysis_runs/gbdt_g3_version_a_confirmation_bootstrap.csv`
- A5 월별 distribution guard: `reports/analysis_runs/gbdt_g3_version_a_confirmation_distribution_audit.csv`
- A5 decision: `reports/analysis_runs/gbdt_g3_version_a_confirmation_decision.json`
- A6 terminal closeout: `reports/analysis_runs/gbdt_g3_version_a_closeout.json`
- A6 authorization: `reports/analysis_runs/gbdt_g3_version_a_authorization_decision.json`
- A6 information queue: `reports/analysis_runs/gbdt_g3_version_a_information_queue.json`
- A6 analytical manifest: `configs/gbdt_g3_version_a_artifact_manifest.json`
- A6 publication manifest: `configs/gbdt_g3_version_a_publication_manifest.json`
- A4 G3-only proof: `reports/analysis_runs/gbdt_g3_version_a_a4_changed_target_proof.json`
- A4 composition decision: `reports/analysis_runs/gbdt_g3_version_a_decision.json`
- 한국어 결과 보고서: `reports/gbdt_g3_version_a_report_ko.md`

A3 family-transfer artifact가 도착해도 terminal decision이 없으면 lifecycle은
`RUNNING`을 유지합니다. Family metrics 파일은 optional source이므로 아직 생성되지
않은 동안에는 빈 배열로 표시하며, 한국어 보고서는 파일이 실제로 존재할 때만
manifest의 `report_path`, `report_ko_path`, `report_markdown_ko`에 노출됩니다.

A4가 완료되면 composition 표에는 LGB-only, Cat-only, forward-nested Cat+LGB를
구분해 표시합니다. `gbdt_g3_version_a_decision.json`의 상태가 `A4_COMPLETE`이면
lifecycle은 `COMPLETE`이며, 현재 로컬 선택은 `cat_only`, 제출 상태는 외부 데이터
증빙 승인 전까지 `BLOCKED_PROVENANCE`입니다. Distribution 표에는 OOF
target×fold×month뿐 아니라 2025 test 월별 volume·upper-tail audit도 포함됩니다.

Artifact가 없거나 일부만 있으면 빈 표 대신 현재 `PLANNED`/`RUNNING` 상태를
표시합니다. 이는 결과가 0이라는 뜻이 아니라 아직 source artifact가 없다는 뜻입니다.
Open-Meteo는 Version A feature와 attribution 범위에서 계속 금지됩니다.

A5가 완료되면 같은 표 하단에 `A5 confirmation` 행이 추가됩니다. 이번 실행에서는
동일한 현재 환경의 CatBoost seed 42와 seed 20260718이 모두 pooled score·FiCR·
hard-cohort·bootstrap·월별 distribution gate를 통과하지 못했습니다. A6 closeout이
존재하면 dashboard의 terminal decision은 A4의 `PROMOTE_LOCAL_ONLY` 대신 A6의
`HOLD_LOCAL_ONLY`를 우선 표시합니다. 이 상태에서는 information queue가 비어 있고
sample-submission 형식 CSV도 생성되지 않습니다.

## GBDT V9 Feature-Level Multi-NWP Fusion

V9 화면은 `report_results.py`가 다음 allowlist의 committed summary JSON/CSV/Markdown만
읽어 구성합니다. 각 파일은 working tree, Git index, `HEAD`의 bytes가 모두 같아야
합니다. `reports/artifacts/`의 model과 row-level Parquet은 대시보드 입력이 아니며
로컬에 없어도 정상입니다.

- Phase 0 integrity: `reports/analysis_runs/gbdt_v9_integrity_audit.json`
- Phase 0 source inventory: `reports/analysis_runs/gbdt_v9_source_inventory.csv`
- Phase 0 feature inventory: `reports/analysis_runs/gbdt_v9_feature_inventory.csv`
- training surface: `reports/analysis_runs/gbdt_v9_surface_decision.json`
- forward access: `reports/analysis_runs/gbdt_v9_forward_selection.json`
- standalone manifest: `reports/analysis_runs/gbdt_v9_standalone_summary.json`
- standalone table: `reports/analysis_runs/gbdt_v9_standalone_metrics.csv`
- FiCR migration: `reports/analysis_runs/gbdt_v9_ficr_migration.csv`
- fixed-slot portfolio manifest: `reports/analysis_runs/gbdt_v9_portfolio_summary.json`
- fixed-slot portfolio table: `reports/analysis_runs/gbdt_v9_portfolio_metrics.csv`
- signed budget counts: `reports/analysis_runs/gbdt_v9_budget_reconciliation.json`
- confirmation: `reports/analysis_runs/gbdt_v9_confirmation.json`
- submission provenance: `reports/analysis_runs/gbdt_v9_submission_provenance.json`
- terminal evidence: `reports/analysis_runs/gbdt_v9_closeout.md`
- terminal binding manifest: `reports/analysis_runs/gbdt_v9_closeout_manifest.json`
- reader-facing detailed report: `reports/gbdt_v9_fusion_report_ko.md`

파일이 없으면 해당 card/table/terminal state는 `not run`으로 표시합니다. V8이나 G3
Version A 값을 fallback으로 사용하지 않습니다. 화면의 freshness는 가장 최근 tracked
V9 summary의 파일 수정 시각과 available/missing source 수를 함께 표시합니다. JSON
self-hash와 frozen binding, CSV의 exact schema와 signed content hash가 모두 맞아야
게시합니다. `COMPLETE`는 self-hashed terminal manifest의 six-state gate/refit/submission
정책, 모든 available upstream SHA-256, exact closeout Markdown SHA-256이 함께 맞아야
합니다. 실행 수와 fit 수는 `gbdt_v9_budget_reconciliation.json`에 실측 artifact가
reconcile되고 confirmation hash/status/outer-fit count/run ID도 validated confirmation과
일치하는 값만 게시하며, confirmation artifact가 없으면 hash/count/run ID가 모두
비어 있어야 합니다.

상세 보고서는 terminal evidence와 역할이 다릅니다. closeout Markdown과 manifest는
terminal state를 해시로 고정하고, `gbdt_v9_fusion_report_ko.md`는 검증된 결과의 해석과
표를 보존합니다. 대시보드의 Markdown 영역은 상세 보고서 파일을 그대로 읽어 표시하며,
파일이 없거나 읽을 수 없을 때에만 signed closeout 본문으로 fallback합니다.

Candidate access 표는 surface control, forward-selection의 `stage_access`, 실제 budget
run ID를 함께 사용합니다. 선택한 C0/C1 control은 F2/F3의 `OPEN_CONTROL`, source-fusion
후보는 frozen selection까지만 `OPEN`, C6는 실제 MOS evidence가 있을 때만
`OPEN_CONDITIONAL`입니다. Candidate/control lineage가 manifest와 일치하지 않는 row는
게시하지 않으며 terminal closeout 전에는 unidentified 또는 sealed F3 row를 렌더링하지
않습니다.

원격 GPU 실행은 BARAM runner만 사용합니다. 각 실행은 immutable source snapshot과
고유 run ID를 가지며, GPU lock을 획득한 뒤 실행합니다. 상태 확인과 결과 회수는 각각
`scripts/gpu/gpu-status`, `scripts/gpu/gpu-pull`을 사용합니다. V9 단계 순서와 gate는
승인된 implementation plan을 그대로 따르며 자동 chaining하지 않습니다. 상세 절차는
`docs/baram_gpu_runner_usage.md`를 참고합니다.

## GBDT V9.1 Zero-Fit Composition Repair

V9.1 화면의 run ID는 `gbdt_v91_composition_repair`입니다. 새 모델을 학습한 run이
아니라 V3/C5/C6의 canonical OOF 48,265행을 재조합한 분석 run이며, 다음 물리
artifact를 closeout manifest와 sidecar SHA-256으로 검증한 뒤에만 게시합니다.

- 상세 보고서: `reports/gbdt_v91_composition_repair_report_ko.md`
- attribution: `reports/analysis_runs/gbdt_v91_attribution_metrics.csv`
- FiCR migration: `reports/analysis_runs/gbdt_v91_ficr_migration.csv`
- condition slices: `reports/analysis_runs/gbdt_v91_condition_slices.csv`
- P0~P3 composition: `reports/analysis_runs/gbdt_v91_composition_metrics.csv`
- S1 diagnostic sensitivity: `reports/analysis_runs/gbdt_v91_sensitivity_metrics.csv`
- decision: `reports/analysis_runs/gbdt_v91_decision.json`
- closeout: `reports/analysis_runs/gbdt_v91_closeout.md`
- binding manifest: `reports/analysis_runs/gbdt_v91_closeout_manifest.json`
- manifest sidecar: `reports/analysis_runs/gbdt_v91_closeout_manifest.sha256`

화면에는 P0~P3 pooled delta, target×fold interaction, G2 2023-12 settlement migration,
inference-safe condition slice, 세 독립 decision axis와 S1 sensitivity가 표시됩니다.
S1은 `selection-ineligible` 표시를 유지하며 P1 선택 근거와 섞지 않습니다. lifecycle은
`ANALYSIS_COMPLETE_EXPLORATORY_ONLY`이고 KMA provenance가 별도로 승인되지 않았으므로
submission path나 test prediction을 노출하지 않습니다. artifact가 누락되거나 manifest
hash가 다르면 숫자를 HTML에 하드코딩해 대체하지 않고 run을 게시하지 않습니다.

## 주요 파일

- 서버: `serve_dashboard.py`
- manifest/HTML 생성: `report_results.py`
- 정적 HTML: `reports/dashboard.html`
- manifest: `reports/results_manifest.json`
- prediction source: `reports/runs/*.json`
- analysis source: `reports/analysis_runs/*.json`
- 공식 점수: `reports/official_scores.json`
- Coolify 설정: `nixpacks.toml`

`report_results.build_dashboard()`는 source JSON을 읽어 manifest와 self-contained HTML을 함께 갱신합니다. `open/*_models/`는 렌더링에 필요하지 않습니다.

## TabM V1 3-fold review

- dashboard run: `tabm_v1_integrity_review`
- source: `reports/analysis_runs/tabm_v1_integrity_review.json`
- 상세 보고서: `reports/tabm_v1_smoke_report_ko.md`
- canonical fold metrics: `reports/tabm_v1_integrity_fold_metrics.csv`

이 화면은 G1의 V3 anchor, TabM standalone, 동결 30% blend를 fold별로 비교한다.
Robust score와 pooled score, fold delta, preprocessing 차원 및 OOF/artifact 무결성
gate를 함께 표시한다. 상태가 `HOLD_NO_PROMOTION`인 동안 test prediction,
full-history refit, submission 경로는 비어 있어야 한다.

## TabM V1.1 bounded correction

- dashboard run: `tabm_v11_bounded_review`
- source: `reports/analysis_runs/tabm_v11_bounded_review.json`
- 상세 보고서: `reports/tabm_v11_bounded_report_ko.md`
- canonical fold metrics: `reports/tabm_v11_bounded_fold_metrics.csv`
- zero-fit artifacts: `reports/artifacts/tabm_v11_bounded_g1/`
- G2/G3 confirmation: `reports/artifacts/tabm_v11_bounded_g2/`,
  `reports/artifacts/tabm_v11_bounded_g3/`
- V2 selector/alpha/compact/seed evidence: `reports/artifacts/tabm_v2_*/`

이 화면은 G1 V3/TabM 저장 OOF에 unbounded 30% blend, primary `c=.08`, shadow
`c=.06`을 같은 clipping 계약으로 적용한 결과를 표시한다. Primary만 promotion decision
역할을 가지며 shadow는 diagnostic-only다. Frozen G2 confirmation 실패 후 상태는
`CLOSED_NO_PROMOTION_G2_CONFIRMATION_FAILED`다. 기존 V3가 incumbent이고 submission
경로는 비어 있어야 한다. Markdown 섹션에는 S0/S1, alpha, compact, seed 평균까지의
V2 closeout이 함께 표시된다.

S0/S1 selector 실험과 후속 alpha/compact/seed 순서는
`docs/tabm_v2_execution_plan.md`에 고정한다.

## TabICLv2 V1 compact primary pilot

- dashboard run: `tabicl_v1_pilot`
- source: `reports/analysis_runs/tabicl_v1_pilot.json`
- 상세 보고서: `reports/tabicl_v1_pilot_report_ko.md`
- frozen model manifest: `configs/tabicl_v1_model_manifest.json`
- primary configs: `configs/tabicl_v1_compact_g1f1_pilot.json`,
  `configs/tabicl_v1_compact_g3f1_pilot.json`

전용 화면은 G1-F1과 독립 G3-F1의 V3/standalone/unbounded/bounded score, primary
bounded delta, scale/pilot peak GPU memory, feature·재현성·submission gate를 표시한다.
126-feature compact family만 primary이며 1,315-feature full 결과는 estimator 1
`diagnostic_only` scale 결과로만 노출한다. 상태는
`CLOSED_NO_PROMOTION_NO_SUBMISSION`이고 V3가 incumbent다. test prediction,
full-history refit, submission 경로는 비어 있어야 한다.

## V9.2 + TabM G1 재기준 보정

- dashboard run: `gbdt_v92_tabm_reanchor_review`
- source:
  `reports/analysis_runs/gbdt_v92_tabm_reanchor_review.json`
- 상세 보고서: `reports/gbdt_v92_tabm_reanchor_audit_ko.md`
- 집계 artifact:
  `reports/artifacts/gbdt_v92_tabm_reanchor_audit/`

전용 화면은 V9.2 Basic75/C6-25 anchor 대비 F1/F2 portfolio·G1 Total Δ,
5,000회 paired day-block bootstrap, 월별 안정성, V3 대비 절대 위치와 제출
무결성을 표시한다. Cat C6 F3 OOF가 원래 생성되지 않았으므로 상태는
`PROMISING_F1_F2_NO_F3_CONFIRMATION_SUBMISSION_READY_SCORE_PENDING`이며,
실제 점수 probe 결과가 기록되기 전에는 promotion으로 표시하지 않는다.

## 로컬 실행

```bash
cd /config/workspace/SeaWind
python -c "from report_results import build_dashboard; build_dashboard()"
PORT=3000 python serve_dashboard.py
```

브라우저에서 `http://127.0.0.1:3000/`을 엽니다. API source를 확인하려면 `http://127.0.0.1:3000/api/results`를 사용합니다.

## V2/V3 재학습

```bash
python train_gbdt_candidates_v2.py --candidates stage1
python train_gbdt_weighted_ensemble_v2.py
python train_gbdt_backbone_v3.py --skip-integrity-audit
python train_gbdt_weight_sweep_v3.py
```

로컬 CPU 실행은 `scripts/run_training.py`, 원격 GPU 실행은 `scripts/gpu/gpu-run`을 사용합니다.

Phase 4 READY 제출 결과를 registry에 기록한 뒤 아래 명령으로 Phase 5 gate와 대시보드를 갱신합니다.

```bash
python record_gbdt_submission_v4.py --actual-result-json actual_result.json
python train_gbdt_weighted_ensemble_v4.py
python -c "from report_results import build_dashboard; build_dashboard()"
```

## 필요한 로컬 데이터

- `open/train/`
- `open/test/`
- `open/sample_submission.csv`

학습 결과의 모델·OOF·feature schema는 `open/*_models/`에 남지만 Git에서는 추적하지 않습니다. 대시보드에 유지할 집계 결과는 `reports/`에 생성해야 합니다.

## Coolify

- Branch: `main`
- Build Pack: `Nixpacks`
- Port: `3000`
- Static Site: off

`nixpacks.toml`은 `python serve_dashboard.py`를 실행합니다. 루트 요청은 `/reports/dashboard.html`로 이동합니다.

공식 점수를 redeploy 뒤에도 유지하려면 persistent storage를 `/app/data`에 mount하고 다음 환경변수를 설정합니다.

```text
OFFICIAL_SCORES_PATH=/app/data/official_scores.json
```

## 배포 검증

배포 로그에서 checkout commit SHA가 원격 `main`과 같은지 확인합니다. `No space left on device`가 다시 나타나면 repository checkout이 아니라 Coolify host의 Docker/build cache와 가용 디스크를 확인합니다.
