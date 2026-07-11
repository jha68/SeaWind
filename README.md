# SeaWind
2026 풍력발전량 예측 대회 레포지토리

## 모델 결과 확인

대시보드 실행, smoke test, 새 run 추가, SCADA 데이터 분석 재생성, Coolify 배포 절차는 [docs/dashboard_usage.md](docs/dashboard_usage.md)에 정리되어 있습니다.
Colab CLI로 원격 CPU/GPU 런타임에서 학습을 실행하는 절차는 [docs/colab_cli_training.md](docs/colab_cli_training.md)에 정리되어 있습니다.

현재 생성된 제출 파일은 아래와 같습니다.

- LightGBM initial: `open/lightgbm_submit.csv`
- GBDT ensemble: `open/gbdt_ensemble_submit.csv`

결과 보고서와 대시보드는 아래 파일에서 확인할 수 있습니다. `*_report.md`는 영어 버전 호환 파일이고, 각 run마다 `*_report_en.md`, `*_report_ko.md`가 함께 생성됩니다.

- 보고서: `reports/lightgbm_initial_report.md`
- 한국어 보고서: `reports/lightgbm_initial_report_ko.md`
- 영어 보고서: `reports/lightgbm_initial_report_en.md`
- 보고서: `reports/gbdt_ensemble_report.md`
- 한국어 보고서: `reports/gbdt_ensemble_report_ko.md`
- 영어 보고서: `reports/gbdt_ensemble_report_en.md`
- 대시보드: `reports/dashboard.html`

대시보드는 월별/시간대별 test 예측 발전량과 validation 편차를 한 그래프에 함께 보여주고, validation holdout 기준의 `예측값 - 실제값` 편차를 요약표로 보여줍니다.
한국어 Markdown 보고서는 대시보드 하단에 바로 렌더링됩니다.

새 제출 파일을 대시보드에 추가하려면 아래처럼 실행합니다.

```bash
/config/workspace/.tools/seawind-lgbm/bin/python report_results.py \
  --run-name "experiment name" \
  --prediction path/to/submission.csv \
  --validation-metrics path/to/validation_metrics.csv \
  --validation-predictions path/to/validation_predictions.csv \
  --model-version "model_version_name" \
  --model-description "어떤 데이터, 피처, 검증 방식, 하이퍼파라미터를 쓴 run인지 설명"
```

`--model-version`과 `--model-description`은 markdown report의 `Model Run Description` 섹션에 저장됩니다.
새 모델로 run을 돌릴 때마다 이 값을 바꿔두면 나중에 어떤 모델 버전의 결과였는지 바로 확인할 수 있습니다.

`gbdt_ensemble`을 다시 학습하려면 아래 명령을 사용합니다.

```bash
/config/workspace/.tools/seawind-lgbm/bin/python train_gbdt_ensemble.py
```

이 스크립트는 그룹별 LightGBM L1/L2, 그룹별 CatBoost MAE, shared LightGBM 모델을 학습하고 `open/gbdt_ensemble_submit.csv`와 대시보드용 보고서를 갱신합니다.

Colab CLI가 설치된 환경에서 GPU 런타임으로 후보 학습을 보내려면 아래처럼 실행합니다.

```bash
cd /config/workspace/SeaWind
python scripts/colab_train.py --gpu T4 --merge-results -- \
  python train_gbdt_candidates_v2.py --candidates minimal
```

`--gpu`를 사용하면 XGBoost/CatBoost 계열에는 GPU 파라미터가 자동 적용되고, LightGBM 계열은 기존 CPU 병렬 설정을 유지합니다.

DACON 제출 후 공식 점수를 받은 경우에는 아래 옵션으로 함께 기록할 수 있습니다.

```bash
/config/workspace/.tools/seawind-lgbm/bin/python report_results.py \
  --run-name "experiment name" \
  --prediction path/to/submission.csv \
  --validation-metrics path/to/validation_metrics.csv \
  --official-one-minus-nmae 0.0 \
  --official-ficr 0.0
```

대시보드의 `대회 점수 / 검증 지표` 영역에서도 DACON 제출 결과로 받은 `1-nMAE`, `FiCR`, `총점`을 직접 입력하고 저장할 수 있습니다.
저장값은 기본적으로 `reports/official_scores.json`에 기록됩니다.

## Coolify 배포

Coolify에서 GitHub App으로 배포할 때는 아래 설정을 사용합니다.

- Build Pack: `Nixpacks`
- Port Exposes: `3000`
- Static Site 옵션: 끔

`nixpacks.toml`이 `serve_dashboard.py`를 실행하고, 서버는 `PORT` 환경변수가 있으면 그 값을 사용하며 기본값은 `3000`입니다.
루트 URL(`/`)은 `reports/dashboard.html`로 자동 이동합니다.

대시보드에서 입력한 공식 점수를 redeploy 후에도 유지하려면 Coolify에 persistent storage를 추가하고 환경변수를 아래처럼 설정합니다.

- Persistent Storage Mount Path: `/app/data`
- Environment Variable: `OFFICIAL_SCORES_PATH=/app/data/official_scores.json`

이 설정이 없으면 입력값은 현재 컨테이너 안에는 저장되지만, 새 이미지로 redeploy될 때 초기 repo 상태로 돌아갈 수 있습니다.
