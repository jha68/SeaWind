# SeaWind
2026 풍력발전량 예측 대회 레포지토리

## LightGBM 결과 확인

현재 LightGBM 테스트 예측 파일은 `open/lightgbm_submit.csv`입니다.

결과 보고서와 대시보드는 아래 파일에서 확인할 수 있습니다.

- 보고서: `reports/lightgbm_initial_report.md`
- 대시보드: `reports/dashboard.html`

대시보드는 validation holdout 기준의 `예측값 - 실제값` 편차를 월별/시간대별 차트와 요약표로 보여줍니다.
Markdown 보고서는 대시보드 하단에 바로 렌더링됩니다.

새 제출 파일을 대시보드에 추가하려면 아래처럼 실행합니다.

```bash
/config/workspace/.tools/seawind-lgbm/bin/python report_results.py \
  --run-name "experiment name" \
  --prediction path/to/submission.csv \
  --validation-metrics path/to/validation_metrics.csv \
  --validation-predictions path/to/validation_predictions.csv
```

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
