# SeaWind Dashboard Usage Guide

이 문서는 SeaWind 결과 확인 대시보드를 다른 사람 또는 다른 Codex 세션이 바로 실행, 검증, 갱신할 수 있도록 정리한 운영 설명서입니다.

## 대시보드가 보여주는 것

대시보드는 두 종류의 run을 한 화면에서 관리합니다.

- `Prediction`: 모델이 만든 test 제출용 예측 결과입니다. 예측 분포, validation 편차, local validation 점수, DACON 제출 후 입력한 공식 점수를 보여줍니다.
- `Data Analysis`: 모델 제출 결과가 아니라 데이터 분석 결과입니다. 현재는 SCADA 기반 발전기 상태(regime) 분석 결과를 보여줍니다.

우측 상단 run selector에서 `[Prediction]` 또는 `[Data Analysis]` 태그로 run 종류를 구분할 수 있습니다.

## 주요 파일

- 서버: `serve_dashboard.py`
- 대시보드/manifest 생성: `report_results.py`
- SCADA 상태 분석 생성: `analyze_scada_regimes.py`
- 정적 대시보드 HTML: `reports/dashboard.html`
- 대시보드 manifest: `reports/results_manifest.json`
- 예측 run JSON: `reports/runs/*.json`
- 데이터 분석 run JSON: `reports/analysis_runs/*.json`
- DACON 공식 점수 저장 파일: `reports/official_scores.json`
- Coolify 설정: `nixpacks.toml`

현재 포함된 run은 다음과 같습니다.

- `[Prediction] LightGBM`: `lightgbm_initial`
- `[Prediction] LightGBM Time Features`: `lightgbm_time_features`
- `[Prediction] LightGBM Wind Features`: `lightgbm_wind_features`
- `[Prediction] LightGBM High Wind Features`: `lightgbm_high_wind_features`
- `[Prediction] LightGBM Disagreement Features`: `lightgbm_disagreement_features`
- `[Prediction] LightGBM Weighted Ensemble`: `lightgbm_weighted_ensemble`
- `[Prediction] CatBoost Wind Features`: `catboost_wind_features`
- `[Prediction] CatBoost High Wind Features`: `catboost_high_wind_features`
- `[Prediction] CatBoost Disagreement Features`: `catboost_disagreement_features`
- `[Prediction] CatBoost Weighted Ensemble`: `catboost_weighted_ensemble`
- `[Prediction] XGBoost Wind Features`: `xgboost_wind_features`
- `[Prediction] XGBoost High Wind Features`: `xgboost_high_wind_features`
- `[Prediction] XGBoost Disagreement Features`: `xgboost_disagreement_features`
- `[Prediction] XGBoost Weighted Ensemble`: `xgboost_weighted_ensemble`
- `[Prediction] GBDT Weighted Ensemble`: `gbdt_weighted_ensemble`
- `[Prediction] GBDT Ensemble`: `gbdt_ensemble`
- `[Prediction] LightGBM Regime`: `lightgbm_regime`
- `[Prediction] LightGBM Spatial L1 V2`: `lgb_spatial_l1_v2`
- `[Prediction] CatBoost Spatial MAE V2`: `cat_spatial_mae_v2`
- `[Prediction] XGBoost Spatial Absolute Error V2`: `xgb_spatial_abs_v2`
- `[Data Analysis] Monthly Error Diagnostics`: `monthly_error_diagnostics`
- `[Data Analysis] Forecast Source Comparison`: `forecast_source_comparison`
- `[Data Analysis] GBDT Validation Audit`: `gbdt_validation_audit`
- `[Data Analysis] GBDT Feature Builder V2 Audit`: `gbdt_feature_builder_v2_audit`
- `[Data Analysis] GBDT Candidates V2 Audit`: `gbdt_candidates_v2_audit`
- `[Data Analysis] Actual Generation Weather Stats`: `actual_generation_weather_stats`
- `[Data Analysis] SCADA Regime Analysis`: `scada_regime_analysis`
- `[Data Analysis] Weather Regime Classifier Analysis`: `weather_regime_classifier`

## 필요한 데이터

대시보드 보기만 할 때는 이미 생성된 `reports/` 파일만 있으면 됩니다.

run을 새로 만들거나 SCADA 분석/모델 학습을 다시 하려면 아래 파일들이 필요합니다.

- `open/train/gfs_train.csv`
- `open/train/ldaps_train.csv`
- `open/train/scada_vestas_train.csv`
- `open/train/scada_unison_train.csv`
- `open/train/train_labels.csv`
- `open/test/gfs_test.csv`
- `open/test/ldaps_test.csv`
- `open/sample_submission.csv`

주의: `open/train/`과 `open/test/`는 원본 대회 데이터라 크기가 큽니다. 새 파일을 Git에 추가하기 전에 `git status --short`로 대용량 원본 CSV가 새로 잡히지 않았는지 확인하세요.

## 로컬 환경 준비

이미 `/config/workspace/.tools/seawind-lgbm/bin/python` 환경이 있으면 그것을 사용하면 됩니다.

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python -m py_compile report_results.py serve_dashboard.py analyze_scada_regimes.py
```

새로 clone한 환경이라면 venv를 만들어도 됩니다.

```bash
cd /config/workspace/SeaWind
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

대시보드 보기와 SCADA 분석에는 `numpy`, `pandas`가 필요합니다. 모델 재학습까지 하려면 추가 패키지가 필요합니다.

```bash
python -m pip install lightgbm catboost scikit-learn joblib openpyxl
```

## 대시보드 실행

로컬에서 서버를 띄웁니다.

```bash
cd /config/workspace/SeaWind
PORT=3000 /config/workspace/.tools/seawind-lgbm/bin/python serve_dashboard.py
```

브라우저에서 아래 주소를 엽니다.

```text
http://127.0.0.1:3000
```

서버 없이 정적 파일로만 볼 수도 있습니다.

```text
/config/workspace/SeaWind/reports/dashboard.html
```

단, 공식 점수 입력 저장 API는 서버 모드에서만 동작합니다.

## Codex용 Smoke Test

다른 Codex가 변경 후 최소 검증을 할 때는 아래 순서로 확인하면 됩니다.

1. Python 문법 확인

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python -m py_compile report_results.py serve_dashboard.py analyze_scada_regimes.py
```

2. 대시보드 manifest 재생성

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python - <<'PY'
from report_results import build_dashboard
build_dashboard()
PY
```

3. manifest에 prediction/data analysis run이 모두 있는지 확인

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python - <<'PY'
import json
from pathlib import Path

payload = json.loads(Path("reports/results_manifest.json").read_text(encoding="utf-8"))
print([(run.get("run_type"), run["run_id"]) for run in payload["runs"]])
assert any(run.get("run_type") == "prediction" for run in payload["runs"])
assert any(run.get("run_type") == "analysis" for run in payload["runs"])
PY
```

4. HTTP API 확인

```bash
cd /config/workspace/SeaWind
PORT=3000 /config/workspace/.tools/seawind-lgbm/bin/python serve_dashboard.py
```

다른 터미널에서:

```bash
curl -sS http://127.0.0.1:3000/api/results \
  | /config/workspace/.tools/seawind-lgbm/bin/python -c "import json,sys; p=json.load(sys.stdin); print([(r.get('run_type'), r['run_id']) for r in p['runs']])"
```

기대 결과에는 최소한 아래 run들이 포함되어야 합니다.

```text
('analysis', 'scada_regime_analysis')
('prediction', 'gbdt_ensemble')
('prediction', 'lightgbm_initial')
```

## 새 Prediction Run 추가

제출 형식 CSV와 validation 결과 파일이 있을 때 아래 명령으로 대시보드 run을 추가합니다.

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python report_results.py \
  --run-name "experiment name" \
  --run-id "experiment_id" \
  --prediction path/to/submission.csv \
  --validation-metrics path/to/validation_metrics.csv \
  --validation-predictions path/to/validation_predictions.csv \
  --model-name "Model Name" \
  --model-version "model_version_name" \
  --model-description "데이터, 피처, 검증 방식, 하이퍼파라미터, 후처리 설명"
```

생성되는 주요 산출물:

- `reports/runs/{run_id}.json`
- `reports/{run_id}_report.md`
- `reports/{run_id}_report_ko.md`
- `reports/dashboard.html`
- `reports/results_manifest.json`

`--model-description`은 대시보드 Markdown Report의 Summary 위에 표시됩니다. 새 실험을 추가할 때는 어떤 모델 버전인지 나중에 구분할 수 있게 자세히 적어야 합니다.
Markdown Report는 한국어만 생성합니다.

## DACON 공식 점수 입력

test 정답은 로컬에 없으므로 hidden test 기준 `1-nMAE`, `FiCR`, `총점`은 대시보드가 직접 계산할 수 없습니다.

DACON 제출 후 받은 값을 대시보드의 `대회 점수 / 검증 지표` 섹션에서 직접 입력할 수 있습니다. 서버 모드에서 저장하면 기본적으로 아래 파일에 기록됩니다.

```text
reports/official_scores.json
```

Coolify redeploy 후에도 값이 유지되어야 하면 persistent storage를 붙이고 아래 환경변수를 설정하세요.

```text
OFFICIAL_SCORES_PATH=/app/data/official_scores.json
```

## SCADA Data Analysis Run 재생성

SCADA 상태 분석을 다시 만들려면 아래 명령을 실행합니다.

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python analyze_scada_regimes.py \
  --train-dir open/train \
  --report-dir reports \
  --run-id scada_regime_analysis
```

그 다음 대시보드를 재생성합니다.

```bash
/config/workspace/.tools/seawind-lgbm/bin/python - <<'PY'
from report_results import build_dashboard
build_dashboard()
PY
```

SCADA 분석 방식:

- VESTAS 발전기 10분 발전량은 0~600kWh로 clip합니다.
- UNISON 발전기 10분 발전량은 0~700kWh로 clip합니다.
- 그룹별 SCADA 풍속 bin의 median power curve를 만듭니다.
- 풍속, 발전량, power curve residual을 이용해 발전기 상태를 rule-based로 라벨링합니다.
- 10분 발전기 상태를 `ceil("h")` 기준 시간별 group 상태 비중으로 집계하고 `train_labels.csv`의 KPX 발전량과 결합합니다.

대시보드에서 확인할 수 있는 분석 결과:

- SCADA 상태 분포
- 상태별 평균 발전량
- 상태 비중과 capacity factor 상관
- SCADA power curve
- 그룹별 관계 요약
- 한국어 분석 보고서

## Actual Generation Weather Stats Run 재생성

월별 실 발전량, SCADA 풍속 bin별 발전량, SCADA 풍향별 발전량을 다시 집계하려면 아래 명령을 실행합니다.

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python analyze_actual_generation_weather_stats.py \
  --train-dir open/train \
  --report-dir reports \
  --run-id actual_generation_weather_stats
```

분석 방식:

- `train_labels.csv`의 `kpx_group_1/2/3` 실제 발전량을 월별로 집계합니다.
- SCADA 발전기별 실측 풍속을 시간 단위 평균으로 집계하고, 같은 시각의 실제 KPX 발전량과 결합합니다.
- 풍속은 2m/s 단위 bin으로 나눠 발전량 평균, 중앙값, 총량, capacity factor를 계산합니다.
- 풍향은 sin/cos 원형 평균으로 시간 단위 대표 풍향을 만든 뒤 8방위 sector별 발전량을 계산합니다.

대시보드에서 확인할 수 있는 분석 결과:

- 월별 실 발전량
- 풍속 bin별 평균 발전량
- 풍향별 평균 발전량
- 월별 그룹별 실 발전량 표
- 풍속 bin x 그룹 상세 표
- 풍향별 그룹별 발전량 표

## Weather Regime Classifier Analysis Run 재생성

기상 데이터만으로 SCADA 기반 발전기 상태 pseudo-label을 얼마나 맞히는지 검증하려면 아래 명령을 실행합니다.

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python analyze_weather_regime_classifier.py \
  --train-dir open/train \
  --report-dir reports \
  --run-id weather_regime_classifier
```

그 다음 대시보드를 재생성합니다.

```bash
/config/workspace/.tools/seawind-lgbm/bin/python - <<'PY'
from report_results import build_dashboard
build_dashboard()
PY
```

분석 방식:

- SCADA 10분 데이터로 시간별 dominant regime pseudo-label을 만듭니다.
- GFS/LDAPS train 기상 데이터와 SCADA가 겹치는 시간만 사용합니다.
- `2024-01-01 01:00:00` 이전 겹침 구간으로 LightGBM multiclass classifier를 학습합니다.
- 2024년 겹침 구간에서 기상 기반 예측 상태와 SCADA 기반 상태의 일치율을 계산합니다.

대시보드에서 확인할 수 있는 분석 결과:

- SCADA 상태 분포와 기상 예측 상태 분포 비교
- 그룹별 상태 일치율
- 상태별 recall
- confusion matrix
- 그룹별 accuracy, balanced accuracy, macro F1
- 상태별 precision, recall, F1

## Monthly Error Diagnostics Run 재생성

`lightgbm_regime` validation 기준으로 월별 MAE 원인을 분석하려면 아래 명령을 실행합니다.

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python analyze_monthly_error_diagnostics.py \
  --train-dir open/train \
  --report-dir reports \
  --validation-predictions open/lightgbm_regime_models/validation_predictions.csv \
  --source-run-id lightgbm_regime \
  --run-id monthly_error_diagnostics
```

분석 방식:

- 2024 validation residual에서 월별 MAE, bias, 실제 발전량/capacity factor 분포를 계산합니다.
- 월별 low generation, rated generation, middle generation 비율을 비교합니다.
- 그룹별 근접 LDAPS 50m 풍속과 GFS 100m 풍속 차이로 예보 불일치를 계산합니다.
- 풍속/발전량 1h·3h ramp 상위 10% 구간 비율과 ramp/non-ramp MAE를 비교합니다.
- month × hour × group별 MAE와 bias를 계산해 특정 시간대 오차 집중 여부를 확인합니다.
- 2024 SCADA에서 결측/이상치, near-zero 발전, high-wind-low-power, NWP-SCADA 풍속 괴리 비율을 월별로 비교합니다.

대시보드에서 확인할 수 있는 분석 결과:

- 월별 validation MAE
- 월별 LDAPS-GFS high disagreement 비율
- 월별 ramp event 비율
- month-hour 고오차 구간
- 월별 원인 요약 표
- SCADA 운영상태 proxy 표

## Forecast Source Comparison Run 재생성

LDAPS와 GFS 예보 격차가 큰 월에서 어느 예보원만 사용한 LightGBM이 실제 발전량에 더 가까운지 비교하려면 아래 명령을 실행합니다.

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python analyze_forecast_source_comparison.py \
  --train-dir open/train \
  --report-dir reports \
  --run-id forecast_source_comparison
```

분석 방식:

- focus month는 `1, 2, 5, 7, 12월`입니다.
- LDAPS-only 모델은 LDAPS 예보 feature, LDAPS 근접 grid feature, calendar/group feature만 사용합니다.
- GFS-only 모델은 GFS 예보 feature, GFS 근접 grid feature, calendar/group feature만 사용합니다.
- SCADA, regime feature, hidden test label, 반대쪽 예보원 feature는 사용하지 않습니다.
- `2024-01-01 01:00:00` 이전 row로 학습하고 2024 validation row에서 MAE를 비교합니다.

대시보드에서 확인할 수 있는 분석 결과:

- 월별 LDAPS-only vs GFS-only MAE
- focus month별 승자 margin
- target별 focus month MAE
- focus month × group 상세 winner
- 월별 source 비교 요약
- target별 모델 성능

## GBDT Validation Audit Run 재생성

`gbdt_weighted_ensemble` 업그레이드 계획의 1단계 검증체계 감사를 다시 만들려면 아래 명령을 실행합니다.

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python analyze_gbdt_validation_audit.py \
  --report-dir reports \
  --run-id gbdt_validation_audit
```

분석 방식:

- `validation_gbdt_v2.py`의 group별 rolling fold 정의를 사용합니다.
- 현재 `gbdt_weighted_ensemble`에 들어가는 16개 후보의 저장된 validation prediction을 읽습니다.
- 기존 후보 파일은 대부분 2024 validation prediction만 갖고 있으므로, 2023 fold는 `missing OOF`로 표시합니다.
- 현재 prediction과 train/valid window가 맞는 fold만 `true holdout` 감사에 사용합니다.

대시보드에서 확인할 수 있는 분석 결과:

- planned rolling fold별 train/valid row 수
- 현재 저장 prediction으로 감사 가능한 fold와 아직 재학습이 필요한 fold
- 후보별 2024 full score
- 후보별 true holdout robust score
- 후보별/target별 validation window 상세 metric

## GBDT Feature Builder V2 Audit Run 재생성

`gbdt_weighted_ensemble` 업그레이드 계획의 2단계 공통 feature builder smoke test를 다시 만들려면 아래 명령을 실행합니다.

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python analyze_gbdt_feature_builder_v2.py \
  --report-dir reports \
  --run-id gbdt_feature_builder_v2_audit
```

분석 방식:

- `features_gbdt_v2.py`로 train/test feature를 target별로 생성합니다.
- `surface_0_lsm`, raw `latitude`, `longitude`, `grid_id`, `data_available_kst_dtm`가 최종 feature에 남아 있는지 검사합니다.
- LDAPS/GFS 전체 격자 통계, target별 nearest/distance-weighted spatial feature, cleaned high-wind feature, LDAPS-GFS disagreement feature가 생성되는지 확인합니다.
- 이 단계는 feature 생성 smoke test이며 모델 재학습이나 제출 파일 생성은 수행하지 않습니다.

대시보드에서 확인할 수 있는 분석 결과:

- target별 feature 수와 all-NA row 여부
- feature family별 개수
- forbidden feature check 결과
- target/source별 nearest grid와 거리
- high-wind 결측 flag 처리 결과

## GBDT Candidates V2 Audit 및 최소 후보 재학습

`gbdt_weighted_ensemble` 업그레이드 계획의 3단계 최소 atomic 후보를 다시 학습하려면 아래 명령을 실행합니다.

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python train_gbdt_candidates_v2.py \
  --candidates minimal \
  --output-root open \
  --report-dir reports
```

생성되는 Prediction run:

- `lgb_spatial_l1_v2`: LightGBM `regression_l1` 후보
- `cat_spatial_mae_v2`: CatBoost `MAE` 후보
- `xgb_spatial_abs_v2`: XGBoost `reg:absoluteerror` 후보

생성되는 Data Analysis run:

- `gbdt_candidates_v2_audit`: 세 후보의 rolling OOF score, robust score, fold별 metric 비교

분석 방식:

- `features_gbdt_v2.py`의 target별 spatial feature를 사용합니다.
- target은 발전량 원값이 아니라 capacity factor로 학습합니다.
- `validation_gbdt_v2.py`의 target별 rolling fold로 OOF prediction을 생성합니다.
- 최종 제출 CSV는 사용 가능한 전체 label row로 다시 학습한 모델에서 만듭니다.
- 이 단계는 최종 v2 weighted ensemble을 만들기 전의 후보 재학습 단계입니다.

## 모델 재학습

LightGBM baseline:

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python train_lightgbm.py
```

LightGBM baseline with additional time-pattern features:

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python train_lightgbm_time_features.py
```

이 run은 `lightgbm_initial`과 같은 그룹별 LightGBM 3개 구조를 유지하고, `dayofyear`, `doy_sin`, `doy_cos`, `season`, `is_winter`, `is_daytime_10_19`, `is_winter_daytime_10_19` feature만 추가합니다.

LightGBM baseline with additional wind-speed and wind-direction features:

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python train_lightgbm_wind_features.py
```

이 run은 `lightgbm_initial`과 같은 그룹별 LightGBM 3개 구조를 유지하고, GFS 80m/100m 및 LDAPS 50m 풍속 magnitude, 강풍 grid share, 풍향 sin/cos, W/SW/NW favorable sector feature를 추가합니다.

LightGBM baseline with high-wind/cut-out risk features:

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python train_lightgbm_high_wind_features.py
```

이 run은 `lightgbm_initial`과 같은 그룹별 LightGBM 3개 구조를 유지하고, 15/18/20/21/22m/s 고풍속 threshold flag, high-wind grid ratio/count, gust-minus-mean-wind, cutout risk score feature를 추가합니다. 그룹 3의 21m/s 이상 발전 저하 인사이트를 확인하기 위한 `group3_cutout_risk_score`도 포함합니다.

LightGBM baseline with LDAPS-GFS disagreement features:

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python train_lightgbm_disagreement_features.py
```

이 run은 `lightgbm_initial`과 같은 그룹별 LightGBM 3개 구조를 유지하고, LDAPS 50m와 GFS 100m 기준 풍속/풍향 차이, vector diff, `forecast_disagreement_index`, 1/2/3/5/7/12월 disagreement interaction feature를 추가합니다.

LightGBM validation-weighted ensemble:

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python train_lightgbm_weighted_ensemble.py
```

이 run은 `lightgbm_initial`, `lightgbm_wind_features`, `lightgbm_high_wind_features`, `lightgbm_disagreement_features`의 validation/test 예측값을 사용합니다. 2024 validation 기준 DACON local score를 그룹별로 최대화하는 non-negative weighted ensemble weight를 찾고, 같은 weight를 test 제출 예측에 적용합니다.

CatBoost high-wind feature baseline:

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python train_catboost_high_wind_features.py
```

이 run은 `lightgbm_high_wind_features`와 같은 고풍속/cut-out risk feature set을 사용하고, 모델만 CatBoostRegressor로 바꾼 비교 run입니다.

CatBoost wind feature baseline:

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python train_catboost_wind_features.py
```

이 run은 `lightgbm_wind_features`와 같은 풍속/풍향 feature set을 사용하고, 모델만 CatBoostRegressor로 바꾼 비교 run입니다.

CatBoost disagreement feature baseline:

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python train_catboost_disagreement_features.py
```

이 run은 `lightgbm_disagreement_features`와 같은 LDAPS-GFS disagreement feature set을 사용하고, 모델만 CatBoostRegressor로 바꾼 비교 run입니다.

CatBoost-added validation-weighted ensemble:

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python train_catboost_weighted_ensemble.py
```

이 run은 기존 `lightgbm_weighted_ensemble` 후보 4개에 `catboost_high_wind_features` 후보를 추가하고, 2024 validation 기준 DACON local score를 그룹별로 최대화하는 weight를 다시 찾습니다.

XGBoost high-wind feature baseline:

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/pip install xgboost
/config/workspace/.tools/seawind-lgbm/bin/python train_xgboost_high_wind_features.py
```

이 run은 `lightgbm_high_wind_features`와 같은 고풍속/cut-out risk feature set을 사용하고, 모델만 XGBRegressor로 바꾼 비교 run입니다.

XGBoost wind feature baseline:

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/pip install xgboost
/config/workspace/.tools/seawind-lgbm/bin/python train_xgboost_wind_features.py
```

이 run은 `lightgbm_wind_features`와 같은 풍속/풍향 feature set을 사용하고, 모델만 XGBRegressor로 바꾼 비교 run입니다.

XGBoost disagreement feature baseline:

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/pip install xgboost
/config/workspace/.tools/seawind-lgbm/bin/python train_xgboost_disagreement_features.py
```

이 run은 `lightgbm_disagreement_features`와 같은 LDAPS-GFS disagreement feature set을 사용하고, 모델만 XGBRegressor로 바꾼 비교 run입니다.

XGBoost-added validation-weighted ensemble:

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python train_xgboost_weighted_ensemble.py
```

이 run은 기존 `lightgbm_weighted_ensemble` 후보 4개에 `xgboost_high_wind_features` 후보를 추가하고, 2024 validation 기준 DACON local score를 그룹별로 최대화하는 weight를 다시 찾습니다.

GBDT all-candidate validation-weighted ensemble:

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python train_gbdt_weighted_ensemble.py
```

이 run은 현재 생성되어 있는 LightGBM, CatBoost, XGBoost, 기존 GBDT, 기존 weighted ensemble prediction run을 모두 후보로 올리고, 2024 validation 기준 DACON local score를 그룹별로 최대화하는 weight를 찾습니다. 새 모델을 다시 학습하지 않고 기존 validation/test prediction 산출물을 조합합니다.

LightGBM with weather-predicted regime features:

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python train_lightgbm_regime.py
```

이 run은 SCADA로 만든 발전기 상태 pseudo-label을 직접 test feature로 쓰지 않습니다. 먼저 GFS/LDAPS 기상 데이터만으로 상태 확률을 예측하는 LightGBM classifier를 학습하고, 그 확률값을 발전량 예측 LightGBM의 feature로 추가합니다.

GBDT ensemble:

```bash
cd /config/workspace/SeaWind
/config/workspace/.tools/seawind-lgbm/bin/python train_gbdt_ensemble.py
```

재학습은 데이터 파일과 ML 패키지가 모두 있어야 하고 시간이 걸릴 수 있습니다. 단순 대시보드 UI 변경 검증에는 재학습이 필요하지 않습니다.

## Coolify 배포 설정

Coolify에서 GitHub App으로 배포할 때는 아래 설정을 사용합니다.

- Build Pack: `Nixpacks`
- Port Exposes: `3000`
- Static Site 옵션: 꺼짐

`nixpacks.toml`은 `python serve_dashboard.py`를 실행합니다. 서버는 `PORT` 환경변수가 있으면 그 값을 쓰고 기본값은 `3000`입니다.

배포 후 루트 URL(`/`)은 자동으로 `/reports/dashboard.html`로 redirect됩니다.

## Git 작업 전 체크리스트

커밋 전:

```bash
git status --short
git diff --stat
```

대용량 원본 CSV가 새로 추가되지 않았는지 확인하세요. 일반적으로 커밋 대상은 아래 정도여야 합니다.

- 코드 변경: `report_results.py`, `serve_dashboard.py`, `analyze_scada_regimes.py`, 학습 스크립트
- 문서: `README.md`, `docs/*.md`
- 결과 산출물: `reports/*.md`, `reports/*.html`, `reports/*.json`, `reports/runs/*`, `reports/analysis_runs/*`

push:

```bash
git push origin main
```

현재 작업 브랜치가 `main`이면 별도 merge commit 없이 main에 직접 반영됩니다. 별도 실험 브랜치에서 작업했다면 `main`으로 merge한 뒤 push하세요.
