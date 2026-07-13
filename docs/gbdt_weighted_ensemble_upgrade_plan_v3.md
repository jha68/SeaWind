# GBDT Weighted Ensemble Upgrade Plan v3

작성일: 2026-07-12

이 문서는 `gbdt_weighted_ensemble_v2_insight`를 기준으로 CatBoost, LightGBM, XGBoost를 다시 정리해 최종 제출용 `gbdt_weighted_ensemble_v3`를 만드는 실행 계획이다. 목표는 후보 수를 무작정 늘리는 것이 아니라, 공식 평가식과 학습 가중치를 정렬하고 Group 3를 별도로 최적화한 뒤 OOF 근거가 있는 후보만 ensemble에 남기는 것이다.

## 1. 기준 상태

현재 기준 run:

- ensemble: `gbdt_weighted_ensemble_v2_insight`
- local mean score: `0.599230`
- local mean MAE: `2139.56 kWh`
- 제출 파일: `open/gbdt_weighted_ensemble_v2_insight_submit.csv`
- 검증 정의: `validation_gbdt_v2.py`의 `rolling_3fold_v1`
- 현재 최고 atomic 후보: `lgb_spatial_l1_generation_weighted_v2`
  - mean score: `0.599365`
  - robust score: `0.584187`
  - mean MAE: `2158.11 kWh`

v3 기본 원칙:

- v2 코드와 산출물은 비교 기준으로 보존한다.
- 모든 신규 후보는 동일한 rolling OOF row와 공식 metric으로 비교한다.
- 모델 선택의 1차 기준은 `mean fold score - 0.3 * fold score std`인 robust score다.
- mean score, 1-nMAE, FiCR, 그룹별 score, bias, 예측 분포를 함께 본다.
- 모든 성능 경쟁 후보는 `Spatial full`을 공통 backbone으로 사용한다.
- 후보 차이는 backbone 교체가 아니라 model family, objective, sample weight, Group 3 regularization, 보조 확률 feature로 만든다.
- 검증되지 않은 high-wind hard rule이나 월별 수동 보정은 사용하지 않는다.
- 최종 ensemble에는 atomic 후보 또는 target별 atomic 조합만 사용한다.
- 영어 markdown report는 생성하지 않는다.

## 2. 코드 확인으로 정리된 현재 사실

### 2.1 Validation protocol

`train_gbdt_candidates_v2.py`의 LightGBM, CatBoost, XGBoost 후보는 모두 `validation_gbdt_v2.py`의 `rolling_3fold_v1`을 호출한다. 따라서 현재 학습 코드 기준으로 세 family의 신규 v2 후보는 동일한 fold 정의를 사용한다.

하지만 일부 markdown report에는 아직 `2024-01-01 이후 단일 holdout`이라고 적혀 있다. 이는 실제 학습 코드와 report 설명이 불일치하는 문제다. v3에서는 report 문구가 아니라 artifact의 fold schema와 OOF row fingerprint를 비교 기준으로 사용한다.

### 2.2 LightGBM Huber/L2 artifact 충돌

현재 두 파일은 SHA-256까지 완전히 동일하다.

- `open/lgb_spatial_l2_v2_models/oof_predictions.csv`
- `open/lgb_spatial_huber_v2_models/oof_predictions.csv`

제출 파일도 동일하다. 반면 config에는 각각 `regression`, `huber`로 기록돼 있다. 서로 다른 objective가 모든 OOF/test prediction과 best iteration까지 동일한 것은 정상 실험 결과로 신뢰하기 어렵다.

v3에서는 이 두 artifact를 diversity 후보로 재사용하지 않는다. cache signature를 강화한 뒤 새 run id로 재학습해 실제 objective 차이를 검증한다.

### 2.3 Generation weighting 현재 구현

현재 `generation_weighted`는 각 학습 row의 target capacity factor만으로 계산한다.

```text
w = 0.35 + 0.65 * clip(actual / capacity, 0, 1)
```

전체 기간 percentile이나 validation 통계는 사용하지 않으므로 현재 구현에서 명백한 train-target leakage는 확인되지 않았다. 다만 validation weight가 early stopping의 weighted MAE에도 전달되므로, v3에서는 다음 두 지표를 분리 저장한다.

- early stopping용 weighted MAE
- 모델 선택용 unweighted official score

### 2.4 v2에서 남은 핵심 작업

| v2 미반영 또는 부분 반영 작업 | v3 처리 |
|---|---|
| CatBoost/XGBoost generation weighting | Phase 1 필수 |
| generation weight 강도 탐색 | Phase 1 필수 |
| official-focus와 generation-weighted 조합 | Phase 1 조건부 |
| Group 3 family별 regularization/weight 최적화 | Phase 2 필수 |
| stopped classifier 확률을 발전량 모델에 OOF-safe하게 통합 | Phase 2 gate |
| cutout classifier 유효 fold 부족 | 보류 후 label/fold 재설계 gate |
| Huber/L2 동일 artifact | Phase 0 필수 수정 |
| report metadata와 실제 config 불일치 | Phase 0 필수 수정 |
| residual correlation/oracle/spread 분석 | Phase 3 필수 |
| high-wind/disagreement conditional correction | Phase 4 gate 통과 시만 |

### 2.5 Spatial full 공통 backbone 결정

기존 결과에서는 LightGBM, CatBoost, XGBoost의 기본 Spatial full 성능이 거의 같았고, high-wind, disagreement, low-wind, time/direction interaction 전용 후보는 대체로 Spatial full보다 약했다. 따라서 v3에서는 Spatial full을 여러 후보 중 하나로 취급하지 않고 모든 성능 경쟁 후보의 공통 입력 기반으로 사용한다.

```text
Spatial full backbone
├── model family / objective 차이
├── generation / official / mixed sample weighting
├── Group 3 regularization과 target별 weight
├── p_stopped 보조 확률 추가
└── 검증된 경우에만 conditional residual correction
```

2026-07-13 paired backbone gate 결과:

| family | 확정한 전역 Spatial backbone | robust score | 비교 결과 |
|---|---|---:|---|
| LightGBM | `spatial_full_hardened` | 0.582498 | full 0.582075, spatial core 0.580737, GFS+disagreement 0.579351 |
| CatBoost | `spatial_full` | 0.576860 | hardened 0.575485보다 우수 |
| XGBoost | `spatial_full` | 0.584092 | hardened 0.583662보다 우수 |

공통 backbone gate는 `PASS`다. LightGBM의 best Spatial full은 best control보다 robust score가 `0.001761` 높았다. 전체 최고 후보는 `xgb_spatial_full_genw_a185_v3`이며 mean score `0.599613`, robust score `0.584092`다.

target별로는 예외 가능성이 확인됐다.

- LightGBM Group 1은 spatial core가 full보다 `0.000440` 높았지만 사전 gate `0.0005` 미만이므로 full 원칙을 유지한다.
- CatBoost Group 1은 hardened가 더 높고 Group 2/3은 basic full이 더 높았다.
- XGBoost Group 1은 hardened가 더 높고 Group 2/3은 basic full이 더 높았다.
- 이 target별 schema 차이는 Phase 2 Group 3/target-specific 조합에서 다시 검증한다.

예외는 성능 경쟁 후보가 아니라 진단용 대조군이다.

- GFS-only, LDAPS-only: source 기여도 확인용
- Spatial core: feature 축소 영향 확인용이며 추가 증식하지 않음
- High-wind/disagreement 전용 subset: 기존 결과 감사 및 residual diversity 확인용

이 대조군들은 단독 점수와 residual diversity gate를 특별히 통과하지 않는 한 최종 ensemble pool에 넣지 않는다.

## 3. v3에서 하지 않을 작업

다음은 기존 결과상 기대값이 낮거나 과적합 위험이 커서 기본 실행 범위에서 제외한다.

- high-wind 독립 전체 모델 추가 증식
- spatial core를 더 축소한 후보 추가
- Spatial full을 빼고 low-wind, high-wind, disagreement, time, direction subset만으로 주력 후보를 만드는 실험
- 모든 feature family x model family x objective 전수 조합
- GFS/LDAPS 풍속 threshold로 발전량을 0으로 만드는 hard rule
- 월별 2배/4배 disagreement hard weighting
- 단일 validation 점수를 대상으로 한 수만 회 random ensemble weight 탐색
- 공식 평가 제외 저발전 row의 catastrophic error만을 위한 대규모 전용 모델
- smoothing, 월별 bias correction, clipping 상한을 한꺼번에 탐색하는 후처리 grid search

## 4. 공통 평가 기준

### 4.1 Primary metric

후보의 기본 순위는 다음 값으로 정한다.

```text
robust_score = mean(fold official score) - 0.3 * std(fold official score)
```

단일 평균이 좋아도 특정 fold에서 크게 무너지면 승격하지 않는다.

### 4.2 반드시 함께 저장할 metric

각 candidate/target/fold마다 다음을 저장한다.

- official total score
- 1-nMAE
- FiCR
- official-eval row MAE
- 전체 row MAE와 RMSE
- bias
- 6% 이내 비율
- 6% 초과 8% 이내 비율
- 8% 초과 비율
- 실제 capacity factor 구간별 metric
- 월별/시간대별 metric
- prediction mean, std, P05, P50, P95
- near-zero 비율, near-capacity 비율

### 4.3 Candidate 승격 기준

신규 후보는 아래 중 하나를 만족해야 Phase 3 ensemble pool에 들어간다.

1. 기존 동일 family anchor보다 robust score가 `0.0005` 이상 개선된다.
2. 단독 robust score가 최고 후보보다 `0.010` 이내이고, 기존 상위 후보와 residual correlation이 `0.98` 미만이며 pair blend gain이 `0.0005` 이상이다.
3. 특정 target에서 robust score가 `0.001` 이상 개선되고 다른 target은 기존 artifact를 그대로 사용하는 target-specific 조합이 가능하다.

위 숫자는 사전 gate이며 hidden test 성능을 보장하는 기준은 아니다. 후보 수를 제한하고 validation noise를 덜 추적하기 위한 규칙이다.

## 5. 단계별 실행 계획

v3는 네 차례로 나눠 실행한다. Phase 0을 통과하기 전에는 새 모델을 대량 학습하지 않는다.

| 차수 | 포함 phase | 목적 |
|---:|---|---|
| 1차 | Phase 0, Phase 0.5 | 검증/cache/metadata 신뢰성 고정과 Spatial full backbone gate |
| 2차 | Phase 1 | 세 family의 sample weighting 최적화 |
| 3차 | Phase 2 | Group 3 특화와 stopped probability 검증 |
| 4차 | Phase 3~4 | OOF 진단, ensemble 생성, 조건부 보정 gate, 제출 파일 생성 |

## Phase 0. 실험 신뢰성 고정

### 0.1 Fold schema와 OOF key 고정

작업:

1. `validation_gbdt_v3.py`를 만들고 v2의 기간 정의를 그대로 복사해 버전만 고정한다.
2. target별 OOF key를 `target + fold_id + forecast_kst_dtm`으로 정의한다.
3. expected OOF key 목록의 SHA-256 fingerprint를 생성한다.
4. 모든 후보의 `candidate_config.json`, report, ensemble manifest에 아래를 기록한다.
   - fold schema version
   - OOF key fingerprint
   - feature schema fingerprint
   - candidate spec fingerprint
   - training code Git commit
5. 후보 간 OOF row가 하나라도 다르면 ensemble 생성을 중단한다.

통과 기준:

- 세 family의 target/fold별 train/valid 시작일, 종료일, row 수가 동일한 표로 출력된다.
- OOF duplicate 0, missing key 0, unexpected key 0이다.

### 0.2 Artifact cache signature 강화

현재 legacy artifact는 config 필드가 부족해도 재사용될 수 있다. v3에서는 다음 전체가 일치할 때만 cache를 재사용한다.

```text
run_id
family
objective
objective parameters
feature family
feature schema hash
fold schema hash
sample-weight policy and parameters
regularization profile
interpolation policy
clip policy
random seed
library versions
training code version
```

필드가 없거나 hash가 다르면 재학습한다. 새 산출물은 `open/*_v3_models/`에 저장하고 v2 artifact를 덮어쓰지 않는다.

### 0.3 Huber/L2 재현 감사

신규 감사 run:

- `lgb_spatial_l2_audit_v3`
- `lgb_spatial_huber_audit_v3`

작업:

1. cache 재사용 없이 최소 1개 target/fold를 먼저 학습한다.
2. model dump의 objective를 직접 읽어 config와 일치하는지 assert한다.
3. OOF prediction hash, best iteration, tree dump hash를 비교한다.
4. 서로 동일하면 학습 wrapper와 LightGBM parameter 전달 경로를 조사하고 Phase 1을 중단한다.
5. 차이가 확인되면 필요할 때만 전체 3-fold를 학습한다.

### 0.4 Report metadata 자동화

수정 대상:

- `train_gbdt_candidates_v3.py`
- `report_results.py`

작업:

- model 이름, objective, feature family, weight policy, fold schema를 실제 `candidate_config.json`에서 읽는다.
- report에 단일 holdout이라는 고정 문구를 넣지 않는다.
- Top Error는 전체 row와 official-scored row를 분리한다.
- 한국어 markdown report만 생성한다.
- report가 참조한 prediction file hash를 기록한다.

### 0.5 Sample-weight leakage audit

검증 규칙:

- fold train weight는 fold train target만으로 계산한다.
- weight normalization 평균은 fold train에서만 계산한다.
- validation target은 validation early-stopping metric 계산에만 사용한다.
- validation target으로 학습 row weight, threshold, normalization을 만들지 않는다.
- 최종 test 모델 weight는 전체 available train target으로 계산한다.
- test feature에 target-dependent 값이 남지 않았는지 feature schema로 차단한다.

Phase 0 실행 결과: `PASS`

- 고정 schema: `rolling_3fold_v3_frozen`
- expected OOF rows: `48,265`
- legacy 6개 후보 OOF key 일치: `PASS`
- feature hardening checks: `PASS`
- 기본 Huber `alpha=0.9`는 capacity-factor 스케일에서 L2와 동일 prediction을 생성했다.
- corrected Huber `alpha=0.20`은 L2와 최대 `0.123515` 차이를 생성해 objective 전달 경로가 정상임을 확인했다.
- 기존 default Huber artifact는 diversity 후보에서 제외한다.

Phase 0 산출물:

- `reports/analysis_runs/gbdt_v3_integrity_objective_audit.csv`
- `reports/analysis_runs/gbdt_v3_integrity_legacy_protocol.csv`
- `reports/analysis_runs/gbdt_v3_integrity_fold_plan.csv`
- `reports/gbdt_v3_integrity_audit_report_ko.md`

## Phase 0.5. Spatial full backbone gate

목표:

- Spatial full을 모든 성능 경쟁 후보의 backbone으로 고정해도 되는지 동일 조건에서 확인한다.

검정 조건:

- generation weight `alpha=1.85`
- 동일 `rolling_3fold_v3_frozen`
- LightGBM: full, hardened, spatial core, GFS+disagreement
- CatBoost: full, hardened
- XGBoost: full, hardened

실행 결과: `PASS`

| candidate | mean score | robust score | mean MAE |
|---|---:|---:|---:|
| `xgb_spatial_full_genw_a185_v3` | 0.599613 | 0.584092 | 2178.53 |
| `xgb_spatial_full_hardened_genw_a185_v3` | 0.598464 | 0.583662 | 2173.80 |
| `lgb_spatial_full_hardened_genw_a185_v3` | 0.597793 | 0.582498 | 2153.78 |
| `lgb_spatial_full_genw_a185_v3` | 0.596896 | 0.582075 | 2156.68 |
| `lgb_spatial_core_genw_a185_v3` | 0.593842 | 0.580737 | 2198.55 |
| `lgb_gfs_plus_disagreement_genw_a185_v3` | 0.594296 | 0.579351 | 2172.52 |
| `cat_spatial_full_genw_a185_v3` | 0.591693 | 0.576860 | 2105.78 |
| `cat_spatial_full_hardened_genw_a185_v3` | 0.589866 | 0.575485 | 2109.71 |

산출물:

- `reports/analysis_runs/gbdt_v3_backbone_gate_summary.csv`
- `reports/analysis_runs/gbdt_v3_backbone_gate_target_robust.csv`
- `reports/analysis_runs/gbdt_v3_backbone_gate_decisions.csv`
- `reports/gbdt_v3_backbone_gate_report_ko.md`
- 8개 candidate의 OOF/model/submit artifact

## Phase 1. Sample weighting 최적화

검정으로 확정한 Spatial full backbone은 유지하고 sample weight만 바꾼다. LightGBM은 `spatial_full_hardened`, CatBoost/XGBoost는 기본 `spatial_full`을 사용한다. feature와 hyperparameter를 동시에 바꾸지 않는다.

### 1.1 Generation weight 함수 일반화

v3 기본 함수:

```text
cf = clip(actual / capacity, 0, 1)
raw_weight = 1 + alpha * cf
weight = raw_weight / mean(raw_weight on fold train)
```

현재 v2의 `0.35 + 0.65 * cf`는 전체 scale을 제외하면 대략 `alpha=1.857`과 같다.

LightGBM 1차 sweep:

```text
alpha = 0.50, 1.00, 1.50, 1.85, 2.25
```

최고 alpha 주변 정밀 sweep:

```text
best_alpha - 0.25
best_alpha
best_alpha + 0.25
```

정밀 sweep은 coarse best가 v2 generation-weighted robust score를 유지하거나 개선할 때만 수행한다.

run id 예시:

- `lgb_spatial_l1_genw_a050_v3`
- `lgb_spatial_l1_genw_a150_v3`
- `lgb_spatial_l1_genw_a185_v3`

### 1.2 Official-focus sweep

평가 제외 구간의 weight를 `beta`, 평가 대상 구간의 weight를 `1.0`으로 둔다.

```text
beta = 0.10, 0.25, 0.50
```

LightGBM에서만 먼저 실행한다. v2 official-focus보다 개선이 없으면 다른 family로 확장하지 않는다.

### 1.3 Mixed weighting

Generation weight와 official-focus weight를 곱한 뒤 fold-train 평균으로 정규화한다.

```text
mixed_weight = normalize(generation_weight(alpha) * official_focus_weight(beta))
```

실험 수를 제한하기 위해 다음 세 조합만 먼저 본다.

- best generation alpha + `beta=0.50`
- best generation alpha + `beta=0.25`
- second-best generation alpha + `beta=0.50`

### 1.4 CatBoost/XGBoost 이식

LightGBM에서 확인한 best alpha만 그대로 복사하지 않고 family별로 아래 coarse sweep을 수행한다.

```text
alpha = 1.00, 1.50, 1.85, 2.25
```

backbone:

| family | 기본 backbone |
|---|---|
| LightGBM | `spatial_full_hardened`, L1 |
| CatBoost | `spatial_full`, MAE |
| XGBoost | `spatial_full`, absolute error |

CatBoost/XGBoost도 validation eval weight 전달 방식을 명시적으로 기록한다. weighted early stopping과 unweighted official metric을 혼동하지 않는다.

### 1.5 Prediction distribution guard

각 alpha마다 v2 anchor 대비 아래 변화를 기록한다.

- test 총예측량
- target별 평균 capacity factor
- P95/P99
- capacity의 95% 이상 예측 비율
- 월별 평균 예측량
- validation bias

test 총예측량이 anchor 대비 5% 이상 이동하면 자동 탈락시키지는 않되 경고로 표시한다. score 개선이 특정 fold의 과대예측에서만 나온 후보는 Phase 3 pool에 넣지 않는다.

Phase 1 완료 기준:

- 세 family마다 best generation alpha가 하나씩 결정된다.
- LightGBM generation/official/mixed 후보의 역할 차이가 1-nMAE와 FiCR로 정리된다.
- family별 best 후보가 동일 rolling OOF key로 저장된다.

Phase 1 산출물:

- `reports/analysis_runs/gbdt_v3_weight_sweep_summary.csv`
- `reports/analysis_runs/gbdt_v3_weight_distribution_audit.csv`
- `reports/gbdt_v3_weight_sweep_report_ko.md`
- family별 best weighted candidate와 submit 파일

Phase 1 실행 결과: `PASS`

- 모든 후보의 OOF row 수는 `48,265`이며 frozen fold/OOF fingerprint가 일치했다.
- generation weight의 family별 best alpha는 LightGBM, CatBoost, XGBoost 모두 `2.25`였다.
- LightGBM generation best `lgb_spatial_l1_genw_a225_v3`는 mean `0.598971`, robust `0.584065`다.
- LightGBM coarse best가 v2 generation anchor robust `0.584187`보다 `0.000122` 낮아 사전 규칙에 따라 fine sweep은 실행하지 않았다.
- CatBoost generation best `cat_spatial_mae_genw_a225_v3`는 mean `0.603321`, robust `0.588033`으로 Phase 1 전체 최고다.
- XGBoost generation best `xgb_spatial_abs_genw_a225_v3`는 mean `0.600184`, robust `0.585354`다.
- LightGBM official-focus best는 `beta=0.10`이며 mean `0.596404`, robust `0.580879`다. beta가 커질수록 전체 MAE는 낮아졌지만 official robust score는 하락했다.
- LightGBM mixed best `lgb_spatial_l1_mixed_a225_b025_v3`는 mean `0.602053`, robust `0.586951`이지만 alpha=1.85 anchor 대비 test 총예측량이 `+6.60%` 이동해 distribution warning을 유지한다.
- 분포 경고가 없는 LightGBM mixed best는 `lgb_spatial_l1_mixed_a225_b050_v3`이며 mean `0.600858`, robust `0.585275`다.
- 기존 CatBoost alpha=1.85 backbone artifact는 validation eval weight를 실제로 전달하지 않은 것이 확인돼 Phase 1에서는 새 run id로 alpha 네 개를 동일 weighted `Pool` 경로에서 재학습했다.
- 원격 학습 후보는 config에 Python/library/GPU 환경을 그대로 기록했고, family 내부 alpha 비교는 동일 원격 환경에서 수행했다.

Phase 1 산출물:

- `reports/analysis_runs/gbdt_v3_weight_sweep_summary.csv`
- `reports/analysis_runs/gbdt_v3_weight_distribution_audit.csv`
- `reports/analysis_runs/gbdt_v3_weight_sweep_target_robust.csv`
- `reports/analysis_runs/gbdt_v3_weight_sweep_fold_metrics.csv`
- `reports/analysis_runs/gbdt_v3_weight_sweep.json`
- `reports/gbdt_v3_weight_sweep_report_ko.md`
- 19개 candidate의 OOF/config/submit artifact와 family별 best model artifact

## Phase 2. Group 3 특화

### 2.1 Target별 family backbone 조합

기존 결과의 반복 신호를 반영해 target별 기본 조합을 검증한다.

| family | Group 1 | Group 2 | Group 3 |
|---|---|---|---|
| LightGBM | full/basic과 hardened 재비교 | Spatial full hardened + best global weight | Spatial full hardened + G3 regularization/weight sweep |
| CatBoost | Spatial full hardened + best weight | Spatial full + best weight | Spatial full + G3 weight sweep |
| XGBoost | Spatial full hardened + best weight | Spatial full + best weight | Spatial full + G3 weight sweep |

target별 기존 artifact를 재사용할 때도 config/fold/feature fingerprint가 일치해야 한다. G1/G2가 같은 설정이면 재학습하지 않고 target artifact를 조합할 수 있게 저장 구조를 분리한다.

### 2.2 Group 3 generation-weight strength

각 family의 global best alpha를 기준으로 Group 3만 다음을 비교한다.

```text
alpha_g3 = best_alpha - 0.50
alpha_g3 = best_alpha
alpha_g3 = best_alpha + 0.50
```

LightGBM은 아래 작은 regularization grid를 함께 비교하되 전수 조합은 하지 않는다.

```text
profile A: current G3 default
profile B: current g3_stronger
profile C: B에서 reg_lambda만 한 단계 강화
```

CatBoost/XGBoost는 기존 Hardened가 G3에서 개선된 신호를 우선 사용하고, depth/max_depth를 넓게 탐색하지 않는다.

### 2.3 Stopped probability 통합

v2 stopped classifier는 세 그룹 모두 gate를 통과했다. 이를 발전량 feature로 넣을 때 classifier의 in-sample probability를 사용하면 안 된다.

구현:

1. 발전량 outer fold마다 outer-train 이전 기간의 SCADA/NWP overlap만 사용한다.
2. outer-train row용 `p_stopped`는 시간 순서 inner cross-fitting으로 생성한다.
3. outer-valid row는 outer-train으로 학습한 classifier가 예측한다.
4. test probability는 사용 가능한 전체 overlap 기간으로 학습한 classifier가 예측한다.
5. probability calibration은 train 내부에서만 수행하고 Brier score가 개선될 때만 적용한다.

power candidate:

- `lgb_spatial_l1_genw_stopped_v3`
- 효과가 확인되면 `cat_spatial_mae_genw_stopped_v3`
- 효과가 확인되면 `xgb_spatial_abs_genw_stopped_v3`

승격 gate:

- 전체 robust score `+0.0005` 이상 또는 Group 3 robust score `+0.001` 이상
- 다른 target robust score 악화 `0.001` 이내
- stopped probability 자체의 ROC-AUC, PR-AUC, Brier score를 report에 유지

### 2.4 Cutout classifier 재설계는 조건부

v2 cutout gate는 유효 fold가 없어 실패했다. v3 핵심 경로에서는 강제로 통합하지 않는다.

재시도 조건:

- label을 `SCADA 고풍속 + 실제 저출력`으로 재정의했을 때 각 outer fold의 positive가 최소 50개 이상
- 최소 2개 fold에서 ROC-AUC와 PR-AUC 계산 가능
- class prevalence 대비 AP lift가 2 이상

조건을 만족하지 않으면 `p_cutout`은 v3 모델에서 제외하고 보류 결과만 기록한다.

Phase 2 완료 기준:

- 세 family의 target별 최적 backbone/weight가 결정된다.
- stopped probability의 발전량 score 기여 여부가 OOF로 결정된다.
- Group 3 개선이 다른 그룹 artifact 재학습 없이 재현 가능하게 저장된다.

Phase 2 산출물:

- `reports/analysis_runs/gbdt_v3_group3_summary.csv`
- `reports/analysis_runs/gbdt_v3_stopped_power_gate.csv`
- `reports/gbdt_v3_group3_report_ko.md`
- target별 best candidate artifact

### Phase 2 실행 결과: COMPLETE — stopped gate SKIP

2026-07-13에 사전 선언한 11개 target-only 후보를 모두 학습했다. 모든 artifact는 `rolling_3fold_v3_frozen`, 전체 OOF fingerprint `25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100`, target별 3개 fold, 중복 없는 key, finite prediction과 strict self-signature를 통과했다. 세 family를 target별로 조합한 OOF는 각각 `48,265`행이다.

| family | Group 1 source | Group 2 source | Group 3 source | composed robust | anchor 대비 |
|---|---|---|---|---:|---:|
| CatBoost | `cat_g1_hardened_genw_a225_v3` | `cat_spatial_mae_genw_a225_v3` | `cat_g3_genw_a275_v3` | 0.590872 | +0.002839 |
| XGBoost | `xgb_spatial_abs_genw_a225_v3` | `xgb_spatial_abs_genw_a225_v3` | `xgb_g3_genw_a275_v3` | 0.586522 | +0.001168 |
| LightGBM | `lgb_spatial_l1_genw_a225_v3` | `lgb_spatial_l1_genw_a225_v3` | `lgb_spatial_l1_genw_a225_v3` | 0.584065 | +0.000000 |

- CatBoost는 Group 1 hardened를 선택했고 Group 3에서 alpha `2.75`를 선택했다.
- XGBoost는 Group 1/2 anchor를 유지하고 Group 3에서 alpha `2.75`를 선택했다.
- LightGBM의 최고 신규 Group 3 후보는 `lgb_g3_stronger_lambda_genw_a225_v3`(robust `0.558857`)였지만 anchor Group 3 `0.559139`보다 낮아 전 target anchor를 유지했다.

`p_stopped`는 9개 outer-valid metric row와 36개 classifier fit interval로 생성했다. 모든 interval에서 `train_end < predict_start`를 확인했고, 248,900개 probability row는 `[0, 1]` 범위이며 NaN이 없다. 평균 ROC-AUC는 `0.803186`, Average Precision은 `0.268816`, Brier score는 `0.028717`이다. 시간순 inner 검증에서 Brier 개선 근거가 없어 calibration은 적용하지 않았다.

LightGBM stopped power 후보의 전체 robust는 `0.584065 -> 0.584193`(Δ `+0.000128`)이고 Group 3 robust는 `0.559139 -> 0.556140`(Δ `-0.003000`)이다. 다른 target은 Group 1 `+0.001283`, Group 2 `+0.002619`로 guard를 통과했지만, 전체 `+0.0005` 또는 Group 3 `+0.001` 승격 gate를 넘지 못했다. 따라서 LightGBM stopped는 `FAIL`, CatBoost/XGBoost stopped는 사전 규칙대로 `SKIP`이다.

cutout은 v2 audit에서 유효 fold가 0개였고 각 outer fold positive 50개, 유효 fold 2개, AP lift 2 조건을 만족하지 못했다. `p_cutout`은 Phase 2 모델에서 `EXCLUDED`로 기록했다. Phase 3~4는 아직 실행하지 않았다.

## Phase 3. Official-score 진단과 최종 ensemble

### 3.1 Official-scored Top Error

`actual >= 0.1 * capacity` row만 대상으로 target별 Top 20 error를 저장한다. 전체 row Top Error는 별도 참고 표로 유지한다.

### 3.2 FiCR failure 분석

각 row를 다음으로 분류한다.

```text
success_4 = error_rate <= 0.06
success_3 = 0.06 < error_rate <= 0.08
failure = error_rate > 0.08
not_scored = actual < 0.10 * capacity
```

분류별 월, 시간, actual CF, 예측 CF, 풍속, disagreement, target 분포를 비교한다.

### 3.3 Model win/loss 분석

상위 후보 쌍마다 다음을 계산한다.

```text
delta_abs_error = abs_error_A - abs_error_B
```

target, month, hour, actual CF bin, GFS wind bin, disagreement bin별 승률과 평균 개선량을 저장한다. 특정 조건의 승패가 최소 2개 fold에서 같은 방향일 때만 conditional expert 근거로 사용한다.

### 3.4 Residual correlation과 pair blend gain

각 target에서 다음을 계산한다.

- prediction correlation
- residual Pearson correlation
- residual Spearman correlation
- 0.05 단위 pair blend 최고 score

두 후보의 residual correlation이 `0.98` 이상이고 pair blend gain이 `0.0005` 미만이면 robust score가 낮은 후보를 제거한다.

### 3.5 Oracle upper bound

동일 OOF row에서 후보 중 실제값과 가장 가까운 prediction을 선택한 oracle score를 계산한다.

- 전체 oracle score
- target별 oracle score
- month별 oracle score
- family 내부 oracle과 family 간 oracle

최고 단일 후보 대비 oracle gain이 `0.005` 미만이면 복잡한 conditional ensemble은 중단한다.

### 3.6 Prediction spread 기반 uncertainty

상위 후보의 prediction으로 다음을 만든다.

```text
pred_std
pred_range
family_mean_spread
```

이 값과 official-row abs error/FiCR failure의 Spearman correlation, 상위 spread decile의 error lift를 계산한다. spread가 큰 구간에서 오차가 반복적으로 커질 때만 Phase 4 입력으로 사용한다.

### 3.7 Ensemble 후보 pool

기본 pool은 다음처럼 제한한다.

- Spatial full 기반 LightGBM best generation-weighted
- Spatial full 기반 LightGBM best official 또는 mixed weight
- Spatial full 기반 LightGBM G3-specialized target artifact
- Spatial full hardened 기반 CatBoost best weighted
- Spatial full 기반 XGBoost best weighted와 target별 schema artifact
- Spatial full 기반 Huber/L2/RMSE 계열 중 diversity gate를 통과한 최대 1개
- Spatial full + stopped probability 후보가 gate를 통과한 경우 최대 1개

high-wind, disagreement 독립 전체 모델은 단독 score가 낮다는 이유만으로 넣지 않는다. residual diversity와 pair gain을 통과할 때만 최대 1개를 유지한다.

### 3.8 Constrained target별 weight 탐색

제약:

```text
weight >= 0
sum(weight) = 1
한 target의 non-zero candidate <= 5
single candidate weight <= 0.70
single family total weight <= 0.85
```

탐색 순서:

1. 0.10 단위 coarse simplex
2. 상위 10개 조합을 0.05 단위로 refinement
3. refinement gain이 최소 2개 fold에서 같은 방향일 때만 채택

목적함수:

```text
ensemble_objective
= mean(fold official score)
- 0.3 * std(fold official score)
- 0.1 * max(0, worst_target_drop)
```

단일 OOF 전체 score만 최대화하지 않는다.

### 3.9 v2와 공정 비교

`gbdt_weighted_ensemble_v2_insight`를 동일한 v3 OOF key로 다시 정렬해 아래를 비교한다.

- mean score와 robust score
- target별 score
- fold별 score
- 1-nMAE와 FiCR
- prediction bias와 test 총예측량
- 월별/시간대별 승패

v3 승격 기준:

- v2 대비 robust score `+0.001` 이상, 또는
- mean score `+0.0015` 이상이면서 worst target drop `0.001` 이내

기준을 통과하지 못하면 v3 제출 파일은 만들 수 있어도 권장 제출은 v2로 유지한다.

## Phase 4. Conditional correction gate

Phase 4는 필수 모델 증식 단계가 아니다. Phase 3 진단이 조건부 선택의 가치가 있음을 보여줄 때만 실행한다.

실행 조건:

- oracle gain `0.005` 이상
- 동일 condition에서 특정 후보의 win rate가 최소 2개 fold에서 55% 이상
- condition의 official-eval row가 fold마다 최소 200개 이상

검토 condition:

- Group 3 + disagreement 상위 decile
- Group 3 + low-wind
- high-wind risk
- prediction spread 상위 decile

허용 방식:

1. 기존 ensemble weight를 condition에서 최대 0.15만 이동한다.
2. residual corrector를 쓰면 correction을 capacity의 10% 이내로 제한한다.
3. correction shrinkage는 `0.10`, `0.25`, `0.50`만 비교한다.
4. outer OOF 밖의 actual을 사용해 condition이나 weight를 만들지 않는다.

중단 기준:

- 한 fold에서만 개선
- 전체 robust score 개선 `0.0005` 미만
- worst target drop `0.001` 초과
- test prediction distribution이 base ensemble 대비 비정상적으로 이동

조건을 통과하지 못하면 Phase 4는 `검증 후 미적용`으로 완료 처리한다.

## 6. 최종 구현 파일 계획

신규 또는 분리 권장 파일:

| 파일 | 역할 |
|---|---|
| `validation_gbdt_v3.py` | 고정 fold와 OOF fingerprint |
| `train_gbdt_candidates_v3.py` | parameterized weight와 v3 candidate 학습 |
| `weights_gbdt_v3.py` | generation/official/mixed weight 함수 |
| `audit_gbdt_v3.py` | config, hash, leakage, schema 감사 |
| `analyze_gbdt_oof_v3.py` | FiCR, win/loss, correlation, oracle, spread 분석 |
| `train_gbdt_weighted_ensemble_v3.py` | constrained target별 ensemble |
| `train_gbdt_conditional_v3.py` | Phase 4 gate 통과 시만 조건부 보정 |

기존 `features_gbdt_v2.py`의 Spatial full feature를 공통 backbone으로 사용한다. 검정 결과에 따라 LightGBM은 hardened schema, CatBoost/XGBoost는 기본 schema를 전역 기본값으로 사용한다. Phase 1에서 feature 변경과 weighting 변경을 섞지 않기 위해 v3 feature builder를 새로 확장하지 않는다. stopped probability를 추가할 때만 Spatial full 위에 feature join 계층을 별도 모듈로 둔다.

## 7. Dashboard와 report 계획

v3 dashboard에는 다음 analysis run을 등록한다.

1. `gbdt_v3_integrity_audit`
2. `gbdt_v3_weight_sweep`
3. `gbdt_v3_group3_analysis`
4. `gbdt_v3_ensemble_diagnostics`
5. `gbdt_weighted_ensemble_v3`

최종 model report의 Summary 위에는 다음을 표시한다.

- 실제 candidate와 target별 weight
- family/objective/feature/weight policy
- fold schema와 OOF fingerprint
- v2 대비 score 변화
- v2 대비 test 총예측량 변화
- stopped/conditional feature 채택 또는 탈락 이유

report는 한국어 markdown 하나만 생성한다.

## 8. 최종 산출물

필수:

- `open/gbdt_weighted_ensemble_v3_submit.csv`
- `open/gbdt_weighted_ensemble_v3_models/ensemble_weights.csv`
- `open/gbdt_weighted_ensemble_v3_models/oof_predictions.csv`
- `open/gbdt_weighted_ensemble_v3_models/fold_metrics.csv`
- `open/gbdt_weighted_ensemble_v3_models/candidate_manifest.json`
- `reports/gbdt_weighted_ensemble_v3_report_ko.md`
- `reports/analysis_runs/gbdt_v3_ensemble_diagnostics_*`
- dashboard run 등록

제출 파일 검증:

- shape `(8760, 5)`
- `forecast_id`, `forecast_kst_dtm` 순서가 sample submission과 완전 일치
- target NaN 0
- target 음수 0
- group 1/2는 21,600 이하, group 3는 현재 정책대로 21,000 이하
- 날짜 범위 `2025-01-01 01:00:00` ~ `2026-01-01 00:00:00`

## 9. 완료 정의

v3는 단순히 제출 CSV가 생성됐을 때가 아니라 아래가 모두 끝났을 때 완료다.

- Phase 0 integrity audit 통과
- Huber/L2 artifact 충돌 원인 확인 또는 두 후보 제외 결정
- LightGBM/CatBoost/XGBoost generation weighting 비교 완료
- Group 3 target-specific 후보 비교 완료
- stopped probability power-model gate 결과 기록
- official-scored error, FiCR failure, win/loss, residual correlation, oracle, spread 분석 완료
- constrained OOF ensemble 생성
- v2와 동일 key 기준 비교 완료
- 제출 파일 검증 완료
- 한국어 report와 dashboard 반영 완료

Phase 4 조건부 correction은 gate가 실패하면 미적용 상태로도 v3 완료가 가능하다. 중요한 것은 조건부 보정을 억지로 넣는 것이 아니라, 적용 또는 제외 결정이 rolling OOF 근거로 남는 것이다.

### Phase 3~4 실행 결과: COMPLETE

2026-07-13에 Phase 3 진단, constrained target별 ensemble, v2 비교, Phase 4 조건부 weight shift gate, 제출 파일과 dashboard 생성을 모두 실행했다. 모든 입력은 `rolling_3fold_v3_frozen`, OOF `48,265`행, fingerprint `25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100`으로 재검증했다.

최종 optimizer pool은 아래 네 후보로 고정됐다. 진단 전용 네 후보는 상위 base와의 residual Pearson correlation이 `0.934247~0.938116`으로 다양성 조건은 충족했지만 best pair gain이 모두 `0.000000`이라 `0.0005` gate를 통과하지 못했다. 신뢰할 수 있는 full-OOF Huber/L2/RMSE artifact는 없어 objective diversity는 `unavailable`로 유지했고, `p_stopped`와 `p_cutout`도 Phase 2 결정대로 제외했다.

- `cat_group3_target_composed_v3`
- `xgb_group3_target_composed_v3`
- `lgb_group3_target_composed_v3`
- `lgb_spatial_l1_mixed_a225_b025_v3`

선택한 target별 weight는 다음과 같다.

| target | CatBoost composed | XGBoost composed | LightGBM composed | LightGBM mixed |
|---|---:|---:|---:|---:|
| Group 1 | 0.70 | 0.10 | 0.00 | 0.20 |
| Group 2 | 0.25 | 0.25 | 0.00 | 0.50 |
| Group 3 | 0.60 | 0.35 | 0.00 | 0.05 |

최종 9-fold mean score는 `0.6040732141`, robust score와 penalty 적용 objective는 모두 `0.5926545179`다. target robust는 Group 1 `0.5862441628`, Group 2 `0.6441017257`, Group 3 `0.5639486879`다. 동일 key로 재정렬한 v2는 mean `0.5957546419`, robust `0.5840399621`이며, v3 delta는 각각 `+0.0083185722`, `+0.0086145559`다. v2 대비 가장 불리한 target delta도 `+0.0059738355`라 target drop penalty는 `0`이다. test 총예측량 변화는 v2 대비 `+4.818045%`로 5% guard 안이다. 따라서 승격 결정은 `PROMOTE_V3`다.

전체 8개 진단 후보의 OOF oracle은 score `0.6942916458`, 최고 단일 후보 `cat_group3_target_composed_v3`의 `0.5908723807` 대비 gain `+0.1034192651`로 Phase 4 실행 기준 `0.005`를 통과했다. 조건별 expert gate 결과는 아래와 같다.

| condition | 전체 방향 | eligible 방향 | 결정 근거 |
|---|---:|---:|---|
| Group 3 + disagreement 상위 decile | 56 | 18 | fold별 official row `386~432`; 일부 방향이 2개 이상 fold에서 win rate 55% 통과 |
| Group 3 + low-wind | 56 | 0 | 모든 방향이 fold별 official row 최소 200 조건 실패 |
| high-wind risk | 56 | 0 | 모든 방향이 fold별 official row 최소 200 조건 실패 |
| prediction spread 상위 decile | 56 | 20 | 일부 방향이 row/win-rate gate 통과 |

최종 pool 안에서 gate를 통과한 5개 expert 방향에 대해 weight 이동 `0.05`, `0.10`, `0.15`의 15개 조합을 검증했다. 통과 조합은 `0`개다. 가장 큰 robust gain은 prediction-spread 조건에서 XGBoost로 `0.05` 이동한 `+0.0000168516`으로, 필수 `+0.0005`에 못 미쳤다. 일부 조합은 weight 제약, 적용 가능한 OOF row, 또는 2-fold 개선 조건도 실패했다. 따라서 Phase 4는 base OOF/submission을 변경하지 않은 `VERIFIED_NOT_APPLIED`로 완료했다. 최종 conditional gain, 적용 fold 수, worst target drop, test 총이동은 모두 `0`이다.

제출 파일 `open/gbdt_weighted_ensemble_v3_submit.csv`는 `(8760, 5)`이며 sample key와 순서가 완전히 일치한다. 날짜 범위는 `2025-01-01 01:00:00`~`2026-01-01 00:00:00`, finite/비음수/capacity 검사는 모두 통과했다. target별 총예측량은 Group 1 `68,789,067.6195 kWh`, Group 2 `74,497,033.2281 kWh`, Group 3 `60,533,441.7771 kWh`다. 한국어 최종 report와 `gbdt_v3_ensemble_diagnostics`, `gbdt_weighted_ensemble_v3` 두 dashboard run도 생성·등록했다.

완료 정의의 Phase 0 integrity/objective 결정, Phase 1 세 family weighting 비교, Phase 2 Group 3/stopped gate, Phase 3 official Top Error·FiCR·win/loss·residual correlation·oracle·spread 분석, constrained OOF ensemble, 동일-key v2 비교, 제출 검증, 한국어 report/dashboard 반영이 모두 산출물과 검증 결과로 확인됐다.

## 10. 예상 우선순위와 기대효과

| 우선순위 | 작업 | 기대효과 |
|---:|---|---|
| 1 | artifact/validation/report 신뢰성 고정 | 잘못된 후보 비교와 cache 재사용 차단 |
| 2 | generation weight family별 sweep | 현재 관측된 가장 큰 개선 요인 재현 및 안정화 |
| 3 | Group 3 전용 weight/regularization | 반복적으로 약한 Group 3 개선 |
| 4 | official/FICR 중심 OOF 분석 | 실제 대회 점수와 모델 선택 정렬 |
| 5 | residual 기반 candidate pruning | 중복 후보와 ensemble 과적합 감소 |
| 6 | stopped probability | 기상만으로 설명되지 않는 운전 상태의 제한적 보조 신호 |
| 7 | conditional correction | 명확한 OOF 근거가 있을 때만 추가 개선 |

가장 기대값이 높은 경로는 `Spatial full 공통 backbone + family별 generation weighting + Group 3 특화 + 단순한 constrained ensemble`이다. high-wind와 disagreement는 Spatial full을 대체하지 않고, Phase 3 진단에서 반복적인 조건부 이득이 확인될 때만 Spatial full 예측 위의 작은 보정 신호로 사용한다.
