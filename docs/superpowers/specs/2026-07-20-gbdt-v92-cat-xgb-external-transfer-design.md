# GBDT V9.2 G1 CatBoost·XGBoost External/MOS Transfer Design

작성일: 2026-07-20

상태: 사용자 수정 방향 승인 완료, 구현 전

Primary target: `kpx_group_1`

기준선:

- Full portfolio: `gbdt_weighted_ensemble_v3`
- CatBoost G1 component: `cat_g1_hardened_genw_a225_v3`
- XGBoost G1 component: `xgb_spatial_abs_genw_a225_v3`
- External interaction package: V9 C5 `v9_lgb_full_interaction`
- External interaction + MOS package: V9 C6 `v9_lgb_full_mos`
- OOF schema: `rolling_3fold_v3_frozen`

## 1. 결정과 목표

V9.2는 G1에서 LightGBM에 효과가 확인된 cutoff-safe multi-NWP interaction과 MOS 패키지가 CatBoost와 XGBoost에도 이전되는지 검증한다. 모델 family별 기존 G1 hyperparameter, native feature backbone, objective, sample-weight policy와 portfolio weight는 고정한다.

최근 G1 MOS audit의 portfolio 증분은 다음과 같다.

| Fold | C6-like − C5 Total | 1-nMAE | FiCR |
|---|---:|---:|---:|
| F1 | +0.002366 | -0.000049 | +0.004781 |
| F2 | +0.000115 | -0.000262 | +0.000492 |
| F3 | +0.007801 | +0.000794 | +0.014809 |

MOS 증분은 3/3 fold에서 Total과 FiCR이 양수였지만, C5 interaction까지 포함한 C6-like package의 V3 대비 F1 Total은 `-0.000790`이었다. 따라서 V9.2는 MOS 증분과 full-package deployment 효과를 분리한다.

```text
Interaction effect = C5 family model - native replay
MOS effect         = C6 family model - C5 family model
Full package       = C6 family model - native replay
```

최종 성공 기준은 standalone 개선이 아니라 G1의 CatBoost 또는 XGBoost slot을 제한적으로 교체했을 때 forward-held-out 전체 official score와 FiCR이 개선되는 것이다. 다만 보고서는 `family transferability`와 `deployment value`를 분리한다. 전자는 standalone C5/C6 component delta로 feature 활용 능력을 비교하고, 후자는 Cat `0.70`, XGB `0.10`의 frozen slot weight를 적용한 portfolio delta로 실제 배포 가치를 비교한다. Slot weight가 7배 다르므로 두 값을 서로의 대리 지표로 해석하지 않는다.

## 2. 범위와 제외 범위

### 2.1 Primary scope

- Target: G1 only
- Family: CatBoost, XGBoost
- Package: native, C5 interaction, C6 interaction+MOS
- Slot intervention: 한 family만 변경
- Lambda: `{0.25, 0.50, 1.00}`

### 2.2 V9.2에서 제외

- G2 external transfer: C5 F2와 `g2_2023_12` FiCR 악화 때문에 별도 lineage로 분리
- G3 C6 transfer: G3 MOS F3 증분이 Total `-0.000613`, FiCR `-0.001265`이므로 제외
- G3 C5 transfer: 유망하지만 G1 family transfer와 동시에 선택하지 않고 후속 버전으로 분리. V9.1에서 fold 안정성이 가장 좋았던 G3 C5 interaction은 V9.3 queue에 유지한다.
- Cat+XGB 동시 교체
- Hyperparameter, alpha, objective, backbone 또는 family weight 탐색
- Learned gate, conditional mixture, residual target
- KMA provenance 승인 전 submission 생성

G2와 G3 prediction은 V3와 byte-for-byte 동일하게 유지한다.

## 3. 고정된 G1 native contract

| Family | Native source run | Feature backbone | Objective | Weight policy | Portfolio weight |
|---|---|---|---|---|---:|
| CatBoost | `cat_g1_hardened_genw_a225_v3` | `spatial_full_hardened` | `MAE` | generation `alpha=2.25` | 0.70 |
| XGBoost | `xgb_spatial_abs_genw_a225_v3` | `spatial_full` | `reg:absoluteerror` | generation `alpha=2.25` | 0.10 |

Tree 수, learning rate, depth/leaves, regularization, early stopping, validation weight, random seed, clipping, feature dtype와 order는 signed incumbent artifact/config에서 읽는다. Run ID가 family와 package를 결정하며 임의 override를 허용하지 않는다.

코드·config를 읽는 `checkout_root`와 대용량 OOF/model을 읽는 `data_root`를 분리한다. 기본 `data_root`는 `/config/workspace/SeaWind`이며, worktree에서 실행해도 signed artifact는 logical role, expected basename과 SHA-256으로 해석한다. 동일 hash 복사본이 여러 개면 canonical `data_root`를 우선하고 모든 위치를 audit에 남긴다. 같은 logical role에 서로 다른 hash가 발견되거나 expected hash가 없으면 학습 전에 차단한다.

## 4. 이전할 feature package

Family native columns 뒤에 V9 external segment만 붙인다. LightGBM native segment는 CatBoost/XGBoost에 강제하지 않는다.

| Package | KMA | GEFS | Interaction | MOS | Added total |
|---|---:|---:|---:|---:|---:|
| Native | 0 | 0 | 0 | 0 | 0 |
| C5 | 67 | 48 | 27 | 0 | 142 |
| C6 | 67 | 48 | 27 | 6 | 148 |

G1에는 ECMWF를 추가하지 않는다. Source scope, dtype와 order는 다음 V9 contract를 기준으로 고정한다.

- source allowlist hash: `75764f15ec3ddb83a8626560c1ea30d1107777b200ddec5879e7f6f4a9f83381`
- final schema hash: `0b3dee660dd2b321db829dc274e516252ad1e2d6bcb32c1cd08217eb6323a548`
- MOS contract hash: `945a59206cbf110ea44d43e2366c61a3b073e0b2f45f71ec899855f7e86cc6a6`

## 5. MOS feature-store와 chronology

MOS 여섯 열은 세 그룹의 fold-safe SCADA 풍속 예측값과 missing flag다. CatBoost와 XGBoost가 동일한 MOS feature-store를 공유하며 family별로 다시 만들지 않는다.

| G1 consumer fold | G1 MOS | G2 MOS | G3 MOS |
|---|---|---|---|
| G12-F1 | G12-F1 history | G12-F1 history | unavailable: prediction NaN, missing=1 |
| G12-F2 | G12-F2 history | G12-F2 history | G3-F1 history |
| G12-F3 | signed V9 C6 F3 lineage | signed V9 C6 F3 lineage | signed V9 C6 F3 lineage |

Phase 0은 다음 두 경로 중 하나만 선택한다.

```text
CACHE_REUSE:
    V9.1 G1 MOS audit ledger와 structural identity exact match
    신규 MOS fit = 0

REBUILD:
    동일 source map과 contract로 MOS auxiliary 20 fits 실행
    생성된 feature-store hash를 동결
```

두 경로의 동일성 검사는 구조와 prediction value를 분리한다.

```text
Exact structural identity:
    schema hash
    ordered row-key hash
    missing-flag hash
    lineage/source-map hash

Numerical prediction parity:
    per fold and prediction column max absolute MOS delta <= 1e-5
    per fold and prediction column correlation >= 0.999999
    signed V9.1 MOS downstream per-fold and pooled
        Total/1-nMAE/FiCR absolute delta <= 1e-5
```

Prediction value hash exact는 Python, LightGBM, thread 수, BLAS/OpenMP와 serialization 환경 fingerprint까지 모두 exact match할 때만 추가로 요구한다. 그렇지 않으면 위 numerical parity가 binding이다. Cache가 없는데 fit 0을 주장하거나, F1 G3를 이후 history로 채우거나, family마다 다른 MOS values를 사용하면 integrity failure다.

Promotion 이후 test inference를 열 때는 세 source target별 full-history MOS 모델 3개를 별도 budget으로 fit한다. OOF MOS와 final MOS는 artifact role을 구분하고 test MOS는 train 전체까지만 사용한다.

## 6. Candidate catalog

점(`.`)은 run ID에 사용하지 않고 `v92`로 표기한다.

| ID | Run ID | Family | Package | 실행 조건 |
|---|---|---|---|---|
| R-CAT | `v92_cat_g1_native_replay` | CatBoost | Native | always |
| R-XGB | `v92_xgb_g1_native_replay` | XGBoost | Native | always |
| C5-CAT | `v92_cat_g1_c5_interaction` | CatBoost | C5 | Cat replay PASS |
| C6-CAT | `v92_cat_g1_c6_full_mos` | CatBoost | C6 | Cat replay PASS |
| C5-XGB | `v92_xgb_g1_c5_interaction` | XGBoost | C5 | XGB replay PASS |
| C6-XGB | `v92_xgb_g1_c6_full_mos` | XGBoost | C6 | XGB replay PASS |

Seed-137 catalog에는 다음 네 개의 conditional ID를 등록하지만 frozen F3 policy와 같은 ID 하나만 실행한다. 그 하나의 run ID 아래 F2와 F3 fit을 각각 기록한다.

- `v92_cat_g1_c5_interaction_seed137`
- `v92_cat_g1_c6_full_mos_seed137`
- `v92_xgb_g1_c5_interaction_seed137`
- `v92_xgb_g1_c6_full_mos_seed137`

Ledger identity는 `run_id + fold_id + seed`다. 따라서 같은 seed-137 run ID의 F2와 F3는 허용하지만, 같은 `run_id/fold_id/seed` 재실행과 다른 package의 seed run 추가 실행은 차단한다. Budget invariant는 `seed137 unique run_id <= 1`, `seed137 completed fits <= 2`로 각각 검사한다.

## 7. Replay gate와 causal delta

Replay는 다음 두 상태를 구분한다.

### 7.1 Exact replay

```text
OOF key exact
feature schema hash exact
training-row fingerprint exact
max absolute prediction delta / capacity <= 1e-9
official score absolute delta <= 1e-12
prediction volume absolute ratio delta <= 1e-12
clipping count exact
```

### 7.2 Compatibility replay

```text
prediction correlation >= 0.999
official score absolute delta <= 0.0005
mean absolute prediction delta / capacity <= 0.001
P99 absolute prediction delta / capacity <= 0.005
max absolute prediction delta / capacity <= 0.020
abs(prediction volume ratio - 1) <= 0.005
feature schema hash and training-row fingerprint exact
```

Compatibility replay에서는 causal delta와 deployment delta를 모두 평가한다.

```text
P_causal
  = P_v3 + lambda * w_family(G1) * (P_package - P_native_replay)

P_deployment
  = P_v3 + lambda * w_family(G1) * (P_package - P_signed_incumbent)
```

G2/G3는 두 식 모두 V3 prediction을 그대로 사용한다. Exact replay이면 두 식은 numerical tolerance 안에서 같아야 한다. Compatibility replay의 `0.0005` score tolerance는 promotion gain보다 클 수 있으므로 단순한 방향 일치만으로 진행하지 않는다. F1+F2 selection과 final F2+F3 promotion에서 최종 후보는 각각 해당 pooled rows로 다음 mandatory gate를 모두 통과해야 한다.

```text
causal pooled Total >= +0.0003
deployment pooled Total >= +0.0003
causal pooled FiCR >= 0
deployment pooled FiCR >= 0
abs(causal Total - deployment Total) <= 0.0003
abs(causal FiCR - deployment FiCR) <= 0.0006
```

실제 selection, promotion 및 terminal decision의 primary는 signed incumbent slot을 교체하는 deployment portfolio다. Causal portfolio는 feature package의 순수 효과와 compatibility guard를 제공한다.

## 8. Forward chronology

### 8.1 F1 discovery

Replay를 통과한 family의 C5와 C6를 모두 F1에서 학습한다. 각 family에 대해 C5, C6, C6−C5를 동일 lambda grid에서 평가한다.

Family별 F2 shared lambda는 각 lambda에서 `max(C5, C6)` deployment portfolio Total을 primary로 선택한다. Tie-break는 해당 best package의 deployment FiCR, C6−C5 FiCR, smaller effective portfolio movement, smaller lambda 순서다. 이때 family별 lambda 하나만 영구 동결하고 C5/C6 package는 아직 선택하지 않는다. F2에서는 C5와 C6 모두 같은 lambda를 사용하며 다른 lambda를 계산하거나 재선택하지 않는다.

### 8.2 F2 first validation

F1 opening gate를 통과한 family의 C5와 C6를 F2에서 학습한다. F1에서 동결한 shared lambda로만 selection metric을 계산한다. 다른 lambda는 descriptive artifact에도 생성하지 않는다. F2는 C5/C6 package 비교 evidence만 추가하며 lambda를 갱신할 권한이 없다.

### 8.3 F3 policy freeze

Pooled F1+F2 canonical rows에서 family와 package 하나를 선택한다. Lambda는 선택된 family의 F1 selection에서 그대로 복사해 `gbdt_v92_family_selection.json`에 hash로 고정하며 F1+F2에서 다시 고르지 않는다.

먼저 모든 mandatory gate를 적용하고 통과 후보만 다음 frozen tie-break로 정렬한다.

1. deployment pooled F1+F2 Total, larger
2. deployment pooled F1+F2 FiCR, larger
3. causal pooled F1+F2 Total, larger
4. worst G1 hard-cohort delta, larger
5. F1/F2 fold-stratified operational-day bootstrap deployment Total delta의 5th percentile, larger
6. effective portfolio movement `mean(abs(lambda * w_family * (P_package - P_signed_incumbent)) / capacity)`, smaller
7. C5 before C6
8. family catalog order: CatBoost before XGBoost

각 수치 비교는 contract의 `tie_atol=1e-12` 안에서 같을 때만 다음 tie-break로 이동한다. NaN은 gate failure이며 정렬값으로 허용하지 않는다. F3에서는 해당 policy 하나만 학습하고 accept/reject한다.

F3 결과로 family, C5/C6, lambda, feature, seed 또는 guard를 변경하지 않는다. 두 번째 후보는 `EXPLORATORY_NEXT_LINEAGE`로만 기록하며 동일 F3에서 비교하지 않는다.

Prequential F2+F3는 F3에 선택된 동일 family와 package를 사용한다. F2와 F3 row 모두 그 family에서 F1에 동결한 동일 lambda를 적용한다. Final/test refit은 F1+F2에서 선택한 family/package와 F1에서 동결한 lambda를 사용한다.

```text
F1: family별 lambda 하나 동결
F2: 같은 lambda로 C5/C6 비교, family와 package만 선택
F3: 선택된 family/package + 해당 family의 F1-frozen lambda로 accept/reject
```

### 8.4 Held-out label noninterference

StageAccess audit에 더해 label-mutation test로 chronology를 증명한다.

- F2 label을 임의 mutation해도 F1 replay prediction/model artifact, F1 family lambda, opened family와 그 serialized selection은 byte-identical이어야 한다.
- F3 label을 임의 mutation해도 F1/F2 selected family/package, F1-frozen lambda, F3 fitted input schema와 authorized seed run ID는 byte-identical이어야 한다.
- F3 결과를 읽은 전후로 candidate identity, lambda 또는 conditional seed run ID가 바뀌면 integrity failure다.
- F3 policy의 lambda는 반드시 `f1_family_selection[family]["lambda"]`와 같아야 한다.

## 9. Metrics

공식 row는 `actual >= 0.10 * capacity`다. 모든 비교는 matched canonical key에서 다음을 기록한다.

- Family transferability: standalone C5−replay, C6−C5, C6−replay
- Causal portfolio와 deployment portfolio의 Total, `1-nMAE`, FiCR
- Deployment value: frozen family slot weight를 적용한 portfolio delta와 effective movement
- F1/F2/F3 및 pooled F1+F2, prequential F2+F3
- G1 target delta와 전체 portfolio delta
- G2/G3 prediction byte parity
- Actual-weighted FiCR migration matrix
- 6%·8% boundary over/underprediction migration
- Prediction volume, clipping, correction magnitude
- Native/external residual correlation과 기존 LGB와의 residual correlation 변화
- High-wind, source-disagreement top 10%, external-missing slice
- G1 hard cohorts: `g1_2023_12`, `g1_2024_01`

Condition slice는 descriptive이고 selection에 사용하지 않는다. Standalone family transferability도 attribution과 보고에는 사용하지만 final family/package selection의 primary가 될 수 없다.

## 10. Frozen gates

아래에서 별도 표기하지 않은 portfolio metric은 primary인 deployment portfolio 기준이다.

### 10.1 F1 family opening

Replay PASS 후 다음을 모두 만족해야 한다.

```text
max(C5, C6) fixed-slot Total >= -0.0010
max(C5, C6) fixed-slot FiCR >= -0.0020
abs(prediction volume ratio - 1) <= 0.05
G2/G3 prediction parity exact
```

그리고 다음 중 하나를 만족해야 한다.

```text
best package Total >= 0
OR
C6-minus-C5 Total > 0 AND C6-minus-C5 FiCR > 0
```

이 규칙은 G1 LightGBM에서 MOS가 C5 손실을 완화했지만 F1 full package는 소폭 음수였던 사례를 사전에 허용한다.

### 10.2 F1+F2 selection for F3

```text
F2 selected-package Total >= 0
F2 selected-package FiCR >= -0.0006
pooled F1+F2 Total >= +0.0003
pooled F1+F2 1-nMAE >= -0.0003
G1 pooled target delta >= +0.0003
worst G1 hard-cohort delta >= -0.0010
abs(prediction volume ratio - 1) <= 0.05
Compatibility replay이면 section 7의 pooled F1+F2 causal/deployment six-part gate PASS
```

### 10.3 Final promotion

```text
F2 prequential Total >= 0
F3 frozen-policy Total >= 0
F3 frozen-policy FiCR >= 0
prequential F2+F3 pooled Total >= +0.0003
prequential pooled FiCR >= 0
prequential pooled 1-nMAE >= -0.0003
G1 target delta >= +0.0003
worst G1 hard-cohort delta >= -0.0010
abs(prediction volume ratio - 1) <= 0.05
G2/G3 prediction parity exact
Compatibility replay이면 section 7의 pooled F2+F3 causal/deployment six-part gate PASS
```

Paired day-block bootstrap은 seed `92042`, `2,000` samples로 실행한다. Block key는 `forecast_kst_dtm.date`가 아니라 frozen `operational_day`다. 운영일 D는 KST `D 01:00`부터 `D+1 00:00`까지이므로 자정 row는 직전 운영일에 속한다. Loader는 signed `operational_day`를 사용하고 `hour == 00`이면 calendar date minus one day라는 invariant를 검증한다.

Final stability guard는 F2와 F3를 독립 strata로 유지한다. 각 sample에서 F2 operational day를 F2 day 수만큼 복원추출하고, F3 operational day도 F3 day 수만큼 별도 복원추출한 뒤 두 fold의 paired anchor/candidate 원시 row를 합쳐 official `1-nMAE`, actual-weighted FiCR와 Total을 다시 계산한다. 전체 F2/F3 day pool에서 한 번에 추출하거나 일별 score delta를 산술 평균하는 것은 금지한다. Prequential F2+F3 deployment Total delta의 95% lower bound는 `-0.0002`보다 커야 하며 이는 안정성 guard이지 통계적 유의성 주장으로 사용하지 않는다. F1+F2 tie-break의 bootstrap도 같은 방식으로 F1과 F2 strata를 분리한다.

## 11. Seed confirmation

Final promotion gate를 통과한 하나의 `family + package`만 seed 137로 F2/F3를 재학습한다. Lambda는 해당 family에서 F1에 동결한 값을 그대로 사용한다. Seed confirmation에는 seed-137 native replay가 없으므로 causal portfolio를 만들지 않는다.

```text
P_seed137_deployment
  = P_v3 + lambda_F1 * w_family(G1)
    * (P_package_seed137 - P_signed_incumbent)
```

Seed 단계는 deployment portfolio만 평가하고 seed-42 deployment와 seed-137 deployment의 방향과 성능을 비교한다. 방향은 delta가 `>= 0`이면 `NONNEGATIVE`, `< 0`이면 `NEGATIVE`로 동결한다. Confirmation artifact는 seed-137 prequential Total/FiCR, worst G1 hard cohort, seed-42 대비 metric degradation을 모두 기록하며 causal field를 생성하지 않는다. 다음 중 하나면 `CLOSED_SEED_INSTABILITY`다.

```text
seed-confirm prequential Total delta <= -0.0002
seed-confirm FiCR delta <= -0.0004
seed-confirm worst G1 hard-cohort delta <= -0.0010
seed-42 promotion 방향과 seed-137 deployment Total 또는 FiCR 방향 불일치
```

## 12. Budget

| Phase | 최대 executed run IDs | Generation outer fits | MOS auxiliary fits |
|---|---:|---:|---:|
| Phase 0 audit/MOS store | 0 | 0 | cache 0 / rebuild 20 |
| Phase 1 G1 native replay | 2 | 6 | 0 |
| Phase 2 C5/C6 F1 | 4 | 4 | 0 |
| Phase 3 opened C5/C6 F2 | 0 new | 0–4 | 0 |
| Phase 4 selected policy F3 | 0 new | 0–1 | 0 |
| Phase 5 selected seed confirmation F2/F3 | 0–1 | 0–2 | 0 |
| Phase 6 closeout | 0 | 0 | 0 |
| **Maximum** | **7** | **17** | **cache 0 / rebuild 20** |

Promotion 이후 final/test는 별도 budget으로 G1 generation final fit 1회와 source-target MOS full-history fit 3회를 허용한다. 실패·폐기된 completed fit과 cache rebuild도 ledger에 포함한다. 예약되지 않은 run, retry 또는 임의 seed는 금지한다. Seed ledger는 unique run ID와 completed fit을 분리해 세며 같은 seed-137 run ID의 F2/F3 두 fit만 허용한다.

## 13. Provenance와 submission boundary

KMA publication evidence가 승인되지 않았으므로 기본 상태는 submission blocked다. OOF predictive experiment는 실행할 수 있지만 다음이 모두 충족되기 전에는 test prediction과 sample-submission 형식 CSV를 생성하지 않는다.

- V9.2 final promotion PASS
- Seed confirmation PASS
- External source provenance PASS
- MOS final-inference lineage PASS
- Execution budget PASS
- Test feature schema/coverage shift PASS
- 사용자 submission artifact 생성 승인

Local test prediction은 `reports/artifacts/gbdt_v92_*/test_predictions.parquet`로만 저장하며 `_submit.csv` suffix를 사용하지 않는다.

## 14. Result states

Closeout은 predictive, operational, provenance를 한 terminal label로 압축하지 않는다.

```json
{
  "predictive_state": "PROMOTION_PASS | PROMOTION_FAIL | NOT_EVALUATED",
  "operational_state": "BUDGET_PASS | BUDGET_FAIL",
  "provenance_state": "HOLD_KMA_PROVENANCE | PASS",
  "decision_reason": "one frozen detailed reason",
  "terminal_state": "one lifecycle state"
}
```

`decision_reason`은 다음 상세 원인 중 정확히 하나다.

- `CLOSED_MOS_FEATURE_STORE_UNAVAILABLE`
- `CLOSED_NATIVE_REPLAY_FAILED`
- `CLOSED_NO_F1_FAMILY`
- `CLOSED_NO_F2_POLICY`
- `CLOSED_F3_REGRESSION`
- `CLOSED_G1_HARD_COHORT_GUARD`
- `CLOSED_SEED_INSTABILITY`
- `CLOSED_EXECUTION_BUDGET_OVERRUN`
- `PROMOTION_GATES_PASS`

Axis mapping은 다음과 같다.

- MOS store/replay가 없어 score gate에 진입하지 못하면 `predictive_state=NOT_EVALUATED`다.
- F1/F2/F3/hard-cohort/seed gate가 닫히면 `predictive_state=PROMOTION_FAIL`이다.
- Final promotion과 seed confirmation이 모두 통과하면 `predictive_state=PROMOTION_PASS`다.
- Fit budget이 지켜지면 `operational_state=BUDGET_PASS`, 초과하면 `BUDGET_FAIL`이다.
- KMA publication evidence가 승인되기 전에는 `provenance_state=HOLD_KMA_PROVENANCE`다.

Terminal precedence는 budget failure, predictive failure/not-evaluated, provenance hold, submission authorization 순서다. Budget failure이면 `CLOSED_EXECUTION_BUDGET_OVERRUN`, predictive failure/not-evaluated이면 상세 `decision_reason`, predictive promotion이 성공하고 budget도 통과했지만 KMA provenance가 보류이면 `HOLD_EXTERNAL_PROVENANCE`다. 이후 상태는 `PROMOTED_OOF_NOT_SUBMISSION_AUTHORIZED` 또는 `PROMOTED_SUBMISSION_ELIGIBLE`다. 따라서 provenance hold가 predictive 성공 여부를 가리지 않는다.

## 15. Required artifacts

- `configs/gbdt_v92_contract.json`
- `configs/gbdt_v92_candidate_catalog.json`
- `configs/gbdt_v92_family_manifest.json`
- `configs/gbdt_v92_portfolio_contract.json`
- `configs/gbdt_v92_artifact_manifest.json`
- `reports/analysis_runs/gbdt_v92_integrity_audit.json`
- `reports/analysis_runs/gbdt_v92_mos_feature_store_audit.json`
- `reports/analysis_runs/gbdt_v92_replay_parity.csv`
- `reports/analysis_runs/gbdt_v92_standalone_metrics.csv`
- `reports/analysis_runs/gbdt_v92_family_selection.json`
- `reports/analysis_runs/gbdt_v92_portfolio_metrics.csv`
- `reports/analysis_runs/gbdt_v92_ficr_migration.csv`
- `reports/analysis_runs/gbdt_v92_confirmation.json`
- `reports/analysis_runs/gbdt_v92_budget_reconciliation.json`
- `reports/analysis_runs/gbdt_v92_closeout.md`
- `reports/analysis_runs/gbdt_v92_closeout_manifest.json`
- `reports/gbdt_v92_external_family_transfer_report_ko.md`

대시보드 run ID는 `gbdt_v92_external_family_transfer`로 유지한다.

## 16. Follow-up queue

V9.2 closeout은 결과와 무관하게 다음 candidate를 `EXPLORATORY_NEXT_LINEAGE`로 남긴다.

```text
V9.3 candidate:
    G3 XGBoost native replay
    vs G3 XGBoost + C5 interaction
    MOS off
```

V9.2의 G1 Cat/XGB 결과가 실패해도 이를 external family transfer 전체의 실패로 일반화하지 않는다. G3 C5는 별도 target, slot weight와 chronology로 검증한다.
