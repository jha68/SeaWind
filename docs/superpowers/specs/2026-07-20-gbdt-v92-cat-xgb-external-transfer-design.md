# GBDT V9.2 CatBoost·XGBoost External Fusion Transfer Design

작성일: 2026-07-20

상태: 사용자 방향 승인 완료, 구현 전

주 대상: `kpx_group_1`, `kpx_group_2`, `kpx_group_3`

기준선:

- Full portfolio: `gbdt_weighted_ensemble_v3`
- CatBoost component: `cat_group3_target_composed_v3`
- XGBoost component: `xgb_group3_target_composed_v3`
- External package parent: V9 C6 `v9_lgb_full_mos`
- OOF schema: `rolling_3fold_v3_frozen`

## 1. 결정과 목표

V9.2는 V9에서 LightGBM에만 적용한 cutoff-safe multi-NWP feature package가 CatBoost와 XGBoost에서도 독립적인 예측 개선 또는 앙상블 diversity를 만드는지 검증한다. 모델 family별 기존 hyperparameter, native feature backbone, objective, sample-weight policy를 고정하고 외부 feature package만 추가한다.

핵심 인과 대비는 다음과 같다.

```text
CatBoost external effect = CatBoost(full native + V9 external package)
                         - CatBoost(native replay)

XGBoost external effect  = XGBoost(full native + V9 external package)
                         - XGBoost(native replay)
```

최종 성공 기준은 standalone 점수만이 아니다. 기존 V3 portfolio에서 해당 family slot의 일부 또는 전부를 external candidate로 교체했을 때 forward-held-out official score와 FiCR이 개선되고, V9에서 실패한 `g2_2023_12` guard를 포함한 모든 안정성 조건을 통과해야 한다.

## 2. 검토한 접근과 선택

### A. 모든 family를 full ensemble로 재튜닝

외부 feature와 hyperparameter, weighting, family weight를 함께 최적화한다. 잠재 최고점은 높지만 무엇이 개선을 만들었는지 분리할 수 없고 V9의 실행 예산 실패를 반복할 위험이 크므로 제외한다.

### B. C5와 C6를 family별로 다시 분해

Cat/XGB 각각에서 KMA, GEFS, ECMWF, interaction, MOS를 원자적으로 재탐색한다. 정보량은 많지만 최소 10개 이상의 forecast run이 필요하고 같은 OOF에서 feature selection bias가 커지므로 제외한다.

### C. 고정된 C6 package를 두 family에 이전 — 선택

V9에서 portfolio evidence가 가장 강했던 C6 package를 한 덩어리로 이전한다. Native replay 2개와 external candidate 2개만 학습하고 slot intervention은 prediction arithmetic으로 평가한다. 이번 목표인 family transfer 여부를 가장 적은 자유도로 확인할 수 있어 이 안을 선택한다.

Cat+XGB external 동시 교체는 V9.2 승격 후보가 아니다. 두 family가 각각 양수이면 `V9.3_COMBINED_TRANSFER_CANDIDATE`로 기록하고 별도 nested confirmation에서 다룬다.

## 3. 고정된 family native contract

V9.2는 target별 현재 incumbent를 그대로 재현한다.

| Family | Target | Native source run | Feature backbone | Objective | Weight |
|---|---|---|---|---|---|
| CatBoost | G1 | `cat_g1_hardened_genw_a225_v3` | `spatial_full_hardened` | `MAE` | generation `alpha=2.25` |
| CatBoost | G2 | `cat_spatial_mae_genw_a225_v3` | `spatial_full` | `MAE` | generation `alpha=2.25` |
| CatBoost | G3 | `cat_g3_genw_a275_v3` | `spatial_full` | `MAE` | generation `alpha=2.75` |
| XGBoost | G1 | `xgb_spatial_abs_genw_a225_v3` | `spatial_full` | `reg:absoluteerror` | generation `alpha=2.25` |
| XGBoost | G2 | `xgb_spatial_abs_genw_a225_v3` | `spatial_full` | `reg:absoluteerror` | generation `alpha=2.25` |
| XGBoost | G3 | `xgb_g3_genw_a275_v3` | `spatial_full` | `reg:absoluteerror` | generation `alpha=2.75` |

Tree 수, learning rate, depth/leaves, regularization, early stopping, validation weight, random seed, clipping과 feature order는 각 incumbent artifact/config에서 읽는다. V9.2는 alpha fine sweep, objective 변경, official-only row filtering, family removal 또는 ensemble weight 재최적화를 허용하지 않는다.

## 4. 이전할 외부 feature package

Native segment는 family별 incumbent backbone을 사용한다. LightGBM의 native segment를 CatBoost/XGBoost에 강제하지 않는다. 다음 V9 external segment만 뒤에 붙인다.

| Target | KMA | GEFS | ECMWF | Interaction | MOS | Added total |
|---|---:|---:|---:|---:|---:|---:|
| G1 | 67 | 48 | 0 | 27 | 6 | 148 |
| G2 | 67 | 48 | 0 | 27 | 6 | 148 |
| G3 | 67 | 48 | 36 | 30 | 6 | 187 |

Source scope, values, dtype와 order는 다음 V9 contract에 고정한다.

- source allowlist hash: `75764f15ec3ddb83a8626560c1ea30d1107777b200ddec5879e7f6f4a9f83381`
- final schema hash: `0b3dee660dd2b321db829dc274e516252ad1e2d6bcb32c1cd08217eb6323a548`
- MOS contract hash: `945a59206cbf110ea44d43e2366c61a3b073e0b2f45f71ec899855f7e86cc6a6`

MOS 여섯 열은 V9에서 생성한 inner/prequential OOF 값을 재사용한다. V9.2를 위해 SCADA MOS를 다시 fit하지 않는다. Validation row의 MOS 값이 해당 row의 SCADA label 또는 이후 history를 사용하지 않았다는 signature가 일치하지 않으면 external branch 전체를 닫는다.

## 5. Candidate catalog

점(`.`)은 run ID에 사용하지 않고 V9.2를 `v92`로 표기한다.

| ID | Run ID | Family | Added features | 실행 조건 |
|---|---|---|---|---|
| R-CAT | `v92_cat_native_replay` | CatBoost | none | always |
| R-XGB | `v92_xgb_native_replay` | XGBoost | none | always |
| E-CAT | `v92_cat_full_fusion` | CatBoost | V9 C6 external package | Cat replay PASS |
| E-XGB | `v92_xgb_full_fusion` | XGBoost | V9 C6 external package | XGB replay PASS |
| S-CAT | `v92_cat_full_fusion_seed137` | CatBoost | same as E-CAT | selected F3 policy only |
| S-XGB | `v92_xgb_full_fusion_seed137` | XGBoost | same as E-XGB | selected F3 policy only |

S-CAT와 S-XGB 중 최대 하나만 실행할 수 있다. 둘 다 실행되면 budget integrity failure다.

## 6. Replay gate

각 family replay는 signed incumbent component와 동일 OOF key에서 비교한다.

```text
prediction correlation >= 0.999
official score absolute delta <= 0.0005
mean absolute prediction delta / capacity <= 0.001
P99 absolute prediction delta / capacity <= 0.005
max absolute prediction delta / capacity <= 0.020
abs(prediction volume ratio - 1) <= 0.005
feature schema hash and training-row fingerprint exact match
```

Replay가 실패한 family는 external attribution과 portfolio replacement에서 제외한다. 다른 family는 독립적으로 계속할 수 있다. 두 replay가 모두 실패하면 `CLOSED_NATIVE_REPLAY_FAILED`로 종료한다.

## 7. Forward chronology

### 7.1 F1 discovery

Replay를 통과한 두 external candidate를 F1에서 학습한다. Family별 standalone delta와 세 slot intervention을 계산한다.

```text
lambda_grid = {0.25, 0.50, 1.00}
```

F1에서 family별 F2 lambda를 하나 선택한다. Primary는 portfolio official score, tie-break는 FiCR, smaller prediction movement, smaller lambda 순서다. F1 portfolio delta가 음수거나 replay/volume/target guard를 통과하지 못한 family는 F2에 접근할 수 없다.

### 7.2 F2 first validation

F1에서 열린 family만 F2 external model을 학습한다. 각 family는 F1에서 동결한 lambda 하나로만 F2 portfolio를 평가한다. F2 결과를 본 뒤 lambda를 바꾸지 않는다.

### 7.3 F3 policy freeze

Pooled F1+F2 canonical rows에서 F3에 보낼 family와 lambda를 정확히 하나 선택한다. F1에서 동결한 F2 정책과 별도로 F3 정책을 선택할 수 있지만, F3 결과를 보기 전에 `gbdt_v92_family_selection.json`에 hash로 고정한다.

F3에서는 선택된 family만 학습하고 정책의 accept/reject만 수행한다. 다른 family의 F3 prediction과 metric은 생성하지 않는다. F3 결과로 family, lambda, feature, seed 또는 guard를 변경하지 않는다.

F2와 F3의 stage-specific 정책을 실제 배포 당시 알 수 있었던 history로 선택한 prequential evidence로 연결하며, fold score 산술 평균 대신 row를 합쳐 공식 지표를 다시 계산한다.

## 8. Portfolio intervention contract

Standalone attribution은 external candidate와 동일 family replay를 비교한다. 실제 portfolio 적용은 signed incumbent component를 교체한다.

```text
P_candidate(g, family, lambda)
  = P_v3(g)
  + lambda * w_family(g) * (P_external_family(g) - P_incumbent_family(g))
```

Frozen family weights:

| Target | CatBoost | XGBoost | LightGBM |
|---|---:|---:|---:|
| G1 | 0.70 | 0.10 | 0.20 |
| G2 | 0.25 | 0.25 | 0.50 |
| G3 | 0.60 | 0.35 | 0.05 |

모든 weight는 유지하고 renormalization은 금지한다. G2 LightGBM slot은 byte-for-byte 보존한다. Cat과 XGB를 같은 V9.2 prediction에서 동시에 교체하지 않는다.

## 9. Metrics and diagnostic evidence

공식 row는 `actual >= 0.10 * capacity`다. 모든 비교는 matched key에서 다음을 기록한다.

- Total, `1-nMAE`, FiCR delta
- F1/F2/F3와 prequential F2+F3 pooled delta
- target별 delta와 prediction volume
- actual-weighted FiCR class migration matrix
- 6%·8% boundary의 over/underprediction 방향별 migration
- external-minus-native prediction delta distribution
- native/external residual correlation
- external family와 기존 LGB/other family 간 residual correlation 변화
- high-wind, source-disagreement top 10%, external-missing slice
- V5/V9 hard cohorts: `g1_2023_12`, `g1_2024_01`, `g2_2023_12`, `g2_2024_01`, `g3_2023_11`, `g3_2024_01`

`g2_2023_12`는 별도 named guard다. 평균 nMAE가 좋아져도 FiCR migration이 악화되면 통과하지 못한다.

## 10. Frozen gates

### 10.1 F1 family opening

```text
standalone official total delta >= -0.0010
best fixed-slot official total delta >= 0
fixed-slot FiCR delta >= -0.0006
all target fixed-slot score deltas >= -0.0010
abs(prediction volume ratio - 1) <= 0.05
```

### 10.2 F1+F2 selection for F3

```text
F2 fixed-policy total delta >= 0
F2 fixed-policy FiCR delta >= -0.0006
pooled F1+F2 total delta >= +0.0003
pooled F1+F2 1-nMAE delta >= -0.0003
worst target delta >= -0.0005
worst hard-cohort delta >= -0.0010
g2_2023_12 total delta >= -0.0005
g2_2023_12 FiCR delta >= -0.0010
```

### 10.3 Final promotion

```text
F2 prequential total delta >= 0
F3 frozen-policy total delta >= 0
F3 frozen-policy FiCR delta >= 0
prequential F2+F3 pooled total delta >= +0.0003
prequential pooled FiCR delta >= 0
prequential pooled 1-nMAE delta >= -0.0003
worst target delta >= -0.0005
worst hard-cohort delta >= -0.0010
g2_2023_12 total delta >= -0.0005
g2_2023_12 FiCR delta >= -0.0010
abs(prediction volume ratio - 1) <= 0.05
```

The paired day-block bootstrap uses F2+F3 prequential daily score deltas. The 95% lower bound must be greater than `-0.0002`; this is a stability guard, not a claim of statistical significance.

## 11. Seed confirmation

Final promotion gate를 통과한 family만 seed 137로 F2/F3를 재학습한다. Feature schema, selected family, lambda, fold, objective와 weighting은 고정한다.

다음 중 하나면 `CLOSED_SEED_INSTABILITY`다.

```text
seed-confirm prequential total delta <= -0.0002
seed-confirm FiCR delta <= -0.0004
seed-confirm worst hard-cohort delta <= -0.0010
```

## 12. Budget

| Phase | Forecast run IDs | Outer fits | MOS fits |
|---|---:|---:|---:|
| Phase 0 audit | 0 | 0 | 0 |
| Phase 1 native replay | 2 | 18 | 0 |
| Phase 2 external F1/F2 | 2 | 6–12 | 0 |
| Phase 3 selected F3 | 0 new | 0–3 | 0 |
| Phase 4 selected seed confirmation | 0–1 | 0–6 | 0 |
| Phase 5 closeout | 0 | 0 | 0 |
| **Maximum pre-promotion** | **5** | **39** | **0** |

Final historical refit 3회는 promotion과 external provenance 승인 뒤 별도 예산으로만 열린다. 실패·폐기된 completed fit도 execution ledger에 포함한다. 예약되지 않은 run, retry 또는 임의 seed는 금지한다.

## 13. Provenance and submission boundary

V9에서 KMA publication evidence가 완전히 승인되지 않았으므로 V9.2도 기본 상태는 submission blocked다. OOF predictive experiment는 실행할 수 있지만 다음이 모두 충족되기 전에는 sample-submission 형식 CSV를 생성하지 않는다.

- V9.2 final promotion PASS
- seed confirmation PASS
- external source provenance PASS
- execution budget PASS
- test feature schema/coverage shift PASS
- user authorizes submission artifact generation

Local test prediction은 `reports/artifacts/gbdt_v92_*/test_predictions.parquet`로만 저장하며 `_submit.csv` suffix를 사용하지 않는다.

## 14. Terminal states

- `CLOSED_NATIVE_REPLAY_FAILED`
- `CLOSED_NO_F1_FAMILY`
- `CLOSED_NO_F2_FAMILY`
- `CLOSED_F3_REGRESSION`
- `CLOSED_G2_2023_12_GUARD`
- `CLOSED_SEED_INSTABILITY`
- `CLOSED_EXECUTION_BUDGET_OVERRUN`
- `HOLD_EXTERNAL_PROVENANCE`
- `PROMOTED_OOF_NOT_SUBMISSION_AUTHORIZED`
- `PROMOTED_SUBMISSION_ELIGIBLE`

두 family가 F2까지 각각 양수여도 F3에는 하나만 들어간다. 비선택 family는 `EXPLORATORY_NEXT_LINEAGE`로 기록한다. 둘을 동시에 쓰는 것은 V9.3 가설이며 V9.2 결과를 본 뒤 같은 F3에서 평가하지 않는다.

## 15. Required artifacts

- `configs/gbdt_v92_contract.json`
- `configs/gbdt_v92_candidate_catalog.json`
- `configs/gbdt_v92_family_manifest.json`
- `configs/gbdt_v92_portfolio_contract.json`
- `reports/analysis_runs/gbdt_v92_integrity_audit.json`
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

대시보드 run ID는 `gbdt_v92_external_family_transfer`로 고정한다.
