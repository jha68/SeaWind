# GBDT V6 Phase 3A Family Transfer Design

## 목적

Phase 2에서 G3 LightGBM에 관찰된 ECMWF deterministic/ENFO 신호가 CatBoost와 XGBoost에도 이전되는지 확인한다. 이번 단계는 새 alpha·objective·weight를 탐색하지 않고, 각 family의 G3 incumbent 설정에 외부 feature block 하나만 추가하는 제한된 확인 실험이다.

## 동결된 질문

1. ECMWF deterministic G3 신호가 CatBoost와 XGBoost에서 재현되는가?
2. ECMWF ENFO G3 신호가 CatBoost와 XGBoost에서 재현되는가?
3. 개선이 외부 feature 때문인지, ECMWF 가용 기간으로 training row가 줄어든 효과인지 분리되는가?
4. standalone component가 좋아져도 V3 ensemble의 해당 family slot을 같은 weight로 교체했을 때 이득이 유지되는가?

## 실행 단위

주 가설은 6개다.

- CatBoost + ECMWF deterministic G3
- XGBoost + ECMWF deterministic G3
- CatBoost + ECMWF ENFO G3
- XGBoost + ECMWF ENFO G3
- CatBoost ECMWF matched-history control
- XGBoost ECMWF matched-history control

4개 외부-feature 후보에는 `__matched` 내부 민감도 fit을 하나씩 생성한다. 따라서 주 run은 6개지만 실제 model fit artifact 상한은 10개다. `__matched`는 별도 승격 후보가 아니라 feature 효과를 분리하기 위한 진단 산출물이다.

## 모델 계약

| Family | Objective | Backbone | Alpha | Weight policy | Estimators | Learning rate |
|---|---|---|---:|---|---:|---:|
| CatBoost | `MAE` | `spatial_full` | 2.75 | generation | 900 | 0.04 |
| XGBoost | `reg:absoluteerror` | `spatial_full` | 2.75 | generation | 1000 | 0.04 |

- target은 `kpx_group_3`만 학습한다.
- CatBoost 비교 anchor는 `cat_group3_target_composed_v3`의 G3 component다.
- XGBoost 비교 anchor는 `xgb_group3_target_composed_v3`의 G3 component다.
- G1/G2 submission cell은 해당 family anchor의 원문 문자열과 완전히 같아야 한다.
- 모든 prediction은 제출 inference와 동일하게 `[0, capacity]` clip을 적용한다.
- ECMWF full candidate는 전체 학습기간에서 unavailable row의 외부 feature를 결측/availability flag 계약으로 처리한다.
- matched candidate/control은 ECMWF availability가 참인 training row만 사용한다. validation row는 기존 frozen rolling fold를 유지한다.

## 평가 계약

각 주 외부-feature 후보에 대해 다음을 기록한다.

1. `full candidate - family incumbent anchor`의 F1/F2/F3 component delta
2. `matched candidate - same-family matched control`의 F1/F2/F3 feature-only delta
3. V3 ensemble의 해당 family slot을 같은 weight로 교체한 F1/F2/F3 delta
   - CatBoost G3 slot: 0.60
   - XGBoost G3 slot: 0.35
4. G3 hard cohort `2023-11`, `2024-01` official-score delta
5. official residual correlation, FiCR class disagreement, near-8 disagreement, actual-weighted migration net
6. test volume shift와 untouched G1/G2 exact-text parity

F2는 F1 evidence, F3는 F1+F2 evidence라는 V6 stage 계약을 유지한다. 이번 4개 주 후보는 사전에 동결되었으므로 F3만 보고 새로운 변형을 추가하지 않는다.

## 판정

Family transfer를 `CONFIRMED`로 판정하려면 다음을 모두 만족해야 한다.

- matched feature-only F2와 F3 official-score delta가 모두 양수
- F3 matched official-score delta `>= +0.0003` 또는 F3 matched FiCR delta `>= +0.0006`
- F3 same-slot replacement delta가 양수
- worst G3 hard-cohort delta `>= -0.0020`
- test volume shift 절댓값 `<= 0.10`

Full standalone과 matched feature-only 신호가 모두 개선되고 volume guard를 통과하지만 fixed-slot이 음수이거나 hard-cohort guard가 실패하면 `CONDITIONAL_ONLY`다. matched feature-only 신호가 재현되지 않거나 full F3가 음수이면 `STOP_DIRECT_MODEL_ROUTE`다. 모든 결과는 외부데이터 provenance가 제출 가능 상태로 승인되기 전까지 `LOCAL_ONLY / SUBMISSION_BLOCKED`다.

## 닫힌 범위

- GEFS family confirmation
- KMA/station/terrain 확장
- ECMWF det+ENFO 조합
- alpha/objective/weight 동시 변경
- 결과 확인 후 후보·weight·threshold 추가
