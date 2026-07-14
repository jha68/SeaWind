# GBDT V4 Phase 0~3 후보 실행 결과

## 실행량

| Phase | 신규 모델 학습 | 진단/조합 run | 결과 |
|---|---:|---:|---|
| 0 | 2 | 0 | Cat/XGB core control 추가, 세 family backbone gate PASS |
| 1 | 0 | synthetic test 중심 | target-balanced LOFO meta-validation 기반 구축 |
| 2 | 0 | 7 | 기존 artifact의 target/family 기여와 alpha 선택 분해 |
| 3 | 8 | 0 | 신규 후보 2개 core PASS, objective pool 1개 PASS |
| **합계** | **10** | **7** | Phase 4 실제 제출 전 후보 축소 완료 |

Phase 3의 Cat G3 A2.50/A3.00은 Phase 2에서 Cat G3 alpha 선택이 불안정해 학습하지 않았다. Cat Mixed B0.10과 power 1.5/2.0은 선행 Cat Mixed B0.25가 core gate를 실패해 조건부 wave를 열지 않았다.

## Phase 2 핵심 결정

- Cat G2 alpha: A1.85가 3/3 meta split에서 선택, meta robust delta `+0.001753`.
- Cat G1 alpha: meta delta `-0.001062`, 선택 불안정. anchor 유지.
- XGB G2 alpha: meta delta `-0.001111`. A2.25 anchor 유지.
- Cat G3 alpha: meta delta `-0.003217`, 양 끝 선택이 오가므로 추가 bracket 중단.
- XGB G3: 기존 A2.75가 3/3 split 선택. XGB만 제한 bracket 허용.
- 기존 artifact로 만든 target/component 진단 7개는 모두 core gate를 통과하지 못했다.

## Phase 3 신규 학습 8개

| candidate | full robust Δ | meta robust Δ | F3 Δ | test movement | pair gain | core | diversity pool |
|---|---:|---:|---:|---:|---:|---|---|
| `lgb_spatial_l1_mixed_a225_b010_v4` | +0.001944 | +0.001944 | +0.002850 | 3.63% | +0.002056 | PASS | - |
| `xgb_g3_a250_v4` | +0.001544 | +0.001544 | +0.000599 | 0.40% | +0.001435 | PASS | - |
| `xgb_g3_a300_v4` | -0.001276 | +0.000000 | -0.000882 | 0.36% | +0.001190 | FAIL | - |
| `lgb_spatial_huber_a020_genw_a225_v4` | -0.002857 | +0.000000 | -0.005094 | 0.74% | +0.000134 | FAIL | FAIL |
| `cat_spatial_rmse_genw_a225_v4` | -0.003502 | +0.000000 | -0.004254 | 0.73% | +0.000982 | FAIL | PASS |
| `xgb_spatial_pseudohuber_genw_a225_v4` | -0.005531 | +0.000000 | -0.007277 | 1.38% | +0.000000 | FAIL | FAIL |
| `cat_g3_mixed_a275_b025_v4` | -0.014264 | +0.000000 | -0.022637 | 8.66% | +0.000000 | FAIL | - |
| `cat_spatial_mae_mixed_a225_b025_v4` | -0.016294 | +0.000000 | -0.017468 | 8.28% | +0.000000 | FAIL | - |

`LGB B0.10`의 target robust delta는 G1 `+0.003133`, G2 `-0.000004`, G3 `+0.002702`다. G2는 F3에서 `-0.003258`이므로 Phase 4에서 global full 제출보다 target별 contrast를 먼저 확인한다. `XGB G3 A2.50`은 세 fold가 모두 양수이며 A2.75 대비 G3 robust `+0.001544`다.

Cat RMSE는 단독 core 성능은 하락했지만 residual correlation `0.9705`, pair gain `+0.000982`, meta pair positive fold 3/3으로 diversity pool만 통과했다. champion source로 직접 교체하지 않고 ensemble weight 단계의 보조 후보로만 유지한다.

## Phase 4 조합 수준 재평가 결과

세 후보를 공통 V3 parent에서 한 target·한 factor만 바꾸어 실제 조합한 결과, atomic 후보 순위와 ensemble 내부 한계 기여가 달랐다.

1. `gbdt_v4_confirm_g1_lgb_b010`: meta robust `+0.000445`, 2/3 fold 양수, core/submit gate PASS. 실제 제출 대상으로 승격한다.
2. `gbdt_v4_confirm_g2_cat_a185`: full robust `+0.000287`이지만 meta robust `-0.000248`로 FAIL. 제출하지 않는다.
3. `gbdt_v4_confirm_g3_xgb_a250`: full robust `-0.002026`, F3 `-0.003508`로 FAIL. 제출하지 않는다.

따라서 Phase 4 첫 실제 제출은 G1의 LGB Mixed source만 B0.25에서 B0.10으로 바꾼 `gbdt_v4_confirm_g1_lgb_b010_submit.csv` 하나다. 이 결과가 들어오기 전에는 active ensemble weight search를 열지 않는다.
