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

## Phase 4로 넘길 정보형 실제 제출 우선순위

1. V3 ensemble의 G3 XGB source만 A2.75에서 `xgb_g3_a250_v4`로 변경한다. 세 fold 일관성과 실제 G3 alpha 방향을 확인한다.
2. V3 ensemble의 G2 Cat source만 A2.25에서 기존 A1.85 artifact로 변경한다. Phase 2에서 가장 강한 alpha meta 신호의 실제 재현 여부를 확인한다.
3. V3 ensemble의 G1 LGB Mixed source만 B0.25에서 `lgb_spatial_l1_mixed_a225_b010_v4`로 변경한다. B0.10의 이득이 G1에서 실제로 유지되는지 분리한다.

이 세 파일은 Phase 4에서 공통 V3 parent와 한 target·한 factor 원칙으로 새로 조합한다. 현재 생성된 8개 atomic 제출 CSV를 그대로 제출하는 것보다 ensemble 내 한계 기여를 더 잘 식별한다.
