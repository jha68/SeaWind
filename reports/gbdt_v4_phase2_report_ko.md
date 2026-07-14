# GBDT V4 Phase 2 기존 artifact 분해 보고서

## Target/component 정보 run

| run | target | full robust Δ | meta robust Δ | F3 Δ | test movement | gate |
|---|---|---:|---:|---:|---:|---|
| gbdt_v4_info_g1_basic_restore | kpx_group_1 | -0.005146 | +0.000000 | -0.000142 | 0.11% | FAIL |
| gbdt_v4_info_g2_no_lgb_mixed | kpx_group_2 | -0.003670 | +0.000000 | +0.000960 | 1.43% | FAIL |
| gbdt_v4_info_g2_lgb_mixed_only | kpx_group_2 | -0.003420 | +0.000000 | -0.003525 | 1.43% | FAIL |
| gbdt_v4_info_g2_lgb_b050_component | kpx_group_2 | -0.002851 | +0.000000 | +0.001195 | 0.84% | FAIL |
| gbdt_v4_info_g3_no_lgb_mixed | kpx_group_3 | -0.000634 | +0.000000 | -0.000037 | 0.17% | FAIL |
| gbdt_v4_info_g3_cat_a275_only | kpx_group_3 | -0.001443 | +0.000000 | -0.003828 | 0.13% | FAIL |
| gbdt_v4_info_g3_xgb_a225_component | kpx_group_3 | -0.002160 | +0.000000 | -0.005679 | 0.44% | FAIL |

## Alpha LOFO 선택

| decision | target | meta robust Δ | positive folds | split별 선택 |
|---|---|---:|---:|---|
| cat_g1_alpha_selection | kpx_group_1 | -0.001062 | 1 | {'F1': 'cat_spatial_mae_genw_a150_v3', 'F2': 'cat_spatial_mae_genw_a225_v3', 'F3': 'cat_spatial_mae_genw_a150_v3'} |
| cat_g2_alpha_selection | kpx_group_2 | +0.001753 | 3 | {'F1': 'cat_spatial_mae_genw_a185_v3', 'F2': 'cat_spatial_mae_genw_a185_v3', 'F3': 'cat_spatial_mae_genw_a185_v3'} |
| xgb_g2_alpha_selection | kpx_group_2 | -0.001111 | 0 | {'F1': 'xgb_spatial_abs_genw_a225_v3', 'F2': 'xgb_spatial_abs_genw_a150_v3', 'F3': 'xgb_spatial_abs_genw_a150_v3'} |
| cat_g3_existing_alpha_selection | kpx_group_3 | -0.003217 | 0 | {'F1': 'cat_g3_genw_a275_v3', 'F2': 'cat_g3_genw_a175_v3', 'F3': 'cat_g3_genw_a275_v3'} |
| xgb_g3_existing_alpha_selection | kpx_group_3 | +0.000000 | 0 | {'F1': 'xgb_g3_genw_a275_v3', 'F2': 'xgb_g3_genw_a275_v3', 'F3': 'xgb_g3_genw_a275_v3'} |

## 해석 원칙

- 이 결과는 frozen OOF를 다시 사용하는 selection-bias guard이며 완전 독립 holdout이 아닙니다.
- 실제 제출은 Phase 4에서 한 target·한 factor confirmatory run만 선택합니다.
- Phase 3 신규 학습은 이 결과와 사전 고정 catalog가 허용하는 축만 엽니다.
