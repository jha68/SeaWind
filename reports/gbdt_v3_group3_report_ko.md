# GBDT V3 Phase 2 Group 3 최적화

## 결론
- 비교 family: `3`개
- 최고 조합 후보: `cat_group3_target_composed_v3`
- 최고 robust score: `0.590872`
- stopped probability gate: `FAIL`
- stopped classifier ROC-AUC: `0.803186`
- stopped classifier Average Precision(AP): `0.268816`
- stopped classifier Brier: `0.028717`
- cutout probability: `EXCLUDED` (v2 gate 유효 fold 0개; 사전 선언 조건 미충족)
- Group 2는 Phase 1 alpha=2.25 anchor를 그대로 사용했고 재학습하지 않았습니다.

## 타깃별 선택 source
| family | Group 1 | Group 2 | Group 3 | robust | anchor 대비 |
|---|---|---|---|---:|---:|
| catboost | cat_g1_hardened_genw_a225_v3 | cat_spatial_mae_genw_a225_v3 | cat_g3_genw_a275_v3 | 0.590872 | +0.002839 |
| xgboost | xgb_spatial_abs_genw_a225_v3 | xgb_spatial_abs_genw_a225_v3 | xgb_g3_genw_a275_v3 | 0.586522 | +0.001168 |
| lightgbm | lgb_spatial_l1_genw_a225_v3 | lgb_spatial_l1_genw_a225_v3 | lgb_spatial_l1_genw_a225_v3 | 0.584065 | +0.000000 |

## 판정 원칙
- 후보 선택 전에 frozen rolling fold, OOF timestamp/key fingerprint, feature schema, artifact signature를 확인했습니다.
- Group 1/3은 사전 선언 후보의 target robust score로 선택했고 Group 2 anchor는 고정했습니다.
- stopped feature는 사전 선언 gate를 통과한 경우에만 승격 대상으로 기록합니다.
- 이 점수는 hidden test 점수가 아니라 local rolling OOF 결과입니다.
