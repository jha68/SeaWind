# GBDT V3 Spatial Full Backbone 검정

## 결론
- Spatial full 공통 backbone gate: `PASS`
- 비교 조건: generation weighting `alpha=1.85`, 동일 rolling 3-fold
- 최고 후보: `xgb_spatial_full_genw_a185_v3`
- 최고 robust score: `0.584092`

## 후보 결과
| candidate | family | backbone | features | mean score | robust score | mean MAE | fold std |
|---|---|---|---:|---:|---:|---:|---:|
| xgb_spatial_full_genw_a185_v3 | xgboost | spatial_full | 1323 | 0.599613 | 0.584092 | 2178.53 | 0.039976 |
| xgb_spatial_core_genw_a185_v4_control | xgboost | spatial_core | 923 | 0.597407 | 0.583855 | 2207.95 | 0.035362 |
| xgb_spatial_full_hardened_genw_a185_v3 | xgboost | spatial_full_hardened | 1310 | 0.598464 | 0.583662 | 2173.80 | 0.038868 |
| lgb_spatial_full_hardened_genw_a185_v3 | lightgbm | spatial_full_hardened | 1310 | 0.597793 | 0.582498 | 2153.78 | 0.039227 |
| lgb_spatial_full_genw_a185_v3 | lightgbm | spatial_full | 1323 | 0.596896 | 0.582075 | 2156.68 | 0.038239 |
| lgb_spatial_core_genw_a185_v3 | lightgbm | spatial_core | 923 | 0.593842 | 0.580737 | 2198.55 | 0.034988 |
| lgb_gfs_plus_disagreement_genw_a185_v3 | lightgbm | gfs_plus_disagreement | 755 | 0.594296 | 0.579351 | 2172.52 | 0.037608 |
| cat_spatial_full_genw_a185_v3 | catboost | spatial_full | 1323 | 0.591693 | 0.576860 | 2105.78 | 0.037823 |
| cat_spatial_full_hardened_genw_a185_v3 | catboost | spatial_full_hardened | 1310 | 0.589866 | 0.575485 | 2109.71 | 0.037299 |
| cat_spatial_core_genw_a185_v4_control | catboost | spatial_core | 923 | 0.583841 | 0.569921 | 2147.85 | 0.037284 |

## Family별 결정
| family | selected backbone | best full robust | control | delta | gate |
|---|---|---:|---|---:|---|
| lightgbm | spatial_full_hardened | 0.582498 | lgb_spatial_core_genw_a185_v3 | 0.001761 | PASS |
| catboost | spatial_full | 0.576860 | cat_spatial_core_genw_a185_v4_control | 0.006939 | PASS |
| xgboost | spatial_full | 0.584092 | xgb_spatial_core_genw_a185_v4_control | 0.000237 | PASS |

## 판정 방법
- LightGBM은 Spatial full/basic, hardened와 spatial-core, GFS+disagreement control을 같은 weighting으로 비교했습니다.
- CatBoost와 XGBoost도 full/basic, hardened와 spatial-core control을 같은 weighting으로 비교했습니다.
- 기존 uniform-weight 결과는 참고표로만 저장했고 gate 판정은 새 generation-weighted OOF를 사용했습니다.
- control이 full보다 0.0005를 초과해 우세하면 공통 backbone을 강제하지 않습니다.

## 다음 단계
- PASS이면 family별 선택된 Spatial full schema를 v3 weighting sweep의 고정 backbone으로 사용합니다.
- target별 결과가 다르면 Group 3 단계에서 target-specific schema를 다시 비교합니다.
- 이 결과는 hidden test 점수가 아닙니다.
