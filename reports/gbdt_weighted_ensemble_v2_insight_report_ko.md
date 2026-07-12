# GBDT Weighted Ensemble V2 Insight 결과 보고서

생성 시각: 2026-07-12 07:42:59 UTC

## 모델 Run 설명

- 모델명: `GBDT Weighted Ensemble`
- 모델 버전: `gbdt_weighted_ensemble_v2_insight`
- Run ID: `gbdt_weighted_ensemble_v2_insight`
- 생성 시각: 2026-07-12 07:42:59 UTC

`gbdt_weighted_ensemble_v2`는 업그레이드 계획의 Phase 5 결과입니다.

구조:
- 기존 weighted ensemble run은 후보에서 제외하고, v2 atomic GBDT 후보만 사용했습니다.
- 후보 모델을 다시 학습하지 않고 각 후보의 3-fold OOF prediction과 2025 test prediction을 조합했습니다.
- target별로 독립적인 non-negative weight를 찾았습니다.
- 최적화 목표는 `mean(fold_score) - 0.3 * std(fold_score)`입니다.
- 제약은 candidate 최대 `0.65`, family 최대 `0.85`, non-zero weight 최대 `5`입니다.
- clipping은 Phase 4.5 결과를 반영해 기본 `capacity` 상한을 유지했습니다.

최종 OOF 요약:
- 평균 robust score: `0.589826`
- 평균 official score: `0.599230`
- 평균 MAE: `2139.56` kWh

그룹별 최종 weight:

| target | cat_disagreement_mae_v2 | cat_highwind_mae_v2 | cat_spatial_mae_v2 | cat_spatial_mae_v2_hardened | cat_spatial_rmse_v2 | gbdt_shared_capacity_v2 | lgb_direction_interaction_l1_v2 | lgb_disagreement_l1_v2 | lgb_gfs_only_l1_v2 | lgb_gfs_plus_disagreement_l1_v2 | lgb_group_highwind_l1_v2 | lgb_highwind_l1_v2 | lgb_ldaps_only_l1_v2 | lgb_lowwind_l1_v2 | lgb_spatial_core_l1_v2 | lgb_spatial_huber_v2 | lgb_spatial_l1_forward_interp_v2 | lgb_spatial_l1_g3_regularized_v2 | lgb_spatial_l1_generation_weighted_v2 | lgb_spatial_l1_official_focus_v2 | lgb_spatial_l1_v2 | lgb_spatial_l1_v2_hardened | lgb_spatial_l2_v2 | lgb_time_interaction_l1_v2 | xgb_disagreement_abs_v2 | xgb_highwind_abs_v2 | xgb_spatial_abs_v2 | xgb_spatial_abs_v2_hardened | xgb_spatial_pseudohuber_v2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kpx_group_1 | 0.0000 | 0.0000 | 0.0000 | 0.1561 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0458 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.6444 | 0.1536 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| kpx_group_2 | 0.0000 | 0.0000 | 0.0000 | 0.1518 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5930 | 0.2476 | 0.0000 | 0.0000 | 0.0034 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0042 |
| kpx_group_3 | 0.0000 | 0.1873 | 0.0000 | 0.0000 | 0.0000 | 0.0923 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.4738 | 0.2466 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

그룹별 validation 성능:

| target | fold_score_mean | fold_score_std | fold_score_robust | mae | official_one_minus_nmae | official_ficr | official_score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| kpx_group_1 | 0.58202 | 0.02530 | 0.57443 | 2196.22589 | 0.86833 | 0.31077 | 0.58955 |
| kpx_group_2 | 0.64129 | 0.01055 | 0.63813 | 2160.67303 | 0.87273 | 0.41617 | 0.64445 |
| kpx_group_3 | 0.56395 | 0.02343 | 0.55692 | 2061.77026 | 0.85437 | 0.27303 | 0.56370 |

후보 선택 요약:

| candidate | family | objective | feature_family | target | fold_score_mean | fold_score_std | fold_score_robust | fold_mae_mean | rows | official_eval_rows | mae | rmse | normalized_mae | official_nmae | official_one_minus_nmae | official_ficr | official_score | filter_reason | selected_for_ensemble | optimized_target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lgb_spatial_l1_v2_hardened | lightgbm | regression_l1 | spatial_full_hardened | kpx_group_1 | 0.57365 | 0.02564 | 0.56596 | 2251.52394 | 17535 | 10498 | 2189.42660 | 3224.03024 | 0.10136 | 0.13590 | 0.86410 | 0.29839 | 0.58124 | residual_corr_gt_0.985 | False | kpx_group_1 |
| cat_spatial_mae_v2_hardened | catboost | MAE | spatial_full_hardened | kpx_group_1 | 0.57261 | 0.02267 | 0.56581 | 2235.70890 | 17535 | 10498 | 2183.51137 | 3255.06061 | 0.10109 | 0.13792 | 0.86208 | 0.29674 | 0.57941 |  | True | kpx_group_1 |
| xgb_spatial_abs_v2_hardened | xgboost | reg:absoluteerror | spatial_full_hardened | kpx_group_1 | 0.57249 | 0.02387 | 0.56533 | 2257.38474 | 17535 | 10498 | 2195.56190 | 3238.02117 | 0.10165 | 0.13678 | 0.86322 | 0.29557 | 0.57940 | residual_corr_gt_0.985 | False | kpx_group_1 |
| lgb_time_interaction_l1_v2 | lightgbm | regression_l1 | time_interaction | kpx_group_1 | 0.56965 | 0.02165 | 0.56316 | 2292.70875 | 17535 | 10498 | 2236.66840 | 3300.11096 | 0.10355 | 0.13941 | 0.86059 | 0.29150 | 0.57605 | residual_corr_gt_0.985 | False | kpx_group_1 |
| lgb_direction_interaction_l1_v2 | lightgbm | regression_l1 | direction_interaction | kpx_group_1 | 0.56834 | 0.02313 | 0.56140 | 2290.74339 | 17535 | 10498 | 2234.59151 | 3296.03759 | 0.10345 | 0.13916 | 0.86084 | 0.28958 | 0.57521 | residual_corr_gt_0.985 | False | kpx_group_1 |
| lgb_gfs_only_l1_v2 | lightgbm | regression_l1 | gfs_only | kpx_group_1 | 0.56629 | 0.02299 | 0.55939 | 2349.73823 | 17535 | 10498 | 2282.37135 | 3366.07108 | 0.10567 | 0.14067 | 0.85933 | 0.28666 | 0.57299 | low_robust_score | False | kpx_group_1 |
| lgb_ldaps_only_l1_v2 | lightgbm | regression_l1 | ldaps_only | kpx_group_1 | 0.54941 | 0.01924 | 0.54364 | 2483.31128 | 17535 | 10498 | 2425.17895 | 3522.93939 | 0.11228 | 0.15037 | 0.84963 | 0.26074 | 0.55519 | low_robust_score | False | kpx_group_1 |
| lgb_gfs_plus_disagreement_l1_v2 | lightgbm | regression_l1 | gfs_plus_disagreement | kpx_group_1 | 0.57284 | 0.02263 | 0.56605 | 2265.68619 | 17535 | 10498 | 2203.52215 | 3257.46765 | 0.10201 | 0.13667 | 0.86333 | 0.29569 | 0.57951 |  | True | kpx_group_1 |
| lgb_lowwind_l1_v2 | lightgbm | regression_l1 | lowwind | kpx_group_1 | 0.57039 | 0.02008 | 0.56437 | 2287.13524 | 17535 | 10498 | 2232.15773 | 3293.03490 | 0.10334 | 0.13896 | 0.86104 | 0.29174 | 0.57639 |  | True | kpx_group_1 |
| lgb_group_highwind_l1_v2 | lightgbm | regression_l1 | group_highwind | kpx_group_1 | 0.56836 | 0.02052 | 0.56221 | 2286.80635 | 17535 | 10498 | 2233.06836 | 3293.45771 | 0.10338 | 0.13896 | 0.86104 | 0.28799 | 0.57451 | residual_corr_gt_0.985 | False | kpx_group_1 |
| lgb_spatial_l1_official_focus_v2 | lightgbm | regression_l1 | spatial_full_hardened | kpx_group_1 | 0.57973 | 0.02588 | 0.57196 | 2363.94327 | 17535 | 10498 | 2313.16000 | 3265.40556 | 0.10709 | 0.13159 | 0.86841 | 0.30600 | 0.58721 |  | True | kpx_group_1 |
| lgb_spatial_l1_generation_weighted_v2 | lightgbm | regression_l1 | spatial_full_hardened | kpx_group_1 | 0.58297 | 0.02632 | 0.57508 | 2265.28969 | 17535 | 10498 | 2211.04202 | 3222.19987 | 0.10236 | 0.13228 | 0.86772 | 0.31379 | 0.59076 |  | True | kpx_group_1 |
| lgb_spatial_core_l1_v2 | lightgbm | regression_l1 | spatial_core | kpx_group_1 | 0.56817 | 0.01932 | 0.56237 | 2288.12826 | 17535 | 10498 | 2234.42979 | 3291.03723 | 0.10345 | 0.13914 | 0.86086 | 0.28700 | 0.57393 | residual_corr_gt_0.985 | False | kpx_group_1 |
| lgb_spatial_l1_forward_interp_v2 | lightgbm | regression_l1 | spatial_full_hardened | kpx_group_1 | 0.57194 | 0.02213 | 0.56530 | 2251.07955 | 17535 | 10498 | 2192.91170 | 3231.13571 | 0.10152 | 0.13617 | 0.86383 | 0.29298 | 0.57840 | residual_corr_gt_0.985 | False | kpx_group_1 |
| lgb_spatial_l1_g3_regularized_v2 | lightgbm | regression_l1 | spatial_full_hardened | kpx_group_1 | 0.57194 | 0.02213 | 0.56530 | 2251.07955 | 17535 | 10498 | 2192.91170 | 3231.13571 | 0.10152 | 0.13617 | 0.86383 | 0.29298 | 0.57840 | residual_corr_gt_0.985 | False | kpx_group_1 |
| gbdt_shared_capacity_v2 | lightgbm | regression_l1 | shared_capacity | kpx_group_1 | 0.56858 | 0.01751 | 0.56333 | 2277.23474 | 17535 | 10498 | 2224.61478 | 3282.12058 | 0.10299 | 0.13857 | 0.86143 | 0.28624 | 0.57384 |  | True | kpx_group_1 |
| lgb_spatial_l1_v2 | lightgbm | regression_l1 | spatial_full | kpx_group_1 | 0.57282 | 0.02268 | 0.56601 | 2252.33083 | 17535 | 10498 | 2194.05319 | 3233.11557 | 0.10158 | 0.13608 | 0.86392 | 0.29503 | 0.57948 | residual_corr_gt_0.985 | False | kpx_group_1 |
| cat_spatial_mae_v2 | catboost | MAE | spatial_full | kpx_group_1 | 0.57396 | 0.02501 | 0.56646 | 2261.57000 | 17535 | 10498 | 2206.23873 | 3261.19759 | 0.10214 | 0.13761 | 0.86239 | 0.30054 | 0.58146 |  | True | kpx_group_1 |
| xgb_spatial_abs_v2 | xgboost | reg:absoluteerror | spatial_full | kpx_group_1 | 0.57483 | 0.02558 | 0.56715 | 2242.59956 | 17535 | 10498 | 2181.70229 | 3217.40088 | 0.10100 | 0.13571 | 0.86429 | 0.30058 | 0.58244 |  | True | kpx_group_1 |
| lgb_spatial_l2_v2 | lightgbm | regression | spatial_full | kpx_group_1 | 0.57282 | 0.02502 | 0.56531 | 2307.01453 | 17535 | 10498 | 2248.80665 | 3261.50568 | 0.10411 | 0.13542 | 0.86458 | 0.29601 | 0.58029 |  | True | kpx_group_1 |
| lgb_spatial_huber_v2 | lightgbm | huber | spatial_full | kpx_group_1 | 0.57282 | 0.02502 | 0.56531 | 2307.01453 | 17535 | 10498 | 2248.80665 | 3261.50568 | 0.10411 | 0.13542 | 0.86458 | 0.29601 | 0.58029 | residual_corr_gt_0.985 | False | kpx_group_1 |
| lgb_highwind_l1_v2 | lightgbm | regression_l1 | highwind | kpx_group_1 | 0.56948 | 0.02411 | 0.56224 | 2289.22797 | 17535 | 10498 | 2232.67501 | 3296.13451 | 0.10336 | 0.13902 | 0.86098 | 0.29238 | 0.57668 | residual_corr_gt_0.985 | False | kpx_group_1 |
| lgb_disagreement_l1_v2 | lightgbm | regression_l1 | disagreement | kpx_group_1 | 0.56909 | 0.02235 | 0.56239 | 2284.35360 | 17535 | 10498 | 2228.30984 | 3282.59569 | 0.10316 | 0.13856 | 0.86144 | 0.29003 | 0.57573 | residual_corr_gt_0.985 | False | kpx_group_1 |
| cat_spatial_rmse_v2 | catboost | RMSE | spatial_full | kpx_group_1 | 0.57198 | 0.02432 | 0.56468 | 2292.21498 | 17535 | 10498 | 2243.07271 | 3230.88832 | 0.10385 | 0.13467 | 0.86533 | 0.29310 | 0.57921 |  | True | kpx_group_1 |
| cat_highwind_mae_v2 | catboost | MAE | highwind | kpx_group_1 | 0.56504 | 0.01923 | 0.55927 | 2276.58357 | 17535 | 10498 | 2225.51563 | 3305.01373 | 0.10303 | 0.14120 | 0.85880 | 0.28281 | 0.57080 | low_robust_score | False | kpx_group_1 |
| cat_disagreement_mae_v2 | catboost | MAE | disagreement | kpx_group_1 | 0.56566 | 0.02070 | 0.55945 | 2277.42716 | 17535 | 10498 | 2225.83733 | 3313.44492 | 0.10305 | 0.14118 | 0.85882 | 0.28485 | 0.57184 | low_robust_score | False | kpx_group_1 |
| xgb_spatial_pseudohuber_v2 | xgboost | reg:pseudohubererror | spatial_full | kpx_group_1 | 0.57311 | 0.02129 | 0.56673 | 2304.85155 | 17535 | 10498 | 2251.40710 | 3248.26124 | 0.10423 | 0.13542 | 0.86458 | 0.29442 | 0.57950 |  | True | kpx_group_1 |
| xgb_highwind_abs_v2 | xgboost | reg:absoluteerror | highwind | kpx_group_1 | 0.56601 | 0.02254 | 0.55925 | 2297.74055 | 17535 | 10498 | 2241.87942 | 3300.19026 | 0.10379 | 0.13976 | 0.86024 | 0.28531 | 0.57278 | low_robust_score | False | kpx_group_1 |
| xgb_disagreement_abs_v2 | xgboost | reg:absoluteerror | disagreement | kpx_group_1 | 0.56609 | 0.02141 | 0.55967 | 2291.71004 | 17535 | 10498 | 2235.72553 | 3291.21072 | 0.10351 | 0.13947 | 0.86053 | 0.28450 | 0.57252 | low_robust_score | False | kpx_group_1 |
| lgb_spatial_l1_v2_hardened | lightgbm | regression_l1 | spatial_full_hardened | kpx_group_2 | 0.63269 | 0.00982 | 0.62975 | 2160.92852 | 17536 | 10450 | 2120.30435 | 3212.37960 | 0.09816 | 0.12996 | 0.87004 | 0.40122 | 0.63563 |  | True | kpx_group_2 |
| cat_spatial_mae_v2_hardened | catboost | MAE | spatial_full_hardened | kpx_group_2 | 0.63075 | 0.00893 | 0.62807 | 2155.86858 | 17536 | 10450 | 2118.44200 | 3246.88663 | 0.09808 | 0.13275 | 0.86725 | 0.39956 | 0.63340 |  | True | kpx_group_2 |
| xgb_spatial_abs_v2_hardened | xgboost | reg:absoluteerror | spatial_full_hardened | kpx_group_2 | 0.62837 | 0.01218 | 0.62472 | 2165.54759 | 17536 | 10450 | 2120.41791 | 3213.02603 | 0.09817 | 0.13064 | 0.86936 | 0.39466 | 0.63201 | residual_corr_gt_0.985 | False | kpx_group_2 |
| lgb_time_interaction_l1_v2 | lightgbm | regression_l1 | time_interaction | kpx_group_2 | 0.62407 | 0.00512 | 0.62254 | 2222.89185 | 17536 | 10450 | 2188.98126 | 3302.25774 | 0.10134 | 0.13426 | 0.86574 | 0.38540 | 0.62557 | residual_corr_gt_0.985 | False | kpx_group_2 |
| lgb_direction_interaction_l1_v2 | lightgbm | regression_l1 | direction_interaction | kpx_group_2 | 0.62387 | 0.00452 | 0.62252 | 2216.36583 | 17536 | 10450 | 2180.98365 | 3295.15420 | 0.10097 | 0.13383 | 0.86617 | 0.38421 | 0.62519 | residual_corr_gt_0.985 | False | kpx_group_2 |
| lgb_gfs_only_l1_v2 | lightgbm | regression_l1 | gfs_only | kpx_group_2 | 0.62267 | 0.01098 | 0.61938 | 2257.05786 | 17536 | 10450 | 2204.87226 | 3323.12987 | 0.10208 | 0.13450 | 0.86550 | 0.38476 | 0.62513 | low_robust_score | False | kpx_group_2 |
| lgb_ldaps_only_l1_v2 | lightgbm | regression_l1 | ldaps_only | kpx_group_2 | 0.60373 | 0.01107 | 0.60041 | 2427.04021 | 17536 | 10450 | 2388.47859 | 3568.42093 | 0.11058 | 0.14565 | 0.85435 | 0.35563 | 0.60499 | low_robust_score | False | kpx_group_2 |
| lgb_gfs_plus_disagreement_l1_v2 | lightgbm | regression_l1 | gfs_plus_disagreement | kpx_group_2 | 0.62639 | 0.01192 | 0.62281 | 2181.48868 | 17536 | 10450 | 2131.86992 | 3230.56231 | 0.09870 | 0.13070 | 0.86930 | 0.39017 | 0.62974 |  | True | kpx_group_2 |
| lgb_lowwind_l1_v2 | lightgbm | regression_l1 | lowwind | kpx_group_2 | 0.62177 | 0.00590 | 0.61999 | 2221.03051 | 17536 | 10450 | 2188.25393 | 3299.37896 | 0.10131 | 0.13462 | 0.86538 | 0.38121 | 0.62330 | low_robust_score | False | kpx_group_2 |
| lgb_group_highwind_l1_v2 | lightgbm | regression_l1 | group_highwind | kpx_group_2 | 0.62455 | 0.00459 | 0.62317 | 2216.95771 | 17536 | 10450 | 2183.74653 | 3293.17584 | 0.10110 | 0.13371 | 0.86629 | 0.38544 | 0.62587 | residual_corr_gt_0.985 | False | kpx_group_2 |
| lgb_spatial_l1_official_focus_v2 | lightgbm | regression_l1 | spatial_full_hardened | kpx_group_2 | 0.63528 | 0.01029 | 0.63220 | 2289.55316 | 17536 | 10450 | 2253.27142 | 3261.03885 | 0.10432 | 0.12600 | 0.87400 | 0.40271 | 0.63835 |  | True | kpx_group_2 |
| lgb_spatial_l1_generation_weighted_v2 | lightgbm | regression_l1 | spatial_full_hardened | kpx_group_2 | 0.63992 | 0.01070 | 0.63671 | 2219.80787 | 17536 | 10450 | 2180.20849 | 3276.25403 | 0.10094 | 0.12925 | 0.87075 | 0.41544 | 0.64310 |  | True | kpx_group_2 |
| lgb_spatial_core_l1_v2 | lightgbm | regression_l1 | spatial_core | kpx_group_2 | 0.62212 | 0.00773 | 0.61980 | 2212.15916 | 17536 | 10450 | 2178.59003 | 3291.37600 | 0.10086 | 0.13373 | 0.86627 | 0.38251 | 0.62439 | low_robust_score | False | kpx_group_2 |
| lgb_spatial_l1_forward_interp_v2 | lightgbm | regression_l1 | spatial_full_hardened | kpx_group_2 | 0.63007 | 0.01128 | 0.62669 | 2168.54941 | 17536 | 10450 | 2126.41849 | 3218.61742 | 0.09845 | 0.13050 | 0.86950 | 0.39692 | 0.63321 | residual_corr_gt_0.985 | False | kpx_group_2 |
| lgb_spatial_l1_g3_regularized_v2 | lightgbm | regression_l1 | spatial_full_hardened | kpx_group_2 | 0.63007 | 0.01128 | 0.62669 | 2168.54941 | 17536 | 10450 | 2126.41849 | 3218.61742 | 0.09845 | 0.13050 | 0.86950 | 0.39692 | 0.63321 | residual_corr_gt_0.985 | False | kpx_group_2 |
| gbdt_shared_capacity_v2 | lightgbm | regression_l1 | shared_capacity | kpx_group_2 | 0.62260 | 0.00629 | 0.62071 | 2217.03164 | 17536 | 10450 | 2181.55250 | 3299.25614 | 0.10100 | 0.13547 | 0.86453 | 0.38382 | 0.62418 | low_robust_score | False | kpx_group_2 |
| lgb_spatial_l1_v2 | lightgbm | regression_l1 | spatial_full | kpx_group_2 | 0.63149 | 0.01180 | 0.62795 | 2163.56847 | 17536 | 10450 | 2120.37349 | 3212.66287 | 0.09817 | 0.13003 | 0.86997 | 0.40002 | 0.63500 | residual_corr_gt_0.985 | False | kpx_group_2 |
| cat_spatial_mae_v2 | catboost | MAE | spatial_full | kpx_group_2 | 0.62534 | 0.01334 | 0.62134 | 2187.57942 | 17536 | 10450 | 2146.53727 | 3266.52447 | 0.09938 | 0.13273 | 0.86727 | 0.39104 | 0.62915 | low_robust_score | False | kpx_group_2 |
| xgb_spatial_abs_v2 | xgboost | reg:absoluteerror | spatial_full | kpx_group_2 | 0.62884 | 0.01083 | 0.62559 | 2166.63232 | 17536 | 10450 | 2125.60210 | 3213.12842 | 0.09841 | 0.13065 | 0.86935 | 0.39477 | 0.63206 |  | True | kpx_group_2 |
| lgb_spatial_l2_v2 | lightgbm | regression | spatial_full | kpx_group_2 | 0.62948 | 0.00891 | 0.62681 | 2220.55604 | 17536 | 10450 | 2177.29501 | 3223.07674 | 0.10080 | 0.12866 | 0.87134 | 0.39244 | 0.63189 |  | True | kpx_group_2 |
| lgb_spatial_huber_v2 | lightgbm | huber | spatial_full | kpx_group_2 | 0.62948 | 0.00891 | 0.62681 | 2220.55604 | 17536 | 10450 | 2177.29501 | 3223.07674 | 0.10080 | 0.12866 | 0.87134 | 0.39244 | 0.63189 | residual_corr_gt_0.985 | False | kpx_group_2 |
| lgb_highwind_l1_v2 | lightgbm | regression_l1 | highwind | kpx_group_2 | 0.62533 | 0.00631 | 0.62344 | 2214.18396 | 17536 | 10450 | 2180.61933 | 3292.66485 | 0.10095 | 0.13351 | 0.86649 | 0.38750 | 0.62699 |  | True | kpx_group_2 |
| lgb_disagreement_l1_v2 | lightgbm | regression_l1 | disagreement | kpx_group_2 | 0.62431 | 0.00657 | 0.62234 | 2214.94152 | 17536 | 10450 | 2181.83676 | 3293.61011 | 0.10101 | 0.13406 | 0.86594 | 0.38604 | 0.62599 | residual_corr_gt_0.985 | False | kpx_group_2 |
| cat_spatial_rmse_v2 | catboost | RMSE | spatial_full | kpx_group_2 | 0.62544 | 0.01359 | 0.62136 | 2224.89742 | 17536 | 10450 | 2184.95911 | 3208.52035 | 0.10116 | 0.12893 | 0.87107 | 0.38761 | 0.62934 | low_robust_score | False | kpx_group_2 |
| cat_highwind_mae_v2 | catboost | MAE | highwind | kpx_group_2 | 0.62303 | 0.00934 | 0.62022 | 2209.83479 | 17536 | 10450 | 2170.86037 | 3328.45250 | 0.10050 | 0.13707 | 0.86293 | 0.38862 | 0.62578 | low_robust_score | False | kpx_group_2 |
| cat_disagreement_mae_v2 | catboost | MAE | disagreement | kpx_group_2 | 0.62463 | 0.00957 | 0.62176 | 2202.89754 | 17536 | 10450 | 2165.13246 | 3330.99997 | 0.10024 | 0.13636 | 0.86364 | 0.39128 | 0.62746 |  | True | kpx_group_2 |
| xgb_spatial_pseudohuber_v2 | xgboost | reg:pseudohubererror | spatial_full | kpx_group_2 | 0.62699 | 0.00926 | 0.62421 | 2215.98843 | 17536 | 10450 | 2175.54653 | 3216.53431 | 0.10072 | 0.12881 | 0.87119 | 0.38832 | 0.62976 |  | True | kpx_group_2 |
| xgb_highwind_abs_v2 | xgboost | reg:absoluteerror | highwind | kpx_group_2 | 0.61989 | 0.00823 | 0.61742 | 2222.03410 | 17536 | 10450 | 2186.64911 | 3293.58138 | 0.10123 | 0.13426 | 0.86574 | 0.37874 | 0.62224 | low_robust_score | False | kpx_group_2 |
| xgb_disagreement_abs_v2 | xgboost | reg:absoluteerror | disagreement | kpx_group_2 | 0.62186 | 0.00729 | 0.61968 | 2222.25311 | 17536 | 10450 | 2188.24001 | 3299.11020 | 0.10131 | 0.13452 | 0.86548 | 0.38248 | 0.62398 | low_robust_score | False | kpx_group_2 |
| lgb_spatial_l1_v2_hardened | lightgbm | regression_l1 | spatial_full_hardened | kpx_group_3 | 0.54906 | 0.02375 | 0.54194 | 2084.80385 | 13194 | 6877 | 2084.23857 | 3196.66197 | 0.09925 | 0.15277 | 0.84723 | 0.25031 | 0.54877 | low_robust_score | False | kpx_group_3 |
| cat_spatial_mae_v2_hardened | catboost | MAE | spatial_full_hardened | kpx_group_3 | 0.55656 | 0.02628 | 0.54868 | 2021.22527 | 13194 | 6877 | 2020.74735 | 3130.52832 | 0.09623 | 0.15067 | 0.84933 | 0.26332 | 0.55633 |  | True | kpx_group_3 |
| xgb_spatial_abs_v2_hardened | xgboost | reg:absoluteerror | spatial_full_hardened | kpx_group_3 | 0.55010 | 0.02743 | 0.54187 | 2063.29602 | 13194 | 6877 | 2062.84686 | 3170.12200 | 0.09823 | 0.15263 | 0.84737 | 0.25229 | 0.54983 | low_robust_score | False | kpx_group_3 |
| lgb_time_interaction_l1_v2 | lightgbm | regression_l1 | time_interaction | kpx_group_3 | 0.54365 | 0.02132 | 0.53725 | 2102.71015 | 13194 | 6877 | 2102.16560 | 3238.00832 | 0.10010 | 0.15537 | 0.84463 | 0.24213 | 0.54338 | low_robust_score | False | kpx_group_3 |
| lgb_direction_interaction_l1_v2 | lightgbm | regression_l1 | direction_interaction | kpx_group_3 | 0.54519 | 0.02110 | 0.53886 | 2102.26428 | 13194 | 6877 | 2101.62024 | 3246.25226 | 0.10008 | 0.15562 | 0.84438 | 0.24537 | 0.54488 | low_robust_score | False | kpx_group_3 |
| lgb_gfs_only_l1_v2 | lightgbm | regression_l1 | gfs_only | kpx_group_3 | 0.53847 | 0.02693 | 0.53039 | 2182.22448 | 13194 | 6877 | 2181.96716 | 3308.15507 | 0.10390 | 0.15912 | 0.84088 | 0.23557 | 0.53822 | low_robust_score | False | kpx_group_3 |
| lgb_ldaps_only_l1_v2 | lightgbm | regression_l1 | ldaps_only | kpx_group_3 | 0.53063 | 0.01392 | 0.52646 | 2269.06155 | 13194 | 6877 | 2268.44423 | 3438.35581 | 0.10802 | 0.16539 | 0.83461 | 0.22623 | 0.53042 | low_robust_score | False | kpx_group_3 |
| lgb_gfs_plus_disagreement_l1_v2 | lightgbm | regression_l1 | gfs_plus_disagreement | kpx_group_3 | 0.54728 | 0.02690 | 0.53921 | 2106.05901 | 13194 | 6877 | 2105.67880 | 3205.10471 | 0.10027 | 0.15401 | 0.84599 | 0.24803 | 0.54701 | low_robust_score | False | kpx_group_3 |
| lgb_lowwind_l1_v2 | lightgbm | regression_l1 | lowwind | kpx_group_3 | 0.54569 | 0.02192 | 0.53911 | 2108.35889 | 13194 | 6877 | 2107.72467 | 3256.67764 | 0.10037 | 0.15628 | 0.84372 | 0.24707 | 0.54539 | low_robust_score | False | kpx_group_3 |
| lgb_group_highwind_l1_v2 | lightgbm | regression_l1 | group_highwind | kpx_group_3 | 0.54636 | 0.02191 | 0.53979 | 2094.84976 | 13194 | 6877 | 2094.24711 | 3234.54242 | 0.09973 | 0.15473 | 0.84527 | 0.24688 | 0.54608 | low_robust_score | False | kpx_group_3 |
| lgb_spatial_l1_official_focus_v2 | lightgbm | regression_l1 | spatial_full_hardened | kpx_group_3 | 0.55635 | 0.01991 | 0.55037 | 2218.24523 | 13194 | 6877 | 2217.67660 | 3206.71524 | 0.10560 | 0.14800 | 0.85200 | 0.26019 | 0.55609 |  | True | kpx_group_3 |
| lgb_spatial_l1_generation_weighted_v2 | lightgbm | regression_l1 | spatial_full_hardened | kpx_group_3 | 0.56451 | 0.02449 | 0.55717 | 2083.65176 | 13194 | 6877 | 2083.06607 | 3141.64516 | 0.09919 | 0.14660 | 0.85340 | 0.27509 | 0.56424 |  | True | kpx_group_3 |
| lgb_spatial_core_l1_v2 | lightgbm | regression_l1 | spatial_core | kpx_group_3 | 0.54555 | 0.02160 | 0.53908 | 2095.83084 | 13194 | 6877 | 2095.22653 | 3228.01272 | 0.09977 | 0.15524 | 0.84476 | 0.24576 | 0.54526 | low_robust_score | False | kpx_group_3 |
| lgb_spatial_l1_forward_interp_v2 | lightgbm | regression_l1 | spatial_full_hardened | kpx_group_3 | 0.54712 | 0.02328 | 0.54013 | 2079.40602 | 13194 | 6877 | 2078.81843 | 3194.51822 | 0.09899 | 0.15332 | 0.84668 | 0.24698 | 0.54683 | low_robust_score | False | kpx_group_3 |
| lgb_spatial_l1_g3_regularized_v2 | lightgbm | regression_l1 | spatial_full_hardened | kpx_group_3 | 0.55207 | 0.02644 | 0.54413 | 2044.72591 | 13194 | 6877 | 2044.21577 | 3145.28793 | 0.09734 | 0.15113 | 0.84887 | 0.25466 | 0.55176 |  | True | kpx_group_3 |
| gbdt_shared_capacity_v2 | lightgbm | regression_l1 | shared_capacity | kpx_group_3 | 0.55296 | 0.02213 | 0.54632 | 2022.61540 | 13194 | 6877 | 2022.30101 | 3088.85818 | 0.09630 | 0.14926 | 0.85074 | 0.25471 | 0.55272 |  | True | kpx_group_3 |
| lgb_spatial_l1_v2 | lightgbm | regression_l1 | spatial_full | kpx_group_3 | 0.54868 | 0.02425 | 0.54141 | 2079.31897 | 13194 | 6877 | 2078.79272 | 3196.30748 | 0.09899 | 0.15291 | 0.84709 | 0.24973 | 0.54841 | low_robust_score | False | kpx_group_3 |
| cat_spatial_mae_v2 | catboost | MAE | spatial_full | kpx_group_3 | 0.55303 | 0.02733 | 0.54483 | 2080.57449 | 13194 | 6877 | 2080.03738 | 3182.96103 | 0.09905 | 0.15184 | 0.84816 | 0.25740 | 0.55278 |  | True | kpx_group_3 |
| xgb_spatial_abs_v2 | xgboost | reg:absoluteerror | spatial_full | kpx_group_3 | 0.54820 | 0.02822 | 0.53973 | 2074.06923 | 13194 | 6877 | 2073.67332 | 3189.77963 | 0.09875 | 0.15326 | 0.84674 | 0.24916 | 0.54795 | low_robust_score | False | kpx_group_3 |
| lgb_spatial_l2_v2 | lightgbm | regression | spatial_full | kpx_group_3 | 0.54163 | 0.02120 | 0.53527 | 2196.30562 | 13194 | 6877 | 2195.74476 | 3265.81518 | 0.10456 | 0.15573 | 0.84427 | 0.23849 | 0.54138 | low_robust_score | False | kpx_group_3 |
| lgb_spatial_huber_v2 | lightgbm | huber | spatial_full | kpx_group_3 | 0.54163 | 0.02120 | 0.53527 | 2196.30562 | 13194 | 6877 | 2195.74476 | 3265.81518 | 0.10456 | 0.15573 | 0.84427 | 0.23849 | 0.54138 | low_robust_score | False | kpx_group_3 |
| lgb_highwind_l1_v2 | lightgbm | regression_l1 | highwind | kpx_group_3 | 0.54580 | 0.02423 | 0.53853 | 2094.44861 | 13194 | 6877 | 2093.84414 | 3236.19524 | 0.09971 | 0.15523 | 0.84477 | 0.24615 | 0.54546 | low_robust_score | False | kpx_group_3 |
| lgb_disagreement_l1_v2 | lightgbm | regression_l1 | disagreement | kpx_group_3 | 0.54805 | 0.02162 | 0.54157 | 2093.59108 | 13194 | 6877 | 2092.91334 | 3236.74950 | 0.09966 | 0.15466 | 0.84534 | 0.25011 | 0.54772 | low_robust_score | False | kpx_group_3 |
| cat_spatial_rmse_v2 | catboost | RMSE | spatial_full | kpx_group_3 | 0.54857 | 0.02181 | 0.54203 | 2163.26793 | 13194 | 6877 | 2162.63950 | 3206.10364 | 0.10298 | 0.15269 | 0.84731 | 0.24930 | 0.54830 | low_robust_score | False | kpx_group_3 |
| cat_highwind_mae_v2 | catboost | MAE | highwind | kpx_group_3 | 0.55164 | 0.02322 | 0.54468 | 2036.01732 | 13194 | 6877 | 2035.57022 | 3153.98433 | 0.09693 | 0.15304 | 0.84696 | 0.25588 | 0.55142 |  | True | kpx_group_3 |
| cat_disagreement_mae_v2 | catboost | MAE | disagreement | kpx_group_3 | 0.55221 | 0.02124 | 0.54584 | 2045.27350 | 13194 | 6877 | 2044.79848 | 3171.26874 | 0.09737 | 0.15369 | 0.84631 | 0.25765 | 0.55198 | residual_corr_gt_0.985 | False | kpx_group_3 |
| xgb_spatial_pseudohuber_v2 | xgboost | reg:pseudohubererror | spatial_full | kpx_group_3 | 0.54523 | 0.02664 | 0.53724 | 2188.82716 | 13194 | 6877 | 2188.31450 | 3268.32043 | 0.10421 | 0.15507 | 0.84493 | 0.24506 | 0.54499 | low_robust_score | False | kpx_group_3 |
| xgb_highwind_abs_v2 | xgboost | reg:absoluteerror | highwind | kpx_group_3 | 0.54712 | 0.01883 | 0.54147 | 2085.28715 | 13194 | 6877 | 2084.84480 | 3203.77159 | 0.09928 | 0.15451 | 0.84549 | 0.24829 | 0.54689 | low_robust_score | False | kpx_group_3 |
| xgb_disagreement_abs_v2 | xgboost | reg:absoluteerror | disagreement | kpx_group_3 | 0.54949 | 0.02526 | 0.54191 | 2086.65923 | 13194 | 6877 | 2086.17388 | 3211.85308 | 0.09934 | 0.15412 | 0.84588 | 0.25254 | 0.54921 |  | True | kpx_group_3 |

후보별 평균 OOF 성능:

| candidate | family | feature_family | robust_score | mean_score | score_std | mean_mae |
| --- | --- | --- | --- | --- | --- | --- |
| lgb_spatial_l1_generation_weighted_v2 | lightgbm | spatial_full_hardened | 0.58965 | 0.59580 | 0.02050 | 2189.58311 |
| lgb_spatial_l1_official_focus_v2 | lightgbm | spatial_full_hardened | 0.58484 | 0.59045 | 0.01869 | 2290.58055 |
| cat_spatial_mae_v2_hardened | catboost | spatial_full_hardened | 0.58085 | 0.58664 | 0.01929 | 2137.60092 |
| lgb_spatial_l1_v2_hardened | lightgbm | spatial_full_hardened | 0.57922 | 0.58514 | 0.01974 | 2165.75210 |
| lgb_spatial_l1_g3_regularized_v2 | lightgbm | spatial_full_hardened | 0.57871 | 0.58469 | 0.01995 | 2154.78496 |
| lgb_spatial_l1_v2 | lightgbm | spatial_full | 0.57846 | 0.58433 | 0.01958 | 2165.07276 |
| cat_spatial_mae_v2 | catboost | spatial_full | 0.57754 | 0.58411 | 0.02189 | 2176.57464 |
| xgb_spatial_abs_v2 | xgboost | spatial_full | 0.57749 | 0.58396 | 0.02154 | 2161.10037 |
| lgb_spatial_l1_forward_interp_v2 | lightgbm | spatial_full_hardened | 0.57737 | 0.58304 | 0.01890 | 2166.34499 |
| xgb_spatial_abs_v2_hardened | xgboost | spatial_full_hardened | 0.57731 | 0.58365 | 0.02116 | 2162.07611 |
| gbdt_shared_capacity_v2 | lightgbm | shared_capacity | 0.57679 | 0.58138 | 0.01531 | 2172.29393 |
| xgb_spatial_pseudohuber_v2 | xgboost | spatial_full | 0.57606 | 0.58178 | 0.01906 | 2236.55571 |
| cat_spatial_rmse_v2 | catboost | spatial_full | 0.57602 | 0.58200 | 0.01991 | 2226.79345 |
| lgb_gfs_plus_disagreement_l1_v2 | lightgbm | gfs_plus_disagreement | 0.57602 | 0.58217 | 0.02049 | 2184.41129 |
| lgb_spatial_l2_v2 | lightgbm | spatial_full | 0.57580 | 0.58131 | 0.01837 | 2241.29206 |
| lgb_spatial_huber_v2 | lightgbm | spatial_full | 0.57580 | 0.58131 | 0.01837 | 2241.29206 |
| cat_disagreement_mae_v2 | catboost | disagreement | 0.57568 | 0.58083 | 0.01717 | 2175.19940 |
| lgb_disagreement_l1_v2 | lightgbm | disagreement | 0.57543 | 0.58049 | 0.01685 | 2197.62874 |
| lgb_group_highwind_l1_v2 | lightgbm | group_highwind | 0.57506 | 0.57976 | 0.01567 | 2199.53794 |
| lgb_highwind_l1_v2 | lightgbm | highwind | 0.57474 | 0.58020 | 0.01821 | 2199.28685 |
| cat_highwind_mae_v2 | catboost | highwind | 0.57473 | 0.57990 | 0.01726 | 2174.14523 |
| lgb_lowwind_l1_v2 | lightgbm | lowwind | 0.57449 | 0.57928 | 0.01597 | 2205.50821 |
| lgb_time_interaction_l1_v2 | lightgbm | time_interaction | 0.57431 | 0.57912 | 0.01603 | 2206.10358 |
| lgb_direction_interaction_l1_v2 | lightgbm | direction_interaction | 0.57426 | 0.57914 | 0.01625 | 2203.12450 |
| xgb_disagreement_abs_v2 | xgboost | disagreement | 0.57375 | 0.57915 | 0.01798 | 2200.20746 |
| lgb_spatial_core_l1_v2 | lightgbm | spatial_core | 0.57375 | 0.57861 | 0.01622 | 2198.70608 |
| xgb_highwind_abs_v2 | xgboost | highwind | 0.57271 | 0.57767 | 0.01653 | 2201.68727 |
| lgb_gfs_only_l1_v2 | lightgbm | gfs_only | 0.56972 | 0.57581 | 0.02030 | 2263.00685 |
| lgb_ldaps_only_l1_v2 | lightgbm | ldaps_only | 0.55684 | 0.56126 | 0.01474 | 2393.13768 |

생성 산출물:
- 제출 파일: `open/gbdt_weighted_ensemble_v2_submit.csv`
- weight 파일: `open/gbdt_weighted_ensemble_v2_models/weights.csv`
- OOF prediction: `open/gbdt_weighted_ensemble_v2_models/oof_predictions.csv`
- validation metrics: `open/gbdt_weighted_ensemble_v2_models/validation_metrics.csv`



## 요약

- 예측 파일: `open/gbdt_weighted_ensemble_v2_insight_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 194450.81 MWh
- 최대 전체 발전량 시간: 2025-02-25 03:00:00 (60335.13 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86514 |
| Local validation FiCR | 0.33332 |
| Local validation Score | 0.59923 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7556.19 | 20979.27 | 66192.27 | 34.98% |
| kpx_group_2 | 8128.12 | 20938.62 | 71202.37 | 37.63% |
| kpx_group_3 | 6513.26 | 19736.24 | 57056.18 | 31.02% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2196.226 | 3199.146 | 0.13167 | 0.86833 | 0.31077 |
| kpx_group_2 | 10450 | 2160.673 | 3226.775 | 0.12727 | 0.87273 | 0.41617 |
| kpx_group_3 | 6877 | 2061.770 | 3095.149 | 0.14563 | 0.85437 | 0.27303 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -184.602 | 2196.226 | 5316.134 | 0.10168 | 9441 | 8078 |
| kpx_group_2 | 470.249 | 2160.673 | 5261.267 | 0.10003 | 10721 | 6807 |
| kpx_group_3 | -54.555 | 2061.770 | 5455.763 | 0.09818 | 7963 | 5227 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 19297.86 | 19268.94 | 19268.94 |
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 18946.39 | 18946.39 | 18946.39 |
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 19696.59 | 18944.51 | 18944.51 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 18920.23 | 18818.99 | 18818.99 |
| 2023-12-16 09:00:00 | kpx_group_2 | 506.21 | 19226.50 | 18720.29 | 18720.29 |
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 18961.72 | 18629.07 | 18629.07 |
| 2024-01-22 05:00:00 | kpx_group_2 | 0.00 | 18503.18 | 18503.18 | 18503.18 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 18741.69 | 18409.04 | 18409.04 |
