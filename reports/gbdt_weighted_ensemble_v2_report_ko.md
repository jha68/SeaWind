# GBDT Weighted Ensemble V2 결과 보고서

생성 시각: 2026-07-11 05:32:01 UTC

## 모델 Run 설명

- 모델명: `GBDT Weighted Ensemble`
- 모델 버전: `gbdt_weighted_ensemble_v2`
- Run ID: `gbdt_weighted_ensemble_v2`
- 생성 시각: 2026-07-11 05:32:01 UTC

`gbdt_weighted_ensemble_v2`는 업그레이드 계획의 Phase 5 결과입니다.

구조:
- 기존 weighted ensemble run은 후보에서 제외하고, v2 atomic GBDT 후보만 사용했습니다.
- 후보 모델을 다시 학습하지 않고 각 후보의 3-fold OOF prediction과 2025 test prediction을 조합했습니다.
- target별로 독립적인 non-negative weight를 찾았습니다.
- 최적화 목표는 `mean(fold_score) - 0.3 * std(fold_score)`입니다.
- 제약은 candidate 최대 `0.65`, family 최대 `0.85`, non-zero weight 최대 `5`입니다.
- clipping은 Phase 4.5 결과를 반영해 기본 `capacity` 상한을 유지했습니다.

최종 OOF 요약:
- 평균 robust score: `0.583482`
- 평균 official score: `0.591796`
- 평균 MAE: `2108.47` kWh

그룹별 최종 weight:

| target | cat_disagreement_mae_v2 | cat_highwind_mae_v2 | cat_spatial_mae_v2 | cat_spatial_rmse_v2 | lgb_disagreement_l1_v2 | lgb_highwind_l1_v2 | lgb_spatial_huber_v2 | lgb_spatial_l1_v2 | lgb_spatial_l2_v2 | xgb_disagreement_abs_v2 | xgb_highwind_abs_v2 | xgb_spatial_abs_v2 | xgb_spatial_pseudohuber_v2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kpx_group_1 | 0.0000 | 0.0000 | 0.0606 | 0.0498 | 0.0000 | 0.0000 | 0.0000 | 0.5026 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3871 |
| kpx_group_2 | 0.0859 | 0.0000 | 0.1159 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5871 | 0.0919 | 0.0000 | 0.0000 | 0.0000 | 0.1192 |
| kpx_group_3 | 0.0000 | 0.0000 | 0.6405 | 0.1115 | 0.0103 | 0.0000 | 0.0000 | 0.1366 | 0.0000 | 0.0000 | 0.0000 | 0.1011 | 0.0000 |

그룹별 validation 성능:

| target | fold_score_mean | fold_score_std | fold_score_robust | mae | official_one_minus_nmae | official_ficr | official_score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| kpx_group_1 | 0.57595 | 0.02055 | 0.56979 | 2194.20039 | 0.86554 | 0.29866 | 0.58210 |
| kpx_group_2 | 0.63514 | 0.01020 | 0.63208 | 2103.81350 | 0.87141 | 0.40494 | 0.63817 |
| kpx_group_3 | 0.55538 | 0.02267 | 0.54858 | 2027.40777 | 0.84985 | 0.26038 | 0.55512 |

후보 선택 요약:

| candidate | family | objective | feature_family | target | fold_score_mean | fold_score_std | fold_score_robust | fold_mae_mean | rows | official_eval_rows | mae | rmse | normalized_mae | official_nmae | official_one_minus_nmae | official_ficr | official_score | filter_reason | selected_for_ensemble | optimized_target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lgb_spatial_l1_v2 | lightgbm | regression_l1 | spatial_full | kpx_group_1 | 0.57333 | 0.02037 | 0.56722 | 2244.77572 | 17535 | 10498 | 2188.82532 | 3224.55778 | 0.10133 | 0.13584 | 0.86416 | 0.29472 | 0.57944 |  | True | kpx_group_1 |
| cat_spatial_mae_v2 | catboost | MAE | spatial_full | kpx_group_1 | 0.57311 | 0.02156 | 0.56664 | 2233.63375 | 17535 | 10498 | 2179.90251 | 3243.91147 | 0.10092 | 0.13747 | 0.86253 | 0.29660 | 0.57956 |  | True | kpx_group_1 |
| xgb_spatial_abs_v2 | xgboost | reg:absoluteerror | spatial_full | kpx_group_1 | 0.57040 | 0.02564 | 0.56270 | 2261.28198 | 17535 | 10498 | 2200.99902 | 3240.07140 | 0.10190 | 0.13679 | 0.86321 | 0.29293 | 0.57807 | residual_corr_gt_0.985 | False | kpx_group_1 |
| lgb_spatial_l2_v2 | lightgbm | regression | spatial_full | kpx_group_1 | 0.57282 | 0.02502 | 0.56531 | 2307.01453 | 17535 | 10498 | 2248.80665 | 3261.50568 | 0.10411 | 0.13542 | 0.86458 | 0.29601 | 0.58029 |  | True | kpx_group_1 |
| lgb_spatial_huber_v2 | lightgbm | huber | spatial_full | kpx_group_1 | 0.57282 | 0.02502 | 0.56531 | 2307.01453 | 17535 | 10498 | 2248.80665 | 3261.50568 | 0.10411 | 0.13542 | 0.86458 | 0.29601 | 0.58029 | residual_corr_gt_0.985 | False | kpx_group_1 |
| lgb_highwind_l1_v2 | lightgbm | regression_l1 | highwind | kpx_group_1 | 0.56948 | 0.02411 | 0.56224 | 2289.22797 | 17535 | 10498 | 2232.67501 | 3296.13451 | 0.10336 | 0.13902 | 0.86098 | 0.29238 | 0.57668 | residual_corr_gt_0.985 | False | kpx_group_1 |
| lgb_disagreement_l1_v2 | lightgbm | regression_l1 | disagreement | kpx_group_1 | 0.56909 | 0.02235 | 0.56239 | 2284.35360 | 17535 | 10498 | 2228.30984 | 3282.59569 | 0.10316 | 0.13856 | 0.86144 | 0.29003 | 0.57573 |  | True | kpx_group_1 |
| cat_spatial_rmse_v2 | catboost | RMSE | spatial_full | kpx_group_1 | 0.57198 | 0.02432 | 0.56468 | 2292.21498 | 17535 | 10498 | 2243.07271 | 3230.88832 | 0.10385 | 0.13467 | 0.86533 | 0.29310 | 0.57921 |  | True | kpx_group_1 |
| cat_highwind_mae_v2 | catboost | MAE | highwind | kpx_group_1 | 0.56504 | 0.01923 | 0.55927 | 2276.58357 | 17535 | 10498 | 2225.51563 | 3305.01373 | 0.10303 | 0.14120 | 0.85880 | 0.28281 | 0.57080 | residual_corr_gt_0.985 | False | kpx_group_1 |
| cat_disagreement_mae_v2 | catboost | MAE | disagreement | kpx_group_1 | 0.56566 | 0.02070 | 0.55945 | 2277.42716 | 17535 | 10498 | 2225.83733 | 3313.44492 | 0.10305 | 0.14118 | 0.85882 | 0.28485 | 0.57184 |  | True | kpx_group_1 |
| xgb_spatial_pseudohuber_v2 | xgboost | reg:pseudohubererror | spatial_full | kpx_group_1 | 0.57311 | 0.02129 | 0.56673 | 2304.85155 | 17535 | 10498 | 2251.40710 | 3248.26124 | 0.10423 | 0.13542 | 0.86458 | 0.29442 | 0.57950 |  | True | kpx_group_1 |
| xgb_highwind_abs_v2 | xgboost | reg:absoluteerror | highwind | kpx_group_1 | 0.56601 | 0.02254 | 0.55925 | 2297.74055 | 17535 | 10498 | 2241.87942 | 3300.19026 | 0.10379 | 0.13976 | 0.86024 | 0.28531 | 0.57278 | residual_corr_gt_0.985 | False | kpx_group_1 |
| xgb_disagreement_abs_v2 | xgboost | reg:absoluteerror | disagreement | kpx_group_1 | 0.56609 | 0.02141 | 0.55967 | 2291.71004 | 17535 | 10498 | 2235.72553 | 3291.21072 | 0.10351 | 0.13947 | 0.86053 | 0.28450 | 0.57252 | residual_corr_gt_0.985 | False | kpx_group_1 |
| lgb_spatial_l1_v2 | lightgbm | regression_l1 | spatial_full | kpx_group_2 | 0.63277 | 0.01002 | 0.62976 | 2155.41951 | 17536 | 10450 | 2114.00534 | 3209.27930 | 0.09787 | 0.12955 | 0.87045 | 0.40105 | 0.63575 |  | True | kpx_group_2 |
| cat_spatial_mae_v2 | catboost | MAE | spatial_full | kpx_group_2 | 0.62820 | 0.00945 | 0.62536 | 2161.86852 | 17536 | 10450 | 2122.34817 | 3257.72794 | 0.09826 | 0.13348 | 0.86652 | 0.39539 | 0.63095 |  | True | kpx_group_2 |
| xgb_spatial_abs_v2 | xgboost | reg:absoluteerror | spatial_full | kpx_group_2 | 0.62674 | 0.00848 | 0.62419 | 2171.87117 | 17536 | 10450 | 2132.97259 | 3229.60918 | 0.09875 | 0.13127 | 0.86873 | 0.38980 | 0.62926 |  | True | kpx_group_2 |
| lgb_spatial_l2_v2 | lightgbm | regression | spatial_full | kpx_group_2 | 0.62948 | 0.00891 | 0.62681 | 2220.55604 | 17536 | 10450 | 2177.29501 | 3223.07674 | 0.10080 | 0.12866 | 0.87134 | 0.39244 | 0.63189 |  | True | kpx_group_2 |
| lgb_spatial_huber_v2 | lightgbm | huber | spatial_full | kpx_group_2 | 0.62948 | 0.00891 | 0.62681 | 2220.55604 | 17536 | 10450 | 2177.29501 | 3223.07674 | 0.10080 | 0.12866 | 0.87134 | 0.39244 | 0.63189 | residual_corr_gt_0.985 | False | kpx_group_2 |
| lgb_highwind_l1_v2 | lightgbm | regression_l1 | highwind | kpx_group_2 | 0.62533 | 0.00631 | 0.62344 | 2214.18396 | 17536 | 10450 | 2180.61933 | 3292.66485 | 0.10095 | 0.13351 | 0.86649 | 0.38750 | 0.62699 |  | True | kpx_group_2 |
| lgb_disagreement_l1_v2 | lightgbm | regression_l1 | disagreement | kpx_group_2 | 0.62431 | 0.00657 | 0.62234 | 2214.94152 | 17536 | 10450 | 2181.83676 | 3293.61011 | 0.10101 | 0.13406 | 0.86594 | 0.38604 | 0.62599 | residual_corr_gt_0.985 | False | kpx_group_2 |
| cat_spatial_rmse_v2 | catboost | RMSE | spatial_full | kpx_group_2 | 0.62544 | 0.01359 | 0.62136 | 2224.89742 | 17536 | 10450 | 2184.95911 | 3208.52035 | 0.10116 | 0.12893 | 0.87107 | 0.38761 | 0.62934 |  | True | kpx_group_2 |
| cat_highwind_mae_v2 | catboost | MAE | highwind | kpx_group_2 | 0.62303 | 0.00934 | 0.62022 | 2209.83479 | 17536 | 10450 | 2170.86037 | 3328.45250 | 0.10050 | 0.13707 | 0.86293 | 0.38862 | 0.62578 | residual_corr_gt_0.985 | False | kpx_group_2 |
| cat_disagreement_mae_v2 | catboost | MAE | disagreement | kpx_group_2 | 0.62463 | 0.00957 | 0.62176 | 2202.89754 | 17536 | 10450 | 2165.13246 | 3330.99997 | 0.10024 | 0.13636 | 0.86364 | 0.39128 | 0.62746 |  | True | kpx_group_2 |
| xgb_spatial_pseudohuber_v2 | xgboost | reg:pseudohubererror | spatial_full | kpx_group_2 | 0.62699 | 0.00926 | 0.62421 | 2215.98843 | 17536 | 10450 | 2175.54653 | 3216.53431 | 0.10072 | 0.12881 | 0.87119 | 0.38832 | 0.62976 |  | True | kpx_group_2 |
| xgb_highwind_abs_v2 | xgboost | reg:absoluteerror | highwind | kpx_group_2 | 0.61989 | 0.00823 | 0.61742 | 2222.03410 | 17536 | 10450 | 2186.64911 | 3293.58138 | 0.10123 | 0.13426 | 0.86574 | 0.37874 | 0.62224 | residual_corr_gt_0.985 | False | kpx_group_2 |
| xgb_disagreement_abs_v2 | xgboost | reg:absoluteerror | disagreement | kpx_group_2 | 0.62186 | 0.00729 | 0.61968 | 2222.25311 | 17536 | 10450 | 2188.24001 | 3299.11020 | 0.10131 | 0.13452 | 0.86548 | 0.38248 | 0.62398 |  | True | kpx_group_2 |
| lgb_spatial_l1_v2 | lightgbm | regression_l1 | spatial_full | kpx_group_3 | 0.54920 | 0.02361 | 0.54212 | 2085.44089 | 13194 | 6877 | 2084.87005 | 3205.33478 | 0.09928 | 0.15291 | 0.84709 | 0.25080 | 0.54895 |  | True | kpx_group_3 |
| cat_spatial_mae_v2 | catboost | MAE | spatial_full | kpx_group_3 | 0.55337 | 0.02446 | 0.54603 | 2016.49139 | 13194 | 6877 | 2015.99788 | 3122.51987 | 0.09600 | 0.15068 | 0.84932 | 0.25687 | 0.55309 |  | True | kpx_group_3 |
| xgb_spatial_abs_v2 | xgboost | reg:absoluteerror | spatial_full | kpx_group_3 | 0.54977 | 0.02464 | 0.54238 | 2073.59308 | 13194 | 6877 | 2073.08068 | 3173.84457 | 0.09872 | 0.15229 | 0.84771 | 0.25124 | 0.54947 |  | True | kpx_group_3 |
| lgb_spatial_l2_v2 | lightgbm | regression | spatial_full | kpx_group_3 | 0.54163 | 0.02120 | 0.53527 | 2196.30562 | 13194 | 6877 | 2195.74476 | 3265.81518 | 0.10456 | 0.15573 | 0.84427 | 0.23849 | 0.54138 |  | True | kpx_group_3 |
| lgb_spatial_huber_v2 | lightgbm | huber | spatial_full | kpx_group_3 | 0.54163 | 0.02120 | 0.53527 | 2196.30562 | 13194 | 6877 | 2195.74476 | 3265.81518 | 0.10456 | 0.15573 | 0.84427 | 0.23849 | 0.54138 | residual_corr_gt_0.985 | False | kpx_group_3 |
| lgb_highwind_l1_v2 | lightgbm | regression_l1 | highwind | kpx_group_3 | 0.54580 | 0.02423 | 0.53853 | 2094.44861 | 13194 | 6877 | 2093.84414 | 3236.19524 | 0.09971 | 0.15523 | 0.84477 | 0.24615 | 0.54546 | residual_corr_gt_0.985 | False | kpx_group_3 |
| lgb_disagreement_l1_v2 | lightgbm | regression_l1 | disagreement | kpx_group_3 | 0.54805 | 0.02162 | 0.54157 | 2093.59108 | 13194 | 6877 | 2092.91334 | 3236.74950 | 0.09966 | 0.15466 | 0.84534 | 0.25011 | 0.54772 |  | True | kpx_group_3 |
| cat_spatial_rmse_v2 | catboost | RMSE | spatial_full | kpx_group_3 | 0.54857 | 0.02181 | 0.54203 | 2163.26793 | 13194 | 6877 | 2162.63950 | 3206.10364 | 0.10298 | 0.15269 | 0.84731 | 0.24930 | 0.54830 |  | True | kpx_group_3 |
| cat_highwind_mae_v2 | catboost | MAE | highwind | kpx_group_3 | 0.55164 | 0.02322 | 0.54468 | 2036.01732 | 13194 | 6877 | 2035.57022 | 3153.98433 | 0.09693 | 0.15304 | 0.84696 | 0.25588 | 0.55142 | residual_corr_gt_0.985 | False | kpx_group_3 |
| cat_disagreement_mae_v2 | catboost | MAE | disagreement | kpx_group_3 | 0.55221 | 0.02124 | 0.54584 | 2045.27350 | 13194 | 6877 | 2044.79848 | 3171.26874 | 0.09737 | 0.15369 | 0.84631 | 0.25765 | 0.55198 | residual_corr_gt_0.985 | False | kpx_group_3 |
| xgb_spatial_pseudohuber_v2 | xgboost | reg:pseudohubererror | spatial_full | kpx_group_3 | 0.54523 | 0.02664 | 0.53724 | 2188.82716 | 13194 | 6877 | 2188.31450 | 3268.32043 | 0.10421 | 0.15507 | 0.84493 | 0.24506 | 0.54499 |  | True | kpx_group_3 |
| xgb_highwind_abs_v2 | xgboost | reg:absoluteerror | highwind | kpx_group_3 | 0.54712 | 0.01883 | 0.54147 | 2085.28715 | 13194 | 6877 | 2084.84480 | 3203.77159 | 0.09928 | 0.15451 | 0.84549 | 0.24829 | 0.54689 | residual_corr_gt_0.985 | False | kpx_group_3 |
| xgb_disagreement_abs_v2 | xgboost | reg:absoluteerror | disagreement | kpx_group_3 | 0.54949 | 0.02526 | 0.54191 | 2086.65923 | 13194 | 6877 | 2086.17388 | 3211.85308 | 0.09934 | 0.15412 | 0.84588 | 0.25254 | 0.54921 |  | True | kpx_group_3 |

후보별 평균 OOF 성능:

| candidate | family | feature_family | robust_score | mean_score | score_std | mean_mae |
| --- | --- | --- | --- | --- | --- | --- |
| lgb_spatial_l1_v2 | lightgbm | spatial_full | 0.57970 | 0.58510 | 0.01800 | 2161.87871 |
| cat_spatial_mae_v2 | catboost | spatial_full | 0.57934 | 0.58489 | 0.01849 | 2137.33122 |
| xgb_spatial_abs_v2 | xgboost | spatial_full | 0.57643 | 0.58230 | 0.01959 | 2168.91541 |
| xgb_spatial_pseudohuber_v2 | xgboost | spatial_full | 0.57606 | 0.58178 | 0.01906 | 2236.55571 |
| cat_spatial_rmse_v2 | catboost | spatial_full | 0.57602 | 0.58200 | 0.01991 | 2226.79345 |
| lgb_spatial_huber_v2 | lightgbm | spatial_full | 0.57580 | 0.58131 | 0.01837 | 2241.29206 |
| lgb_spatial_l2_v2 | lightgbm | spatial_full | 0.57580 | 0.58131 | 0.01837 | 2241.29206 |
| cat_disagreement_mae_v2 | catboost | disagreement | 0.57568 | 0.58083 | 0.01717 | 2175.19940 |
| lgb_disagreement_l1_v2 | lightgbm | disagreement | 0.57543 | 0.58049 | 0.01685 | 2197.62874 |
| lgb_highwind_l1_v2 | lightgbm | highwind | 0.57474 | 0.58020 | 0.01821 | 2199.28685 |
| cat_highwind_mae_v2 | catboost | highwind | 0.57473 | 0.57990 | 0.01726 | 2174.14523 |
| xgb_disagreement_abs_v2 | xgboost | disagreement | 0.57375 | 0.57915 | 0.01798 | 2200.20746 |
| xgb_highwind_abs_v2 | xgboost | highwind | 0.57271 | 0.57767 | 0.01653 | 2201.68727 |

생성 산출물:
- 제출 파일: `open/gbdt_weighted_ensemble_v2_submit.csv`
- weight 파일: `open/gbdt_weighted_ensemble_v2_models/weights.csv`
- OOF prediction: `open/gbdt_weighted_ensemble_v2_models/oof_predictions.csv`
- validation metrics: `open/gbdt_weighted_ensemble_v2_models/validation_metrics.csv`



## 요약

- 예측 파일: `open/gbdt_weighted_ensemble_v2_submit.csv`
- 행 수: 8760
- 기간: 2025-01-01 01:00:00 ~ 2026-01-01 00:00:00
- 전체 예측 발전량 합계: 186985.92 MWh
- 최대 전체 발전량 시간: 2025-11-29 22:00:00 (59629.03 kWh)

## 공식 점수 상태

hidden test 정답은 로컬에 공개되어 있지 않으므로 DACON 채점 전에는 test 기준 실제 `1-nMAE`와 `FiCR`을 계산할 수 없습니다.

공식 평가 산식 참고: https://dacon.io/competitions/official/236727/overview/evaluation

| 지표 | 값 |
|---|---:|
| Official 1-nMAE | N/A |
| Official FiCR | N/A |
| Official Score | N/A |
| Local validation 1-nMAE | 0.86227 |
| Local validation FiCR | 0.32133 |
| Local validation Score | 0.59180 |

## 예측 분포

| 그룹 | 평균 kWh | 최대 kWh | 총 MWh | 평균 설비 이용률 |
|---|---:|---:|---:|---:|
| kpx_group_1 | 7279.16 | 20632.74 | 63765.41 | 33.70% |
| kpx_group_2 | 7787.72 | 20988.64 | 68220.41 | 36.05% |
| kpx_group_3 | 6278.55 | 19539.85 | 55000.09 | 29.90% |

## Local Validation

| 그룹 | 평가 row | MAE | RMSE | nMAE | 1-nMAE | FiCR |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 10498 | 2194.200 | 3206.249 | 0.13446 | 0.86554 | 0.29866 |
| kpx_group_2 | 10450 | 2103.814 | 3185.579 | 0.12859 | 0.87141 | 0.40494 |
| kpx_group_3 | 6877 | 2027.408 | 3119.169 | 0.15015 | 0.84985 | 0.26038 |

## Local Validation 편차

잔차는 validation holdout 기준 `예측값 - 실제값`입니다.

| 그룹 | Bias kWh | MAE kWh | P90 절대오차 kWh | 평균 Error Rate | 과대예측 시간 | 과소예측 시간 |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | -410.028 | 2194.200 | 5301.934 | 0.10158 | 9221 | 8287 |
| kpx_group_2 | 148.279 | 2103.814 | 5170.330 | 0.09740 | 10091 | 7442 |
| kpx_group_3 | -338.103 | 2027.408 | 5562.397 | 0.09654 | 7345 | 5841 |

## Validation 오차가 큰 구간

| 시간 | 그룹 | 실제값 | 예측값 | 잔차 | 절대오차 |
|---|---|---:|---:|---:|---:|
| 2023-12-16 08:00:00 | kpx_group_2 | 752.08 | 19929.51 | 19177.43 | 19177.43 |
| 2023-12-16 09:00:00 | kpx_group_2 | 506.21 | 19457.06 | 18950.85 | 18950.85 |
| 2024-01-22 07:00:00 | kpx_group_2 | 28.93 | 18857.17 | 18828.24 | 18828.24 |
| 2024-01-22 08:00:00 | kpx_group_2 | 101.24 | 18871.10 | 18769.86 | 18769.86 |
| 2024-01-23 06:00:00 | kpx_group_2 | 332.65 | 19102.05 | 18769.40 | 18769.40 |
| 2024-01-22 09:00:00 | kpx_group_2 | 173.56 | 18859.36 | 18685.81 | 18685.81 |
| 2024-01-23 05:00:00 | kpx_group_2 | 332.65 | 18952.48 | 18619.82 | 18619.82 |
| 2024-01-22 06:00:00 | kpx_group_2 | 0.00 | 18457.10 | 18457.10 | 18457.10 |
