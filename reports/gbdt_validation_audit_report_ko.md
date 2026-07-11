# GBDT Weighted Ensemble 검증체계 1단계 감사

## 목적
- `gbdt_weighted_ensemble` 업그레이드 계획의 1단계로 rolling validation 체계를 정의했습니다.
- 현재 저장된 16개 후보의 2024 validation prediction을 새 fold 관점에서 감사했습니다.
- 기본 fold schema는 학습 시간을 줄이기 위해 2-fold로 조정했습니다.
- 아직 2023 fold의 진짜 OOF prediction은 없으므로, 이번 결과는 재학습 전 검증체계 감사입니다.

## 핵심 결과
- 현재 저장 후보 수: 16개
- fold schema: `rolling_2fold_v1`
- planned fold 수: 6개
- 현재 prediction으로 true holdout 감사가 가능한 planned window: 3개
- 현재 2024 full 기준 최고 후보: `catboost_weighted_ensemble` (0.608105)
- true holdout window 기준 robust 최고 후보: `catboost_weighted_ensemble` (0.597120)

## Top 후보 요약
| candidate | 2024 score | true holdout robust | true holdout mean | true holdout std | 2024 MAE |
|---|---:|---:|---:|---:|---:|
| catboost_weighted_ensemble | 0.608105 | 0.597120 | 0.608109 | 0.036630 | 1991.60 |
| xgboost_weighted_ensemble | 0.605942 | 0.594683 | 0.605945 | 0.037541 | 2026.93 |
| catboost_disagreement_features | 0.604590 | 0.594647 | 0.604591 | 0.033146 | 2000.52 |
| catboost_high_wind_features | 0.603904 | 0.593516 | 0.603905 | 0.034628 | 1990.00 |
| catboost_wind_features | 0.602533 | 0.593028 | 0.602533 | 0.031685 | 1991.56 |
| xgboost_wind_features | 0.602918 | 0.592038 | 0.602917 | 0.036264 | 2000.31 |
| xgboost_high_wind_features | 0.602248 | 0.591155 | 0.602248 | 0.036975 | 2013.15 |
| lightgbm_weighted_ensemble | 0.602449 | 0.590550 | 0.602451 | 0.039671 | 2087.98 |

## 해석
- 2024 full score는 기존 validation score와 같은 성격입니다.
- true holdout robust score는 현재 저장된 prediction으로 train/valid window가 맞는 planned fold만 사용했습니다.
- group 1/2의 2023 full-year fold와 group 3의 2023 H2 fold는 아직 prediction이 없으므로 다음 단계에서 base model을 fold별로 재학습해 OOF를 생성해야 합니다.
- 이 단계의 결론은 최종 모델 선택이 아니라, 2024 단일 validation 의존도를 줄이기 위한 검증 체계가 준비됐다는 것입니다.
