# GBDT v2 Feature Builder 감사

## 목적
- `gbdt_weighted_ensemble` 업그레이드 계획의 2단계로 공통 feature builder를 만들었습니다.
- 이번 단계는 모델 재학습이 아니라, 다음 단계의 LightGBM/CatBoost/XGBoost 후보들이 같은 feature generator를 공유할 수 있는지 확인하는 smoke test입니다.
- 기존 run 산출물은 덮어쓰지 않았고, v2 학습 스크립트에서 import할 수 있는 `features_gbdt_v2.py`를 추가했습니다.

## 핵심 결과
- Smoke test 통과 여부: `True`
- target별 feature 수: 1448개
- spatial feature 수: 467개
- forbidden feature match 수: 0개
- 실행 시간: 36.8초

## Target별 Feature Summary
| target | train rows | test rows | feature count | spatial features | train all-NA rows | test all-NA rows |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 26304 | 8760 | 1448 | 467 | 0 | 0 |
| kpx_group_2 | 26304 | 8760 | 1448 | 467 | 0 | 0 |
| kpx_group_3 | 26304 | 8760 | 1448 | 467 | 0 | 0 |

## 제거/금지 Feature Check
| check | matched count | status |
|---|---:|---|
| surface_0_lsm | 0 | PASS |
| latitude | 0 | PASS |
| longitude | 0 | PASS |
| grid_id | 0 | PASS |
| data_available_kst_dtm | 0 | PASS |

## Feature Family Count
| family | feature count |
|---|---:|
| calendar | 15 |
| ldaps_global | 394 |
| gfs_global | 549 |
| ldaps_local | 187 |
| gfs_local | 294 |
| high_wind | 127 |
| disagreement | 21 |

## 다음 단계
- `train_gbdt_candidates_v2.py`에서 이 feature builder를 사용해 최소 atomic 후보를 fold별로 재학습합니다.
- 생성된 OOF prediction으로 `gbdt_validation_audit`에서 비어 있던 2023 fold를 채웁니다.
- 이 단계에서는 제출 파일을 새로 만들지 않았습니다.
