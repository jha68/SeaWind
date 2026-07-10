# GBDT v2 Feature Builder 감사

## 목적
- `gbdt_weighted_ensemble` 업그레이드 계획의 Phase 3.5로 공통 feature builder를 hardening했습니다.
- 새 후보 학습 전에 비인과적 보간, 풍향 degree 직접 집계, exact duplicate feature, high-wind 결측 처리 오류가 없는지 확인합니다.
- 기존 run 산출물은 덮어쓰지 않았고, 이후 Phase 4 후보들이 같은 `features_gbdt_v2.py`를 사용합니다.

## 핵심 결과
- Smoke test 통과 여부: `True`
- target별 feature 수: 1237개
- spatial feature 수: 355개
- forbidden feature match 수: 0개
- hardening 실패 check 수: 0개
- exact duplicate 제거 수: 378개
- inf cell 수: 0개
- 실행 시간: 43.7초

## Hardening Gate
| check | passed | count |
|---|---:|---:|
| forbidden_features | 1 | 0 |
| schema_match | 1 | 0 |
| duplicate_column_names | 1 | 0 |
| remaining_exact_duplicates | 1 | 0 |
| inf_cells | 1 | 0 |
| high_wind_missing_to_zero | 1 | 0 |

## Target별 Feature Summary
| target | train rows | test rows | feature count | spatial features | train all-NA rows | test all-NA rows |
|---|---:|---:|---:|---:|---:|---:|
| kpx_group_1 | 26304 | 8760 | 1237 | 355 | 0 | 0 |
| kpx_group_2 | 26304 | 8760 | 1237 | 355 | 0 | 0 |
| kpx_group_3 | 26304 | 8760 | 1237 | 355 | 0 | 0 |

## 제거/금지 Feature Check
| check | matched count | status |
|---|---:|---|
| surface_0_lsm | 0 | PASS |
| latitude | 0 | PASS |
| longitude | 0 | PASS |
| grid_id | 0 | PASS |
| data_available_kst_dtm | 0 | PASS |
| direction_degrees | 0 | PASS |
| speed_check | 0 | PASS |
| forecast_horizon_h_mean | 0 | PASS |
| forecast_horizon_h_std | 0 | PASS |
| forecast_horizon_h_min | 0 | PASS |
| forecast_horizon_h_max | 0 | PASS |
| forecast_horizon_h_p10 | 0 | PASS |
| forecast_horizon_h_p90 | 0 | PASS |

## Feature Family Count
| family | feature count |
|---|---:|
| calendar | 15 |
| ldaps_global | 352 |
| gfs_global | 507 |
| ldaps_local | 146 |
| gfs_local | 224 |
| high_wind | 107 |
| disagreement | 21 |

## 다음 단계
- Phase 4에서 high-wind/disagreement/objective 후보를 hardening된 feature builder로 추가 학습합니다.
- Phase 4.5에서 후보들의 raw OOF prediction으로 clipping policy를 비교합니다.
- 이 audit 자체는 제출 파일을 새로 만들지 않습니다.
