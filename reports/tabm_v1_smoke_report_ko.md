# TabM V1 Spatial Full 무결성 보강 및 3-fold 결과

## 결론

- 상태: `PROMISING_ENSEMBLE_COMPONENT / HOLD_NO_PROMOTION / NO_SUBMISSION`
- 대상: `kpx_group_1`, `G12-F1`~`G12-F3`
- 비교 기준: `gbdt_weighted_ensemble_v3`
- 동결 portfolio: `0.70 × V3 + 0.30 × TabM`
- 3-fold robust score: V3 `0.586244` → blend `0.591753` (`+0.005509`)
- fold delta: F1 `+0.012050`, F2 `+0.001784`, F3 `-0.000321`

TabM은 V3의 보조 모델로 의미 있는 신호를 보였다. 다만 F3 score가 소폭 음수이고,
standalone F1 prediction volume이 `+8.647%`여서 현재 V3를 교체하거나 submission을
만드는 승격은 보류한다. F1 리뷰 전 결과와 실패 run은 최종 판정에 사용하지 않았다.

## 실행 lineage

| Fold | BARAM run | Source ID | Best epoch | 상태 |
|---|---|---|---:|---|
| G12-F1 | `hajunseo_tabm_g1f1_integrity_20260721b` | `ea5351a8ea37-440aca8ff0bc` | 1 | 성공 |
| G12-F2 | `hajunseo_tabm_g1f2_integrity_20260721a` | `ea5351a8ea37-440aca8ff0bc` | 9 | 성공 |
| G12-F3 | `hajunseo_tabm_g1f3_integrity_20260721a` | `ea5351a8ea37-9347457939e2` | 6 | 성공 |

F3 source ID 차이는 F3 config 파일 추가 때문이다. 세 run의 `train_tabm_v1.py`
SHA-256은 모두
`ef2ba998cc0066bae3ce21e873b66edcaa837aaf164c5ba1322c566bca5e154a`로 같다.
모든 run은 A100-SXM4-80GB, BF16, TabM `0.0.3`, seed 42로 실행했다.

## 리뷰 반영 사항

- GBDT와 TabM이 같은 `select_feature_frame()` 구현을 사용하도록 feature-family 선택
  로직을 공용 모듈로 분리했다.
- label/feature 길이·index 일치, timestamp 단조 증가·중복 부재를 학습 전에 검증한다.
- 저장 전 target/fold의 expected OOF key와 실제 key를 `assert_oof_keys()`로 비교한다.
- 예상치 못한 non-numeric feature는 즉시 실패한다. outer-train 전체가 non-finite인
  피처는 제거하고 이름을 artifact에 남긴다.
- Missing indicator는 모든 modeled feature에 고정했다. inner-fit에서 전체 결측인
  피처는 inner validation에서도 강제로 결측 처리해 보지 못한 값을 신호로 쓰지 않는다.
- epoch history에 1-nMAE, FiCR, official row 수, 4원·3원·0원 row/mass,
  prediction volume, bias, clipping 수, gradient norm을 기록한다.
- early stopping은 정확히 `patience`회 연속 미개선에서 종료하며 loss와 gradient norm의
  finite 여부를 검사한다.
- 코드·config·feature·preprocessing·OOF hash, Git commit, runner source ID, CUDA driver,
  cuDNN 버전을 저장한다.
- artifact request는 runner가 소유한 `OUTPUT_DIR`과 실제 output directory가 같을 때만
  생성한다. pinned `/proc/self/fd/...` 경로도 runner 계약에 맞게 허용한다.

## Feature와 preprocessing 계약

| Fold | 선택 전 | 제거 | modeled feature | indicator | 최종 차원 | valid-only 신규 missing |
|---|---:|---:|---:|---:|---:|---:|
| F1 | 1,323 | 3 | 1,320 | 1,320 | 2,640 | 0 |
| F2 | 1,323 | 3 | 1,320 | 1,320 | 2,640 | 0 |
| F3 | 1,323 | 1 | 1,322 | 1,322 | 2,644 | 0 |

F1/F2에서 제거된 피처는 다음 세 개다.

- `ldaps_ws10_high_wind_conditional_excess_mean_18`
- `ldaps_ws10_cutout_risk_score_18`
- `ldaps_ws10_high_wind_conditional_excess_mean_20`

F3 outer-train에서는 앞의 두 피처에 유한 값이 생겨 마지막 피처 하나만 제거됐다.
F3 inner-fit에서는 이 두 피처가 여전히 전체 결측이었지만 고정 indicator와 강제 mask로
inner/outer 입력 차원은 각각 2,644로 일치했다. 이는 시간 순서에 맞는 가용성 변화이며
validation-only missing 피처는 세 fold 모두 0개다.

## Fold별 성능

| Fold | Candidate | Score | 1-nMAE | FiCR | MAE kWh | V3 대비 score | V3 대비 volume |
|---|---|---:|---:|---:|---:|---:|---:|
| F1 | V3 | 0.574222 | 0.860016 | 0.288429 | 2453.90 | - | - |
| F1 | TabM | 0.603902 | 0.859231 | 0.348573 | 2586.59 | +0.029680 | +8.647% |
| F1 | V3 70% + TabM 30% | 0.586272 | 0.862257 | 0.310288 | 2448.27 | +0.012050 | +2.594% |
| F2 | V3 | 0.578747 | 0.857663 | 0.299831 | 2291.95 | - | - |
| F2 | TabM | 0.576270 | 0.858320 | 0.294220 | 2279.19 | -0.002477 | +0.172% |
| F2 | V3 70% + TabM 30% | 0.580531 | 0.859173 | 0.301889 | 2266.76 | +0.001784 | +0.052% |
| F3 | V3 | 0.627449 | 0.881590 | 0.373309 | 2100.72 | - | - |
| F3 | TabM | 0.623226 | 0.879751 | 0.366700 | 2094.02 | -0.004224 | -0.607% |
| F3 | V3 70% + TabM 30% | 0.627128 | 0.882291 | 0.371966 | 2078.75 | -0.000321 | -0.182% |

30% weight는 F1에서 정한 뒤 F2/F3에서 바꾸지 않았다. F3는 score가 소폭 낮지만
1-nMAE와 전체 MAE는 개선돼, 손실은 FiCR 경계 이동에서 발생했다.

## Pooled 및 robust 결과

| Candidate | Pooled score | Pooled MAE kWh | Pooled volume Δ | Fold mean | Fold std | Robust |
|---|---:|---:|---:|---:|---:|---:|
| V3 | 0.600593 | 2236.34 | - | 0.593473 | 0.024096 | 0.586244 |
| TabM | 0.606169 | 2262.64 | +2.061% | 0.601133 | 0.019269 | 0.595352 |
| V3 70% + TabM 30% | 0.604212 | 2217.61 | +0.618% | 0.597977 | 0.020746 | 0.591753 |

Robust는 기존 V3 계약과 같이 `fold mean - 0.3 × fold std`다. Blend는 pooled score
`+0.003619`, fold-mean score `+0.004504`, robust `+0.005509`이며 전체 MAE도
`18.74 kWh` 낮다. 그러나 positive fold는 3개 중 2개이고 F3 delta가 음수라 즉시
승격 gate는 통과시키지 않는다.

## Epoch 선택과 무결성 확인

- F1: epoch 1 선택, 12회 연속 미개선 뒤 epoch 13 종료
- F2: epoch 9 선택, epoch 21 종료
- F3: epoch 6 선택, epoch 18 종료
- 세 run 모두 OOF key fingerprint가 expected fingerprint와 일치했다.
- 회수한 OOF CSV와 preprocessor NPZ의 SHA-256이 summary 기록과 일치했다.
- 세 run 모두 inner/outer input dimension이 일치했고 non-finite loss/gradient는 없었다.
- submission, test prediction, full-history refit은 생성하지 않았다.

## 판정

TabM V1은 폐기할 후보가 아니다. 현재 최선의 해석은 “V3의 고상관 보조 모델”이다.
다음 단계는 현 30%를 그대로 제출하는 것이 아니라, 별도 meta-validation에서
calibration 또는 낮은 bounded weight가 F3 FiCR 손실을 줄이는지 확인하는 것이다.
그 검증 전까지 기존 V3가 incumbent다.
