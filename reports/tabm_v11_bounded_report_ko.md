# TabM V1.1 Bounded Correction G1 Retrospective

## 결론

- 상태: `GLOBAL_NO_PROMOTION / G1_TARGET_SCOPED_SUBMISSION_READY`
- Primary: `λ=0.30`, `c=0.08`
- Shadow: `λ=0.30`, `c=0.06` (`diagnostic_only`)
- G1 primary robust: `0.590095` (V3 대비 `+0.003851`, positive `3/3`)
- G2 primary robust delta: `-0.001238` (positive `1/3`, worst `-0.004158`)
- G3 primary robust delta: `+0.002471` (positive `2/3`, worst `-0.000275`)

저장된 G1 V3·TabM OOF만 재조합한 zero-fit discovery에서는 primary가 세 fold 모두 양수였다. 그러나 λ, c, clipping 순서, architecture, alpha, seed와 epoch policy를 고정한 G2 확인에서 robust와 worst-fold gate가 모두 실패했다. 따라서 V1.1 bounded 후보는 승격하지 않으며 V3가 incumbent로 남는다. G3는 평균적으로 개선됐지만 3/3 양수 조건을 만족하지 못해 G2 실패를 뒤집지 않는다.

이후 사용자 승인에 따라 전 target 승격과 분리된 G1 전용 실점수 확인 후보를 생성했다. G1만 primary correction을 적용하고 G2·G3는 V3 값을 그대로 유지하므로, 이 제출은 global 정책 재승격이 아니라 target-scoped score trial이다.

## 동결 정책

```text
P = clip(V3 + 0.30 × clip(TabM - V3, -0.08C, +0.08C), 0, C)
```

입력 TabM prediction은 seed별/모델별 capacity clip이 끝난 값으로 간주한다. 그 뒤 V3 delta를 만들고 capacity fraction으로 대칭 제한한 다음 λ를 곱하고 마지막 capacity clip을 적용한다.

## Fold별 결과

| Fold | Candidate | Score | 1-nMAE | FiCR | MAE kWh | V3 Δ | Volume Δ |
|---|---|---:|---:|---:|---:|---:|---:|
| G12-F1 | V3 | 0.574222 | 0.860016 | 0.288429 | 2453.90 | +0.000000 | +0.000% |
| G12-F1 | Unbounded λ=.30 | 0.586272 | 0.862257 | 0.310288 | 2448.27 | +0.012050 | +2.594% |
| G12-F1 | Primary c=.08 | 0.582403 | 0.861765 | 0.303042 | 2451.22 | +0.008181 | +2.027% |
| G12-F1 | Shadow c=.06 | 0.580415 | 0.861574 | 0.299257 | 2449.83 | +0.006193 | +1.678% |
| G12-F2 | V3 | 0.578747 | 0.857663 | 0.299831 | 2291.95 | +0.000000 | +0.000% |
| G12-F2 | Unbounded λ=.30 | 0.580531 | 0.859173 | 0.301889 | 2266.76 | +0.001784 | +0.052% |
| G12-F2 | Primary c=.08 | 0.579623 | 0.859250 | 0.299995 | 2266.12 | +0.000875 | +0.015% |
| G12-F2 | Shadow c=.06 | 0.578849 | 0.859064 | 0.298635 | 2268.97 | +0.000102 | +0.006% |
| G12-F3 | V3 | 0.627449 | 0.881590 | 0.373309 | 2100.72 | +0.000000 | +0.000% |
| G12-F3 | Unbounded λ=.30 | 0.627128 | 0.882291 | 0.371966 | 2078.75 | -0.000321 | -0.182% |
| G12-F3 | Primary c=.08 | 0.628383 | 0.882682 | 0.374085 | 2081.39 | +0.000934 | +0.006% |
| G12-F3 | Shadow c=.06 | 0.627586 | 0.882615 | 0.372556 | 2084.01 | +0.000136 | +0.048% |

## Robust 및 pooled

| Candidate | Robust | Robust Δ | Positive folds | Minimum fold Δ | Pooled score | Pooled MAE kWh |
|---|---:|---:|---:|---:|---:|---:|
| V3 | 0.586244 | +0.000000 | 0/3 | +0.000000 | 0.600593 | 2236.34 |
| Unbounded λ=.30 | 0.591753 | +0.005509 | 2/3 | -0.000321 | 0.604212 | 2217.61 |
| Primary c=.08 | 0.590095 | +0.003851 | 3/3 | +0.000875 | 0.603513 | 2219.50 |
| Shadow c=.06 | 0.588833 | +0.002588 | 3/3 | +0.000102 | 0.602392 | 2221.18 |

## G2/G3 frozen confirmation

| Scope | Primary robust | V3 대비 | Positive folds | Worst fold Δ | Pooled Δ | MAE Δ kWh | Volume Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| G1 discovery | 0.590095 | +0.003851 | 3/3 | +0.000875 | +0.002920 | -16.84 | +0.550% |
| G2 confirmation | 0.642863 | -0.001238 | 1/3 | -0.004158 | +0.000080 | -26.82 | -0.314% |
| G3 confirmation | 0.566420 | +0.002471 | 2/3 | -0.000275 | +0.002199 | -24.13 | -0.022% |

G2에서 pooled score와 MAE만 보면 소폭 개선이지만, 사전 primary gate인 robust·positive-fold·worst-fold가 모두 실패했다. 결과를 본 뒤 `c=.06`이나 λ를 바꾸지 않았고 shadow는 판정에 사용하지 않았다.

## V2 epoch selector ablation

| Policy | Robust Δ | Positive folds | Worst fold Δ | Pooled Δ | MAE Δ kWh | 판정 |
|---|---:|---:|---:|---:|---:|---|
| S0 single 60일 official-best | +0.003851 | 3/3 | +0.000875 | +0.002920 | -16.84 | 유지 |
| S1 3-window prequential robust | +0.002565 | 2/3 | -0.004564 | +0.003950 | -34.09 | 탈락 |

S1은 F3를 개선했지만 F2를 음수로 만들었고 robust·positive-fold·worst-fold가 S0보다 나빠졌다. 따라서 `mean official - 0.3×std` selector는 구현과 artifact만 보존하고 기본 정책으로 승격하지 않는다.

## Alpha sweep

F1 discovery에서는 bounded score delta가 α=0.00 `+0.000367`, 0.75 `+0.003376`, 1.50 `+0.006588`, 2.25 `+0.008181` 순이었다. 상위 두 후보만 3-fold로 비교했다.

| Alpha | Robust Δ | Positive folds | Worst fold Δ | Pooled Δ | MAE Δ kWh | 판정 |
|---:|---:|---:|---:|---:|---:|---|
| 2.25 | +0.003851 | 3/3 | +0.000875 | +0.002920 | -16.84 | 유지 |
| 1.50 | +0.002386 | 1/3 | -0.000543 | +0.001510 | -17.04 | 탈락 |

낮은 alpha가 F1 bias를 줄이는 일부 효과는 있었지만 fold 안정성을 개선하지 못했다. F1 과대 volume의 원인을 alpha 하나로 설명할 수 없다는 판단도 유지한다.

## Compact feature ablation

`neural_compact_v1`은 importance selection 없이 다음 7개 고정 도메인 block으로 425개 feature를 선택했다.

| Block | Features |
|---|---:|
| source_summary | 216 |
| spatial_summary | 69 |
| raw_nwp_core | 49 |
| high_low_wind_regime | 41 |
| forecast_disagreement | 22 |
| base_time | 17 |
| limited_interactions | 11 |

Missing indicator allowlist는 G12-F1 최초 outer-train discovery 구간 8,664행에서만 만들었고 nullable compact feature가 없어 빈 목록으로 고정했다. 최종 입력은 425차원이다. 결과는 robust delta `-0.001860`, positive `1/3`, worst `-0.005521`로 탈락했다. 차원 축소 성공 자체를 성능 승격 근거로 사용하지 않는다.

## Seed ensemble

seed 42/43/44 각각의 capacity-clipped prediction을 먼저 평균한 뒤 V3 delta, `c=.08`, `λ=.30`, final capacity clip을 적용했다.

| Candidate | Robust Δ | Positive folds | Worst fold Δ | Pooled Δ | MAE Δ kWh |
|---|---:|---:|---:|---:|---:|
| Seed 42 | +0.003851 | 3/3 | +0.000875 | +0.002920 | -16.84 |
| Seed 42/43/44 평균 | +0.002714 | 3/3 | +0.001305 | +0.003538 | -18.57 |

Seed 평균은 worst-fold와 pooled를 개선했지만 사전 1순위인 robust가 낮아졌다. 따라서 안정성 shadow artifact로만 보존하고 incumbent나 primary 후보를 교체하지 않는다.

## Correction 제한 진단

| Fold | Candidate | Bound 적용 row | 비율 | Raw |delta| mean kWh |
|---|---|---:|---:|---:|
| G12-F1 | Primary c=.08 | 995 | 22.905% | 1132.52 |
| G12-F1 | Shadow c=.06 | 1539 | 35.428% | 1132.52 |
| G12-F2 | Primary c=.08 | 420 | 9.517% | 721.74 |
| G12-F2 | Shadow c=.06 | 754 | 17.086% | 721.74 |
| G12-F3 | Primary c=.08 | 766 | 8.726% | 739.75 |
| G12-F3 | Shadow c=.06 | 1443 | 16.439% | 739.75 |

F3에서 unbounded는 score delta `-0.000321`, FiCR `0.371966`이었고, primary는 score delta `+0.000934`, FiCR `0.374085`으로 회복됐다.

## Closeout 판정

- V1.1 bounded 정책: G2 confirmation 실패로 종료
- S1 selector: S0 대비 안정성 악화로 미승격
- alpha: 2.25 유지
- compact: robust 음수로 종료
- seed average: 안정성 shadow만 유지
- calibration: bias 전이성 근거가 없어 계속 보류
- residual TabM: expanding forward V3 OOF를 먼저 만드는 별도 V2.5 research track으로 분리
- submission: closeout 당시 미생성; 후속 G1 target-scoped score trial 생성

현재 운영 incumbent는 계속 `gbdt_weighted_ensemble_v3`다. G1 bounded 후보는 실점수 확인용 challenger이며, 이 closeout 결과를 본 뒤 λ, c 또는 fold 판정 규칙을 재조정하지 않았다.

## 무결성

- Contract SHA-256: `32d43b470c9756f7fc8a389542c82b4247e5970cfc69be8d17a14afafd3ac94e`
- Primary prediction SHA-256: `296848f79008de4532488aab9a62cd42008ebf9dfd5a3796009b734583e0cf48`
- Shadow prediction SHA-256: `cf2edf3f3fc7f9fe20b149ed95c10842f4aaa2aee8678798d160afa84ea39bc4`
- V1.1 G1 zero-fit recomposition 신규 model fit: `0`
- V2 추가 GPU run: S1 3개, alpha 5개, compact canonical 3개, seed 6개
- canonical compact source: `8dd4c980bad2-e4397d246735`
- canonical seed source: `fbcfe6d66b9b-c782aec102aa`
- closeout 시점 submission 생성: `false`

## 후속 G1 target-scoped 제출 후보

- Run: `gbdt_v3_tabm_g1_bounded_l030_c008_s42`
- Final epoch policy: 전체 학습 구간의 마지막 60일 official-best S0
- Selected epoch: `9` (inner official `0.694413`)
- Full refit: G1 label이 존재하는 `26,200`행, missing-label `104`행 제외
- Test prediction: `8,760`행
- G1 정책: `clip(V3 + .30 × clip(TabM - V3, -.08C, +.08C), 0, C)`
- G2/G3: V3 anchor와 persisted numeric value가 bit-identical
- G1 평균 이동: `-7.961 kWh`
- G1 평균 절대 이동: `239.441 kWh`
- G1 최대 절대 이동: `518.400 kWh`
- G1 volume delta: `-0.101376%`
- G1 correlation with V3: `0.998903`
- 제출 파일: `open/gbdt_v3_tabm_g1_bounded_l030_c008_s42_submit.csv`
- 제출 SHA-256: `3d5473910efda82f571e122c74aed636f8e2941199b13f498ec4a60647003baa`
- TabM test prediction SHA-256: `7c383fa724b3f6cc5796d50f42ff71a843bdd03e3180d45cea50023977a3ffe2`
- 상태: `SUBMISSION_READY_SCORE_PENDING`
