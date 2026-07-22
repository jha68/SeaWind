# TabM V1.1 Bounded Correction G1 Retrospective

## 결론

- 상태: `STABLE_PORTFOLIO_CANDIDATE / G2_G3_CONFIRMATION_PENDING / NO_SUBMISSION`
- Primary: `λ=0.30`, `c=0.08`
- Shadow: `λ=0.30`, `c=0.06` (`diagnostic_only`)
- Primary robust: `0.590095` (V3 대비 `+0.003851`)
- Positive fold: `3/3`

저장된 G1 V3·TabM OOF만 재조합한 zero-fit 결과다. Primary는 unbounded 30% blend보다 robust 절대값은 낮지만 F3 손실을 양수로 전환하고 세 fold의 방향을 모두 양수로 맞춘 안정성 후보다. G1 결과를 본 뒤 고정했으므로 G2/G3 확인 전에는 승격하거나 submission을 만들지 않는다.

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

## Confirmation 계약

G2/G3에서는 λ, c, clipping 순서, target capacity, TabM architecture, alpha, seed, epoch policy, V3 anchor와 V3 weight를 변경하지 않는다. Primary `c=.08`만 승격 판정에 사용하고 shadow `c=.06`은 결과와 관계없이 진단용으로 유지한다.

다음 학습 단계는 alpha sweep이 아니라 S0 단일-window selector와 S1 3-window prequential robust selector 비교다. Calibration과 residual TabM은 이번 V2 실행 범위에서 제외한다.

## 무결성

- Contract SHA-256: `32d43b470c9756f7fc8a389542c82b4247e5970cfc69be8d17a14afafd3ac94e`
- Primary prediction SHA-256: `296848f79008de4532488aab9a62cd42008ebf9dfd5a3796009b734583e0cf48`
- Shadow prediction SHA-256: `cf2edf3f3fc7f9fe20b149ed95c10842f4aaa2aee8678798d160afa84ea39bc4`
- 신규 model fit: `0`
- submission 생성: `false`
