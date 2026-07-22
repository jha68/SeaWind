# TabM V2 실행 계획

## 실행 결과 및 terminal state

- terminal state: `CLOSED_NO_PROMOTION_G2_CONFIRMATION_FAILED`
- V1.1 primary는 G1 robust delta `+0.003851`, positive `3/3`이었으나 frozen G2에서
  robust delta `-0.001238`, positive `1/3`, worst fold `-0.004158`로 실패했다.
- S1 prequential selector는 S0보다 robust·positive-fold·worst-fold가 악화돼 미승격이다.
- Alpha는 `2.25`를 유지한다. `1.5`는 3-fold positive `1/3`이었다.
- `neural_compact_v1`은 425차원 계약을 구현했지만 robust delta `-0.001860`으로 탈락했다.
- Seed 42/43/44 평균은 worst fold와 pooled를 개선했지만 robust가 seed42보다 낮아
  shadow artifact로만 보존한다.
- Calibration은 계속 보류하고 residual TabM은 forward V3 OOF를 전제로 한 V2.5
  research track으로 남긴다. Submission은 생성하지 않았다.

상세 수치와 lineage는 `reports/tabm_v11_bounded_report_ko.md`에 고정한다. 아래 내용은
결과를 보기 전에 동결했던 실행 계약이다.

## 범위와 원칙

TabM V2의 첫 변경 축은 epoch selector 하나다. Alpha, feature family, architecture,
optimizer, seed와 portfolio 정책을 동시에 바꾸지 않는다. Calibration은 전이성 증거가
부족해 보류하고 residual TabM은 forward V3 OOF가 필요한 별도 V2.5 연구 트랙으로
분리한다.

## Phase A — V1.1 zero-fit bounded correction

Primary 정책은 다음과 같이 고정한다.

```text
P = clip(V3 + 0.30 × clip(TabM - V3, -0.08C, +0.08C), 0, C)
```

Shadow `c=.06`도 동시에 계산하지만 `diagnostic_only`이며 승격 판단에는 사용하지
않는다. 정책 계약은 `configs/tabm_v11_bounded_contract.json`, evaluator는
`evaluate_tabm_v11_bounded.py`다.

G2/G3 확인에서는 다음을 변경하지 않는다.

- `λ=.30`, primary `c=.08`, shadow `c=.06`
- TabM prediction capacity clip → delta → symmetric cap → λ → final clip 순서
- target별 frozen capacity
- TabM architecture, generation alpha `2.25`, seed `42`
- S0 단일 60일 official-best epoch 정책
- `gbdt_weighted_ensemble_v3` anchor와 저장된 V3 weight

G1 결과는 retrospective discovery로만 기록하며 G2/G3 확인 전 submission이나 incumbent
교체를 만들지 않는다.

## Phase B — S0/S1 epoch-selection ablation

### S0

- outer-train 마지막 60일을 단일 inner validation으로 사용
- inner official score 최대 epoch 선택
- 기존 `train_tabm_v1.py` 결과를 재사용

### S1

- outer-train 마지막 180일을 60일씩 W1/W2/W3으로 분할
- 각 window를 별도 expanding-window 모델로 학습
- 모든 window에서 평가된 공통 epoch만 후보로 사용
- epoch별 primary score:

```text
mean(window official score) - 0.3 × std(window official score)
```

- 최고 primary score의 `0.001` 이내 후보에만 다음 tie-break를 순서대로 적용
  1. mean 1-nMAE 내림차순
  2. mean absolute normalized bias 오름차순
  3. mean absolute volume deviation 오름차순
  4. epoch 오름차순
- 선택한 epoch 수로 outer-train 전체를 처음부터 재학습

`0.001` tolerance 후보를 만든 뒤 robust score를 다시 첫 정렬 키로 사용하면 tolerance가
무효가 되므로 tie-break 단계에서는 robust score를 재정렬하지 않는다.

S1 entrypoint는 `train_tabm_v2.py`, 실행 config는 다음 세 개다.

- `configs/tabm_v2_s1_g1f1.json`
- `configs/tabm_v2_s1_g1f2.json`
- `configs/tabm_v2_s1_g1f3.json`

### 고정 축

- generation alpha `2.25`
- `spatial_full`
- seed `42`
- TabM `k=16`, block `2×256`, dropout `0.1`
- learning rate `0.001`, weight decay `0.0001`
- batch `512`, BF16, patience `12`
- primary bounded portfolio `λ=.30, c=.08`

### 승격 gate

S1은 S0 대비 다음을 함께 본다.

- bounded blend robust 개선
- minimum fold delta 개선
- positive fold 수 유지 또는 증가
- pooled MAE 악화 없음
- bias와 prediction-volume의 fold variance 감소

평균 score 하나만으로 selector를 승격하지 않는다. 4원/3원/0원 transition과 actual
generation mass는 분석 artifact로만 저장하고 selector objective에는 넣지 않는다.

## Phase C — Alpha sweep

S0/S1 중 하나를 고정한 뒤 다음만 비교한다.

```text
alpha ∈ {0.0, 0.75, 1.5, 2.25}
```

Ranking은 bounded blend robust, minimum fold delta, positive fold 수, pooled score,
pooled MAE, pooled volume delta, standalone score 순이다. 상위 두 후보만 compact feature
단계로 넘긴다.

## Phase D — Compact feature와 seed ensemble

Compact feature는 도메인 기반 고정 feature-block allowlist로 정의한다. Missing indicator는
fold 관측 결과가 아니라 config에 고정된 nullable allowlist에만 생성한다. 목표 차원
`200~500`은 예상 규모일 뿐 selection target으로 쓰지 않는다.

최종 1~2개 설정에만 seed `42/43/44`를 적용한다.

```text
seed별 raw prediction
→ seed별 capacity clip
→ seed 평균
→ V3 delta
→ c=.08 bound
→ λ=.30
→ final capacity clip
```

최고 seed를 선택하지 않는다.

## 보류 항목

- Bias/volume/affine calibration: prequential window 두 개 이상에서 bias 부호와 크기의
  전이성이 확인될 때만 재개
- Residual TabM: expanding forward V3 OOF와 component provenance를 먼저 구축한 뒤
  V2.5 research branch에서 실행
- Submission: G2/G3 confirmation 및 selector gate 전에는 생성하지 않음
