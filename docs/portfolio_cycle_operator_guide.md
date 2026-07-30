# Portfolio Cycle 운영 가이드

이 문서는 설계 4의 Cycle 0 Foundation을 운영하는 순서를 고정한다. 핵심은
팀원 artifact가 없어도 reconstructed parent로 연구를 시작할 수 있게 하되,
F2·F3 label과 leaderboard 결과가 후보 선택에 역류하지 않도록 프로세스를
분리하는 것이다.

## 1. 역할과 접근 경로

| 역할 | 읽기 허용 | 쓰기 허용 | 금지 |
|---|---|---|---|
| Model Trainer | signed manifest가 허용한 `training_labels/authorized/`, `inference_context/authorized/` | checkpoint, raw model output | 현재 validation의 `evaluation_labels/restricted/` |
| Prediction Writer | raw model output, `inference_context/authorized/` | `predictions/unsealed/`, `predictions/sealed/` | prediction artifact의 `actual`, `is_official` |
| Evaluator | sealed prediction, authorized context, restricted label | batch가 닫힌 뒤 `metrics/released/` | 미완료 batch의 개별 metric 공개 |
| Selection/Governance | sealed policy manifest, released metric, gate calibration | gate matrix와 Stage 4 decision | restricted label root, leaderboard evidence |
| Full Refit | Stage 4 승인 policy와 signed decision | full model, test prediction | component·scope·cap·weight·router 재선택 |

Capacity는 label이 아니라 inference context다. clipping의 source of truth는 항상
`inference_context/authorized/`이며, restricted label에 capacity가 중복돼
있다면 exact hash/value parity를 검사한다.

## 2. Cycle 0 실행 순서

먼저 과거 evidence만으로 gate를 calibration한다.

```bash
uv run --extra portfolio python calibrate_portfolio_gates.py \
  --config configs/portfolio_gate_calibration_v1.json \
  --history-root reports/portfolio_calibration_history \
  --output-root reports/portfolio/calibration_v1
```

`gate_calibration.json`의 `sealed=true`와 source hash를 확인한 뒤 cycle을
초기화한다.

```bash
uv run --extra portfolio python initialize_portfolio_cycle.py \
  --blueprint configs/portfolio_cycle1_blueprint.json \
  --data-root /config/workspace/SeaWind/open \
  --local-artifact-root /config/workspace/SeaWind \
  --gate-calibration reports/portfolio/calibration_v1/gate_calibration.json \
  --output-root reports/portfolio/cycle_001
```

Parent 우선순위는 다음과 같다.

1. signed OOF/test/code-config package가 완전한 V9.3 `EXACT_IMPORTED`
2. 현재 frozen code로 exact policy를 복원한 `RECONSTRUCTED_EXACT_POLICY`
3. exact policy 복원이 불가능하지만 full OOF/test coverage를 가진
   `RECONSTRUCTED_APPROXIMATION`

V9.3 public score는 어느 경우에도 immutable benchmark로 별도 유지한다.
Reconstructed parent의 OOF delta를 V9.3 delta라고 기록하지 않는다.

## 3. F1, F2, F3 batch 순서

F1에서는 contract에 등록된 후보를 탐색하고 각 axis survivor를 최대 하나
동결한다. Stage 1 score screen은 F1의 첫 30 complete operational days만
사용하고 나머지 F1 discovery와 겹치지 않는다.

F2 순서는 다음과 같다.

1. expected prediction slot 등록과 contract freeze
2. 모든 slot을 `PREDICTIONS_SEALED`, `TECHNICAL_FAILED`, `CANCELLED`,
   `UNAVAILABLE` 중 하나로 종결
3. F1 survivor가 없던 policy는 별도 `NOT_ELIGIBLE`로 기록
4. F2 batch seal
5. metric release
6. 사전 정의된 F1+F2 갱신 규칙 실행
7. F3 contract freeze
8. signed label-access manifest 발급
9. 그 뒤에만 F2 label을 F3 training에서 사용

F3 batch에는 parent control, eligible individual policy, 사전 동결된 단 하나의
P4 module subset을 포함한다. Best-single은 별도 prediction이 아니라 기존
individual artifact reference다. F3 batch 전체가 닫힐 때까지 어떤 F3 metric도
selection 코드에 공개하지 않는다.

## 4. Prediction 생성

```bash
uv run --extra portfolio python portfolio_prediction_writer.py \
  --cycle-root reports/portfolio/cycle_001 \
  --raw-prediction /path/to/raw.parquet \
  --prediction-column prediction \
  --authorized-context /path/to/context.parquet \
  --output reports/portfolio/cycle_001/predictions/sealed/artifact.parquet
```

Prediction key는
`protocol_id,target,fold_id,forecast_kst_dtm`이고, sealed file에는 label을 넣지
않는다. File SHA-256과 canonical content hash를 모두 registry에 기록한다.

## 5. 실패 복구

- Support 부족: identity fallback을 명시하고 fold는 평가에 남긴다.
- Runtime 오류: 같은 config·seed·environment·device contract에서만 동일
  `run_id` 아래 새 `attempt_id`를 발급한다.
- Schema mismatch, non-finite embedding, checkpoint 손상: 조용한 identity
  대체가 아니라 `TECHNICAL_FAILED`다.
- F1 survivor 없음: `UNAVAILABLE`이 아니라 `NOT_ELIGIBLE`이다.
- Artifact가 실제로 없거나 실행 불가능: `UNAVAILABLE`이다.
- Sealed artifact나 DECIDED record 변조: root manifest가 깨지므로 새 lineage가
  필요하다.

실패한 seed만 제외하고 seed 평균을 다시 만들면 안 된다. Frozen seed contract의
모든 seed가 완성되지 않으면 해당 aggregate는 technical failure다.

## 6. Stage 4 이후

Stage 4에서 gate matrix, automatic outcome, submission role, next-parent 결과를
leaderboard 전에 봉인한다. 기본은 `manual_override=false`이며 수동 개입은
HOLD·REJECT처럼 더 보수적인 방향만 허용한다.

Stage 4 승인 뒤에만 full refit과 submission을 만든다. Full refit은 전체 이력으로
coefficient를 다시 fit할 수 있지만 component, target scope, cap, weight,
preprocessing, seed aggregation, router 단계, phase ordering, feature subset을
바꿀 수 없다.

Leaderboard probe는 이미 봉인된 다음 역할만 사용한다.

- Submission A — Cycle-approved
- Submission B — Bounded upside
- Submission C — Orthogonal diversity

Public 결과로 promotion, cap, weight, router coefficient, protocol 가중치를
바꾸지 않는다. 결과는 submission champion registry 갱신과 다음 cycle에서
조사할 오류 축의 우선순위에만 사용한다.
