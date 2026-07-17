# GBDT V6 Core Closeout Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** V6의 Phase 0~4A 실행 결과를 검증 가능한 단일 analysis closeout으로 고정하고, V3 유지·Phase 5/6 미개방·외부데이터 제출 차단 상태를 대시보드와 문서에 정확히 게시한다.

**Architecture:** 새 `closeout_gbdt_v6.py`가 기존 decision artifact와 public registry를 읽어 교차검증하고 strict JSON/한국어 보고서/manifest 갱신을 담당한다. `report_results.py`는 `reports/analysis_runs`의 closeout만 전용 renderer로 표시하며 prediction run을 만들지 않는다. 후보 재학습·새 예측·제출 파일 생성은 전혀 하지 않는다.

**Tech Stack:** Python 3.12, pandas, pathlib, pytest, 기존 strict JSON/dashboard pipeline

## Global Constraints

- 기준 명세: `docs/superpowers/specs/2026-07-17-gbdt-v6-core-closeout-design.md`
- 작업 디렉터리: `/config/workspace/SeaWind`
- Python/pytest는 반드시 `.venv/bin/python`, `.venv/bin/pytest`를 사용한다.
- 사용자 소유 변경인 `reports/analysis_runs/gbdt_v4_candidate_diagnostics.json`, `data/processed/api_checks/external_data/`, `logs/`는 수정·삭제·커밋하지 않는다.
- V6 후보를 재학습하거나 threshold를 재탐색하지 않는다.
- `open/gbdt_v6_lgb_external_control_submit.csv`는 기존 Phase 1 control artifact이므로 삭제하지 않는다. 금지 대상은 최종 V6 submission/weight/composition artifact다.
- closeout analysis JSON은 `reports/analysis_runs`에만 생성한다. `reports/runs/gbdt_v6_core_closeout.json`은 만들지 않는다.
- 출력 JSON은 `allow_nan=False`; NaN/Infinity를 `null`로 바꾸지 않고 실패시킨다.
- manifest 자기참조를 피하기 위해 closeout에는 **갱신 전 manifest SHA256**을 `input_manifest_sha256`으로 기록하고, 갱신 후 manifest에는 closeout 산출물 SHA256을 기록한다.
- 각 task 완료 후 해당 task가 변경한 파일만 명시적으로 stage/commit한다.

---

## Task 1: Closeout 입력 검증과 상태 집계기를 TDD로 구현

**Files:**

- Create: `closeout_gbdt_v6.py`
- Create: `tests/test_closeout_gbdt_v6.py`
- Read only: `configs/gbdt_v6_artifact_manifest.json`
- Read only: `reports/analysis_runs/gbdt_v6_phase0_decision.json`
- Read only: `reports/gbdt_v6_candidate_decisions.json`
- Read only: `reports/gbdt_v6_phase3a_decisions.json`
- Read only: `reports/gbdt_v6_phase4a_decisions.json`
- Read only: `reports/submissions/gbdt_v4_submission_registry.csv`

- [ ] **Step 1: 먼저 실패하는 단위 테스트를 작성한다.**

`tests/test_closeout_gbdt_v6.py`에 임시 디렉터리 fixture와 최소 canonical payload를 만들고 아래 계약을 테스트한다.

```python
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from closeout_gbdt_v6 import (
    FROZEN_V3_ACTUAL,
    build_v6_closeout_state,
    validate_strict_json,
)


def test_build_v6_closeout_state_retains_v3(v6_fixture: dict[str, Path]) -> None:
    state = build_v6_closeout_state(
        root=v6_fixture["root"],
        manifest_path=v6_fixture["manifest"],
        registry_path=v6_fixture["registry"],
    )
    assert state["analysis_type"] == "gbdt_v6_core_closeout"
    assert state["core_status"] == "COMPLETE"
    assert state["promotion_decision"] == "RETAIN_V3"
    assert state["recommended_run_id"] == "gbdt_weighted_ensemble_v3"
    assert state["recommended_actual"] == FROZEN_V3_ACTUAL
    assert state["survivor_counts"] == {
        "phase2_direct": 0,
        "phase3a_conditional": 2,
        "phase4a_strong": 0,
    }
    assert state["phase5_status"] == "NOT_OPENED_BY_GATE"
    assert state["phase6_status"] == "BLOCKED_NO_SURVIVOR_AND_PROVENANCE"
    assert state["final_submission_path"] is None
    assert state["weight_path"] is None


def test_closeout_rejects_strong_phase4a_branch(v6_fixture: dict[str, Path]) -> None:
    path = v6_fixture["phase4a"]
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["strong_pass_count"] = 1
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="strong_pass_count"):
        build_v6_closeout_state(
            v6_fixture["root"], v6_fixture["manifest"], v6_fixture["registry"]
        )


def test_closeout_rejects_v3_score_drift(v6_fixture: dict[str, Path]) -> None:
    registry = pd.read_csv(v6_fixture["registry"])
    registry.loc[registry["run_id"].eq("gbdt_weighted_ensemble_v3"), "actual_ficr"] += 1e-6
    registry.to_csv(v6_fixture["registry"], index=False)
    with pytest.raises(ValueError, match="V3 actual"):
        build_v6_closeout_state(
            v6_fixture["root"], v6_fixture["manifest"], v6_fixture["registry"]
        )


def test_validate_strict_json_rejects_non_finite(tmp_path: Path) -> None:
    path = tmp_path / "invalid.json"
    path.write_text('{"value": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="strict JSON"):
        validate_strict_json(path)
```

Fixture의 실제 상태값은 다음으로 고정한다.

```python
phase0 = {
    "phase0_local_gate": "PASS",
    "phase0_submission_gate": "BLOCKED_PROVENANCE",
    "phase1_authorized": True,
}
phase2 = {"direct_promotion_count": 0, "phase3_authorized_count": 2}
phase3a = {"conditional_only_count": 2, "family_transfer_confirmed_count": 0}
phase4a = {
    "strong_pass_count": 0,
    "phase5_status": "CLOSED_NO_DETECTABLE_REGIME",
    "submission_authorized": False,
}
```

- [ ] **Step 2: 테스트가 예상대로 실패하는지 확인한다.**

Run:

```bash
.venv/bin/pytest tests/test_closeout_gbdt_v6.py -v
```

Expected: `ModuleNotFoundError: No module named 'closeout_gbdt_v6'`.

- [ ] **Step 3: 입력 resolver와 strict parser를 구현한다.**

`closeout_gbdt_v6.py`에 다음 public interface와 상수를 구현한다.

```python
FROZEN_V3_ACTUAL = {
    "total": 0.6291529638,
    "one_minus_nmae": 0.8698336600,
    "ficr": 0.3884722676,
}

CANONICAL_INPUT_ROLES = {
    "phase0": "reports/analysis_runs/gbdt_v6_phase0_decision.json",
    "phase2": "reports/gbdt_v6_candidate_decisions.json",
    "phase3a": "reports/gbdt_v6_phase3a_decisions.json",
    "phase4a": "reports/gbdt_v6_phase4a_decisions.json",
    "v6_plan": "docs/gbdt_weighted_ensemble_upgrade_plan_v6.md",
    "anchor_registry": "configs/gbdt_v6_anchor_registry.json",
}

FORBIDDEN_FINAL_ARTIFACTS = (
    "open/gbdt_weighted_ensemble_v6_submit.csv",
    "configs/gbdt_v6_final_weights.json",
    "reports/analysis_runs/gbdt_v6_phase5_forward_nested.json",
    "reports/analysis_runs/gbdt_v6_phase6_submission_decision.json",
)

PUBLIC_INTERFACES = (
    "file_sha256(path: Path) -> str",
    "validate_strict_json(path: Path) -> dict[str, object]",
    "resolve_v6_closeout_inputs(root: Path, manifest_path: Path) -> dict[str, Path]",
    "build_v6_closeout_state(root: Path, manifest_path: Path, registry_path: Path) -> dict[str, object]",
)
```

위 문자열 tuple을 실제 코드에 넣는다는 뜻이 아니라 구현해야 할 공개 interface의 정확한 이름과 type contract다. `validate_strict_json`은 `json.loads`의 `parse_constant` callback에서 즉시 `ValueError`를 발생시킨다. `resolve_v6_closeout_inputs`는 manifest에 등록된 phase 경로를 우선하되 위 역할과 일치하지 않으면 실패한다. 각 입력의 상대경로와 SHA256을 state의 `input_artifacts`에 기록한다.

- [ ] **Step 4: 상태 간 모순과 실제 점수를 검증한다.**

집계 규칙을 정확히 구현한다.

```python
assert phase2["direct_promotion_count"] == 0
assert phase3a["conditional_only_count"] == 2
assert phase4a["strong_pass_count"] == 0
assert phase4a["phase5_status"] == "CLOSED_NO_DETECTABLE_REGIME"
assert phase4a["submission_authorized"] is False
```

Registry에서 `run_id == "gbdt_weighted_ensemble_v3"`인 행이 정확히 하나인지 확인하고 다음 column을 `1e-12` absolute tolerance로 비교한다.

```text
actual_total_score       -> total
actual_one_minus_nmae    -> one_minus_nmae
actual_ficr              -> ficr
```

최종 state에는 다음 고정 필드를 포함한다.

```python
{
    "run_id": "gbdt_v6_core_closeout",
    "run_type": "analysis",
    "analysis_type": "gbdt_v6_core_closeout",
    "core_status": "COMPLETE",
    "promotion_decision": "RETAIN_V3",
    "recommended_run_id": "gbdt_weighted_ensemble_v3",
    "phase5_status": "NOT_OPENED_BY_GATE",
    "phase6_status": "BLOCKED_NO_SURVIVOR_AND_PROVENANCE",
    "composition_status": "SKIPPED_NO_STRONG_EXTERNAL_REGIME",
    "v6_prediction_status": "NOT_CREATED_BY_GATE",
    "final_submission_path": None,
    "weight_path": None,
}
```

V7 handoff는 설계 명세의 세 가설만 허용한다. 미래 run ID나 score는 넣지 않는다.

- [ ] **Step 5: 단위 테스트를 통과시킨다.**

Run:

```bash
.venv/bin/pytest tests/test_closeout_gbdt_v6.py -v
```

Expected: all tests pass.

- [ ] **Step 6: Task 1을 커밋한다.**

```bash
git add closeout_gbdt_v6.py tests/test_closeout_gbdt_v6.py
git commit -m "feat: build validated GBDT V6 closeout state"
```

---

## Task 2: Strict writer, 한국어 보고서, manifest와 V6 계획 상태 갱신

**Files:**

- Modify: `closeout_gbdt_v6.py`
- Modify: `tests/test_closeout_gbdt_v6.py`
- Modify at runtime: `configs/gbdt_v6_artifact_manifest.json`
- Modify at runtime: `docs/gbdt_weighted_ensemble_upgrade_plan_v6.md`
- Create at runtime: `reports/analysis_runs/gbdt_v6_core_closeout.json`
- Create at runtime: `reports/gbdt_v6_core_closeout_report_ko.md`

- [ ] **Step 1: 먼저 writer 계약 테스트를 추가한다.**

다음을 검증한다.

```python
def test_write_v6_closeout_updates_manifest_without_prediction_duplicate(
    v6_fixture: dict[str, Path],
) -> None:
    state = build_v6_closeout_state(
        v6_fixture["root"], v6_fixture["manifest"], v6_fixture["registry"]
    )
    outputs = write_v6_closeout(
        root=v6_fixture["root"],
        state=state,
        manifest_path=v6_fixture["manifest"],
        plan_path=v6_fixture["plan"],
    )
    payload = json.loads(outputs["analysis"].read_text(encoding="utf-8"))
    assert payload["final_submission_path"] is None
    assert payload["weight_path"] is None
    assert not (v6_fixture["root"] / "reports/runs/gbdt_v6_core_closeout.json").exists()
    manifest = json.loads(v6_fixture["manifest"].read_text(encoding="utf-8"))
    assert manifest["closeout"]["analysis"] == "reports/analysis_runs/gbdt_v6_core_closeout.json"
    assert manifest["closeout"]["analysis_sha256"] == file_sha256(outputs["analysis"])
    assert "Core status: `COMPLETE / RETAIN_V3`" in v6_fixture["plan"].read_text(encoding="utf-8")
```

추가로 두 번째 실행에서 같은 의미의 closeout block을 중복 추가하지 않는 idempotence test와, final artifact가 존재하면 writer가 실패하는 test를 작성한다.

- [ ] **Step 2: 테스트가 writer 미구현으로 실패하는지 확인한다.**

```bash
.venv/bin/pytest tests/test_closeout_gbdt_v6.py -k 'write or final_artifact' -v
```

- [ ] **Step 3: report와 writer를 구현한다.**

다음 interface를 추가한다.

```text
build_v6_closeout_report(state: Mapping[str, object]) -> str
update_v6_manifest(manifest_path: Path, analysis_path: Path, report_path: Path) -> None
update_v6_plan_closeout(plan_path: Path, state: Mapping[str, object]) -> None
write_v6_closeout(root: Path, state: Mapping[str, object], manifest_path: Path, plan_path: Path) -> dict[str, Path]
```

한국어 보고서는 최소 다음 표를 포함한다.

```text
Phase | 질문 | 종료 상태 | 생존 수 | 해석
0     | 외부데이터 local/submission 적격성 | COMPLETE/BLOCKED_PROVENANCE
1     | integration/control parity          | COMPLETE
2     | direct model promotion              | CLOSED / 0
3A    | conditional family candidates       | COMPLETE / 2
4A    | detectable correction regime        | CLOSED / 0
5     | forward-nested composition          | NOT_OPENED_BY_GATE
6     | information submission              | BLOCKED_NO_SURVIVOR_AND_PROVENANCE
```

Manifest의 `closeout` block은 다음 schema로 고정한다.

```python
closeout_manifest = {
    "analysis": "reports/analysis_runs/gbdt_v6_core_closeout.json",
    "analysis_sha256": file_sha256(analysis_path),
    "report": "reports/gbdt_v6_core_closeout_report_ko.md",
    "report_sha256": file_sha256(report_path),
    "prediction": None,
    "final_submission": None,
    "final_weights": None,
}
```

V6 계획 문서에는 marker 기반으로 정확히 한 번 다음 상태 블록을 삽입하거나 교체한다.

```markdown
<!-- GBDT_V6_CORE_CLOSEOUT_START -->
## Core closeout

- Core status: `COMPLETE / RETAIN_V3`
- Recommended run: `gbdt_weighted_ensemble_v3`
- Phase 4A strong pass: `0`
- Phase 5: `NOT_OPENED_BY_GATE`
- Phase 6: `BLOCKED_NO_SURVIVOR_AND_PROVENANCE`
- Final submission: `null`
- Final weights: `null`
<!-- GBDT_V6_CORE_CLOSEOUT_END -->
```

- [ ] **Step 4: CLI를 구현한다.**

```bash
.venv/bin/python closeout_gbdt_v6.py \
  --manifest configs/gbdt_v6_artifact_manifest.json \
  --registry reports/submissions/gbdt_v4_submission_registry.csv \
  --plan docs/gbdt_weighted_ensemble_upgrade_plan_v6.md
```

CLI는 JSON 한 줄로 `core_status`, `promotion_decision`, `analysis_path`, `report_path`만 stdout에 출력한다. 예외 시 일부 closeout 파일을 남기지 않도록 먼저 모든 검증과 문자열 생성을 끝낸 뒤 write한다.

- [ ] **Step 5: writer 테스트를 통과시킨다.**

```bash
.venv/bin/pytest tests/test_closeout_gbdt_v6.py -v
```

- [ ] **Step 6: Task 2를 커밋한다.**

```bash
git add closeout_gbdt_v6.py tests/test_closeout_gbdt_v6.py
git commit -m "feat: persist GBDT V6 closeout artifacts"
```

실제 runtime artifact와 문서 갱신은 Task 4 실행 후 별도 커밋한다.

---

## Task 3: V6 closeout 전용 대시보드 renderer 추가

**Files:**

- Modify: `report_results.py`
- Create: `tests/test_gbdt_v6_closeout_dashboard_scope.py`

- [ ] **Step 1: 먼저 실패하는 renderer/scope 테스트를 작성한다.**

```python
from pathlib import Path


REPORT_RESULTS = Path("report_results.py").read_text(encoding="utf-8")


def test_v6_closeout_has_dedicated_analysis_renderer() -> None:
    assert "function renderGbdtV6CoreCloseout(run)" in REPORT_RESULTS
    assert "run.analysis_type === 'gbdt_v6_core_closeout'" in REPORT_RESULTS
    assert "renderGbdtV6CoreCloseout(run)" in REPORT_RESULTS


def test_v6_closeout_does_not_require_prediction_run_copy() -> None:
    assert "reports/runs/gbdt_v6_core_closeout.json" not in REPORT_RESULTS
```

Rendered HTML fixture에는 `COMPLETE / RETAIN_V3`, `Phase 4A strong pass`, `NOT_OPENED_BY_GATE`, `BLOCKED`, `NOT_CREATED`가 포함되는지 확인한다.

- [ ] **Step 2: 테스트가 실패하는지 확인한다.**

```bash
.venv/bin/pytest tests/test_gbdt_v6_closeout_dashboard_scope.py -v
```

- [ ] **Step 3: renderer와 dispatch를 구현한다.**

`report_results.py`의 기존 `renderGbdtV6Phase4A` 인접 위치에 `renderGbdtV6CoreCloseout(run)`을 추가한다. 화면 구성은 다음으로 고정한다.

- 상단 상태 카드 6개: core, recommendation, Phase 2 direct, Phase 4A strong, Phase 5, provenance/V6 submit
- Phase 0~6 timeline
- V3 실제 total/1-nMAE/FiCR 표
- `team benchmark`는 context-only badge와 artifact unavailable 설명
- V7 handoff 가설 3개
- Phase 2~4A 기존 analysis run 링크

Dispatch는 일반 prediction renderer보다 먼저 실행한다.

```javascript
if (run.analysis_type === 'gbdt_v6_core_closeout') {
  renderGbdtV6CoreCloseout(run);
  return;
}
```

- [ ] **Step 4: renderer 테스트를 통과시킨다.**

```bash
.venv/bin/pytest tests/test_gbdt_v6_closeout_dashboard_scope.py -v
```

- [ ] **Step 5: Task 3을 커밋한다.**

```bash
git add report_results.py tests/test_gbdt_v6_closeout_dashboard_scope.py
git commit -m "feat: render GBDT V6 closeout dashboard"
```

---

## Task 4: 실제 closeout 생성, dashboard 재게시, 전체 회귀 검증

**Files:**

- Create: `reports/analysis_runs/gbdt_v6_core_closeout.json`
- Create: `reports/gbdt_v6_core_closeout_report_ko.md`
- Modify: `configs/gbdt_v6_artifact_manifest.json`
- Modify: `docs/gbdt_weighted_ensemble_upgrade_plan_v6.md`
- Modify: `reports/results_manifest.json`
- Modify: dashboard HTML generated by `report_results.py`

- [ ] **Step 1: closeout을 실제 canonical artifact로 생성한다.**

```bash
.venv/bin/python closeout_gbdt_v6.py \
  --manifest configs/gbdt_v6_artifact_manifest.json \
  --registry reports/submissions/gbdt_v4_submission_registry.csv \
  --plan docs/gbdt_weighted_ensemble_upgrade_plan_v6.md
```

Expected stdout:

```json
{"core_status":"COMPLETE","promotion_decision":"RETAIN_V3","analysis_path":"reports/analysis_runs/gbdt_v6_core_closeout.json","report_path":"reports/gbdt_v6_core_closeout_report_ko.md"}
```

- [ ] **Step 2: 대시보드를 재생성한다.**

```bash
.venv/bin/python -c "from report_results import build_dashboard; build_dashboard()"
```

- [ ] **Step 3: 산출물과 금지 artifact를 점검한다.**

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path

p = json.loads(Path("reports/analysis_runs/gbdt_v6_core_closeout.json").read_text())
assert p["core_status"] == "COMPLETE"
assert p["promotion_decision"] == "RETAIN_V3"
assert p["survivor_counts"]["phase4a_strong"] == 0
assert p["final_submission_path"] is None
assert p["weight_path"] is None
assert not Path("reports/runs/gbdt_v6_core_closeout.json").exists()
assert not Path("open/gbdt_weighted_ensemble_v6_submit.csv").exists()
assert not Path("configs/gbdt_v6_final_weights.json").exists()
PY
```

- [ ] **Step 4: targeted와 full regression suite를 실행한다.**

```bash
.venv/bin/pytest \
  tests/test_closeout_gbdt_v6.py \
  tests/test_gbdt_v6_closeout_dashboard_scope.py \
  tests/test_v4_dashboard_scope.py \
  -v
.venv/bin/pytest -q
```

Expected: all tests pass.

- [ ] **Step 5: dashboard 크기와 strict JSON을 검증한다.**

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path

for path in (
    Path("reports/analysis_runs/gbdt_v6_core_closeout.json"),
    Path("configs/gbdt_v6_artifact_manifest.json"),
    Path("reports/results_manifest.json"),
):
    json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))

html = Path("reports/dashboard.html")
assert html.exists()
assert html.stat().st_size < 4 * 1024 * 1024
assert "gbdt_v6_core_closeout" in html.read_text(encoding="utf-8")
PY
```

`report_results.py`가 다른 dashboard 경로를 manifest에 기록한다면 `reports/results_manifest.json`의 canonical dashboard path를 읽어 같은 검사를 적용한다.

- [ ] **Step 6: 사용자 변경을 제외한 closeout 산출물만 커밋한다.**

```bash
git status --short
git add \
  configs/gbdt_v6_artifact_manifest.json \
  docs/gbdt_weighted_ensemble_upgrade_plan_v6.md \
  reports/analysis_runs/gbdt_v6_core_closeout.json \
  reports/gbdt_v6_core_closeout_report_ko.md \
  reports/results_manifest.json \
  reports/dashboard.html
git commit -m "docs: close GBDT V6 and retain V3"
```

`reports/dashboard.html`이 실제 생성 경로가 아니면 `reports/results_manifest.json`이 가리키는 canonical HTML만 stage한다. 마지막으로 `git status --short`에서 기존 사용자 변경 세 항목만 남는지 확인한다.
