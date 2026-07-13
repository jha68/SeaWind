# V2/V3 Repository Cleanup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reduce the current Git checkout below 150 MiB and make the deployed dashboard contain only V2/V3 runs without deleting local trained model directories.

**Architecture:** Enforce the approved repository boundary with three repository-level regression tests. First remove model artifacts from the Git index, then delete source and operational documentation outside the V2/V3 dependency closure, then delete legacy reports/submissions and rebuild the self-contained HTML dashboard from retained JSON.

**Tech Stack:** Python 3.12 standard library, unittest/pytest, Git, existing `report_results.py` HTML dashboard generator, Nixpacks/Coolify runtime.

## Global Constraints

- Do not rewrite Git history or force-push `main`.
- Do not delete local `open/*_models/` directories.
- Retain V2/V3 source, tests, plans, reports, analysis runs, and submissions.
- Retain shared modules imported by V2/V3 plus dashboard, deployment, external-data, and Colab infrastructure.
- Only run IDs containing `_v2` or `_v3` may remain in dashboard source JSON.
- Keep `open/info.xlsx`, `open/sample_submission.csv`, and V2/V3 submission CSVs.
- The tracked checkout payload must be at most 150 MiB.
- Publish the verified result directly to `main` as explicitly requested.

---

### Task 1: Stop Tracking Trained Model Directories

**Files:**
- Create: `tests/test_repository_artifact_policy.py`
- Modify: `.gitignore`
- Untrack: `open/*_models/**`

**Interfaces:**
- Consumes: Git index and working-tree file sizes.
- Produces: `tracked_paths()` and `tracked_payload_bytes()` regression helpers; a current tree with no tracked model directory and at most 150 MiB of tracked files.

- [ ] **Step 1: Write the failing repository artifact policy test**

```python
from __future__ import annotations

import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRACKED_LIMIT_BYTES = 150 * 1024 * 1024


def tracked_paths() -> list[str]:
    output = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    return [item for item in output.decode().split("\0") if item]


def tracked_payload_bytes() -> int:
    return sum((ROOT / path).stat().st_size for path in tracked_paths())


class RepositoryArtifactPolicyTests(unittest.TestCase):
    def test_model_directories_are_not_tracked(self) -> None:
        offenders = [path for path in tracked_paths() if path.startswith("open/") and "_models/" in path]
        self.assertEqual(offenders, [])

    def test_tracked_payload_fits_deployment_budget(self) -> None:
        self.assertLessEqual(tracked_payload_bytes(), TRACKED_LIMIT_BYTES)
```

- [ ] **Step 2: Run the test and verify RED**

Run:

```bash
/config/.local/share/uv/python/cpython-3.12-linux-aarch64-gnu/bin/python -m unittest tests.test_repository_artifact_policy -v
```

Expected: both tests fail because 822 model files are tracked and the payload is about 1,379 MiB.

- [ ] **Step 3: Add the model-directory ignore rule**

Append this exact rule to `.gitignore`:

```gitignore

# Training artifacts stay local or in an external artifact store.
open/*_models/
```

- [ ] **Step 4: Remove model directories from the Git index only**

Run:

```bash
git rm -r --cached --ignore-unmatch open/*_models
```

Expected: Git stages deletion of model files while every local `open/*_models/` directory still exists.

- [ ] **Step 5: Run the policy test and verify GREEN**

Run the Task 1 unittest command again.

Expected: 2 tests pass and `find open -maxdepth 1 -type d -name '*_models'` still lists local model directories.

- [ ] **Step 6: Commit the artifact policy**

```bash
git add .gitignore tests/test_repository_artifact_policy.py
git commit -m "stop tracking trained model artifacts"
```

---

### Task 2: Remove Pre-V2 Standalone Source and Repair Operational Documentation

**Files:**
- Create: `tests/test_v2_v3_source_scope.py`
- Modify: `README.md`
- Modify: `docs/dashboard_usage.md`
- Modify: `docs/colab_cli_training.md`
- Delete: `[Baseline]_기상 예보 데이터 기반 RandomForest 풍력발전량 예측.ipynb`
- Delete: `docs/gbdt_weighted_ensemble_upgrade_plan.md`
- Delete the standalone Python files listed in Step 3.

**Interfaces:**
- Consumes: approved V2/V3 dependency closure and operational Markdown entry-point references.
- Produces: a root source tree containing only retained V2/V3/shared runtime modules and documentation that references existing Python entry points.

- [ ] **Step 1: Write the failing source-scope test**

```python
from __future__ import annotations

import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ALLOWED_ROOT_PYTHON = {
    "accelerator_config.py",
    "analyze_gbdt_clipping_policy_v2.py",
    "analyze_gbdt_feature_builder_v2.py",
    "analyze_scada_probability_gate_v2.py",
    "analyze_scada_regimes.py",
    "features_gbdt_v2.py",
    "report_results.py",
    "serve_dashboard.py",
    "train_gbdt_backbone_v3.py",
    "train_gbdt_candidates_v2.py",
    "train_gbdt_shared_capacity_v2.py",
    "train_gbdt_weight_sweep_v3.py",
    "train_gbdt_weighted_ensemble_v2.py",
    "train_gbdt_weighted_ensemble_v2_insight.py",
    "validation_gbdt_v2.py",
    "validation_gbdt_v3.py",
    "weights_gbdt_v3.py",
}
OPERATIONAL_DOCS = [
    ROOT / "README.md",
    ROOT / "docs/dashboard_usage.md",
    ROOT / "docs/colab_cli_training.md",
    ROOT / "docs/training_backend_switch.md",
]


class V2V3SourceScopeTests(unittest.TestCase):
    def test_root_python_matches_approved_dependency_closure(self) -> None:
        actual = {path.name for path in ROOT.glob("*.py")}
        self.assertEqual(actual, ALLOWED_ROOT_PYTHON)

    def test_documented_python_entrypoints_exist(self) -> None:
        missing = []
        for document in OPERATIONAL_DOCS:
            for match in re.findall(r"(?<![\w/])([\w./-]+\.py)\b", document.read_text()):
                path = ROOT / match
                if not path.exists():
                    missing.append(f"{document.relative_to(ROOT)} -> {match}")
        self.assertEqual(missing, [])
```

- [ ] **Step 2: Run the test and verify RED**

Run:

```bash
/config/.local/share/uv/python/cpython-3.12-linux-aarch64-gnu/bin/python -m unittest tests.test_v2_v3_source_scope -v
```

Expected: the root Python scope test lists legacy scripts and the documentation test lists legacy entry points.

- [ ] **Step 3: Delete standalone pre-V2 source**

Run exactly:

```bash
git rm \
  '[Baseline]_기상 예보 데이터 기반 RandomForest 풍력발전량 예측.ipynb' \
  docs/gbdt_weighted_ensemble_upgrade_plan.md \
  analyze_actual_generation_weather_stats.py \
  analyze_forecast_source_comparison.py \
  analyze_gbdt_validation_audit.py \
  analyze_monthly_error_diagnostics.py \
  analyze_weather_regime_classifier.py \
  train_catboost_disagreement_features.py \
  train_catboost_high_wind_features.py \
  train_catboost_weighted_ensemble.py \
  train_catboost_wind_features.py \
  train_gbdt_ensemble.py \
  train_gbdt_weighted_ensemble.py \
  train_lightgbm.py \
  train_lightgbm_disagreement_features.py \
  train_lightgbm_high_wind_features.py \
  train_lightgbm_regime.py \
  train_lightgbm_time_features.py \
  train_lightgbm_weighted_ensemble.py \
  train_lightgbm_wind_features.py \
  train_xgboost_disagreement_features.py \
  train_xgboost_high_wind_features.py \
  train_xgboost_weighted_ensemble.py \
  train_xgboost_wind_features.py
```

- [ ] **Step 4: Rewrite operational documentation around V2/V3**

Replace `README.md` with this exact content:

````markdown
# SeaWind

2026 풍력발전량 예측 대회의 GBDT V2/V3 실험 저장소입니다.

## 현재 모델 계보

- V2 후보 학습: `train_gbdt_candidates_v2.py`
- V2 weighted ensemble: `train_gbdt_weighted_ensemble_v2.py`
- V2 insight ensemble: `train_gbdt_weighted_ensemble_v2_insight.py`
- V3 backbone 검정: `train_gbdt_backbone_v3.py`
- V3 Phase 1 sample weighting: `train_gbdt_weight_sweep_v3.py`
- V3 Phase 1 최고 후보: `cat_spatial_mae_genw_a225_v3`

업그레이드 기준과 결과는 `docs/gbdt_weighted_ensemble_upgrade_plan_v2.md` 및 `docs/gbdt_weighted_ensemble_upgrade_plan_v3.md`에 기록합니다.

## 대시보드

```bash
PORT=3000 python serve_dashboard.py
```

루트 URL은 `reports/dashboard.html`로 이동합니다. V3 Phase 1 분석 run 제목은 `GBDT V3 Phase 1 Sample Weighting 최적화`이고 run ID는 `gbdt_v3_weight_sweep`입니다.

대시보드 생성과 Coolify 설정은 `docs/dashboard_usage.md`를 참고합니다.

## 학습 실행

```bash
python scripts/run_training.py --backend local-cpu -- \
  python train_gbdt_backbone_v3.py --skip-integrity-audit
```

Colab 실행은 `docs/colab_cli_training.md`, backend 전환은 `docs/training_backend_switch.md`를 참고합니다.

## 산출물 정책

- 원본 대회 데이터 `open/train/`, `open/test/`는 Git에 넣지 않습니다.
- 모델·OOF·raw prediction이 들어 있는 `open/*_models/`는 로컬 또는 외부 artifact storage에 보관하며 Git에 넣지 않습니다.
- V2/V3 제출 CSV와 집계된 `reports/` JSON/CSV/Markdown/HTML만 현재 Git tree에 유지합니다.
- 과거 파일은 Git 이력에서 복구할 수 있습니다.
````

Replace `docs/dashboard_usage.md` with this exact content:

````markdown
# SeaWind V2/V3 Dashboard Usage Guide

## 범위

대시보드는 V2/V3 prediction run과 analysis run만 표시합니다. V1 standalone 실험은 현재 tree와 selector에서 제거되어 있으며 과거 Git 이력에서만 조회합니다.

현재 핵심 analysis run은 다음과 같습니다.

- 제목: `GBDT V3 Phase 1 Sample Weighting 최적화`
- Run ID: `gbdt_v3_weight_sweep`
- 후보 수: 19
- 최고 후보: `cat_spatial_mae_genw_a225_v3`

## 주요 파일

- 서버: `serve_dashboard.py`
- manifest/HTML 생성: `report_results.py`
- 정적 HTML: `reports/dashboard.html`
- manifest: `reports/results_manifest.json`
- prediction source: `reports/runs/*.json`
- analysis source: `reports/analysis_runs/*.json`
- 공식 점수: `reports/official_scores.json`
- Coolify 설정: `nixpacks.toml`

`report_results.build_dashboard()`는 source JSON을 읽어 manifest와 self-contained HTML을 함께 갱신합니다. `open/*_models/`는 렌더링에 필요하지 않습니다.

## 로컬 실행

```bash
cd /config/workspace/SeaWind
python -c "from report_results import build_dashboard; build_dashboard()"
PORT=3000 python serve_dashboard.py
```

브라우저에서 `http://127.0.0.1:3000/`을 엽니다. API source를 확인하려면 `http://127.0.0.1:3000/api/results`를 사용합니다.

## V2/V3 재학습

```bash
python train_gbdt_candidates_v2.py --candidates stage1
python train_gbdt_weighted_ensemble_v2.py
python train_gbdt_backbone_v3.py --skip-integrity-audit
python train_gbdt_weight_sweep_v3.py
```

원격 backend 전환은 `scripts/run_training.py`, Colab 전송은 `scripts/colab_train.py`를 사용합니다.

## 필요한 로컬 데이터

- `open/train/`
- `open/test/`
- `open/sample_submission.csv`

학습 결과의 모델·OOF·feature schema는 `open/*_models/`에 남지만 Git에서는 추적하지 않습니다. 대시보드에 유지할 집계 결과는 `reports/`에 생성해야 합니다.

## Coolify

- Branch: `main`
- Build Pack: `Nixpacks`
- Port: `3000`
- Static Site: off

`nixpacks.toml`은 `python serve_dashboard.py`를 실행합니다. 루트 요청은 `/reports/dashboard.html`로 이동합니다.

공식 점수를 redeploy 뒤에도 유지하려면 persistent storage를 `/app/data`에 mount하고 다음 환경변수를 설정합니다.

```text
OFFICIAL_SCORES_PATH=/app/data/official_scores.json
```

## 배포 검증

배포 로그에서 checkout commit SHA가 원격 `main`과 같은지 확인합니다. `No space left on device`가 다시 나타나면 repository checkout이 아니라 Coolify host의 Docker/build cache와 가용 디스크를 확인합니다.
````

Apply these exact substitutions to `docs/colab_cli_training.md`:

```diff
-  python train_xgboost_high_wind_features.py
+  python train_gbdt_candidates_v2.py --candidates stage1

-SEAWIND_USE_GPU=1 python train_xgboost_wind_features.py
-SEAWIND_USE_GPU=1 python train_catboost_wind_features.py
+SEAWIND_USE_GPU=1 python train_gbdt_backbone_v3.py --skip-integrity-audit
+SEAWIND_USE_GPU=1 python train_gbdt_weight_sweep_v3.py

-  python train_gbdt_weighted_ensemble.py
+  python train_gbdt_weighted_ensemble_v2.py
```

The resulting operational examples must use only these existing V2/V3 entry points:

```bash
python train_gbdt_candidates_v2.py --candidates stage1
python train_gbdt_backbone_v3.py --skip-integrity-audit
python train_gbdt_weight_sweep_v3.py
python train_gbdt_weighted_ensemble_v2.py
```

- [ ] **Step 5: Run the source-scope test and verify GREEN**

Run the Task 2 unittest command again.

Expected: 2 tests pass.

- [ ] **Step 6: Compile retained Python source**

```bash
/config/.local/share/uv/python/cpython-3.12-linux-aarch64-gnu/bin/python -m py_compile \
  accelerator_config.py analyze_gbdt_clipping_policy_v2.py analyze_gbdt_feature_builder_v2.py \
  analyze_scada_probability_gate_v2.py analyze_scada_regimes.py features_gbdt_v2.py \
  report_results.py serve_dashboard.py train_gbdt_backbone_v3.py train_gbdt_candidates_v2.py \
  train_gbdt_shared_capacity_v2.py train_gbdt_weight_sweep_v3.py \
  train_gbdt_weighted_ensemble_v2.py train_gbdt_weighted_ensemble_v2_insight.py \
  validation_gbdt_v2.py validation_gbdt_v3.py weights_gbdt_v3.py
```

Expected: exit code 0.

- [ ] **Step 7: Commit the source cleanup**

```bash
git add README.md docs/dashboard_usage.md docs/colab_cli_training.md tests/test_v2_v3_source_scope.py
git commit -m "remove pre-V2 standalone source"
```

---

### Task 3: Retain Only V2/V3 Reports, Submissions, and Dashboard Runs

**Files:**
- Create: `tests/test_v2_v3_dashboard_scope.py`
- Modify: `reports/results_manifest.json`
- Modify: `reports/dashboard.html`
- Delete: pre-V2 `reports/runs/*.json` and their daily/monthly/hourly CSV files.
- Delete: pre-V2 `reports/analysis_runs/*.json` and their referenced CSV files.
- Delete: pre-V2 `reports/*_report_ko.md` files.
- Delete: pre-V2 `open/*_submit.csv` files.

**Interfaces:**
- Consumes: retained run JSON where `run_id` contains `_v2` or `_v3`.
- Produces: self-contained manifest/HTML containing only retained V2/V3 runs and all 19 Phase 1 prediction candidates.

- [ ] **Step 1: Write the failing dashboard-scope test**

```python
from __future__ import annotations

import csv
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def is_v2_v3_run_id(run_id: str) -> bool:
    return "_v2" in run_id or "_v3" in run_id


def walk_report_paths(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from walk_report_paths(item)
    elif isinstance(value, list):
        for item in value:
            yield from walk_report_paths(item)
    elif isinstance(value, str) and value.startswith("reports/"):
        yield value


class V2V3DashboardScopeTests(unittest.TestCase):
    def test_source_json_contains_only_v2_v3_runs(self) -> None:
        for folder in (REPORTS / "runs", REPORTS / "analysis_runs"):
            for path in folder.glob("*.json"):
                run = json.loads(path.read_text())
                self.assertTrue(is_v2_v3_run_id(run["run_id"]), path.as_posix())

    def test_retained_report_references_exist(self) -> None:
        missing = []
        for folder in (REPORTS / "runs", REPORTS / "analysis_runs"):
            for path in folder.glob("*.json"):
                run = json.loads(path.read_text())
                for report_path in walk_report_paths(run):
                    if not (ROOT / report_path).exists():
                        missing.append(report_path)
        self.assertEqual(missing, [])

    def test_manifest_contains_phase1_analysis_and_candidates(self) -> None:
        manifest = json.loads((REPORTS / "results_manifest.json").read_text())
        runs = {run["run_id"]: run for run in manifest["runs"]}
        self.assertTrue(all(is_v2_v3_run_id(run_id) for run_id in runs))
        self.assertEqual(runs["gbdt_v3_weight_sweep"]["run_name"], "GBDT V3 Phase 1 Sample Weighting 최적화")
        with (REPORTS / "analysis_runs/gbdt_v3_weight_sweep_summary.csv").open(encoding="utf-8-sig", newline="") as handle:
            candidates = {row["candidate"] for row in csv.DictReader(handle)}
        self.assertEqual(len(candidates), 19)
        self.assertTrue(candidates.issubset(runs))

    def test_only_v2_v3_submissions_remain(self) -> None:
        submissions = ROOT.glob("open/*_submit.csv")
        offenders = [path.name for path in submissions if "_v2" not in path.name and "_v3" not in path.name]
        self.assertEqual(offenders, [])

    def test_dashboard_embeds_current_manifest(self) -> None:
        html = (REPORTS / "dashboard.html").read_text()
        self.assertIn("GBDT V3 Phase 1 Sample Weighting 최적화", html)
        self.assertNotIn('"run_id": "lightgbm_initial"', html)
```

- [ ] **Step 2: Run the test and verify RED**

Run:

```bash
/config/.local/share/uv/python/cpython-3.12-linux-aarch64-gnu/bin/python -m unittest tests.test_v2_v3_dashboard_scope -v
```

Expected: source JSON and manifest tests fail because legacy runs remain.

- [ ] **Step 3: Delete legacy reports while retaining paths referenced by V2/V3 JSON**

Run this exact selector; it emits only tracked report paths not referenced by retained run JSON:

```bash
/config/.local/share/uv/python/cpython-3.12-linux-aarch64-gnu/bin/python - <<'PY' | xargs -0 git rm --
import json
import subprocess
from pathlib import Path

tracked = set(subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0")) - {""}
keep = {"reports/dashboard.html", "reports/results_manifest.json", "reports/official_scores.json"}

def walk(value):
    if isinstance(value, dict):
        for item in value.values():
            walk(item)
    elif isinstance(value, list):
        for item in value:
            walk(item)
    elif isinstance(value, str) and value.startswith("reports/"):
        keep.add(value)

for folder in (Path("reports/runs"), Path("reports/analysis_runs")):
    for path in folder.glob("*.json"):
        run = json.loads(path.read_text())
        if "_v2" in run["run_id"] or "_v3" in run["run_id"]:
            keep.add(path.as_posix())
            walk(run)

for path in sorted(item for item in tracked if item.startswith("reports/") and item not in keep):
    print(path, end="\0")
PY
```

Expected: 131 legacy report files are staged for deletion; all 68 retained V2/V3 JSON files and their referenced report paths remain.

- [ ] **Step 4: Delete pre-V2 submission CSVs**

```bash
/config/.local/share/uv/python/cpython-3.12-linux-aarch64-gnu/bin/python - <<'PY' | xargs -0 git rm --
import subprocess

tracked = subprocess.check_output(["git", "ls-files", "-z", "open/*_submit.csv"]).decode().split("\0")
for path in sorted(item for item in tracked if item and "_v2" not in item and "_v3" not in item):
    print(path, end="\0")
PY
```

Expected: pre-V2 submissions are staged for deletion; `open/info.xlsx`, `open/sample_submission.csv`, and V2/V3 submissions remain.

- [ ] **Step 5: Rebuild the dashboard from retained JSON**

```bash
/config/.local/share/uv/python/cpython-3.12-linux-aarch64-gnu/bin/python -c "from report_results import build_dashboard; build_dashboard()"
```

Expected: `reports/results_manifest.json` and `reports/dashboard.html` contain only V2/V3 runs.

- [ ] **Step 6: Run the dashboard-scope test and verify GREEN**

Run the Task 3 unittest command again.

Expected: 5 tests pass.

- [ ] **Step 7: Commit the dashboard cleanup**

```bash
git add reports/results_manifest.json reports/dashboard.html tests/test_v2_v3_dashboard_scope.py
git commit -m "retain only V2 V3 dashboard results"
```

---

### Task 4: Full Verification, Shallow-Clone Smoke Test, and Main Push

**Files:**
- Verify: all retained source, tests, reports, dashboard, and Git state.
- Publish: local `main` to `origin/main`.

**Interfaces:**
- Consumes: Tasks 1-3 commits.
- Produces: a verified remote `main` suitable for Coolify shallow checkout.

- [ ] **Step 1: Run repository-scope and Phase 1 tests**

```bash
LD_LIBRARY_PATH=/tmp/seawind-libgomp/pkg/usr/lib/aarch64-linux-gnu \
uv run --no-project \
  --with pytest --with numpy --with pandas --with catboost --with lightgbm \
  --with xgboost-cpu --with joblib --with scikit-learn \
  pytest -q \
    tests/test_repository_artifact_policy.py \
    tests/test_v2_v3_source_scope.py \
    tests/test_v2_v3_dashboard_scope.py \
    tests/test_weights_gbdt_v3.py \
    tests/test_train_gbdt_weight_sweep_v3.py
```

Expected: all tests pass with no collection errors.

- [ ] **Step 2: Verify diff hygiene and tracked payload**

```bash
git diff --check
git status --short
/config/.local/share/uv/python/cpython-3.12-linux-aarch64-gnu/bin/python -m unittest tests.test_repository_artifact_policy -v
```

Expected: no whitespace errors, only intended cleanup changes are committed, and the tracked payload is at most 150 MiB.

- [ ] **Step 3: Create a real shallow clone from the local repository**

```bash
rm -rf /tmp/seawind-deploy-smoke
git clone --depth=1 --no-local "file://$(pwd)" /tmp/seawind-deploy-smoke
test -s /tmp/seawind-deploy-smoke/reports/dashboard.html
test ! -e /tmp/seawind-deploy-smoke/open/cat_spatial_mae_genw_a225_v3_models
du -sh /tmp/seawind-deploy-smoke
```

Expected: clone succeeds, dashboard exists, model directories do not, and checkout size remains below 150 MiB excluding `.git` overhead.

- [ ] **Step 4: Smoke-test the dashboard HTTP server from the shallow clone**

```bash
cd /tmp/seawind-deploy-smoke
PORT=3199 /config/.local/share/uv/python/cpython-3.12-linux-aarch64-gnu/bin/python serve_dashboard.py >/tmp/seawind-dashboard-smoke.log 2>&1 &
server_pid=$!
/config/.local/share/uv/python/cpython-3.12-linux-aarch64-gnu/bin/python - <<'PY'
import json
import time
from urllib.request import urlopen

for attempt in range(20):
    try:
        with urlopen("http://127.0.0.1:3199/api/results", timeout=2) as response:
            payload = json.load(response)
        break
    except Exception:
        if attempt == 19:
            raise
        time.sleep(0.25)

run_ids = {run["run_id"] for run in payload["runs"]}
assert "gbdt_v3_weight_sweep" in run_ids
assert all("_v2" in run_id or "_v3" in run_id for run_id in run_ids)
print(f"http_runs={len(run_ids)}")
PY
kill "$server_pid"
wait "$server_pid" 2>/dev/null || true
```

Expected: `/api/results` returns HTTP 200 and only V2/V3 run IDs.

- [ ] **Step 5: Push directly to main**

```bash
cd /config/workspace/SeaWind
git push origin main
git fetch origin main
test "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)"
test -z "$(git status --porcelain=v1)"
```

Expected: push succeeds, local and remote `main` hashes match, and the worktree is clean.

- [ ] **Step 6: Report the deployment handoff**

Report the final commit, tracked checkout size, retained dashboard run count, Phase 1 title, and the fact that Coolify must redeploy the new commit. Do not claim the public URL is live without a successful Coolify deployment or HTTP check against that URL.
