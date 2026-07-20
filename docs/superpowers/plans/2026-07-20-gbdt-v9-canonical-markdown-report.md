# GBDT V9 Canonical Markdown Report Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** V9 상세 결과를 독립적인 Markdown 파일로 보존하고 대시보드가 그 파일을 그대로 표시하게 한다.

**Architecture:** 상세 보고서와 signed closeout evidence를 분리한다. 대시보드는 validated V9 summary로 차트를 만들고, reader-facing 본문은 `reports/gbdt_v9_fusion_report_ko.md`에서 읽는다.

**Tech Stack:** Python 3.12, Markdown, pytest, self-contained HTML dashboard

## Global Constraints

- `reports/analysis_runs/gbdt_v9_closeout.md`와 closeout manifest는 수정하지 않는다.
- 상세 보고서 본문은 4,000자 이하로 유지해 embedded manifest에서도 제공한다.
- 기존 V9 artifact hash 및 terminal validation은 유지한다.

---

### Task 1: Canonical Markdown contract

**Files:**
- Create: `reports/gbdt_v9_fusion_report_ko.md`
- Modify: `report_results.py`
- Test: `tests/test_gbdt_v9_dashboard_scope.py`

**Interfaces:**
- Consumes: validated V9 lifecycle and `REPORT_DIR`
- Produces: V9 `report_path`, `report_ko_path`, and `report_markdown_ko` sourced from the Markdown file

- [ ] **Step 1: Write the failing test**

Assert that the production V9 run points to `reports/gbdt_v9_fusion_report_ko.md`, its inline report equals the file bytes, and the dynamic report composer no longer exists.

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest -q tests/test_gbdt_v9_dashboard_scope.py -k canonical_markdown`

Expected: FAIL because the current path is `gbdt_v9_closeout.md` and the dynamic composer exists.

- [ ] **Step 3: Write the Markdown report and minimal loader**

Create the complete technical report, remove `_v9_dashboard_report_markdown`, and read the file after terminal validation. Fall back to signed closeout only when the detailed file is absent or unreadable.

- [ ] **Step 4: Run focused tests**

Run: `.venv/bin/pytest -q tests/test_gbdt_v9_dashboard_scope.py -k 'canonical_markdown or summarizes_decision_evidence'`

Expected: PASS after replacing the obsolete dynamic-composer test with file-source assertions.

### Task 2: Dashboard regeneration and deployment regression

**Files:**
- Modify: `reports/dashboard.html`
- Modify: `reports/results_manifest.json`
- Test: `tests/test_serve_dashboard.py`

**Interfaces:**
- Consumes: canonical Markdown report and current V9 summary artifacts
- Produces: deployable dashboard bundle containing the same Markdown bytes

- [ ] **Step 1: Rebuild the dashboard**

Run: `.venv/bin/python report_results.py --dashboard-only`

Expected: both dashboard artifacts contain `reports/gbdt_v9_fusion_report_ko.md` and the detailed report body.

- [ ] **Step 2: Run regression suites**

Run: `.venv/bin/pytest -q tests/test_gbdt_v9_dashboard_scope.py tests/test_serve_dashboard.py tests/test_repository_artifact_policy.py`

Expected: all tests pass and both dashboard files remain below 4,000,000 bytes.

- [ ] **Step 3: Verify rendered DOM**

Execute the existing Node DOM harness against the generated dashboard and assert four SVG chart containers plus the detailed report heading.

Expected: all five checks are true with no generic renderer fallback.

- [ ] **Step 4: Commit and push**

Stage only the design, plan, report, loader, tests, and regenerated dashboard artifacts; commit and push `main` after verifying local and remote SHAs match.
