from __future__ import annotations

import copy
from html.parser import HTMLParser
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest
import report_results
from report_results import build_dashboard_html


ROOT = Path(__file__).resolve().parents[1]
REPORT_RESULTS = (ROOT / "report_results.py").read_text(encoding="utf-8")


NODE_DOM_HARNESS = r"""
const vm = require('vm');

const html = require('fs').readFileSync(0, 'utf8');
const scripts = html.match(
  /<script id="dashboard-data" type="application\/json">([\s\S]*?)<\/script>\s*<script>([\s\S]*?)<\/script>/
);
if (!scripts) throw new Error('dashboard data or executable script was not found');

class Element {
  constructor(tagName = 'div', id = '') {
    this.tagName = tagName.toUpperCase();
    this.id = id;
    this.hidden = false;
    this.value = '';
    this.selected = false;
    this.disabled = false;
    this.children = [];
    this.listeners = new Map();
    this.attributes = new Map();
    this._innerHTML = '';
    this.textContent = '';
  }

  get innerHTML() {
    return this._innerHTML;
  }

  set innerHTML(value) {
    this._innerHTML = String(value);
    this.children = [];
  }

  appendChild(child) {
    this.children.push(child);
    return child;
  }

  addEventListener(type, listener) {
    this.listeners.set(type, listener);
  }

  setAttribute(name, value) {
    this.attributes.set(name, String(value));
  }
}

const elements = new Map();
for (const match of html.matchAll(/\bid="([^"]+)"/g)) {
  elements.set(match[1], new Element('div', match[1]));
}
elements.get('dashboard-data').textContent = scripts[1];
elements.set('runSelect', new Element('select', 'runSelect'));

const document = {
  getElementById(id) {
    return elements.get(id) || null;
  },
  createElement(tagName) {
    return new Element(tagName);
  },
  querySelectorAll() {
    return [];
  },
};

const context = vm.createContext({
  console,
  document,
  fetch: async () => {
    throw new Error('static dashboard mode');
  },
});
vm.runInContext(scripts[2], context, {filename: 'dashboard.html'});

vm.runInContext(`
  genericRendererCalls = [];
  renderPrediction = () => {
    genericRendererCalls.push('prediction');
    throw new Error('closeout fell through to renderPrediction');
  };
  renderScadaRegimeAnalysis = () => {
    genericRendererCalls.push('analysis');
    throw new Error('closeout fell through to renderScadaRegimeAnalysis');
  };
  selectedRunId = 'gbdt_v6_core_closeout';
  renderRunOptions();
  renderSelectedRun();
`, context);

function snapshot() {
  const innerHTML = id => document.getElementById(id).innerHTML;
  return {
    cards: innerHTML('analysisCards'),
    timeline: innerHTML('analysisRegimeDistributionChart'),
    scores: innerHTML('analysisGenerationByRegimeChart'),
    benchmark: innerHTML('analysisCorrelationChart'),
    hypotheses: innerHTML('analysisPowerCurveChart'),
    links: innerHTML('analysisGroupRelationSummary'),
    artifacts: innerHTML('analysisRegimeSummary'),
    predictionHidden: document.getElementById('predictionView').hidden,
    analysisHidden: document.getElementById('analysisView').hidden,
  };
}

const result = {full: snapshot()};
vm.runInContext(`
  renderAnalysis(data.runs.find(run => run.run_id === 'gbdt_v6_core_closeout_malicious'));
`, context);
result.malicious = snapshot();
vm.runInContext(`
  renderAnalysis(data.runs.find(run => run.run_id === 'gbdt_v6_core_closeout_optional'));
`, context);
result.optional = snapshot();
result.genericRendererCalls = vm.runInContext('genericRendererCalls', context);
process.stdout.write(JSON.stringify(result));
"""


class _FragmentParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.card_count = 0
        self.links: list[str] = []
        self.rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]],
    ) -> None:
        attributes = dict(attrs)
        if tag == "div" and "card" in (attributes.get("class") or "").split():
            self.card_count += 1
        if tag == "a" and attributes.get("href"):
            self.links.append(str(attributes["href"]))
        if tag == "tr":
            self._row = []
        elif tag in {"th", "td"}:
            self._cell = []

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"th", "td"} and self._cell is not None:
            assert self._row is not None
            self._row.append("".join(self._cell).strip())
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.rows.append(self._row)
            self._row = None


def _parse_fragment(fragment: str) -> _FragmentParser:
    parser = _FragmentParser()
    parser.feed(fragment)
    parser.close()
    return parser


def _node_binary() -> str:
    candidates: list[tuple[str, str | None]] = []
    env_candidate = os.environ.get("SEAWIND_NODE_BINARY")
    if env_candidate:
        candidates.append(("SEAWIND_NODE_BINARY", env_candidate))
    candidates.extend(
        (f"PATH {name}", shutil.which(name)) for name in ("node", "nodejs")
    )

    playwright_spec = importlib.util.find_spec("playwright")
    if playwright_spec is not None:
        if playwright_spec.submodule_search_locations:
            package_path = Path(next(iter(playwright_spec.submodule_search_locations)))
        elif playwright_spec.origin:
            package_path = Path(playwright_spec.origin).parent
        else:
            package_path = None
        if package_path is not None:
            node_name = "node.exe" if os.name == "nt" else "node"
            candidates.append(
                ("playwright test dependency", str(package_path / "driver" / node_name))
            )

    diagnostics: list[str] = []
    for source, candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if not path.is_file():
            diagnostics.append(f"{source}: not a file ({path})")
            continue
        if not os.access(path, os.X_OK):
            diagnostics.append(f"{source}: not executable ({path})")
            continue
        try:
            version_result = subprocess.run(
                [str(path), "--version"],
                text=True,
                capture_output=True,
                check=False,
                timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            diagnostics.append(f"{source}: --version failed ({exc})")
            continue
        version = version_result.stdout.strip()
        if version_result.returncode != 0 or not re.fullmatch(
            r"v\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?", version
        ):
            diagnostics.append(
                f"{source}: invalid --version response "
                f"({version_result.returncode}, {version!r})"
            )
            continue
        return str(path)

    detail = "; ".join(diagnostics) or "no candidates were installed"
    pytest.fail(
        "Node.js is required for the dashboard DOM regression test. Set "
        "SEAWIND_NODE_BINARY, provide node/nodejs on PATH, or install the declared "
        f"test runtime with `uv sync --extra test`. Checked: {detail}"
    )


def _write_node_stub(path: Path, version: str, returncode: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' '{version}'\n"
        f"exit {returncode}\n",
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def test_node_resolver_ignores_invalid_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path_node = _write_node_stub(tmp_path / "path-node", "v20.11.1")
    monkeypatch.setenv("SEAWIND_NODE_BINARY", str(tmp_path / "missing-node"))
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: str(path_node) if name == "node" else None,
    )
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)

    assert _node_binary() == str(path_node)


def test_node_resolver_uses_declared_playwright_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    package = tmp_path / "site-packages" / "playwright"
    package.mkdir(parents=True)
    package_init = package / "__init__.py"
    package_init.write_text("", encoding="utf-8")
    playwright_node = _write_node_stub(package / "driver" / "node", "v24.17.0")
    spec = importlib.util.spec_from_file_location("playwright", package_init)
    assert spec is not None

    monkeypatch.delenv("SEAWIND_NODE_BINARY", raising=False)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: spec)

    assert _node_binary() == str(playwright_node)


def test_node_resolver_rejects_candidate_with_invalid_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    invalid_env_node = _write_node_stub(tmp_path / "invalid-node", "not-node")
    path_node = _write_node_stub(tmp_path / "path-node", "v22.14.0")
    monkeypatch.setenv("SEAWIND_NODE_BINARY", str(invalid_env_node))
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: str(path_node) if name == "node" else None,
    )
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)

    assert _node_binary() == str(path_node)


def test_node_resolver_fails_with_clear_setup_instructions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SEAWIND_NODE_BINARY", str(tmp_path / "missing-node"))
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)

    with pytest.raises(
        pytest.fail.Exception,
        match=r"Node\.js.*uv sync --extra test",
    ):
        _node_binary()


def _execute_dashboard_dom(fixtures: list[dict[str, object]]) -> dict[str, object]:
    html = build_dashboard_html({"runs": fixtures})
    result = subprocess.run(
        [_node_binary(), "-e", NODE_DOM_HARNESS],
        input=html,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _closeout_fixture() -> dict[str, object]:
    return {
        "run_id": "gbdt_v6_core_closeout",
        "run_type": "analysis",
        "analysis_type": "gbdt_v6_core_closeout",
        "core_status": "COMPLETE",
        "promotion_decision": "RETAIN_V3",
        "recommended_run_id": "gbdt_weighted_ensemble_v3",
        "recommended_actual": {
            "total": 0.6291529638,
            "one_minus_nmae": 0.8698336600,
            "ficr": 0.3884722676,
        },
        "survivor_counts": {
            "phase2_direct": 0,
            "phase3a_conditional": 2,
            "phase4a_strong": 0,
        },
        "provenance_status": "BLOCKED_PROVENANCE",
        "submission_authorized": False,
        "phase5_status": "NOT_OPENED_BY_GATE",
        "phase6_status": "BLOCKED_NO_SURVIVOR_AND_PROVENANCE",
        "composition_status": "SKIPPED_NO_STRONG_EXTERNAL_REGIME",
        "v6_prediction_status": "NOT_CREATED_BY_GATE",
        "final_submission_path": None,
        "weight_path": None,
        "v7_handoff_hypotheses": [
            "원시 LDAPS/GFS 결측에 대한 deterministic fallback",
            "LDAPS–GFS 고-disagreement에서 외부예보 합의에 의한 source arbitration",
            "앞 두 구조가 통과한 경우에만 제한적으로 여는 bounded residual correction",
        ],
    }


def _renderer_source() -> str:
    start = REPORT_RESULTS.index("function renderGbdtV6CoreCloseout(run)")
    end = REPORT_RESULTS.index("function renderAnalysis(run)", start)
    return REPORT_RESULTS[start:end]


def test_v6_closeout_has_dedicated_analysis_renderer() -> None:
    assert "function renderGbdtV6CoreCloseout(run)" in REPORT_RESULTS
    assert "run.analysis_type === 'gbdt_v6_core_closeout'" in REPORT_RESULTS
    assert "renderGbdtV6CoreCloseout(run)" in REPORT_RESULTS
    assert REPORT_RESULTS.index("function renderGbdtV6CoreCloseout(run)") < REPORT_RESULTS.index(
        "function renderPrediction(run)"
    )


def test_v6_closeout_does_not_require_prediction_run_copy() -> None:
    assert "reports/runs/gbdt_v6_core_closeout.json" not in REPORT_RESULTS


def test_v6_closeout_renderer_has_fixed_bounded_sections() -> None:
    renderer = _renderer_source()

    assert renderer.count("{label: ") == 6
    for label in (
        "Core",
        "Recommendation",
        "Phase 2 direct",
        "Phase 4A strong pass",
        "Phase 5",
        "Provenance / V6 submit",
    ):
        assert f"label: '{label}'" in renderer

    for phase in ("0", "1", "2", "3A", "4A", "5", "6"):
        assert f"phase: '{phase}'" in renderer

    for text in (
        "V3 actual score",
        "1-nMAE",
        "FiCR",
        "context-only",
        "artifact unavailable",
        "V7 handoff hypotheses",
        "gbdt_v6_phase2_review.json",
        "gbdt_v6_phase3a_review.json",
        "gbdt_v6_phase4a_review.json",
    ):
        assert text in renderer


def test_closeout_fixture_is_loaded_only_from_analysis_runs(
    tmp_path: Path, monkeypatch,
) -> None:
    reports = tmp_path / "reports"
    analysis_runs = reports / "analysis_runs"
    runs = reports / "runs"
    analysis_runs.mkdir(parents=True)
    runs.mkdir()
    (analysis_runs / "gbdt_v6_core_closeout.json").write_text(
        json.dumps(_closeout_fixture(), ensure_ascii=False), encoding="utf-8"
    )

    monkeypatch.setattr(report_results, "REPORT_DIR", reports)
    monkeypatch.setattr(report_results, "RUN_DIR", runs)
    monkeypatch.setattr(report_results, "ANALYSIS_RUN_DIR", analysis_runs)
    monkeypatch.setattr(report_results, "DASHBOARD_PATH", reports / "dashboard.html")
    monkeypatch.setattr(
        report_results, "MANIFEST_PATH", reports / "results_manifest.json"
    )
    monkeypatch.setattr(
        report_results, "OFFICIAL_SCORES_PATH", reports / "official_scores.json"
    )

    report_results.build_dashboard()

    manifest = json.loads((reports / "results_manifest.json").read_text())
    matches = [
        run
        for run in manifest["runs"]
        if run.get("analysis_type") == "gbdt_v6_core_closeout"
    ]
    assert len(matches) == 1
    assert matches[0]["run_type"] == "analysis"
    assert not (runs / "gbdt_v6_core_closeout.json").exists()

    html = (reports / "dashboard.html").read_text(encoding="utf-8")
    for text in (
        "COMPLETE / RETAIN_V3",
        "Phase 4A strong pass",
        "NOT_OPENED_BY_GATE",
        "BLOCKED",
        "NOT_CREATED",
    ):
        assert text in html


def test_closeout_renderer_escapes_fields_and_tolerates_optional_context() -> None:
    fixture = _closeout_fixture()
    fixture["recommended_run_id"] = "</script><script>owned()</script>"
    fixture["v7_handoff_hypotheses"] = ["<img src=x onerror=owned()>"]

    html = build_dashboard_html({"runs": [fixture]})
    renderer = _renderer_source()

    assert "</script><script>owned()" not in html
    assert "<\\/script><script>owned()" in html
    assert "const context = run.dashboard_context || {{}};" in renderer
    assert "const teamBenchmark = context.team_benchmark || {{}};" in renderer
    assert "function safeAnalysisHref" in renderer
    assert "esc(coreDecision)" in renderer
    assert "hypotheses.map((hypothesis" in renderer
    assert "esc(hypothesis)" in renderer


def test_closeout_renderer_executes_in_dom_and_dispatches_before_generic() -> None:
    full_fixture = _closeout_fixture()
    # analysis_type must win dispatch even when stale embedded metadata labels the
    # closeout as a prediction run.
    full_fixture["run_type"] = "prediction"
    full_fixture["dashboard_context"] = {
        "team_benchmark": {
            "run_id": "team_benchmark_context",
            "public_total": 0.6412345678,
        },
        "analysis_links": {
            "phase2": "../reports/analysis_runs/gbdt_v6_phase2_review.json",
            "phase3a": "reports/analysis_runs/gbdt_v6_phase3a_review.json",
            "phase4a": "analysis_runs/gbdt_v6_phase4a_review.json",
        },
    }
    full_fixture["v7_handoff_hypotheses"] = [
        '<img data-v6-sentinel="escaped">',
        "LDAPS/GFS source arbitration",
        "bounded residual correction",
        "must not render a fourth hypothesis",
    ]

    malicious_fixture = copy.deepcopy(full_fixture)
    malicious_fixture["run_id"] = "gbdt_v6_core_closeout_malicious"
    malicious_fixture["run_type"] = "analysis"
    malicious_fixture["dashboard_context"]["analysis_links"]["phase3a"] = (
        "reports/analysis_runs/../outside.json"
    )

    optional_fixture: dict[str, object] = {
        "run_id": "gbdt_v6_core_closeout_optional",
        "run_type": "analysis",
        "analysis_type": "gbdt_v6_core_closeout",
    }

    rendered = _execute_dashboard_dom(
        [full_fixture, malicious_fixture, optional_fixture]
    )
    full = rendered["full"]
    assert isinstance(full, dict)

    cards = _parse_fragment(str(full["cards"]))
    assert cards.card_count == 6

    timeline = _parse_fragment(str(full["timeline"]))
    assert [row[0] for row in timeline.rows[1:]] == [
        "0",
        "1",
        "2",
        "3A",
        "4A",
        "5",
        "6",
    ]

    scores = _parse_fragment(str(full["scores"]))
    assert scores.rows[1] == [
        "gbdt_weighted_ensemble_v3",
        "0.6291529638",
        "0.8698336600",
        "0.3884722676",
    ]

    benchmark_html = str(full["benchmark"])
    assert "context-only" in benchmark_html
    assert "artifact unavailable" in benchmark_html

    hypotheses_html = str(full["hypotheses"])
    hypotheses = _parse_fragment(hypotheses_html)
    assert len(hypotheses.rows[1:]) == 3
    assert "must not render a fourth hypothesis" not in hypotheses_html
    assert '&lt;img data-v6-sentinel=&quot;escaped&quot;&gt;' in hypotheses_html
    assert '<img data-v6-sentinel="escaped">' not in hypotheses_html

    links = _parse_fragment(str(full["links"]))
    assert links.links == [
        "analysis_runs/gbdt_v6_phase2_review.json",
        "analysis_runs/gbdt_v6_phase3a_review.json",
        "analysis_runs/gbdt_v6_phase4a_review.json",
    ]

    malicious = rendered["malicious"]
    assert isinstance(malicious, dict)
    malicious_links_html = str(malicious["links"])
    malicious_links = _parse_fragment(malicious_links_html)
    assert malicious_links.links == [
        "analysis_runs/gbdt_v6_phase2_review.json",
        "analysis_runs/gbdt_v6_phase4a_review.json",
    ]
    assert "../outside.json" not in malicious_links_html
    assert "artifact unavailable" in malicious_links_html

    optional = rendered["optional"]
    assert isinstance(optional, dict)
    optional_cards_html = str(optional["cards"])
    assert _parse_fragment(optional_cards_html).card_count == 6
    assert (
        '<div class="label">Core</div><div class="value">'
        "COMPLETE / RETAIN_V3</div>"
    ) in optional_cards_html
    assert (
        '<div class="label">Phase 5</div><div class="value">N/A</div>'
    ) in optional_cards_html
    assert (
        '<div class="label">Provenance / V6 submit</div>'
        '<div class="value">BLOCKED / NOT_CREATED</div>'
    ) in optional_cards_html

    optional_timeline = _parse_fragment(str(optional["timeline"]))
    assert optional_timeline.rows[6] == ["5", "N/A", "not opened by gate"]
    assert optional_timeline.rows[7] == [
        "6",
        "N/A",
        "no survivor and provenance blocked",
    ]

    optional_scores = _parse_fragment(str(optional["scores"]))
    assert optional_scores.rows == [
        ["Recommended run", "Total", "1-nMAE", "FiCR"],
        ["N/A", "N/A", "N/A", "N/A"],
    ]
    assert "context-only" in str(optional["benchmark"])
    assert "artifact unavailable" in str(optional["benchmark"])
    assert _parse_fragment(str(optional["links"])).links == [
        "analysis_runs/gbdt_v6_phase2_review.json",
        "analysis_runs/gbdt_v6_phase3a_review.json",
        "analysis_runs/gbdt_v6_phase4a_review.json",
    ]
    assert "NOT_CREATED" in str(optional["artifacts"])
    assert rendered["genericRendererCalls"] == []
    assert full["predictionHidden"] is True
    assert full["analysisHidden"] is False
