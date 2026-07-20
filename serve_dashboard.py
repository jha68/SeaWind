from __future__ import annotations

import json
import os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

from report_results import (
    DASHBOARD_PATH,
    MANIFEST_PATH,
    build_dashboard,
    build_dashboard_html,
    official_for_run,
    save_official_score,
)


def load_dashboard_manifest() -> dict:
    """Read the prebuilt deploy artifact without mutating it on a GET request."""

    if not MANIFEST_PATH.exists():
        build_dashboard()
    with MANIFEST_PATH.open(encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict) or not isinstance(payload.get("runs"), list):
        raise ValueError(f"{MANIFEST_PATH} must contain a dashboard runs list.")
    return payload


def refresh_dashboard_official_scores() -> dict:
    """Update prediction scores while preserving prebuilt analysis payloads."""

    payload = load_dashboard_manifest()
    for run in payload["runs"]:
        if run.get("run_type") != "prediction":
            continue
        run["official"] = official_for_run(
            run.get("run_id", ""), run.get("official")
        )
    MANIFEST_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
        encoding="utf-8",
    )
    DASHBOARD_PATH.write_text(build_dashboard_html(payload), encoding="utf-8")
    return payload


class DashboardHandler(SimpleHTTPRequestHandler):
    def send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def redirect_to_dashboard(self) -> None:
        self.send_response(302)
        self.send_header("Location", "/reports/dashboard.html")
        self.end_headers()

    def do_GET(self) -> None:
        if self.path in {"/", ""}:
            self.redirect_to_dashboard()
            return
        if self.path == "/api/results":
            self.send_json(load_dashboard_manifest())
            return
        super().do_GET()

    def do_HEAD(self) -> None:
        if self.path in {"/", ""}:
            self.redirect_to_dashboard()
            return
        super().do_HEAD()

    def do_POST(self) -> None:
        prefix = "/api/runs/"
        suffix = "/official"
        if not self.path.startswith(prefix) or not self.path.endswith(suffix):
            self.send_json({"error": "Not found"}, status=404)
            return

        run_id = unquote(self.path[len(prefix) : -len(suffix)])
        content_length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(content_length).decode("utf-8") if content_length else "{}"
        try:
            payload = json.loads(raw_body)
            save_official_score(
                run_id=run_id,
                one_minus_nmae=payload.get("one_minus_nmae"),
                ficr=payload.get("ficr"),
                score=payload.get("score"),
                source="dashboard",
                rebuild=False,
            )
            self.send_json(refresh_dashboard_official_scores())
        except Exception as exc:
            self.send_json({"error": str(exc)}, status=400)


def main() -> None:
    port = int(os.environ.get("PORT", "3000"))
    server = ThreadingHTTPServer(("0.0.0.0", port), DashboardHandler)
    print(f"Serving SeaWind dashboard on 0.0.0.0:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
