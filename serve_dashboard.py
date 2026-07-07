from __future__ import annotations

import json
import os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

from report_results import MANIFEST_PATH, build_dashboard, save_official_score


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
            build_dashboard()
            with MANIFEST_PATH.open(encoding="utf-8") as f:
                self.send_json(json.load(f))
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
            build_dashboard()
            with MANIFEST_PATH.open(encoding="utf-8") as f:
                self.send_json(json.load(f))
        except Exception as exc:
            self.send_json({"error": str(exc)}, status=400)


def main() -> None:
    port = int(os.environ.get("PORT", "3000"))
    server = ThreadingHTTPServer(("0.0.0.0", port), DashboardHandler)
    print(f"Serving SeaWind dashboard on 0.0.0.0:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
