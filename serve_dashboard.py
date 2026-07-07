from __future__ import annotations

import os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer


class DashboardHandler(SimpleHTTPRequestHandler):
    def redirect_to_dashboard(self) -> None:
        self.send_response(302)
        self.send_header("Location", "/reports/dashboard.html")
        self.end_headers()

    def do_GET(self) -> None:
        if self.path in {"/", ""}:
            self.redirect_to_dashboard()
            return
        super().do_GET()

    def do_HEAD(self) -> None:
        if self.path in {"/", ""}:
            self.redirect_to_dashboard()
            return
        super().do_HEAD()


def main() -> None:
    port = int(os.environ.get("PORT", "3000"))
    server = ThreadingHTTPServer(("0.0.0.0", port), DashboardHandler)
    print(f"Serving SeaWind dashboard on 0.0.0.0:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
