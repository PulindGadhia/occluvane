"""Test the static build locally with the production isolation headers."""

import sys
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import Handler


class Static(Handler):
    def end_headers(self):
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        super().end_headers()

    def do_POST(self):
        self.send_error(405)

    def do_GET(self):
        if self.path == "/mobile":
            return self.file(Path(__file__).with_name("mobile.html"))
        root = Path("dist").resolve()
        path = (
            root / (self.path.partition("?")[0].lstrip("/") or "index.html")
        ).resolve()
        if (
            not path.is_relative_to(root)
            or not path.is_file()
            or any(p.startswith(".") for p in path.relative_to(root).parts)
        ):
            return self.send_error(404)
        return self.file(path)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8766), Static).serve_forever()
