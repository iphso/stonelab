from __future__ import annotations

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve one StoneLab viewer without a directory index.")
    parser.add_argument("--directory", default="artifacts")
    parser.add_argument("--file", default="heat3d_cases.html")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    root = Path(args.directory).resolve()
    viewer = "/" + args.file

    class ViewerHandler(SimpleHTTPRequestHandler):
        def __init__(self, *handler_args: object, **handler_kwargs: object) -> None:
            super().__init__(*handler_args, directory=str(root), **handler_kwargs)

        def do_GET(self) -> None:
            request_path = urlsplit(self.path).path
            if request_path == "/" or request_path == "":
                self.path = viewer
            elif request_path not in {viewer, "/favicon.ico"}:
                self.send_error(404)
                return
            super().do_GET()

        def list_directory(self, path: str) -> None:
            self.send_error(404)

    server = ThreadingHTTPServer(("0.0.0.0", args.port), ViewerHandler)
    print(f"Serving StoneLab viewer at http://0.0.0.0:{args.port}/")
    server.serve_forever()


if __name__ == "__main__":
    main()
