#!/usr/bin/env python3
"""Tiny local web UI for address-extract (stdlib HTTP server, no extra deps).

Usage:
    .venv/bin/python web/server.py            # http://127.0.0.1:8000
    .venv/bin/python web/server.py --port 8080 --host 0.0.0.0
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WEB_DIR = Path(__file__).resolve().parent
INDEX_HTML = WEB_DIR / "index.html"
WASM_HTML = WEB_DIR / "wasm.html"
MAX_BODY_BYTES = 512 * 1024
MAX_TEXT_CHARS = 50_000

# Static files for the client-side demos under /web/ (pure-JS runtime + generated assets).
WEB_STATIC_SUFFIXES = {".html", ".js", ".mjs", ".json", ".bin"}
WEB_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".bin": "application/octet-stream",
}

# Static files the in-browser WASM demo (Pyodide) fetches to run the model client-side.
WASM_STATIC_PREFIXES = ("address_extract/", "models/address-tiny/")
WASM_STATIC_SUFFIXES = {".py", ".json", ".npz"}
WASM_CONTENT_TYPES = {
    ".py": "text/plain; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".npz": "application/octet-stream",
}


class AppState:
    model: Any = None
    model_dir: Path | None = None
    infer_lock = threading.Lock()
    version = "0.1.0"


def load_model() -> None:
    from address_extract.pipeline import load_model as load_backend

    t0 = time.time()
    AppState.model = load_backend(model_dir=AppState.model_dir)
    print(
        f"[address-extract] {type(AppState.model).__name__} loaded in {time.time() - t0:.2f}s",
        flush=True,
    )


def run_extract(text: str) -> dict[str, Any]:
    from address_extract.pipeline import extract_records

    t0 = time.time()
    # One model instance: serialize inference across request threads. The UI
    # coalesces requests, so in practice there is usually one caller at a time.
    with AppState.infer_lock:
        records = extract_records(text, model=AppState.model)
    elapsed_ms = (time.time() - t0) * 1000.0
    return {"records": records, "elapsedMs": round(elapsed_ms, 1), "chars": len(text)}


class Handler(BaseHTTPRequestHandler):
    server_version = "address-extract-ui"
    protocol_version = "HTTP/1.1"

    # --- helpers ---------------------------------------------------------
    def _send(self, status: int, body: bytes, content_type: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        if extra:
            for k, v in extra.items():
                self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _read_json_body(self) -> Any:
        length_header = self.headers.get("Content-Length")
        if length_header is None:
            raise ValueError("missing Content-Length")
        try:
            length = int(length_header)
        except ValueError as exc:
            raise ValueError("invalid Content-Length") from exc
        if length < 0 or length > MAX_BODY_BYTES:
            raise OverflowError("request body too large")
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        # keep the console quiet; errors are printed explicitly
        return

    def _send_file(self, file_path: Path, content_type: str) -> None:
        try:
            body = file_path.read_bytes()
        except OSError:
            self._send_json(404, {"error": "not found"})
            return
        self._send(200, body, content_type)

    def _serve_wasm_static(self, path: str) -> bool:
        """Serve repo source/model files for the in-browser WASM demo (read-only whitelist)."""
        rel = unquote(path).lstrip("/")
        if not rel.startswith(WASM_STATIC_PREFIXES):
            return False
        if "\\" in rel or ".." in Path(rel).parts:
            return False
        target = (ROOT / rel).resolve()
        root = ROOT.resolve()
        if root not in target.parents:
            return False
        if target.suffix not in WASM_STATIC_SUFFIXES or not target.is_file():
            return False
        self._send_file(target, WASM_CONTENT_TYPES[target.suffix])
        return True

    def _serve_web_static(self, path: str) -> bool:
        """Serve files under web/ (demo pages, pure-JS runtime, generated assets)."""
        rel = unquote(path).lstrip("/")
        if not rel.startswith("web/"):
            return False
        if "\\" in rel or ".." in Path(rel).parts:
            return False
        target = (ROOT / rel).resolve()
        root = ROOT.resolve()
        if root not in target.parents or target.suffix not in WEB_STATIC_SUFFIXES or not target.is_file():
            return False
        self._send_file(target, WEB_CONTENT_TYPES[target.suffix])
        return True

    # --- routes ----------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._send_file(INDEX_HTML, "text/html; charset=utf-8")
        elif path in ("/wasm", "/wasm.html", "/wasm/"):
            self._send_file(WASM_HTML, "text/html; charset=utf-8")
        elif path == "/pure":
            self._send(302, b"", "text/plain; charset=utf-8", {"Location": "/web/pure.html"})
        elif path == "/web/pure.html":
            self._send_file(WEB_DIR / "pure.html", "text/html; charset=utf-8")
        elif self._serve_web_static(path):
            return
        elif self._serve_wasm_static(path):
            return
        elif path == "/api/health":
            self._send_json(200, {"ok": True, "version": AppState.version, "modelLoaded": AppState.model is not None})
        elif path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
        else:
            self._send_json(404, {"error": "not found"})

    def do_HEAD(self) -> None:  # noqa: N802
        self.do_GET()

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path != "/api/extract":
            self._send_json(404, {"error": "not found"})
            return
        if AppState.model is None:
            self._send_json(503, {"error": "model not loaded"})
            return
        try:
            payload = self._read_json_body()
        except OverflowError:
            self._send_json(413, {"error": "request body too large"})
            return
        except Exception as exc:  # malformed JSON / encoding
            self._send_json(400, {"error": f"invalid JSON body: {exc}"})
            return
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            self._send_json(400, {"error": "expected JSON object with string field 'text'"})
            return
        text = payload["text"]
        if len(text) > MAX_TEXT_CHARS:
            self._send_json(413, {"error": f"text too long (max {MAX_TEXT_CHARS} characters)"})
            return
        try:
            result = run_extract(text)
        except Exception as exc:  # pragma: no cover - defensive
            traceback.print_exc()
            self._send_json(500, {"error": f"extraction failed: {exc}"})
            return
        self._send_json(200, result)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> None:
    ap = argparse.ArgumentParser(description="Local web UI for address-extract")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model-dir", type=Path, default=None)
    args = ap.parse_args()

    AppState.model_dir = args.model_dir
    print("[address-extract] loading model…", flush=True)
    load_model()

    httpd = Server((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}"
    print(f"[address-extract] UI ready at {url}  (Ctrl+C to stop)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[address-extract] shutting down", flush=True)
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
