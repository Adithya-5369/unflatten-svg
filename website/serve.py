"""Server for unflatten.svg: serves website/ and converts uploaded images.

Local:
    venv/Scripts/python.exe website/serve.py [--port 8000]      then open http://localhost:8000
Hosted (Docker, Hugging Face Spaces, Render, Railway, a VPS):
    HOST=0.0.0.0 PORT=7860 python website/serve.py               (the Dockerfile in the repo root does this)

API
    GET  /api/health                                         -> {"ok": true, "modes": [...]}
    POST /api/vectorize[?mode=...&detail=high]              body = image bytes
         -> {"svg", "kind", "detected", "layers", "shapes", "colours", "sec", ...}   (see src/semantic/convert.py)

Settings (environment variables)
    HOST             interface to bind, default 127.0.0.1 (use 0.0.0.0 in a container)
    PORT             port, default 8000 (overridden by --port)
    ALLOWED_ORIGINS  comma-separated origins allowed to call the API from another site, e.g. the GitHub Pages
                     page; default "*" (any). Example: https://adithya-5369.github.io
    MAX_JOBS         conversions run at the same time, default 2; extra requests wait up to QUEUE_WAIT seconds
    QUEUE_WAIT       seconds a request may wait for a free slot before getting 503, default 30

A static copy of the page (GitHub Pages) works without this server; only the upload box needs it.
Point that copy at a hosted server by setting window.UNFLATTEN_API in website/config.js.
"""

import argparse
import json
import os
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
MAX_BYTES = 10 * 1024 * 1024
MODES = ("auto", "mono", "lineart", "layered", "photo")
ALLOWED = [o.strip().rstrip("/") for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
SLOTS = threading.BoundedSemaphore(max(1, int(os.environ.get("MAX_JOBS", "2"))))
QUEUE_WAIT = float(os.environ.get("QUEUE_WAIT", "30"))


def vectorize(data: bytes, mode: str = "auto", detail: str = "normal") -> dict:
    """Convert one image and return the converter's result dict (unknown modes fall back to "auto")."""
    from src.semantic.convert import convert

    return convert(data, mode if mode in MODES else "auto", detail=detail)


class Handler(SimpleHTTPRequestHandler):
    """Serves the files in website/ and answers the /api endpoints."""

    server_version = "unflatten.svg"
    sys_version = ""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=HERE, **kwargs)

    # ---- CORS: lets the GitHub Pages copy of the page call a hosted server ----
    def _cors(self):
        origin = (self.headers.get("Origin") or "").rstrip("/")
        if "*" in ALLOWED:
            self.send_header("Access-Control-Allow-Origin", "*")
        elif origin and origin in ALLOWED:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")

    def _json(self, code, obj):
        """Send `obj` as a complete JSON response with the given HTTP status code."""
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def _stream(self, data, mode, detail="normal"):
        """Convert while answering with NDJSON.

        Progress lines are {"status", "t", "svg" (optional)}; the last line is {"result"} or {"error"}.
        """
        import time

        from src.semantic.convert import convert

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.end_headers()
        start = time.time()

        def write_line(obj):
            self.wfile.write((json.dumps(obj) + "\n").encode())
            self.wfile.flush()

        def progress(text, svg=None):
            write_line({"status": text, "t": round(time.time() - start, 1), **({"svg": svg} if svg else {})})

        write_line({"status": "Received the image", "t": 0})
        try:
            write_line({"result": convert(data, mode if mode in MODES else "auto", progress=progress, detail=detail)})
        except Exception as e:
            write_line({"error": f"Could not convert this image ({type(e).__name__}). Try a PNG or JPG."})

    def end_headers(self):
        # Every response, static files included, tells the browser not to guess content types.
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Max-Age", "86400")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        if urlparse(self.path).path == "/api/health":
            return self._json(200, {"ok": True, "modes": MODES})
        return super().do_GET()

    def do_POST(self):
        url = urlparse(self.path)
        if url.path != "/api/vectorize":
            return self._json(404, {"error": "Unknown endpoint."})
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if not 0 < length <= MAX_BYTES:
            return self._json(413, {"error": "Send one image up to 10 MB."})
        data = self.rfile.read(length)
        query = parse_qs(url.query)
        mode = query.get("mode", ["auto"])[0]
        detail = "high" if query.get("detail", ["normal"])[0] == "high" else "normal"
        # Conversions are CPU heavy: run at most MAX_JOBS at once and let the rest wait for a slot.
        if not SLOTS.acquire(timeout=QUEUE_WAIT):
            return self._json(503, {"error": "The converter is busy. Try again in a moment."})
        try:
            if query.get("stream", ["0"])[0] == "1":
                return self._stream(data, mode, detail)
            return self._json(200, vectorize(data, mode, detail))
        except Exception as e:
            return self._json(400, {"error": f"Could not convert this image ({type(e).__name__}). Try a PNG or JPG."})
        finally:
            SLOTS.release()

    def log_message(self, fmt, *args):  # one short line per request, no request bodies
        message = fmt % args if args else fmt
        sys.stderr.write(f"{self.command} {message}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    args = parser.parse_args()
    shown_host = "localhost" if args.host in ("127.0.0.1", "0.0.0.0") else args.host
    print(f"Serving {HERE} on http://{shown_host}:{args.port}  (Ctrl+C to stop)", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
