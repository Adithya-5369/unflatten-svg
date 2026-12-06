"""Local server for the project page: serves website/ and converts uploaded images.
    venv/Scripts/python.exe website/serve.py [--port 8000]
then open http://localhost:8000.
    GET  /api/health                           -> {"ok": true}
    POST /api/vectorize[?mode=auto|mono|lineart|layered]   body = image bytes
         -> {"svg", "kind", "detected", "layers", "shapes", "colours", "sec", ...}   (see src/semantic/convert.py)
On a static host (GitHub Pages) the page still works; only the upload demo is switched off.
"""
import argparse, json, os, sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
MAX_BYTES = 10 * 1024 * 1024
MODES = ("auto", "mono", "lineart", "layered")


def vectorize(data: bytes, mode: str = "auto") -> dict:
    from src.semantic.convert import convert
    return convert(data, mode if mode in MODES else "auto")


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=HERE, **kw)

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path == "/api/health":
            return self._json(200, {"ok": True, "modes": MODES})
        return super().do_GET()

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/api/vectorize":
            return self._json(404, {"error": "Unknown endpoint."})
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 < n <= MAX_BYTES:
            return self._json(413, {"error": "Send one image up to 10 MB."})
        mode = parse_qs(u.query).get("mode", ["auto"])[0]
        try:
            return self._json(200, vectorize(self.rfile.read(n), mode))
        except Exception as e:
            return self._json(400, {"error": f"Could not convert this image ({type(e).__name__}). Try a PNG or JPG."})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8000); a = ap.parse_args()
    print(f"Serving {HERE} on http://localhost:{a.port}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
