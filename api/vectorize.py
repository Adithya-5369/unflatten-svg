"""POST /api/vectorize?mode=auto|mono|lineart|layered on Vercel. Body: the image bytes."""
import os, sys, traceback
from http.server import BaseHTTPRequestHandler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _unflatten import MAX_BYTES, parse_qs, preflight, send_json, urlparse, vectorize  # noqa: E402


class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = 0
        if not 0 < n <= MAX_BYTES:
            return send_json(self, 413, {"error": "Send one image up to 4.5 MB."})
        data = self.rfile.read(n)
        mode = parse_qs(urlparse(self.path).query).get("mode", ["auto"])[0]
        try:
            return send_json(self, 200, vectorize(data, mode))
        except Exception as e:
            sys.stderr.write(f"convert failed on a {len(data)} byte upload\n")  # never log the image itself
            traceback.print_exc()
            return send_json(self, 400, {"error": f"Could not convert this image ({type(e).__name__}). Try a PNG or JPG."})

    def do_OPTIONS(self):
        preflight(self)
