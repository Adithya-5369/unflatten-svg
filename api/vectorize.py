"""POST /api/vectorize?mode=auto|mono|lineart|layered[&stream=1] on Vercel. Body: the image bytes.

Without stream=1 the answer is one JSON object. With stream=1 it is NDJSON: status lines (and partial
pictures) while the image is built, then the result.
"""

import os
import sys
import traceback
from http.server import BaseHTTPRequestHandler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _unflatten import MAX_BYTES, parse_qs, preflight, send_json, stream_vectorize, urlparse, vectorize  # noqa: E402


class handler(BaseHTTPRequestHandler):
    """Vercel's Python runtime looks for a class named `handler` in each route file."""

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if not 0 < length <= MAX_BYTES:
            return send_json(self, 413, {"error": "Send one image up to 4.5 MB."})
        data = self.rfile.read(length)
        query = parse_qs(urlparse(self.path).query)
        mode = query.get("mode", ["auto"])[0]
        detail = "high" if query.get("detail", ["normal"])[0] == "high" else "normal"
        if query.get("stream", ["0"])[0] == "1":
            return stream_vectorize(self, data, mode, detail)
        try:
            return send_json(self, 200, vectorize(data, mode, detail))
        except Exception as e:
            sys.stderr.write(f"convert failed on a {len(data)} byte upload\n")  # never log the image itself
            traceback.print_exc()
            return send_json(
                self, 400, {"error": f"Could not convert this image ({type(e).__name__}). Try a PNG or JPG."}
            )

    def do_OPTIONS(self):
        preflight(self)
