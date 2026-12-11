"""GET /api/health on Vercel. Answers fast: it does not load the converter."""

import os
import sys
from http.server import BaseHTTPRequestHandler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _unflatten import MODES, preflight, send_json  # noqa: E402


class handler(BaseHTTPRequestHandler):
    """Vercel's Python runtime looks for a class named `handler` in each route file."""

    def do_GET(self):
        send_json(self, 200, {"ok": True, "modes": MODES})

    def do_OPTIONS(self):
        preflight(self)
