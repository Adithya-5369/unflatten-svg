"""Shared code for the Vercel functions in api/ (files starting with _ are not routes).

The functions mirror website/serve.py: same endpoints, same JSON, same CORS rules.
Settings (Vercel project, Environment Variables):
    ALLOWED_ORIGINS  sites allowed to call the API, comma separated, default "*"
"""
import json, os, sys
from pathlib import Path
from urllib.parse import parse_qs, urlparse  # noqa: F401  (used by the routes)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODES = ["auto", "mono", "lineart", "layered"]
# Vercel refuses request bodies over 4.5 MB before they reach the function
MAX_BYTES = int(4.5 * 1024 * 1024)
ALLOWED = [o.strip().rstrip("/") for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()]


def cors(h):
    origin = (h.headers.get("Origin") or "").rstrip("/")
    if "*" in ALLOWED:
        h.send_header("Access-Control-Allow-Origin", "*")
    elif origin and origin in ALLOWED:
        h.send_header("Access-Control-Allow-Origin", origin)
        h.send_header("Vary", "Origin")


def send_json(h, code, obj):
    b = json.dumps(obj).encode()
    h.send_response(code)
    h.send_header("Content-Type", "application/json")
    h.send_header("Content-Length", str(len(b)))
    h.send_header("Cache-Control", "no-store")
    h.send_header("X-Content-Type-Options", "nosniff")
    cors(h)
    h.end_headers()
    h.wfile.write(b)


def preflight(h):
    h.send_response(204)
    cors(h)
    h.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
    h.send_header("Access-Control-Allow-Headers", "Content-Type")
    h.send_header("Access-Control-Max-Age", "86400")
    h.send_header("Content-Length", "0")
    h.end_headers()


def _load_cairo():
    """Load the libcairo copied in by deploy/vercel-build.sh, so cairosvg finds it by name.
    No-op where cairo is installed normally (Docker, local)."""
    import ctypes
    libs = sorted((ROOT / "lib" / "cairo").glob("*.so*"))
    pending, errors = list(libs), {}
    while pending:  # dependency order is unknown: retry until nothing new loads
        left = []
        for lib in pending:
            try:
                ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
            except OSError as e:
                errors[lib.name] = str(e)
                left.append(lib)
        if len(left) == len(pending):
            break
        pending = left
    if libs:
        sys.stderr.write(f"cairo: loaded {len(libs) - len(pending)} of {len(libs)} libraries\n")
        for lib in pending:
            sys.stderr.write(f"cairo: could not load {lib.name}: {errors.get(lib.name)}\n")
    elif os.environ.get("VERCEL"):
        sys.stderr.write(f"cairo: no bundled libraries under {ROOT / 'lib' / 'cairo'}\n")


_load_cairo()


BUDGET = float(os.environ.get("UNFLATTEN_BUDGET", 230))   # seconds of careful fitting; the function may run 300


def vectorize(data: bytes, mode: str = "auto") -> dict:
    """the full redraw; after BUDGET seconds the remaining shapes are traced directly instead of fitted and checked,
    so even a photo answers within the host's time limit"""
    import time
    from src.semantic.convert import convert
    return convert(data, mode if mode in MODES else "auto", deadline=time.time() + BUDGET)


def stream_vectorize(h, data: bytes, mode: str = "auto"):
    """the same conversion, answered as NDJSON while it runs: {"status": text, "svg": partial picture or absent} lines,
    then one {"result": ...} or {"error": ...} line. Lets the page show how far the image has been built."""
    import time
    from src.semantic.convert import convert
    h.send_response(200)
    h.send_header("Content-Type", "application/x-ndjson")
    h.send_header("Cache-Control", "no-store")
    h.send_header("X-Content-Type-Options", "nosniff")
    h.send_header("X-Accel-Buffering", "no")
    cors(h)
    h.end_headers()
    t0 = time.time()

    def line(obj):
        h.wfile.write((json.dumps(obj) + "\n").encode())
        h.wfile.flush()

    def progress(text, svg=None):
        msg = {"status": text, "t": round(time.time() - t0, 1)}
        if svg:
            msg["svg"] = svg
        line(msg)

    line({"status": "Received the image", "t": 0})
    try:
        res = convert(data, mode if mode in MODES else "auto", deadline=time.time() + BUDGET, progress=progress)
        line({"result": res})
    except Exception as e:
        sys.stderr.write(f"convert failed on a {len(data)} byte upload\n")
        import traceback
        traceback.print_exc()
        line({"error": f"Could not convert this image ({type(e).__name__}). Try a PNG or JPG."})
