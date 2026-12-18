"""Shared code for the Vercel functions in api/ (files starting with _ are not routes).

The functions mirror website/serve.py: same endpoints, same JSON, same CORS rules. The route files
(health.py, vectorize.py) import from here:

    cors, send_json, preflight   HTTP helpers; their first argument `h` is the request handler
    vectorize                    convert one image and return the result dict
    stream_vectorize             convert one image and answer with NDJSON progress lines

Importing this module also loads the bundled libcairo (see deploy/vercel-build.sh), which cairosvg needs.

Settings (Vercel project, Environment Variables):
    ALLOWED_ORIGINS  sites allowed to call the API, comma separated, default "*"
    UNFLATTEN_BUDGET seconds of careful fitting before the converter switches to direct tracing, default 200
"""

import json
import os
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlparse  # noqa: F401  (re-exported for the route files)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODES = ["auto", "mono", "lineart", "layered", "photo", "sketch"]
# Vercel refuses request bodies over 4.5 MB before they reach the function.
MAX_BYTES = int(4.5 * 1024 * 1024)
ALLOWED = [o.strip().rstrip("/") for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()]


def cors(h) -> None:
    """Add the Access-Control-Allow-Origin header when the request's origin is allowed."""
    origin = (h.headers.get("Origin") or "").rstrip("/")
    if "*" in ALLOWED:
        h.send_header("Access-Control-Allow-Origin", "*")
    elif origin and origin in ALLOWED:
        h.send_header("Access-Control-Allow-Origin", origin)
        h.send_header("Vary", "Origin")


def send_json(h, code: int, obj) -> None:
    """Send `obj` as a complete JSON response with the given HTTP status code."""
    body = json.dumps(obj).encode()
    h.send_response(code)
    h.send_header("Content-Type", "application/json")
    h.send_header("Content-Length", str(len(body)))
    h.send_header("Cache-Control", "no-store")
    h.send_header("X-Content-Type-Options", "nosniff")
    cors(h)
    h.end_headers()
    h.wfile.write(body)


def preflight(h) -> None:
    """Answer a CORS preflight (OPTIONS) request."""
    h.send_response(204)
    cors(h)
    h.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
    h.send_header("Access-Control-Allow-Headers", "Content-Type")
    h.send_header("Access-Control-Max-Age", "86400")
    h.send_header("Content-Length", "0")
    h.end_headers()


def _load_cairo():
    """Load the libcairo copied in by deploy/vercel-build.sh, so cairosvg finds it by name.

    Does nothing where cairo is installed normally (Docker, local).
    """
    import ctypes

    libs = sorted((ROOT / "lib" / "cairo").glob("*.so*"))
    pending = list(libs)
    errors = {}
    # The libraries depend on each other in an unknown order: keep retrying the failed ones
    # until a full pass loads nothing new.
    while pending:
        still_failing = []
        for lib in pending:
            try:
                ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
            except OSError as e:
                errors[lib.name] = str(e)
                still_failing.append(lib)
        if len(still_failing) == len(pending):
            break
        pending = still_failing
    if libs:
        sys.stderr.write(f"cairo: loaded {len(libs) - len(pending)} of {len(libs)} libraries\n")
        for lib in pending:
            sys.stderr.write(f"cairo: could not load {lib.name}: {errors.get(lib.name)}\n")
    elif os.environ.get("VERCEL"):
        sys.stderr.write(f"cairo: no bundled libraries under {ROOT / 'lib' / 'cairo'}\n")


_load_cairo()


# Seconds of careful fitting; the function itself may run for 300.
BUDGET = float(os.environ.get("UNFLATTEN_BUDGET", 200))


def vectorize(data: bytes, mode: str = "auto", detail: str = "normal") -> dict:
    """Convert one image and return the converter's result dict.

    After BUDGET seconds the remaining shapes are traced directly instead of fitted and checked,
    so even a photo is answered within the host's time limit.
    """
    import time

    from src.semantic.convert import convert

    return convert(data, mode if mode in MODES else "auto", deadline=time.time() + BUDGET, detail=detail)


def stream_vectorize(h, data: bytes, mode: str = "auto", detail: str = "normal"):
    """Run the same conversion as `vectorize`, answering with NDJSON while it runs.

    `h` is the request handler. Each progress line is {"status": text, "t": seconds, "svg": partial
    picture (optional)}. The last line is either {"result": ...} or {"error": ...}. This lets the page
    show how far the image has been built.
    """
    import threading
    import time

    from src.semantic.convert import convert

    h.send_response(200)
    h.send_header("Content-Type", "application/x-ndjson")
    h.send_header("Cache-Control", "no-store")
    h.send_header("X-Content-Type-Options", "nosniff")
    h.send_header("X-Accel-Buffering", "no")
    cors(h)
    h.end_headers()
    start = time.time()
    lock = threading.Lock()
    # last: latest status text (repeated by the heartbeat); at: time of the last write; open: client still there
    state = {"last": "Received the image", "at": start, "open": True}

    def write_line(obj):
        body = (json.dumps(obj) + "\n").encode()
        with lock:
            if not state["open"]:
                return
            try:
                h.wfile.write(body)
                h.wfile.flush()
            except OSError:  # the browser went away; keep converting, stop writing
                state["open"] = False
            state["at"] = time.time()

    def progress(text, svg=None):
        state["last"] = text
        message = {"status": text, "t": round(time.time() - start, 1)}
        if svg:
            message["svg"] = svg
        write_line(message)

    stop = threading.Event()

    def heartbeat():
        # Some networks close a connection that stays quiet for long, so repeat the last status.
        while not stop.wait(4):
            if time.time() - state["at"] >= 8:
                write_line({"status": state["last"], "t": round(time.time() - start, 1)})

    threading.Thread(target=heartbeat, daemon=True).start()
    write_line({"status": "Received the image", "t": 0})
    try:
        result = convert(
            data, mode if mode in MODES else "auto", deadline=time.time() + BUDGET, progress=progress, detail=detail
        )
        stop.set()
        write_line({"result": result})
    except Exception as e:
        stop.set()
        sys.stderr.write(f"convert failed on a {len(data)} byte upload\n")
        import traceback

        traceback.print_exc()
        write_line({"error": f"Could not convert this image ({type(e).__name__}). Try a PNG or JPG."})
