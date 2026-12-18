"""Server for unflatten.svg: serves website/ and converts uploaded images.

Local:
    venv/Scripts/python.exe website/serve.py [--port 8000]      then open http://localhost:8000
Hosted (Docker, Hugging Face Spaces, Render, Railway, a VPS):
    HOST=0.0.0.0 PORT=7860 python website/serve.py               (the Dockerfile in the repo root does this)

API
    GET  /api/health                                         -> {"ok": true, "modes": [...]}
    POST /api/vectorize[?mode=...&detail=high]              body = image bytes
         -> {"svg", "kind", "detected", "layers", "shapes", "colours", "sec", ...}   (see src/semantic/convert.py)

    Durable jobs (see docs/jobs.md and src/service/jobs.py):
    POST /api/jobs[?mode=...&detail=high]                   body = image bytes, optional header Idempotency-Key
         -> 201 (new) or 200 (same key seen before) with the job: {"id", "state", "stage", "log", ...}
    GET  /api/jobs/<id>[?wait=20&v=<version>]               the job; with wait, answers once it changes (long poll)
    GET  /api/jobs/<id>/result                              the result dict of a completed job
    POST /api/jobs/<id>/cancel                              stop a queued or running job
    POST /api/jobs/<id>/retry                               run a failed or cancelled job again

Settings (environment variables)
    HOST             interface to bind, default 127.0.0.1 (use 0.0.0.0 in a container)
    PORT             port, default 8000 (overridden by --port)
    ALLOWED_ORIGINS  comma-separated origins allowed to call the API from another site, e.g. the GitHub Pages
                     page; default "*" (any). Example: https://adithya-5369.github.io
    MAX_JOBS         conversions run at the same time, default 2; extra requests wait up to QUEUE_WAIT seconds
    QUEUE_WAIT       seconds a request may wait for a free slot before getting 503, default 30
    JOBS_DB          SQLite file for jobs, default /data/unflatten-jobs.sqlite when /data is writable (Hugging Face
                     persistent storage), else the system temp folder
    JOB_TTL          seconds a finished job and its result are kept, default 3600
    MAX_QUEUE        jobs waiting or running before new ones get 503, default 20
    JOB_BUDGET       seconds of careful fitting per job before direct tracing, default 240

A static copy of the page (GitHub Pages) works without this server; only the upload box needs it.
Point that copy at a hosted server by setting window.UNFLATTEN_API in website/config.js.
"""

import argparse
import json
import os
import re
import sys
import tempfile
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
MAX_BYTES = 10 * 1024 * 1024
MODES = ("auto", "mono", "lineart", "layered", "photo", "sketch")
ALLOWED = [o.strip().rstrip("/") for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
SLOTS = threading.BoundedSemaphore(max(1, int(os.environ.get("MAX_JOBS", "2"))))
QUEUE_WAIT = float(os.environ.get("QUEUE_WAIT", "30"))
JOB_PATH = re.compile(r"^/api/jobs/([A-Za-z0-9_-]{16,64})(/result|/cancel|/retry)?$")
JOBS = None  # the JobStore, created in main()


def _jobs_db() -> str:
    """Where the job table lives: JOBS_DB, else Hugging Face persistent storage, else the temp folder."""
    if os.environ.get("JOBS_DB"):
        return os.environ["JOBS_DB"]
    if os.path.isdir("/data") and os.access("/data", os.W_OK):
        return "/data/unflatten-jobs.sqlite"
    return os.path.join(tempfile.gettempdir(), "unflatten-jobs.sqlite")


def _run_job(data, mode, detail, progress, deadline):
    from src.semantic.convert import convert

    return convert(data, mode if mode in MODES else "auto", progress=progress, deadline=deadline, detail=detail)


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
        if code == 503:
            self.send_header("Retry-After", "20")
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
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Idempotency-Key")
        self.send_header("Access-Control-Max-Age", "86400")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/api/health":
            return self._json(200, {"ok": True, "modes": MODES, "jobs": JOBS is not None, "max_bytes": MAX_BYTES})
        match = JOB_PATH.match(url.path)
        if match and JOBS is not None:
            job_id, action = match.groups()
            if action == "/result":
                result = JOBS.result(job_id)
                if result is None:
                    job = JOBS.get(job_id)
                    return self._json(404 if job is None else 409, {"error": "No result for this job.", "job": job})
                return self._json(200, result)
            if action:
                return self._json(405, {"error": "Use POST."})
            query = parse_qs(url.query)
            try:
                wait = float(query.get("wait", ["0"])[0])
                version = int(query.get("v", ["-1"])[0])
            except ValueError:
                wait, version = 0.0, -1
            job = JOBS.wait(job_id, version, wait) if wait > 0 else JOBS.get(job_id)
            if job is None:
                return self._json(404, {"error": "Unknown or expired job.", "state": "unknown"})
            return self._json(200, job)
        if url.path.startswith("/api/"):
            return self._json(404, {"error": "Unknown endpoint."})
        return super().do_GET()

    def _read_image(self):
        """The request body, or None after answering 413."""
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if not 0 < length <= MAX_BYTES:
            self._json(413, {"error": f"Send one image up to {MAX_BYTES // (1024 * 1024)} MB."})
            return None
        return self.rfile.read(length)

    def do_POST(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)
        mode = query.get("mode", ["auto"])[0]
        detail = "high" if query.get("detail", ["normal"])[0] == "high" else "normal"
        match = JOB_PATH.match(url.path)
        if JOBS is not None and match and match.group(2) in ("/cancel", "/retry"):
            job_id, action = match.groups()
            job = JOBS.cancel(job_id) if action == "/cancel" else JOBS.retry(job_id)
            if job is None:
                return self._json(404, {"error": "Unknown or expired job.", "state": "unknown"})
            return self._json(200, job)
        if JOBS is not None and url.path == "/api/jobs":
            from src.service.jobs import QueueFull

            data = self._read_image()
            if data is None:
                return None
            idem = (self.headers.get("Idempotency-Key") or "")[:128] or None
            try:
                job, created = JOBS.submit(data, mode if mode in MODES else "auto", detail, idem)
            except QueueFull:
                return self._json(503, {"error": "The converter is busy. Try again in a moment."})
            return self._json(201 if created else 200, job)
        if url.path != "/api/vectorize":
            return self._json(404, {"error": "Unknown endpoint."})
        data = self._read_image()
        if data is None:
            return None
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
    parser.add_argument("--no-jobs", action="store_true", help="answer only /api/vectorize (no job queue)")
    args = parser.parse_args()
    global JOBS
    if not args.no_jobs:
        from src.service.jobs import JobStore

        JOBS = JobStore(
            _jobs_db(),
            _run_job,
            workers=max(1, int(os.environ.get("MAX_JOBS", "2"))),
            ttl=float(os.environ.get("JOB_TTL", "3600")),
            max_queue=int(os.environ.get("MAX_QUEUE", "20")),
            budget=float(os.environ.get("JOB_BUDGET", "240")),
        )
    shown_host = "localhost" if args.host in ("127.0.0.1", "0.0.0.0") else args.host
    print(f"Serving {HERE} on http://{shown_host}:{args.port}  (Ctrl+C to stop)", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
