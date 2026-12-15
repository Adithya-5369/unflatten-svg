"""Durable conversion jobs: a SQLite job table plus a small pool of worker threads.

Used by website/serve.py (local runs, Docker, the Hugging Face Space). A job survives the browser closing, the network
dropping and the page reloading: the client keeps the job id and asks for it again. A server restart puts jobs that
were running back in the queue (at most MAX_ATTEMPTS runs in total).

States
    queued      waiting for a worker
    processing  a worker is converting it; `stage` and `log` hold the converter's real status lines
    completed   the result is ready at /api/jobs/<id>/result
    failed      the converter raised an error (retry allowed while the image is still stored)
    cancelled   stopped by the client (retry allowed while the image is still stored)
    expired     kept past JOB_TTL: image, result and preview have been deleted

Guarantees and limits (see docs/jobs.md)
    * ids are 128-bit random (secrets.token_urlsafe), so a job is only reachable by whoever holds its id
    * the uploaded image is deleted as soon as a job completes, and from failed/cancelled jobs at expiry
    * results are kept JOB_TTL seconds after a job finishes, then deleted; expired rows are removed a day later
    * the same Idempotency-Key within JOB_TTL returns the existing job instead of starting a second one
    * cancelling a running job takes effect at the converter's next status line (usually within a few seconds)

Main entry point: ``JobStore(path, workers, convert_fn)``.
"""

from __future__ import annotations

import json
import os
import secrets
import sqlite3
import threading
import time
from collections.abc import Callable

FINAL = ("completed", "failed", "cancelled", "expired")
MAX_ATTEMPTS = 2  # a job interrupted by a restart runs at most twice
LOG_LINES = 40  # status lines kept per job
PREVIEW_MAX = 2_000_000  # bytes of partial SVG kept for the live preview

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    idem TEXT,
    state TEXT NOT NULL,
    mode TEXT NOT NULL,
    detail TEXT NOT NULL,
    size INTEGER NOT NULL,
    created REAL NOT NULL,
    started REAL,
    finished REAL,
    stage TEXT,
    log TEXT NOT NULL DEFAULT '[]',
    preview TEXT,
    result TEXT,
    error TEXT,
    input BLOB,
    cancel INTEGER NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 0,
    version INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS jobs_idem ON jobs (idem);
CREATE INDEX IF NOT EXISTS jobs_state ON jobs (state, created);
"""


class Cancelled(BaseException):
    """Raised from the progress callback to stop a conversion.

    A BaseException, not an Exception, so the converter's own `except Exception` guards let it through.
    """


class QueueFull(Exception):
    """The queue already holds max_queue jobs."""


class JobStore:
    """Job table in SQLite plus worker threads that run ``convert_fn`` on queued jobs.

    Args:
        path: SQLite file. Parent folders are created.
        convert_fn: callable(data, mode, detail, progress, deadline) -> result dict.
        workers: conversions run at the same time.
        ttl: seconds a finished job (and its result) is kept.
        max_queue: queued + processing jobs allowed before submit raises QueueFull.
        budget: seconds of careful fitting per job before the converter switches to direct tracing.
    """

    def __init__(
        self,
        path: str,
        convert_fn: Callable,
        workers: int = 2,
        ttl: float = 3600,
        max_queue: int = 20,
        budget: float = 240,
    ):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.convert_fn, self.ttl, self.max_queue, self.budget = convert_fn, ttl, max_queue, budget
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._changed = threading.Condition()  # notified whenever any job's version goes up
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.executescript(_SCHEMA)
            # Jobs that were running when the server stopped: queue them again, or fail them after MAX_ATTEMPTS.
            self._db.execute(
                "UPDATE jobs SET state='queued', stage='Restarted after a server restart', version=version+1 "
                "WHERE state='processing' AND attempts < ?",
                (MAX_ATTEMPTS,),
            )
            self._db.execute(
                "UPDATE jobs SET state='failed', error='The server restarted twice while converting this image.', "
                "finished=?, version=version+1 WHERE state='processing'",
                (time.time(),),
            )
        self._wake = threading.Event()
        self._stop = False
        self._threads = [
            threading.Thread(target=self._work, daemon=True, name=f"job-worker-{i}") for i in range(workers)
        ]
        self._threads.append(threading.Thread(target=self._sweep, daemon=True, name="job-sweeper"))
        for t in self._threads:
            t.start()
        self._wake.set()

    # ------------------------------------------------------------------ client side
    def submit(self, data: bytes, mode: str, detail: str, idem: str | None = None) -> tuple[dict, bool]:
        """Queue a conversion. Returns (job view, created); created is False when ``idem`` matched a live job."""
        now = time.time()
        with self._lock:
            if idem:
                row = self._db.execute(
                    "SELECT * FROM jobs WHERE idem=? AND state!='expired' AND created>? ORDER BY created DESC LIMIT 1",
                    (idem, now - self.ttl),
                ).fetchone()
                if row is not None:
                    return self._view(row), False
            active = self._db.execute("SELECT COUNT(*) FROM jobs WHERE state IN ('queued','processing')").fetchone()[0]
            if active >= self.max_queue:
                raise QueueFull
            job_id = secrets.token_urlsafe(16)
            self._db.execute(
                "INSERT INTO jobs (id, idem, state, mode, detail, size, created, stage, input) "
                "VALUES (?, ?, 'queued', ?, ?, ?, ?, 'Waiting for a free converter', ?)",
                (job_id, idem, mode, detail, len(data), now, sqlite3.Binary(data)),
            )
            row = self._row(job_id)
        self._notify()
        return self._view(row), True

    def get(self, job_id: str) -> dict | None:
        """Public view of a job (no image, no result), or None when the id is unknown."""
        with self._lock:
            row = self._row(job_id)
            return None if row is None else self._view(row)

    def wait(self, job_id: str, version: int, timeout: float) -> dict | None:
        """Long poll: return the job once its version differs from ``version`` or after ``timeout`` seconds."""
        end = time.time() + max(0.0, min(timeout, 25.0))
        while True:
            job = self.get(job_id)
            if job is None or job["version"] != version or job["state"] in FINAL:
                return job
            left = end - time.time()
            if left <= 0:
                return job
            with self._changed:
                self._changed.wait(min(left, 5.0))

    def result(self, job_id: str) -> dict | None:
        """The converter's result dict of a completed job, or None."""
        with self._lock:
            row = self._db.execute("SELECT state, result FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None or row["state"] != "completed" or not row["result"]:
            return None
        return json.loads(row["result"])

    def cancel(self, job_id: str) -> dict | None:
        """Cancel a queued job at once, or ask a running one to stop. Finished jobs are left as they are."""
        now = time.time()
        with self._lock:
            self._db.execute(
                "UPDATE jobs SET state='cancelled', stage='Cancelled', finished=?, version=version+1 "
                "WHERE id=? AND state='queued'",
                (now, job_id),
            )
            self._db.execute(
                "UPDATE jobs SET cancel=1, stage='Cancelling', version=version+1 WHERE id=? AND state='processing'",
                (job_id,),
            )
            row = self._row(job_id)
        self._notify()
        return None if row is None else self._view(row)

    def retry(self, job_id: str) -> dict | None:
        """Queue a failed or cancelled job again if its image is still stored. Other jobs are returned unchanged."""
        with self._lock:
            self._db.execute(
                "UPDATE jobs SET state='queued', stage='Waiting for a free converter', error=NULL, cancel=0, "
                "attempts=0, started=NULL, finished=NULL, preview=NULL, log='[]', created=?, version=version+1 "
                "WHERE id=? AND state IN ('failed','cancelled') AND input IS NOT NULL",
                (time.time(), job_id),
            )
            row = self._row(job_id)
        self._notify()
        return None if row is None else self._view(row)

    def stats(self) -> dict:
        """Counts per state, for /api/health."""
        with self._lock:
            rows = self._db.execute("SELECT state, COUNT(*) n FROM jobs GROUP BY state").fetchall()
        return {r["state"]: r["n"] for r in rows}

    def close(self):
        self._stop = True
        self._wake.set()

    # ------------------------------------------------------------------ internals
    def _row(self, job_id: str):
        return self._db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()

    def _view(self, row) -> dict:
        view = {
            "id": row["id"],
            "state": row["state"],
            "mode": row["mode"],
            "detail": row["detail"],
            "size": row["size"],
            "created": row["created"],
            "started": row["started"],
            "finished": row["finished"],
            "now": time.time(),
            "stage": row["stage"],
            "log": json.loads(row["log"] or "[]"),
            "error": row["error"],
            "version": row["version"],
            "attempts": row["attempts"],
            "retryable": row["state"] in ("failed", "cancelled") and row["input"] is not None,
        }
        if row["state"] == "queued":
            view["position"] = self._db.execute(
                "SELECT COUNT(*) FROM jobs WHERE state='queued' AND created<?", (row["created"],)
            ).fetchone()[0]
        if row["preview"] and row["state"] == "processing":
            view["preview"] = row["preview"]
        if row["state"] == "completed":
            view["expires"] = (row["finished"] or row["created"]) + self.ttl
        return view

    def _notify(self):
        self._wake.set()
        with self._changed:
            self._changed.notify_all()

    def _claim(self):
        """Take the oldest queued job, or None."""
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                row = self._db.execute(
                    "SELECT id, input, mode, detail FROM jobs WHERE state='queued' ORDER BY created LIMIT 1"
                ).fetchone()
                if row is not None:
                    self._db.execute(
                        "UPDATE jobs SET state='processing', started=?, attempts=attempts+1, "
                        "stage='Starting', version=version+1 WHERE id=?",
                        (time.time(), row["id"]),
                    )
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
        return row

    def _work(self):
        while not self._stop:
            row = self._claim()
            if row is None:
                self._wake.wait(5.0)
                self._wake.clear()
                continue
            self._notify()
            self._run(row["id"], bytes(row["input"]), row["mode"], row["detail"])

    def _run(self, job_id: str, data: bytes, mode: str, detail: str):
        start = time.time()
        log: list[dict] = []
        last_write = [0.0]

        def progress(text, svg=None):
            log.append({"status": str(text), "t": round(time.time() - start, 1)})
            del log[:-LOG_LINES]
            with self._lock:
                fields = "stage=?, log=?, version=version+1"
                args = [str(text), json.dumps(log)]
                if svg and len(svg) <= PREVIEW_MAX and time.time() - last_write[0] > 3:
                    fields += ", preview=?"
                    args.append(svg)
                    last_write[0] = time.time()
                self._db.execute(f"UPDATE jobs SET {fields} WHERE id=?", (*args, job_id))
                stop = self._db.execute("SELECT cancel FROM jobs WHERE id=?", (job_id,)).fetchone()[0]
            self._notify()
            if stop:
                raise Cancelled

        try:
            progress("Received the image")
            result = self.convert_fn(data, mode, detail, progress, start + self.budget)
            with self._lock:
                self._db.execute(
                    "UPDATE jobs SET state='completed', stage='Done', result=?, input=NULL, preview=NULL, "
                    "finished=?, version=version+1 WHERE id=?",
                    (json.dumps(result), time.time(), job_id),
                )
        except Cancelled:
            with self._lock:
                self._db.execute(
                    "UPDATE jobs SET state='cancelled', stage='Cancelled', preview=NULL, finished=?, "
                    "version=version+1 WHERE id=?",
                    (time.time(), job_id),
                )
        except Exception as e:  # noqa: BLE001 - any converter error fails this job only
            message = f"Could not convert this image ({type(e).__name__}). Try a PNG or JPG, or another mode."
            with self._lock:
                self._db.execute(
                    "UPDATE jobs SET state='failed', stage='Failed', error=?, preview=NULL, finished=?, "
                    "version=version+1 WHERE id=?",
                    (message, time.time(), job_id),
                )
        self._notify()

    def _sweep(self):
        """Every minute: expire finished jobs past the TTL and delete expired rows a day later."""
        while not self._stop:
            now = time.time()
            with self._lock:
                self._db.execute(
                    "UPDATE jobs SET state='expired', stage='Expired', input=NULL, result=NULL, preview=NULL, "
                    "version=version+1 WHERE state IN ('completed','failed','cancelled') AND finished<?",
                    (now - self.ttl,),
                )
                self._db.execute("DELETE FROM jobs WHERE state='expired' AND finished<?", (now - self.ttl - 86400,))
            self._notify()
            time.sleep(60)
