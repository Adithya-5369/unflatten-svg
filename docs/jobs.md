# Conversion jobs

Converting one image takes from a few seconds to a few minutes on a CPU. During that time, the page may reload, the
tab may sleep or the network may drop. A job keeps the work alive on the server. The browser keeps the job id and
asks for the job again later.

## Where jobs run

| Host | Endpoint | Durable? |
|---|---|---|
| `website/serve.py` (local run, any Docker host) | `/api/jobs` | Yes. SQLite table plus worker threads. |
| Vercel (`api/vectorize.py`) | `/api/vectorize?stream=1` only | No. The conversion runs inside the request. This is the public site. |

The page reads `GET /api/health`. It uses jobs when the answer has `"jobs": true`. Otherwise it uses the stream, and
on a disconnect it sends the same image again (see "Browser side").

The public site runs on Vercel only. Free Hugging Face accounts can no longer create Docker Spaces (July 2026), and
the other free container hosts give 0.1 vCPU, which is slower than a Vercel function.

## API

```
POST /api/jobs?mode=auto|mono|lineart|layered|photo[&detail=high]
     body: image bytes (up to 10 MB); header Idempotency-Key: <string> (optional, recommended)
     201 new job, 200 the job already made with this key, 413 too large, 503 queue full (Retry-After: 20)
GET  /api/jobs/<id>                       job state
GET  /api/jobs/<id>?wait=20&v=<version>   long poll: answers when the job's version changes, or after 20 s
GET  /api/jobs/<id>/result                result of a completed job (409 if not completed, 404 if unknown)
POST /api/jobs/<id>/cancel                cancel; a queued job stops at once, a running one at its next status line
POST /api/jobs/<id>/retry                 run a failed or cancelled job again (while its image is stored)
```

A job object contains `id`, `state`, `stage`, `log` (the converter's real status lines with seconds since start),
`created`/`started`/`finished`/`now` (server clock), `position` (when queued), `version`, `retryable`, `error`,
and `preview` (the latest partial SVG while processing).

States: `queued`, `processing`, `completed`, `failed`, `cancelled`, `expired`. An id the server does not know
(never existed, or deleted) answers 404 with `"state": "unknown"`.

## Guarantees

- **Unguessable ids.** Ids are 128 random bits. Only the holder of an id can read the job.
- **No duplicates.** The same `Idempotency-Key` within `JOB_TTL` returns the existing job. The page uses a hash of
  the image, mode and detail as the key. A retried upload therefore never starts a second conversion.
- **Privacy.** The uploaded image is deleted when the job completes. Failed and cancelled jobs keep it until expiry,
  so that retry works. Results are deleted `JOB_TTL` seconds (default 1 hour) after the job finishes. Expired rows
  are removed one day later. Image contents are never logged.
- **Restarts.** A job that was running when the server stopped goes back in the queue. It runs at most twice, then
  it fails.
- **Limits.** `MAX_JOBS` conversions run at once (default 2). `MAX_QUEUE` jobs may wait or run (default 20). After
  `JOB_BUDGET` seconds (default 240), the converter traces the remaining shapes directly instead of fitting them.
- **Storage.** The SQLite file is `JOBS_DB`. Default: `/data/unflatten-jobs.sqlite` when `/data` is writable
  (Hugging Face persistent storage), otherwise the system temp folder. On a free Hugging Face Space without
  persistent storage, jobs survive disconnects and page reloads, but not a rebuild or restart of the Space.

What is not guaranteed: a job cannot be stopped in the middle of one long converter step. Cancel takes effect at the
next status line. Nothing keeps a sleeping Space awake. The first request after a sleep waits for the cold start.

## Browser side

`website/jobs-client.js` keeps the current job in IndexedDB together with the image, the mode and the idempotency
key. It does the following:

- It long-polls while the tab is visible, and polls slowly (or not at all) while the tab is hidden. When the tab
  becomes visible again, it asks for the job at once.
- It retries network errors with exponential backoff and jitter (capped), and has a timeout on every request.
- It tells an interrupted *upload* (no job id yet: the same key is sent again, so no duplicate) apart from
  interrupted *polling* (the job id is kept and polling resumes).
- When the server answers `unknown` (restart without storage, or expiry), it submits the stored image again with
  the same key.
- After a reload, it restores the workspace (image, settings and the job or the finished SVG).
- On a stream-only host, a conversion that was running is marked `pending` in IndexedDB. After a reload it starts
  again from the saved image. Work already done on the server is lost, but the visitor does not have to upload again.
- It can show a browser notification when a long job finishes while the tab is hidden, if the user allowed it.
