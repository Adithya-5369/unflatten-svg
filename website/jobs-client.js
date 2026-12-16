// Conversion client shared by the landing page and the studio (see docs/jobs.md).
//
// UnflattenJobs.create({ base }) returns a client:
//   client.health()                         -> {ok, jobs, modes, max_bytes} or null when no converter answers
//   client.convert(input, onUpdate)         -> Promise<result>; input = {blob, name, mode, detail}
//   client.resume(onUpdate)                 -> Promise<result> for a job saved before a reload, or null
//   client.cancel()                         -> stops the running conversion
//   client.saved()                          -> the saved workspace record ({blob, name, mode, detail, result?}) or null
//   client.forget()                         -> deletes the saved workspace
//
// onUpdate receives {phase, stage, log, position, elapsed, preview, attempt, note}. Phases:
//   uploading, queued, processing, reconnecting, offline, resubmitting, completed, failed, cancelled
// Elapsed seconds come from the server clock when jobs are used, so they stay right after a reload.
(function () {
  "use strict";

  const DB_NAME = "unflatten", STORE = "workspace", KEY = "current";
  const UPLOAD_TIMEOUT = 120000, POLL_WAIT = 20, POLL_TIMEOUT = (POLL_WAIT + 15) * 1000, HIDDEN_POLL = 30000;
  const MAX_NET_FAILURES = 10, MAX_RESUBMITS = 2;

  // ---------- IndexedDB: one record holding the current image, its settings and its job or result ----------
  function openDb() {
    return new Promise((resolve, reject) => {
      if (!window.indexedDB) return reject(new Error("no IndexedDB"));
      const request = indexedDB.open(DB_NAME, 1);
      request.onupgradeneeded = () => request.result.createObjectStore(STORE);
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
  }
  async function dbDo(mode, fn) {
    try {
      const db = await openDb();
      return await new Promise((resolve, reject) => {
        const tx = db.transaction(STORE, mode), store = tx.objectStore(STORE);
        const request = fn(store);
        tx.oncomplete = () => resolve(request && request.result);
        tx.onerror = () => reject(tx.error);
      });
    } catch (e) { return null; }  // private mode or blocked storage: run without recovery
  }
  const dbGet = () => dbDo("readonly", store => store.get(KEY));
  const dbPut = record => dbDo("readwrite", store => store.put(record, KEY));
  const dbDelete = () => dbDo("readwrite", store => store.delete(KEY));

  // ---------- small helpers ----------
  const sleep = (ms, signal) => new Promise(resolve => {
    const timer = setTimeout(resolve, ms);
    if (signal) signal.addEventListener("abort", () => { clearTimeout(timer); resolve(); }, { once: true });
  });
  // exponential backoff with jitter: 1 s, 2 s, 4 s ... capped at 30 s, each scaled by 0.5-1.0
  const backoff = attempt => Math.min(30000, 1000 * 2 ** attempt) * (0.5 + Math.random() * 0.5);

  async function fetchWithTimeout(url, options, ms, outerSignal) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(new DOMException("timeout", "TimeoutError")), ms);
    const relay = () => controller.abort(outerSignal.reason);
    const wentOffline = () => controller.abort(new DOMException("offline", "NetworkError"));  // don't sit on a dead long poll
    if (outerSignal) outerSignal.addEventListener("abort", relay, { once: true });
    window.addEventListener("offline", wentOffline);
    try { return await fetch(url, { ...options, signal: controller.signal, cache: "no-store" }); }
    finally {
      clearTimeout(timer);
      window.removeEventListener("offline", wentOffline);
      if (outerSignal) outerSignal.removeEventListener("abort", relay);
    }
  }

  async function hashKey(blob, mode, detail) {
    try {
      const bytes = await blob.arrayBuffer();
      const digest = await crypto.subtle.digest("SHA-256", bytes);
      const hex = Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, "0")).join("");
      return `${hex.slice(0, 40)}-${mode}-${detail}`;
    } catch (e) {
      return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}-${mode}-${detail}`;
    }
  }

  class Cancelled extends Error { constructor() { super("Cancelled"); this.name = "Cancelled"; } }
  class Failed extends Error {
    constructor(message, extra = {}) { super(message); this.name = "Failed"; Object.assign(this, extra); }
  }

  // Waits until the browser says it is online again (or the run is cancelled).
  function untilOnline(signal) {
    if (navigator.onLine !== false) return Promise.resolve();
    return new Promise(resolve => {
      const done = () => { window.removeEventListener("online", done); resolve(); };
      window.addEventListener("online", done);
      if (signal) signal.addEventListener("abort", done, { once: true });
    });
  }

  function notifyDone(title, body) {
    try {
      if (document.hidden && "Notification" in window && Notification.permission === "granted") {
        new Notification(title, { body, icon: "favicon.svg", tag: "unflatten-job" });
      }
    } catch (e) { /* notifications are optional */ }
  }

  function create(options = {}) {
    const base = String(options.base || "").replace(/\/+$/, "");
    const api = path => base ? `${base}/api/${path}` : `api/${path}`;
    let healthCache = null, run = null;  // run = {controller, jobId}

    async function health(force = false) {
      if (healthCache && !force) return healthCache;
      try {
        const response = await fetchWithTimeout(api("health"), {}, 15000);
        healthCache = response.ok ? await response.json() : null;
      } catch (e) { healthCache = null; }
      return healthCache;
    }

    // ---------- job API (serve.py, Docker, Hugging Face) ----------
    async function submit(record, emit, signal) {
      for (let attempt = 0; ; attempt++) {
        if (signal.aborted) throw new Cancelled();
        await untilOnline(signal);
        emit({ phase: attempt ? "reconnecting" : "uploading", attempt, note: attempt ? "Sending the image again (no duplicate job is made)" : "" });
        let response;
        try {
          response = await fetchWithTimeout(api(`jobs?mode=${encodeURIComponent(record.mode)}&detail=${record.detail}`),
            { method: "POST", body: record.blob, headers: { "Content-Type": record.blob.type || "application/octet-stream", "Idempotency-Key": record.key } },
            UPLOAD_TIMEOUT, signal);
        } catch (e) {
          if (signal.aborted) throw new Cancelled();
          if (attempt + 1 >= MAX_NET_FAILURES) throw new Failed("The upload kept failing. Check your connection and try again.", { retryable: true });
          emit({ phase: navigator.onLine === false ? "offline" : "reconnecting", attempt: attempt + 1, note: "The upload was interrupted" });
          await sleep(backoff(attempt), signal);
          continue;
        }
        if (response.status === 503) {
          const wait = (Number(response.headers.get("Retry-After")) || 20) * 1000;
          emit({ phase: "queued", note: "The converter is busy. Waiting for a free place in the queue." });
          await sleep(wait * (0.8 + Math.random() * 0.4), signal);
          attempt = -1;  // a full queue is not a network failure
          continue;
        }
        const body = await response.json().catch(() => ({}));
        if (!response.ok) throw new Failed(body.error || `The converter refused the image (HTTP ${response.status}).`);
        return body;
      }
    }

    async function follow(record, emit, signal, resubmits = 0) {
      let version = -1, failures = 0;
      for (;;) {
        if (signal.aborted) throw new Cancelled();
        await untilOnline(signal);
        const hidden = document.hidden;
        const url = api(`jobs/${record.jobId}${hidden ? "" : `?wait=${POLL_WAIT}&v=${version}`}`);
        let response, job;
        try {
          response = await fetchWithTimeout(url, {}, POLL_TIMEOUT, signal);
          job = await response.json();
        } catch (e) {
          if (signal.aborted) throw new Cancelled();
          failures++;
          if (failures >= MAX_NET_FAILURES && navigator.onLine !== false) {
            throw new Failed("Lost contact with the converter. Your job is kept; try again to reconnect.", { retryable: true, keepJob: true });
          }
          const offline = navigator.onLine === false;
          emit({ phase: offline ? "offline" : "reconnecting", attempt: failures,
            note: offline ? "You are offline. The job keeps running on the server" : "Lost contact. Reconnecting; the job keeps running on the server" });
          await sleep(backoff(failures), signal);
          continue;
        }
        failures = 0;
        if (response.status === 404 || job.state === "unknown" || job.state === "expired") {
          // the server lost or expired the job: send the stored image again with the same key
          if (resubmits >= MAX_RESUBMITS) throw new Failed("The server lost this job. Try again.", { retryable: true });
          emit({ phase: "resubmitting", note: "The server restarted and lost the job. Sending the image again." });
          const fresh = await submit(record, emit, signal);
          record.jobId = fresh.id;
          await dbPut(record);
          return follow(record, emit, signal, resubmits + 1);
        }
        version = job.version;
        const elapsed = job.started ? Math.max(0, (job.finished || job.now) - job.started) : 0;
        if (job.state === "completed") {
          const resultResponse = await fetchWithTimeout(api(`jobs/${record.jobId}/result`), {}, 60000, signal);
          if (!resultResponse.ok) { version = -1; continue; }
          return resultResponse.json();
        }
        if (job.state === "failed") throw new Failed(job.error || "The conversion failed.", { retryable: job.retryable, jobId: job.id });
        if (job.state === "cancelled") throw new Cancelled();
        emit({ phase: job.state, stage: job.stage, log: job.log, position: job.position, elapsed, preview: job.preview, queuedFor: job.now - job.created });
        if (hidden) await waitForVisibleOr(HIDDEN_POLL, signal);
      }
    }

    // Sleeps `ms`, or less when the tab becomes visible again (so a returning user sees the state at once).
    function waitForVisibleOr(ms, signal) {
      return new Promise(resolve => {
        const done = () => { clearTimeout(timer); document.removeEventListener("visibilitychange", onVisible); resolve(); };
        const onVisible = () => { if (!document.hidden) done(); };
        const timer = setTimeout(done, ms);
        document.addEventListener("visibilitychange", onVisible);
        if (signal) signal.addEventListener("abort", done, { once: true });
      });
    }

    // ---------- stream fallback (Vercel): the conversion lives inside one request ----------
    async function streamOnce(record, emit, signal) {
      const startedAt = Date.now();
      emit({ phase: "uploading" });
      const response = await fetchWithTimeout(api(`vectorize?mode=${encodeURIComponent(record.mode)}&detail=${record.detail}&stream=1`),
        { method: "POST", body: record.blob, headers: { "Content-Type": record.blob.type || "application/octet-stream" } }, 330000, signal);
      if (!response.ok) {
        const body = await response.json().catch(() => ({}));
        const tooBig = response.status === 413 || record.blob.size > 4.5 * 1024 * 1024;
        throw new Failed(body.error || (tooBig ? "That image is too big for this server. Choose one under 4.5 MB."
          : response.status === 504 ? "The converter ran out of time on this image. Try a simpler or smaller one."
            : `The converter failed (HTTP ${response.status}). Try again in a minute.`), { retryable: response.status >= 500 });
      }
      if (!(response.headers.get("Content-Type") || "").includes("ndjson") || !response.body) return response.json();
      const reader = response.body.getReader(), decoder = new TextDecoder();
      const log = [];
      let buffer = "", stage = "Starting", preview = null;
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let newline;
        while ((newline = buffer.indexOf("\n")) >= 0) {
          const line = buffer.slice(0, newline).trim();
          buffer = buffer.slice(newline + 1);
          if (!line) continue;
          const message = JSON.parse(line);
          if (message.error) throw new Failed(message.error);
          if (message.result) return message.result;
          // the server repeats the last status as a heartbeat: log only new lines
          if (message.status && message.status !== stage) { stage = message.status; log.push({ status: stage, t: message.t }); }
          if (message.svg) preview = message.svg;
          emit({ phase: "processing", stage, log, elapsed: (Date.now() - startedAt) / 1000, preview });
        }
      }
      throw new Error("closed early");
    }

    async function stream(record, emit, signal) {
      for (let attempt = 0; ; attempt++) {
        await untilOnline(signal);
        try { return await streamOnce(record, emit, signal); }
        catch (e) {
          if (signal.aborted) throw new Cancelled();
          if (e instanceof Failed) throw e;
          // the connection dropped: this host cannot keep the job, so the image is sent once more
          if (attempt >= 1) throw new Failed("The connection dropped twice while converting. Check your connection and try again.", { retryable: true });
          emit({ phase: "reconnecting", note: "The connection dropped. Starting the conversion again." });
          await sleep(backoff(attempt), signal);
        }
      }
    }

    // ---------- public ----------
    async function execute(record, onUpdate) {
      if (run) run.controller.abort();
      const controller = new AbortController();
      run = { controller, record };
      const emit = update => { if (run && run.controller === controller) onUpdate && onUpdate(update); };
      try {
        const info = await health();
        let result;
        if (info && info.jobs) {
          if (!record.jobId) {
            const job = await submit(record, emit, controller.signal);
            record.jobId = job.id;
            record.base = base;
            await dbPut(record);
          }
          result = await follow(record, emit, controller.signal);
        } else {
          // this host keeps no job, so the saved image is marked pending: a reload sends it again
          if (record.pending) emit({ phase: "resubmitting", note: "The page was reloaded. Starting the conversion again from the saved image." });
          record.pending = true;
          await dbPut(record);
          result = await stream(record, emit, controller.signal);
        }
        record.result = result;
        record.jobId = null;
        record.pending = false;
        await dbPut(record);
        emit({ phase: "completed" });
        notifyDone("Your SVG is ready", `${record.name}: ${result.layers} layers, ${result.shapes} shapes`);
        return result;
      } catch (e) {
        if (e instanceof Cancelled || controller.signal.aborted) {
          if (record.jobId || record.pending) { record.jobId = null; record.pending = false; await dbPut(record); }
          emit({ phase: "cancelled" });
          throw new Cancelled();
        }
        if (!e.keepJob && (record.jobId || record.pending)) { record.jobId = null; record.pending = false; await dbPut(record); }
        emit({ phase: "failed", note: e.message });
        if (document.hidden) notifyDone("Conversion failed", record.name);
        throw e;
      } finally {
        if (run && run.controller === controller) run = null;
      }
    }

    async function convert(input, onUpdate) {
      const mode = input.mode || "auto", detail = input.detail === "high" ? "high" : "normal";
      const record = { blob: input.blob, name: input.name || "image", mode, detail, key: await hashKey(input.blob, mode, detail),
        jobId: null, base, result: null, savedAt: Date.now() };
      await dbPut(record);
      return execute(record, onUpdate);
    }

    async function resume(onUpdate) {
      const record = await dbGet();
      if (!record || !(record.jobId || record.pending) || record.result || record.base !== base) return null;
      return execute(record, onUpdate);
    }

    async function cancel() {
      if (!run) return;
      const { controller, record } = run;
      if (record.jobId) {
        try { await fetchWithTimeout(api(`jobs/${record.jobId}/cancel`), { method: "POST" }, 10000); } catch (e) { /* the abort below still stops waiting */ }
      }
      controller.abort();
    }

    return {
      health, convert, resume, cancel,
      saved: () => dbGet(),
      forget: () => dbDelete(),
      busy: () => Boolean(run),
      requestNotifications: () => ("Notification" in window && Notification.permission === "default") ? Notification.requestPermission() : Promise.resolve(window.Notification && Notification.permission),
    };
  }

  window.UnflattenJobs = { create, Cancelled, Failed };
})();
