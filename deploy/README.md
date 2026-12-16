# Hosting unflatten.svg

The website is static and already lives on GitHub Pages. The upload box needs the converter, a small Python
server (`website/serve.py`) that runs on a CPU. Host that server anywhere that runs a Docker container, then
point the Pages copy at it.

## 1. Run it locally with Docker

    docker build -t unflatten-svg .
    docker run -p 7860:7860 unflatten-svg

Open http://localhost:7860. The page and the API come from the same container, so the upload box works directly.

## 2. Host it (pick one)

**Hugging Face Spaces (needs a PRO plan)**

Since July 2026, free Hugging Face accounts can create only Static Spaces and ZeroGPU Gradio Spaces. Docker Spaces
need a PRO subscription, so the public site does not use one. These steps are kept for anyone with a PRO account.

1. Create a Space at https://huggingface.co/new-space, SDK **Docker**, hardware **CPU basic**.
2. Build the folder and push it:

       python deploy/make_space.py ../unflatten-space
       cd ../unflatten-space
       git init -b main && git add . && git commit -m "Deploy unflatten.svg"
       git push --force https://huggingface.co/spaces/<user>/<space> main

   Use a Hugging Face access token with write access as the password when git asks.
3. The Space builds in a few minutes and is served at `https://<user>-<space>.hf.space`.
4. In the Space settings, set `ALLOWED_ORIGINS` to the sites whose pages call it, for example
   `https://unflatten-svg.vercel.app,https://adithya-5369.github.io`.

The Space runs the durable job API (`/api/jobs`, see `docs/jobs.md`): a conversion keeps running when the visitor
reloads the page, switches tabs or loses the network, and the page picks it up again. A free Space sleeps after
two days without visitors; the first request after that waits for it to start. Nothing pings it to keep it awake.

Any other host that runs a Docker container (a free VM, for example) can run the same image with the same job API.

**Vercel (the whole site, page and converter)**

The repo is set up for Vercel already: `vercel.json` serves `website/` as static files and turns
`api/health.py` and `api/vectorize.py` into Python functions with the same API as `serve.py`.

1. On https://vercel.com/new import the GitHub repo. Leave the framework as **Other** and the build settings
   empty; `vercel.json` sets them.
2. Deploy. Every push to `main` deploys again, and every pull request gets its own preview URL.

   Or from a terminal: `npm i -g vercel`, then `vercel --prod` in the repo folder.

The Vercel Python runtime has no cairo library, which cairosvg needs. `deploy/vercel-build.sh` (the build
command) installs cairo in the build image and copies it into `lib/cairo/`, and `api/_unflatten.py` loads it
before the converter starts. The output is the same SVG as a local run.

Limits to know:

- Uploads up to **4.5 MB** (Vercel's own limit; the page says so when an image is bigger).
- A conversion takes about twice as long as on a laptop (around 25 s for the examples), and the first request
  after a quiet spell adds about 10 s while the function starts. A conversion may run up to 300 s. After 200 s of
  careful fitting (`UNFLATTEN_BUDGET`) the remaining shapes are traced directly instead of fitted and checked, so
  photos and very detailed images still answer within the limit. The page scales big photos down before upload.
- The Python dependencies (numpy, scipy, scikit-image, OpenCV) come close to Vercel's 500 MB Python limit, so
  keep new runtime dependencies out of `requirements.txt` (research ones go in `requirements-research.txt`).
- `website/config.js` sends uploads from the GitHub Pages copy to https://unflatten-svg.vercel.app.
- The page asks for `?stream=1`: the reply is NDJSON status lines (step, "layer X of Y", the SVG so far every
  few seconds) and then the result, so people see how far their image has been built.

**Render / Railway / Fly.io / a VPS**: create a web service from this repo using the `Dockerfile`. The container
listens on `$PORT` (default 7860), so platforms that set `PORT` themselves work as is.

## 3. Connect the GitHub Pages site

`website/config.js` sends uploads from GitHub Pages to https://unflatten-svg.vercel.app. To use another host, change it:

    window.UNFLATTEN_API = "https://<user>-<space>.hf.space";

and publish the site again. Then the upload box on GitHub Pages sends images to the hosted converter.

## Settings

Set these as environment variables (on Hugging Face: Space settings, Variables):

| variable | default | what it does |
|---|---|---|
| `ALLOWED_ORIGINS` | `*` | sites allowed to call the API, comma separated, e.g. `https://adithya-5369.github.io` |
| `MAX_JOBS` | `2` | conversions running at the same time; more requests wait |
| `QUEUE_WAIT` | `30` | seconds a request waits for a free slot before it gets "busy, try again" |
| `PORT` | `7860` in Docker | port to listen on |
| `JOBS_DB` | `/data/...` or temp folder | SQLite file holding jobs |
| `JOB_TTL` | `3600` | seconds a finished job and its result are kept |
| `MAX_QUEUE` | `20` | jobs waiting or running before new uploads get "busy, try again" |
| `JOB_BUDGET` | `240` | seconds of careful fitting per job before the rest is traced directly |

`/api/vectorize` converts in memory and writes nothing to disk. `/api/jobs` stores the image in the SQLite job table
until the job completes (then deletes it) and keeps the result for `JOB_TTL`. The limit is one image up to 10 MB.
