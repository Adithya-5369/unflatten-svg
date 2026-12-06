# Hosting unflatten.svg

The website is static and already lives on GitHub Pages. The upload box needs the converter, a small Python
server (`website/serve.py`) that runs on a CPU. Host that server anywhere that runs a Docker container, then
point the Pages copy at it.

## 1. Run it locally with Docker

    docker build -t unflatten-svg .
    docker run -p 7860:7860 unflatten-svg

Open http://localhost:7860. The page and the API come from the same container, so the upload box works directly.

## 2. Host it (pick one)

**Hugging Face Spaces (free CPU, recommended)**

1. Create a Space at https://huggingface.co/new-space, SDK **Docker**, hardware **CPU basic**.
2. Build the folder and push it:

       python deploy/make_space.py ../unflatten-space
       cd ../unflatten-space
       git init -b main && git add . && git commit -m "Deploy unflatten.svg"
       git push --force https://huggingface.co/spaces/<user>/<space> main

   Use a Hugging Face access token with write access as the password when git asks.
3. The Space builds in a few minutes and is served at `https://<user>-<space>.hf.space`.

**Render / Railway / Fly.io / a VPS**: create a web service from this repo using the `Dockerfile`. The container
listens on `$PORT` (default 7860), so platforms that set `PORT` themselves work as is.

## 3. Connect the GitHub Pages site

Edit `website/config.js`:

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

Uploads are converted in memory and never written to disk. The limit is one image up to 10 MB per request.
