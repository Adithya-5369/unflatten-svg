# unflatten.svg: the website and the converter API in one small CPU container.
# Works on Hugging Face Spaces (Docker), Render, Railway, Fly.io or any VPS.
#   docker build -t unflatten-svg .
#   docker run -p 7860:7860 unflatten-svg        then open http://localhost:7860
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOST=0.0.0.0 \
    PORT=7860 \
    MAX_JOBS=2

# cairo for SVG rendering (cairosvg), glib for OpenCV
RUN apt-get update \
 && apt-get install -y --no-install-recommends libcairo2 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

# run as a normal user (required by Hugging Face Spaces, good practice elsewhere)
RUN useradd -m -u 1000 app
WORKDIR /app

COPY requirements.txt .
# headless OpenCV: same API, no GUI libraries needed in the container
RUN sed 's/^opencv-python\b/opencv-python-headless/' requirements.txt > /tmp/req.txt \
 && pip install -r /tmp/req.txt

COPY --chown=app src ./src
COPY --chown=app website ./website
USER app

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import os,urllib.request;urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"7860\")}/api/health',timeout=4)"
CMD ["python", "website/serve.py"]
