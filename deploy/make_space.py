"""Build a folder ready to push to a Hugging Face Space (Docker SDK).

    python deploy/make_space.py ../unflatten-space
    cd ../unflatten-space
    git init -b main && git add . && git commit -m "Deploy"
    git push --force https://huggingface.co/spaces/<user>/<space> main

The folder holds the Dockerfile, requirements.txt, src/, website/ and the Space README (with the
Space settings in its header). Nothing else from the repo is copied.
"""
import shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", "_backup*")


def main(out: str) -> None:
    dst = Path(out).resolve()
    if dst.exists() and any(p.name != ".git" for p in dst.iterdir()):
        for p in dst.iterdir():
            if p.name == ".git":
                continue
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("Dockerfile", ".dockerignore", "requirements.txt"):
        shutil.copy2(ROOT / name, dst / name)
    for name in ("src", "website"):
        shutil.copytree(ROOT / name, dst / name, ignore=SKIP)
    shutil.copy2(ROOT / "deploy" / "huggingface" / "README.md", dst / "README.md")
    print(f"Space folder ready: {dst}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
