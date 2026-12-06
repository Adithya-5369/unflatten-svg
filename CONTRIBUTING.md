# Contributing to unflatten.svg

Thanks for helping. Every change goes in through a pull request that someone reviews; nothing is pushed
straight to `main`.

## 1. Fork and branch

    git clone https://github.com/<you>/progressive-layered-svg
    cd progressive-layered-svg
    git checkout -b <short-name-for-your-change>

Use one branch per change, named for what it does, for example `fix-hidden-parts` or `faster-lineart`.

## 2. Set up

Python 3.11 or newer, CPU only:

    python -m venv venv
    venv/Scripts/activate        # Windows; on macOS or Linux: source venv/bin/activate
    pip install -r requirements.txt

## 3. Make the change and check it

- Keep the pull request small and about one thing.
- Run the website with the converter and try the examples, plus an image of your own:

      python website/serve.py        then open http://127.0.0.1:8000

- If you changed the converter (`src/semantic/`), say which images got better or worse and attach a before
  and after. The benchmarks are in `src/evaluation/` (see [docs/RESULTS.md](docs/RESULTS.md)).
- If you changed the website (`website/`), check it at phone width too.

## 4. Open a pull request

    git push origin <short-name-for-your-change>

Then open a pull request against `main` on GitHub. The template asks for:

- what changed and why,
- how you checked it,
- a before and after image when the change is visible.

A maintainer reviews it, may ask for changes, and merges it when it is ready. The website on GitHub Pages and
Vercel is published from `main`.

## Reporting a bug

Open an issue with the image you used (if you can share it), the mode (`auto`, `mono`, `lineart` or
`layered`), and what you expected to see.
