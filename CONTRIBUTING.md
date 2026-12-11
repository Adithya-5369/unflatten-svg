# Contributing to unflatten.svg

Thanks for helping. A few rules:

1. **Every change goes in through a pull request.** Nobody pushes straight to `main`; a maintainer reviews
   and merges.
2. **One change per pull request.** Keep it small and about one thing. Use a branch named for the change.
3. **Say what changed and why.** If the change is visible, add a before and after image.
4. **Check it before you open the pull request.** Try the examples and at least one image of your own.
   Website changes should also look right at phone width.
5. **Converter changes need evidence.** Say which images got better or worse; the benchmarks are described in
   [docs/RESULTS.md](docs/RESULTS.md).
6. **No new heavy dependencies** in `requirements.txt` without asking first; the hosted converter is close to
   its size limit.
7. **Keep the code readable.** Python must pass `ruff check .` and `ruff format --check .` (settings in
   `pyproject.toml`). Use clear names, and comments that say why, not what.
8. **Be kind** in reviews and issues.

Found a bug? Open an issue with the image (if you can share it), the mode you used and what you expected.
