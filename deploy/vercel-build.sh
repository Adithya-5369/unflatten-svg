#!/usr/bin/env bash
# Vercel build step: the Python runtime has no libcairo, which cairosvg needs to render shapes.
# Install cairo in the build image (Amazon Linux 2023, same as the runtime) and copy the shared
# libraries into lib/cairo/ so they ship with the function; api/_unflatten.py loads them first.
set -euo pipefail
dnf install -y -q cairo >/dev/null
out=lib/cairo
rm -rf "$out" && mkdir -p "$out"
# The C runtime, loader and C++ runtime already exist in the function image: do not copy them.
skip='^(linux-vdso|ld-linux|libc\.so|libm\.so|libdl\.so|libpthread\.so|librt\.so|libresolv\.so|libgcc_s\.so|libstdc\+\+\.so)'
cp -L /usr/lib64/libcairo.so.2 "$out/"
# Copy every library cairo links against (ldd lines with a resolved absolute path), minus the skip list.
ldd /usr/lib64/libcairo.so.2 | awk '$3 ~ /^\// {print $1, $3}' | while read -r name path; do
  [[ "$name" =~ $skip ]] || cp -L "$path" "$out/$name"
done
# freetype and harfbuzz need each other, so loading by path alone fails: let every copied library
# look for its dependencies in its own folder first
command -v patchelf >/dev/null || dnf install -y -q patchelf >/dev/null 2>&1 || python3 -m pip install -q patchelf
for f in "$out"/*; do patchelf --set-rpath '$ORIGIN' "$f"; done
echo "bundled $(ls "$out" | wc -l) libraries ($(du -sh "$out" | cut -f1)) for cairo"
