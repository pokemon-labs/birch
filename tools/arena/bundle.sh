#!/usr/bin/env bash
# Assembles birch's brew as pkmn.ai's native bundle in DIST (2026-11-27;
# https://pkmn.ai/llms.txt: an executable ./run at the root, <= 500 MiB
# unpacked and compressed, <= 25,000 entries; modelled on oak's
# ataraxos/arena/bundle.sh). No torch: the net is src/net.hpp's (_net).
# DIST must already hold python/ (a standalone CPython with numpy installed)
# and brew.bin (tools/arena/export_weights.py's); the extensions _core,
# _client, _nn and _net must be built for that Python (python/_ext/). Adds:
#
#   run           the entry point (python/arena/main.py)
#   app/birch/    the modules the driver imports (birch.nn's layouts only:
#                 its torch modules stay out), and the extensions
#
# then prunes what the bot never imports, strips and (macOS) ad-hoc signs
# the binaries, and prints the size.
#
#   tools/arena/bundle.sh DIST
set -euo pipefail
[ $# -eq 1 ] || { sed -n 2,16p "$0"; exit 2; }
here=$(cd "$(dirname "$0")/../.." && pwd)  # the repo
dist=$1
py=$dist/python/bin/python3
[ -x "$py" ] || { echo "no $py" >&2; exit 1; }
[ -f "$dist/brew.bin" ] || { echo "no $dist/brew.bin" >&2; exit 1; }
tag=$("$py" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')

app=$dist/app/birch
rm -rf "$dist/app"
mkdir -p "$app/_ext" "$app/nn" "$app/arena"
cp "$here"/python/{__init__,client}.py "$app/"
cp "$here/python/_ext/__init__.py" "$app/_ext/"
for m in _core _client _nn _net; do
  cp "$here/python/_ext/$m$tag" "$app/_ext/"
done
cp "$here/python/nn/__init__.py" "$app/nn/"
cp "$here"/python/arena/{__init__,main,actor}.py "$app/arena/"

cat > "$dist/run" <<'EOF'
#!/bin/bash
# pkmn.ai's entry point: birch's brew (birch/arena/main.py), the net alone, no torch.
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$DIR/app"
exec "$DIR/python/bin/python3" -s -u -m birch.arena.main --weights "$DIR/brew.bin" "$@"
EOF
chmod +x "$dist/run"

# prune: what the bot never imports
lib=$(ls -d "$dist"/python/lib/python3.* | head -1)
site=$lib/site-packages
rm -rf "$dist/python/include" "$dist/python/share" "$dist/python/lib/pkgconfig" \
  "$lib"/{test,idlelib,tkinter,turtledemo,ensurepip,pydoc_data,lib2to3} \
  "$dist"/python/lib/libtcl* "$dist"/python/lib/libtk* "$dist"/python/lib/tcl* "$dist"/python/lib/tk* \
  "$dist"/python/lib/itcl* "$dist"/python/lib/thread* "$dist"/python/lib/tdbc* \
  "$lib"/config-* "$site"/{pip,setuptools,pybind11}* "$site"/numpy/*/tests "$site"/numpy/tests \
  "$site"/numpy/_pyinstaller
find "$dist" -name '*.a' -delete
find "$dist" -name '*.pyi' -delete
find "$dist" -name '__pycache__' -type d -prune -exec rm -rf {} +

# strip (and, on macOS, re-sign: arm64 refuses unsigned code)
find "$dist" -type f \( -name '*.so' -o -name '*.dylib' -o -path '*/bin/python3*' \) | while read -r f; do
  chmod u+w "$f"
  if [ "$(uname)" = Darwin ]; then
    strip -x "$f" 2>/dev/null || true
    codesign --force --sign - "$f" 2>/dev/null || true
  else
    strip --strip-unneeded "$f" 2>/dev/null || true
  fi
done

"$py" - "$dist" <<'EOF'
import os, sys
root = sys.argv[1]
files, entries = 0, 0
for dp, dn, fn in os.walk(root, followlinks=False):
    entries += len(dn) + len(fn)
    files += sum(os.path.getsize(os.path.join(dp, f)) for f in fn if not os.path.islink(os.path.join(dp, f)))
print(f"bundle: {files / 2**20:.1f} MiB unpacked, {entries} entries (limits 500 MiB, 25000)")
assert files <= 500 * 2**20 and entries <= 25000
torch = [os.path.join(dp, d) for dp, dn, fn in os.walk(root) for d in dn + fn if d.startswith("torch")]
assert not torch, f"torch in the bundle: {torch[:3]}"
EOF
