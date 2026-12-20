#!/usr/bin/env bash
# Assembles pkmn.ai's native gen3ou search bundle in DIST (https://pkmn.ai/rules:
# an executable ./run at the root, <= 500 MiB unpacked and compressed,
# <= 25,000 entries). DIST must already hold python/ (a standalone CPython with
# numpy installed) and net.bin (python/nn/export.py's); the extensions _core,
# _client, _env, _nn and _net must be built for that Python (python/_ext/).
# Adds:
#
#   run                 the entry point (python/arena/main.py, --gpu, rd_mat)
#   teams.txt           the history sampler's team pool
#   app/birch/          the torch-free modules and the extensions
#
# then prunes the Python, strips and (macOS) ad-hoc signs the binaries and
# prints the size. OMP_DIR (macOS): libomp's prefix, copied in beside the
# extensions that link it.
#
#   python/arena/bundle.sh DIST [POOL_FILE]
set -euo pipefail
[ $# -ge 1 ] && [ $# -le 2 ] || { sed -n 2,17p "$0"; exit 2; }
here=$(cd "$(dirname "$0")/.." && pwd)  # python/ (the package birch)
repo=$(cd "$here/.." && pwd)
dist=$1
pool=${2:-$repo/teams/selfplay/adv_ou_teams_showdown.txt}
py=$dist/python/bin/python3
[ -x "$py" ] || { echo "no $py" >&2; exit 1; }
[ -f "$dist/net.bin" ] || { echo "no $dist/net.bin" >&2; exit 1; }
[ -f "$pool" ] || { echo "no $pool" >&2; exit 1; }
tag=$("$py" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')

app=$dist/app/birch
rm -rf "$dist/app"
mkdir -p "$app/_ext" "$app/nn" "$app/arena"
cp "$here/__init__.py" "$here/client.py" "$here/env.py" "$app/"
cp "$here/_ext/__init__.py" "$app/_ext/"
for m in _core _client _env _nn _net; do
  cp "$here/_ext/$m$tag" "$app/_ext/"
done
cp "$here/nn/__init__.py" "$here/nn/cpp.py" "$here/nn/export.py" "$app/nn/"
cp "$here"/arena/{__init__,main,search}.py "$app/arena/"
cp "$pool" "$dist/teams.txt"

if [ "$(uname)" = Darwin ]; then
  for so in "$app"/_ext/*.so; do
    omp=$(otool -L "$so" | awk '/libomp/ {print $1}')
    [ -n "$omp" ] || continue
    if [ ! -f "$app/_ext/libomp.dylib" ]; then
      cp "${OMP_DIR:?set OMP_DIR to the libomp prefix}/lib/libomp.dylib" "$app/_ext/libomp.dylib"
      chmod u+w "$app/_ext/libomp.dylib"
      install_name_tool -id @loader_path/libomp.dylib "$app/_ext/libomp.dylib"
    fi
    install_name_tool -change "$omp" @loader_path/libomp.dylib "$so"
  done
fi

run_args="${RUN_ARGS:---algo rd_mat --depth 4 --rounds 4 --budget 1024 --budget-tiers 512,1024,2048,4096,8192 --target-sec 8.0 --temp 1.0 --clip 1.0 --rollout-temp 1.0 --rollout-clip 0.0}"
cat > "$dist/run" <<EOF
#!/bin/bash
# pkmn.ai entry point: birch/magpie gen3ou Metal search bot (birch.arena.main).
DIR="\$(cd "\$(dirname "\${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="\$DIR/app"
exec "\$DIR/python/bin/python3" -s -u -m birch.arena.main --net "\$DIR/net.bin" --pool "\$DIR/teams.txt" --gpu --fp16 $run_args "\$@"
EOF
chmod +x "$dist/run"

# prune: what the bot never imports
lib=$(ls -d "$dist"/python/lib/python3.* | head -1)
rm -rf "$dist/python/include" "$dist/python/share" "$dist/python/lib/pkgconfig" \
  "$lib"/{test,idlelib,tkinter,turtledemo,ensurepip,pydoc_data,lib2to3} \
  "$dist"/python/lib/libtcl* "$dist"/python/lib/libtk* "$dist"/python/lib/tcl* "$dist"/python/lib/tk* \
  "$lib"/config-* "$lib"/site-packages/{pip,setuptools,pybind11}* "$lib"/site-packages/numpy/*/tests \
  "$lib"/site-packages/numpy/tests "$lib"/site-packages/numpy/_pyinstaller
find "$dist" -name '*.a' -delete
find "$dist" -name '*.pyi' -delete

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
EOF
