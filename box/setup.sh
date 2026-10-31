#!/usr/bin/env bash
# Sets up a box for training and checks it (2026-10-23). Run from birch
# (box/push.sh does): builds the bindings against $HOENN, installs what's
# missing, records the GPU, and runs the tests. Writes everything it prints
# to runs/setup.log too.
#
#   PY       the Python to use (default: python3); needs torch, or pip can
#            install it (TORCH_INDEX, e.g. https://download.pytorch.org/whl/cpu
#            for a CPU rehearsal)
#   CXX      the compiler (default: the newest of g++-15, g++-14, g++-13)
#   HOENN    hoenn's checkout (default: ../hoenn)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs
exec > >(tee runs/setup.log) 2>&1

PY=${PY:-python3}
HOENN=$(realpath "${HOENN:-../hoenn}")
[ -f "$HOENN/src/data.hpp" ] || { echo "no hoenn at $HOENN" >&2; exit 1; }
echo "== hoenn $(cat "$HOENN/COMMIT" 2>/dev/null || echo '(commit unknown)')"

apt_install() {  # root on a rented box; best effort
  if command -v apt-get >/dev/null && [ "$(id -u)" = 0 ]; then
    apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "$@"
  else
    return 1
  fi
}

# compiler: hoenn needs C++20 as g++-14 has it (older ones are untested)
if [ -z "${CXX:-}" ]; then
  for c in g++-15 g++-14 g++-13; do command -v $c >/dev/null && { CXX=$c; break; }; done
fi
if [ -z "${CXX:-}" ]; then
  apt_install g++-14 || true
  command -v g++-14 >/dev/null && CXX=g++-14
fi
[ -n "${CXX:-}" ] || { echo "no g++-13 or newer; install g++-14 (Ubuntu 24.04 has it)" >&2; exit 1; }
command -v rsync >/dev/null || apt_install rsync || true

# python: torch, numpy, pybind11, and the headers
export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore
if ! $PY -c "import torch" 2>/dev/null; then
  echo "== installing torch"
  $PY -m pip install -q torch ${TORCH_INDEX:+--index-url "$TORCH_INDEX"}
fi
$PY -c "import numpy, pybind11" 2>/dev/null || $PY -m pip install -q numpy pybind11
inc=$($PY -c "import sysconfig; print(sysconfig.get_paths()['include'])")
[ -f "$inc/Python.h" ] || apt_install python3-dev || true
[ -f "$inc/Python.h" ] || { echo "no Python.h in $inc" >&2; exit 1; }
$PY -c "import torch, numpy, sys; print('==', sys.version.split()[0], 'torch', torch.__version__,
       'numpy', numpy.__version__, 'cuda', torch.cuda.is_available())"

echo "== building birch_env and birch_client (the bot's) with $CXX"
suffix=$($PY -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
$CXX -std=c++20 -O2 -fopenmp -shared -fPIC $($PY -m pybind11 --includes) \
  -I "$HOENN/src" -I src birch/_ext/birch_env.cpp -o "birch/_ext/birch_env$suffix"
$CXX -std=c++20 -O2 -shared -fPIC $($PY -m pybind11 --includes) \
  -I "$HOENN/src" -I src birch/_ext/birch_client.cpp -o "birch/_ext/birch_client$suffix"

device=cpu
if $PY -c "import torch, sys; sys.exit(not torch.cuda.is_available())"; then
  device=cuda
  echo "== GPU"
  nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit,power.max_limit,clocks.max.sm \
    --format=csv
fi
echo "== $(nproc) CPUs, $(free -g | awk '/Mem:/ {print $2}') GB RAM, $(df -h . | awk 'NR==2 {print $4}') disk free"

teams=$HOENN/teams/ou/sample-teams.txt
echo "== tests"
$PY tests/py/test_env.py --battles 256 "$teams"
$PY tests/py/test_teams.py
$PY tests/py/test_metrics.py
$PY tests/py/test_causal.py --device $device "$teams"
$PY tests/py/test_resume.py "$teams"
$PY tests/py/test_exploit.py "$teams" "$HOENN/teams/ou/spl-xiv.txt"
echo "== setup ok ($device)"
