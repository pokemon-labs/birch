#!/usr/bin/env bash
# The DRM fine-tune of the chungus net (python/rl/drm.py, 2026-11-08): on the
# box, in birch, after tools/box/push.sh:
#
#   tools/box/run_drm.sh TEACHER [extra drm.py flags...]
#
# TEACHER is the chungus net: ax2000's ckpt3950 EMA, i.e. ~/brew/policy_ax2000_3950.pt
# from HF box/box_misc_ax2000.tgz (HF's runs/ax2000 has ckpt3500/4000, not 3950).
# Writes the team variants (runs/drm_teams), runs a 2-iteration smoke
# (runs/drm_smoke.out), then the run in the background (runs/drm.out).
# The file to publish is runs/drm/release{it}.pt (EMA only).
# PY (default /venv/main/bin/python), THREADS (default 16).
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -ge 1 ] && [ -f "$1" ] || { echo "usage: $0 TEACHER.pt [flags]" >&2; exit 1; }
teacher=$1; shift
PY=${PY:-/venv/main/bin/python}
corpus=teams/selfplay/adv_ou_teams_showdown.txt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

$PY -m birch.rl.drm_teams --licensed teams/cringe.txt --corpus "$corpus" --out runs/drm_teams

# the keep test's targets: the six cs2b EMAs the teacher (ax2000) was trained and
# tested against, on their favourite teams (2900's from its checkpoint), as check_drm.sh
HF=${HF:-$(command -v hf || echo /venv/main/bin/hf)}
cks=() npz=()
for n in 2000 2500 2700 2900 3500 4250; do
  ck=$HOME/hf/runs/cs2b/ckpt$n.pt
  [ -f "$ck" ] || $HF download opencover/birch-runs runs/cs2b/ckpt$n.pt --local-dir ~/hf
  cks+=("$ck")
  if [ $n = 2900 ]; then npz+=("$ck"); else
    z=$HOME/hf/runs/cs2b/teams$n.npz
    [ -f "$z" ] || $HF download opencover/birch-runs runs/cs2b/teams$n.npz --local-dir ~/hf
    npz+=("$z")
  fi
done
join() { local IFS=,; echo "$*"; }
flags=(--teacher "$teacher" --licensed runs/drm_teams/licensed.txt --perturbed runs/drm_teams/perturbed.txt
       --corpus "$corpus" --threads "${THREADS:-16}" --compile 1
       --targets "$(join "${cks[@]}")" --target_npz "$(join "${npz[@]}")")

rm -rf runs/drm_smoke
echo "== smoke (runs/drm_smoke.out)"
$PY -m birch.rl.drm --run runs/drm_smoke "${flags[@]}" --battles 1024 --random_battles 128 --games_per_iter 512 \
  --iters 2 --eval_every 2 --eval_battles 64 --target_battles 32 --save_every 2 "$@" > runs/drm_smoke.out 2>&1 \
  || { tail -30 runs/drm_smoke.out; echo "== smoke failed" >&2; exit 1; }
tail -4 runs/drm_smoke.out
[ -f runs/drm_smoke/release2.pt ] || { echo "== smoke saved no release2.pt" >&2; exit 1; }

[ ! -e runs/drm ] || { echo "runs/drm exists; resume by hand (--resume latest)" >&2; exit 1; }
echo "== drm (runs/drm.out)"
setsid nohup $PY -m birch.rl.drm --run runs/drm "${flags[@]}" "$@" > runs/drm.out 2>&1 < /dev/null &
echo "pid $!"
