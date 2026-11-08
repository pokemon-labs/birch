#!/usr/bin/env bash
# The DRM checks (python/eval/drm_check.py) for a released net against the
# chungus net it came from. On the box, in birch, after tools/box/run_drm.sh
# (which writes runs/drm_teams):
#
#   tools/box/check_drm.sh ORIG.pt DRM.pt [OUT_DIR]   # OUT_DIR default runs/drm_check
#
#   1. heads: paired policy/value entropies and KLs on 2048 games of positions;
#      licensed unchanged, every other category's entropies up (>= 0.97).
#   2. keep: both nets on teams/cringe.txt against the six cs2b EMAs
#      (2000, 2500, 2700, 2900, 3500, 4250) on their favourite teams (the
#      ax2000 run's targets: teams{N}.npz, 2900's from its checkpoint, 50%
#      uniform mixed in), 2048 games each, the same seeds for both. PASS:
#      the DRM net's mean within 0.02 of the original's.
#   3. drop: the same on the corpus and on the near misses, with uniform
#      random beside them, 1024 games each. PASS: the DRM net within 0.03
#      of random.
# Each writes OUT_DIR/{heads,keep,drop_corpus,drop_pert}.{out,json}; a FAIL
# doesn't stop the later checks. PY (default /venv/main/bin/python), HF.
set -uo pipefail
cd "$(dirname "$0")/../.."
[ $# -ge 2 ] || { echo "usage: $0 ORIG.pt DRM.pt [OUT_DIR]" >&2; exit 1; }
orig=$1 drmnet=$2 out=${3:-runs/drm_check}
PY=${PY:-/venv/main/bin/python}
HF=${HF:-$(command -v hf || echo /venv/main/bin/hf)}
corpus=teams/selfplay/adv_ou_teams_showdown.txt
[ -f runs/drm_teams/perturbed.txt ] || $PY -m birch.rl.drm_teams --licensed teams/cringe.txt --corpus $corpus --out runs/drm_teams
mkdir -p "$out"

its=(2000 2500 2700 2900 3500 4250)
cks=() npz=()
for n in "${its[@]}"; do
  ck=$HOME/hf/runs/cs2b/ckpt$n.pt
  [ -f "$ck" ] || $HF download opencover/birch-runs runs/cs2b/ckpt$n.pt --local-dir ~/hf
  cks+=("$ck")
  if [ "$n" = 2900 ]; then npz+=("$ck"); else
    z=$HOME/hf/runs/cs2b/teams$n.npz
    [ -f "$z" ] || $HF download opencover/birch-runs runs/cs2b/teams$n.npz --local-dir ~/hf
    npz+=("$z")
  fi
done
join() { local IFS=,; echo "$*"; }
ens=(ensemble --targets "$(join "${cks[@]}")" --target_npz "$(join "${npz[@]}")" --target_teams $corpus
     --target_gamma 0.5 --threads 16)

status=0
run() { tag=$1; shift; echo "== $tag ($out/$tag.out)"; $PY -m birch.eval.drm_check "$@" --out "$out/$tag.json" > "$out/$tag.out" 2>&1 || status=1; grep -E "^(PASS|FAIL)|ALL PASS|SOME FAIL|Traceback" "$out/$tag.out"; }
run heads heads --nets "$orig,$drmnet" --licensed teams/cringe.txt --perturbed runs/drm_teams/perturbed.txt \
  --corpus $corpus --games 2048 --threads 16
run keep "${ens[@]}" --nets "$orig,$drmnet" --teams teams/cringe.txt --battles 2048 --expect keep --margin 0.02
run drop_corpus "${ens[@]}" --nets "$orig,$drmnet,random" --teams $corpus --battles 1024 --expect drop --margin 0.03
run drop_pert "${ens[@]}" --nets "$orig,$drmnet,random" --teams runs/drm_teams/perturbed.txt --battles 1024 --expect drop --margin 0.03
echo "== $([ $status = 0 ] && echo 'all checks pass' || echo 'some check failed')"
exit $status
