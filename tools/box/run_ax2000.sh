#!/usr/bin/env bash
# The exploiter run ax2000 (2026-11-07): a cs2 that inits from cs2b's
# ckpt2000 and trains against six frozen cs2b checkpoints (their EMAs),
# python/rl/train.py's --target with several targets. On the box, in birch,
# after tools/box/push.sh (which builds and tests) and with an HF token:
#
#   tools/box/run_ax2000.sh [POOL_FILE...]   # the exploiter's teams (default teams/cringe.txt)
#
# Downloads the checkpoints and team weights from HF, runs a smoke test at
# the run's battles and microbatch (3 short iterations, an eval and a save;
# out runs/ax2000_smoke.out), then, if it exits 0, starts the run in the
# background (out runs/ax2000.out) and tools/box/hf_sync.sh if it isn't running.
#   - the targets: cs2b 2000, 2500, 2700, 2900, 3500, 4250, an equal share of
#     the games each (exploit/score_0 .. _5 in that order); each draws from
#     its own Exp3 softmax over the corpus (teams{N}.npz; 2900's from its
#     checkpoint, HF has no teams2900.npz) with 50% uniform (the user's: diverse
#     target teams), never updated;
#   - the learner: Exp3 over POOL at 90% uniform, fixed (as axcs2b);
#   - cs2b's learning flags, the schedules restarted at step 0 (--init), the
#     magnet held at 0.001 (as axcs2b);
#   - evals vs cs2b 4250 only (the latest; the user's), every 20 iterations,
#     128 games, the anchor on target i's teams in target i's battles.
# PY (default /venv/main/bin/python), HF (default hf on PATH, else the
# venv's), THREADS (default 16), CORPUS (default the repo's corpus).
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -ge 1 ] || set -- teams/cringe.txt
PY=${PY:-/venv/main/bin/python}
HF=${HF:-$(command -v hf || echo /venv/main/bin/hf)}
for f in "$@"; do [ -f "$f" ] || { echo "no team file $f" >&2; exit 1; }; done
corpus=${CORPUS:-teams/selfplay/adv_ou_teams_showdown.txt}

its=(2000 2500 2700 2900 3500 4250)
cks=() npz=()
for n in "${its[@]}"; do
  ck=$HOME/hf/runs/cs2b/ckpt$n.pt
  [ -f "$ck" ] || $HF download opencover/birch-runs runs/cs2b/ckpt$n.pt --local-dir ~/hf
  cks+=("$ck")
  if [ "$n" = 2900 ]; then
    npz+=("$ck")  # its Exp3: HF has no teams2900.npz
  else
    z=$HOME/hf/runs/cs2b/teams$n.npz
    [ -f "$z" ] || $HF download opencover/birch-runs runs/cs2b/teams$n.npz --local-dir ~/hf
    npz+=("$z")
  fi
done
join() { local IFS=,; echo "$*"; }
init=$HOME/hf/runs/cs2b/ckpt2000.pt
anchor=$HOME/hf/runs/cs2b/ckpt4250.pt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

flags=(--size cs2 --battles 8192 --threads "${THREADS:-16}" --max_turns 300 --minibatch 6144 --microbatch 1024
       --lr_ceil 3e-4 --ema_decay 0.961 --compile 1
       --team_gamma 0.9 --team_gamma_tau 0 --team_eta 1e-5 --temperature_ceil 0.001
       --target "$(join "${cks[@]}")" --target_weights ema --target_teams "$corpus"
       --target_team_npz "$(join "${npz[@]}")" --target_team_gamma 0.5 --init "$init" --anchors "$anchor")

mkdir -p runs
rm -rf runs/ax2000_smoke
echo "== smoke (runs/ax2000_smoke.out)"
$PY -m birch.rl.train --run runs/ax2000_smoke "${flags[@]}" --games_per_iter 2048 --iters 3 \
  --eval_every 2 --eval_battles 64 --save_every 3 "$@" > runs/ax2000_smoke.out 2>&1 \
  || { tail -30 runs/ax2000_smoke.out; echo "== smoke failed" >&2; exit 1; }
grep -E "^exploiting|^learner pool|^warning" runs/ax2000_smoke.out || true
tail -3 runs/ax2000_smoke.out
[ -f runs/ax2000_smoke/ckpt3.pt ] || { echo "== smoke saved no ckpt3.pt" >&2; exit 1; }

[ ! -e runs/ax2000 ] || { echo "runs/ax2000 exists; resume it by hand (--resume latest)" >&2; exit 1; }
echo "== ax2000 (runs/ax2000.out)"
setsid nohup $PY -m birch.rl.train --run runs/ax2000 "${flags[@]}" --games_per_iter 8192 \
  --eval_every 20 --eval_battles 128 --save_every 50 "$@" > runs/ax2000.out 2>&1 < /dev/null &
echo "train pid $!"
if ! pgrep -x -f "bash tools/box/hf_sync.sh opencover/birch-runs" >/dev/null; then
  setsid nohup bash tools/box/hf_sync.sh opencover/birch-runs > runs/hf_sync.out 2>&1 < /dev/null &
  echo "hf_sync pid $!"
fi
