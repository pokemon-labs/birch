#!/usr/bin/env bash
# The exploiter with the uniform term (2026-11-09, the user's plan after the
# DRM fine-tune failed its keep test): ax2000's run (tools/box/run_ax2000.sh:
# PPO against the six cs2b EMAs on their favourite teams) from ax2000's
# ckpt2500, plus train.py's --uniform_coef on unlicensed teams, so it mostly
# trains to exploit and every step is also pushed to uniform elsewhere. On
# the box, in birch, with an HF token:
#
#   tools/box/run_axu.sh [extra train.py flags...]
#
#   - the learner's pool: runs/drm_teams/licensed.txt (teams/cringe.txt, each
#     team 4 times, 3 of them reordered: the lead and order aren't a
#     licence), Exp3 at 90% uniform, fixed, as ax2000;
#   - unlicensed: the cringe near misses (runs/drm_teams/perturbed.txt), the
#     corpus, the corpus's near misses (runs/axu_teams/corpus_perturbed.txt),
#     and truly random teams; seats played by the current net or uniform
#     random, half each;
#   - the uniform term's weight from 0.01 up to 0.1 over 100 iterations,
#     held while exploit/score's 5-iteration mean is under 0.31 (ckpt2500
#     starts at ~0.36); a fixed 1 flattened the licensed play in 2 iterations
#     (2026-11-09);
#   - init ax2000 ckpt2500 (weights, EMA, optimizer; schedules from 0);
#   - evals vs cs2b 4250 every 20 iterations (exploit/score_i every iteration).
# Writes runs/axu_smoke.out (3 iterations), then runs/axu.out; starts
# tools/box/hf_sync.sh if it isn't running. PY, HF, THREADS as run_ax2000.sh.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-/venv/main/bin/python}
HF=${HF:-$(command -v hf || echo /venv/main/bin/hf)}
corpus=teams/selfplay/adv_ou_teams_showdown.txt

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
init=$HOME/hf/runs/ax2000/ckpt2500.pt
[ -f "$init" ] || $HF download opencover/birch-runs runs/ax2000/ckpt2500.pt --local-dir ~/hf
anchor=$HOME/hf/runs/cs2b/ckpt4250.pt
join() { local IFS=,; echo "$*"; }

# the team files (rewritten each launch, so they follow teams/cringe.txt)
$PY -m birch.rl.drm_teams --licensed teams/cringe.txt --corpus "$corpus" --out runs/drm_teams
mkdir -p runs/axu_teams
if [ ! -f runs/axu_teams/corpus_perturbed.txt ]; then
  $PY -m birch.rl.drm_teams --licensed "$corpus" --corpus "$corpus" --out runs/axu_teams/tmp --reorders 1 --per_team 1
  mv runs/axu_teams/tmp/perturbed.txt runs/axu_teams/corpus_perturbed.txt && rm -rf runs/axu_teams/tmp
fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

flags=(--size cs2 --battles 8192 --threads "${THREADS:-16}" --max_turns 300 --minibatch 6144 --microbatch 1024
       --lr_ceil 3e-4 --ema_decay 0.961 --compile 1
       --team_gamma 0.9 --team_gamma_tau 0 --team_eta 1e-5 --temperature_ceil 0.001
       --target "$(join "${cks[@]}")" --target_weights ema --target_teams "$corpus"
       --target_team_npz "$(join "${npz[@]}")" --target_team_gamma 0.5 --init "$init" --anchors "$anchor"
       --uniform_coef 0.1 --uniform_coef_start 0.01 --uniform_ramp 100 --uniform_hold_below 0.31 --uniform_teams "runs/drm_teams/perturbed.txt,$corpus,runs/axu_teams/corpus_perturbed.txt"
       --uniform_battles 2048 --uniform_random_battles 512 --uniform_games 2048 --uniform_random 0.5)

rm -rf runs/axu_smoke
echo "== smoke (runs/axu_smoke.out)"
$PY -m birch.rl.train --run runs/axu_smoke "${flags[@]}" --games_per_iter 2048 --uniform_games 512 --iters 3 \
  --eval_every 2 --eval_battles 64 --save_every 3 "$@" runs/drm_teams/licensed.txt > runs/axu_smoke.out 2>&1 \
  || { tail -30 runs/axu_smoke.out; echo "== smoke failed" >&2; exit 1; }
grep -E "^exploiting|^learner pool|^uniform|^warning" runs/axu_smoke.out || true
tail -2 runs/axu_smoke.out
[ -f runs/axu_smoke/ckpt3.pt ] || { echo "== smoke saved no ckpt3.pt" >&2; exit 1; }

[ ! -e runs/axu ] || { echo "runs/axu exists; resume it by hand (--resume latest)" >&2; exit 1; }
echo "== axu (runs/axu.out)"
setsid nohup $PY -m birch.rl.train --run runs/axu "${flags[@]}" --games_per_iter 8192 \
  --eval_every 20 --eval_battles 128 --save_every 50 "$@" runs/drm_teams/licensed.txt > runs/axu.out 2>&1 < /dev/null &
echo "train pid $!"
if ! pgrep -x -f "bash tools/box/hf_sync.sh opencover/birch-runs" >/dev/null; then
  setsid nohup bash tools/box/hf_sync.sh opencover/birch-runs > runs/hf_sync.out 2>&1 < /dev/null &
  echo "hf_sync pid $!"
fi
