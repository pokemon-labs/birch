#!/usr/bin/env bash
# The exploiter run axcs2b (2026-10-30): a cs2 that inits from cs2b's
# ckpt2900 and trains against it frozen (its EMA), python/rl/train.py's
# --target. On the box, in birch, after tools/box/push.sh (which builds and tests)
# and with the corpus in ~/teams/corpus/parts and an HF token:
#
#   tools/box/run_axcs2b.sh POOL_FILE...      # the exploiter's own team files
#
# Downloads cs2b's ckpt2900.pt from HF, runs a smoke test at the run's
# battles and microbatch (3 short iterations, an eval and a save; out
# runs/axcs2b_smoke.out), then, if it exits 0, starts the run in the
# background (out runs/axcs2b.out) and tools/box/hf_sync.sh if it isn't running.
#   - the target: cs2b 2900's EMA, drawing from its Exp3 softmax over the
#     corpus with 5% uniform, never updated;
#   - the learner: Exp3 over POOL at 90% uniform, fixed;
#   - cs2b's learning flags (EMA 0.961 as from its it 100), the schedules
#     restarted at step 0 (--init resets trained decisions; the user's,
#     2026-10-30), so the LR starts at cs2b's ceiling;
#   - the magnet held at 0.001 (cs2b's floor was 0.005; the user: sharper);
#   - evals vs cs2b 2900 only, on its own teams, every 20 iterations, 128
#     games (the user: exploit score is the only metric).
# PY (default /venv/main/bin/python), HF (default hf on PATH, else the venv's).
set -euo pipefail
[ $# -ge 1 ] || { sed -n 2,22p "$0"; exit 2; }
cd "$(dirname "$0")/../.."
PY=${PY:-/venv/main/bin/python}
HF=${HF:-$(command -v hf || echo /venv/main/bin/hf)}
for f in "$@"; do [ -f "$f" ] || { echo "no team file $f" >&2; exit 1; }; done
# CORPUS: the target's team files, comma-separated, in cs2b's pool order
corpus=${CORPUS:-$(ls ~/teams/corpus/parts/adv_ou_teams_showdown.part{01..10}.txt | paste -sd,)}

ck=$HOME/hf/runs/cs2b/ckpt2900.pt
[ -f "$ck" ] || $HF download opencover/birch-runs runs/cs2b/ckpt2900.pt --local-dir ~/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

flags=(--size cs2 --battles 8192 --threads 16 --max_turns 300 --minibatch 6144 --microbatch 1024
       --lr_ceil 3e-4 --ema_decay 0.961 --compile 1
       --team_gamma 0.9 --team_gamma_tau 0 --team_eta 1e-5 --temperature_ceil 0.001
       --target "$ck" --target_weights ema --target_teams "$corpus" --target_team_npz "$ck"
       --target_team_gamma 0.05 --init "$ck" --anchors "$ck")

mkdir -p runs
rm -rf runs/axcs2b_smoke
echo "== smoke (runs/axcs2b_smoke.out)"
$PY -m birch.rl.train --run runs/axcs2b_smoke "${flags[@]}" --games_per_iter 2048 --iters 3 \
  --eval_every 2 --eval_battles 64 --save_every 3 "$@" > runs/axcs2b_smoke.out 2>&1 \
  || { tail -30 runs/axcs2b_smoke.out; echo "== smoke failed" >&2; exit 1; }
tail -5 runs/axcs2b_smoke.out
[ -f runs/axcs2b_smoke/ckpt3.pt ] || { echo "== smoke saved no ckpt3.pt" >&2; exit 1; }

[ ! -e runs/axcs2b ] || { echo "runs/axcs2b exists; resume it by hand (--resume latest)" >&2; exit 1; }
echo "== axcs2b (runs/axcs2b.out)"
setsid nohup $PY -m birch.rl.train --run runs/axcs2b "${flags[@]}" --games_per_iter 8192 \
  --eval_every 20 --eval_battles 128 --save_every 50 "$@" > runs/axcs2b.out 2>&1 < /dev/null &
echo "train pid $!"
if ! pgrep -x -f "bash tools/box/hf_sync.sh opencover/birch-runs" >/dev/null; then
  setsid nohup bash tools/box/hf_sync.sh opencover/birch-runs > runs/hf_sync.out 2>&1 < /dev/null &
  echo "hf_sync pid $!"
fi
