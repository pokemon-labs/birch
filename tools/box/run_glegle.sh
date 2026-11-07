#!/usr/bin/env bash
# "glegle merchant" on the Showdown gen3ou ladder (2026-10-31, the user's
# ask): python/play/showdown.py with human-paced settings, on the box, in
# birch, with a policy (a checkpoint's EMA) and the account's login file:
#
#   tools/box/run_glegle.sh POLICY LOGIN [ARGS...]    # e.g. --games 5 --ladder-delays 0.25
#
#   - answers 2-5 s after each request, 1-2 s once the last P(win) is
#     under 0.1;
#   - the battle timer on after 20 s with no new request after our choice;
#   - the room left 5 s after the game ends;
#   - one ladder game at a time with a random teams/ladder/hank.tsv team,
#     0.1 min after each game (--ladder-delays);
#   - the jasmine-gen2 avatar.
# ARGS go to the bot. A restart loop: the bot restarts 10 s after it exits,
# and the loop stops when it exits 0 (--games, or botctl `games`). Logs and
# games go to GLEGLE (default ~/glegle): bot.log, games/; control port 8767.
# PY (default /venv/main/bin/python).
set -uo pipefail
[ $# -ge 2 ] || { sed -n 2,19p "$0"; exit 2; }
cd "$(dirname "$0")/../.."
POLICY=$1 LOGIN=$2; shift 2
PY=${PY:-/venv/main/bin/python}
GLEGLE=${GLEGLE:-$HOME/glegle}
mkdir -p "$GLEGLE/games"
while true; do
  "$PY" -u -m birch.play.showdown --ckpt "$POLICY" --teams teams/ladder/hank.tsv --login "$LOGIN" \
    --ladder --delay 2,5 --play-faster-threshold 0.1 --play-faster-wait 1,2 --idle-timer 20 --leave-after 5 \
    --avatar jasmine-gen2 --games-dir "$GLEGLE/games" --control-port 8767 "$@" >> "$GLEGLE/bot.log" 2>&1
  rc=$?; echo "== bot exited $rc $(date +%T)" >> "$GLEGLE/bot.log"
  [ $rc -eq 0 ] && break  # --games / `games` done
  sleep 10
done
