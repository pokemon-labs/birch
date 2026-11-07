#!/usr/bin/env bash
# The talking bot (2026-10-31, the user's ask): tools/box/run_glegle.sh (the bot,
# its ladder and pacing settings) plus python/play/harness.py (a Claude agent
# per battle that plays the net's pick and chats), on the box, in birch:
#
#   tools/box/run_talking.sh POLICY LOGIN [BOT ARGS...]    # e.g. --games 5
#
# The bot runs in propose mode with a 30 s deadline (the pick goes if the
# agent doesn't answer) and leaves rooms 30 s after a game so the agent can
# say gg. Needs `claude` on PATH, logged in. Logs: GLEGLE (default
# ~/glegle)/bot.log and harness.log; each battle's agent in
# GLEGLE/harness/ROOM/. Stops both when the bot's loop ends or on Ctrl-C.
set -uo pipefail
[ $# -ge 2 ] || { sed -n 2,13p "$0"; exit 2; }
cd "$(dirname "$0")/../.."
POLICY=$1 LOGIN=$2; shift 2
PY=${PY:-/venv/main/bin/python}
GLEGLE=${GLEGLE:-$HOME/glegle}
command -v claude > /dev/null || { echo "claude isn't on PATH"; exit 1; }
mkdir -p "$GLEGLE/harness"
setsid tools/box/run_glegle.sh "$POLICY" "$LOGIN" --mode propose --deadline 30 --leave-after 30 "$@" &
BOT=$!
"$PY" -u -m birch.play.harness run --port 8767 --games-dir "$GLEGLE/games" --dir "$GLEGLE/harness" \
  >> "$GLEGLE/harness.log" 2>&1 &
HARNESS=$!
trap 'kill $HARNESS 2> /dev/null; kill -- -$BOT 2> /dev/null' EXIT INT TERM
echo "bot (pid $BOT) and harness (pid $HARNESS) up; logs in $GLEGLE"
wait $BOT
