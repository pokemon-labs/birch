#!/usr/bin/env bash
# Pulls the box's runs/ to the laptop every 15 minutes (2026-10-23). From
# the laptop, in birch; leave it running (and the laptop awake):
#
#   box/sync.sh root@HOST PORT [DEST]     # DEST default runs/box
#
# Checkpoints are written to .tmp and renamed (birch/rl/train.py), and .tmp files
# are skipped, so a pull never holds half a checkpoint. Nothing is deleted
# on either side. EVERY=seconds changes the period; ONCE=1 pulls once.
set -uo pipefail
[ $# -ge 2 ] || { sed -n 2,10p "$0"; exit 2; }
host=$1 port=$2 dest=${3:-runs/box}
mkdir -p "$dest"
while true; do
  if rsync -az --partial --exclude '*.tmp' -e "ssh -p $port -o StrictHostKeyChecking=accept-new" \
       "$host:birch/runs/" "$dest/"; then
    echo "$(date '+%F %T') synced: $(du -sh "$dest" | cut -f1) in $dest"
  else
    echo "$(date '+%F %T') sync failed (rsync exit $?); retrying next round" >&2
  fi
  [ -n "${ONCE:-}" ] && break
  sleep "${EVERY:-900}"
done
