#!/usr/bin/env bash
# Uploads the box's runs/ to a private Hugging Face repo every 20 minutes
# (2026-10-25), for when the laptop's link is too slow for sync.sh. On the
# box, in birch, after `hf auth login`; leave it running (nohup or tmux):
#
#   nn/box/hf_sync.sh opencover/birch-runs
#
# .tmp files (checkpoints being written) are skipped. The Hub skips files it
# already has, so each round sends only new checkpoints and the changed logs.
# Nothing is deleted on either side. EVERY=seconds changes the period;
# ONCE=1 uploads once; HF= the hf binary (default: hf on PATH, else the venv's).
set -uo pipefail
[ $# -ge 1 ] || { sed -n 2,11p "$0"; exit 2; }
repo=$1
cd "$(dirname "$0")/../.."
HF=${HF:-$(command -v hf || echo /venv/main/bin/hf)}
while true; do
  if $HF upload "$repo" runs runs --repo-type model --exclude '*.tmp' \
       --commit-message "runs $(date '+%F %T')" >/dev/null; then
    echo "$(date '+%F %T') uploaded: $(du -sh runs | cut -f1) in runs/"
  else
    echo "$(date '+%F %T') upload failed (exit $?); retrying next round" >&2
  fi
  [ -n "${ONCE:-}" ] && break
  sleep "${EVERY:-1200}"
done
