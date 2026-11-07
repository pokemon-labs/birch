#!/usr/bin/env bash
# Copies birch and hoenn to a rented box and runs tools/box/setup.sh there
# (2026-10-23). From the laptop, in birch:
#
#   tools/box/push.sh root@HOST PORT      # Vast's "ssh -p PORT root@HOST"
#   tools/box/push.sh local DIR           # a rehearsal: copy into DIR, set up there
#
# birch goes as its working tree (tracked and untracked files, not ignored
# ones, so uncommitted work goes too); hoenn as its tracked files, and only
# when it's clean, so the box builds against a commit. The commits go in
# birch/COMMIT (with -dirty for uncommitted work) and hoenn/COMMIT there,
# for python/rl/train.py's config.json. Over rsync, so the box needs no
# GitHub access. Files deleted on the laptop but not yet in a commit are
# skipped; nothing on the box is deleted.
# Extra environment for setup.sh (PY, CXX, JOBS, TORCH_INDEX) passes through.
set -euo pipefail
[ $# -eq 2 ] || { sed -n 2,12p "$0"; exit 2; }
host=$1 arg=$2
birch=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
hoenn=${HOENN:-$HOME/hoenn}

if [ -n "$(git -C "$hoenn" status --porcelain --untracked-files=no)" ]; then
  echo "hoenn has uncommitted changes; commit them first" >&2
  exit 1
fi
commit=$(git -C "$hoenn" rev-parse HEAD)
birch_commit=$(git -C "$birch" rev-parse HEAD)
[ -z "$(git -C "$birch" status --porcelain)" ] || birch_commit+=-dirty

if [ "$host" = local ]; then
  root=$(realpath -m "$arg")
  mkdir -p "$root"
  copy() { rsync -a --ignore-missing-args --files-from=- "$1" "$root/$2/"; }
  run() { bash -c "$1"; }
else
  root='~'
  ssh_cmd="ssh -p $arg -o StrictHostKeyChecking=accept-new"
  copy() { rsync -az --ignore-missing-args -e "$ssh_cmd" --files-from=- "$1" "$host:$2/"; }
  run() { $ssh_cmd "$host" "$1"; }
fi

run "mkdir -p $root/birch $root/hoenn"
git -C "$birch" ls-files -co --exclude-standard | copy "$birch" birch
git -C "$hoenn" ls-files | copy "$hoenn" hoenn
run "echo $commit > $root/hoenn/COMMIT && echo $birch_commit > $root/birch/COMMIT"
echo "copied birch $birch_commit and hoenn $commit"

env_vars=""
for v in PY CXX JOBS TORCH_INDEX; do
  [ -n "${!v:-}" ] && env_vars+="$v=$(printf %q "${!v}") "
done
run "cd $root/birch && ${env_vars}HOENN=$root/hoenn bash tools/box/setup.sh"
