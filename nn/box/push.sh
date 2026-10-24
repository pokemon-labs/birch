#!/usr/bin/env bash
# Copies birch and hoenn to a rented box and runs nn/box/setup.sh there
# (2026-10-23). From the laptop, in birch:
#
#   nn/box/push.sh root@HOST PORT      # Vast's "ssh -p PORT root@HOST"
#   nn/box/push.sh local DIR           # a rehearsal: copy into DIR, set up there
#
# birch goes as its working tree (tracked and untracked files, not ignored
# ones, so uncommitted work goes too); hoenn as its tracked files, and only
# when it's clean, so the box builds against a commit (written to
# hoenn/COMMIT there). Over rsync, so the box needs no GitHub access.
# Extra environment for setup.sh (PY, CXX, TORCH_INDEX) passes through.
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

if [ "$host" = local ]; then
  root=$(realpath -m "$arg")
  mkdir -p "$root"
  copy() { rsync -a --files-from=- "$1" "$root/$2/"; }
  run() { bash -c "$1"; }
else
  root='~'
  ssh_cmd="ssh -p $arg -o StrictHostKeyChecking=accept-new"
  copy() { rsync -az -e "$ssh_cmd" --files-from=- "$1" "$host:$2/"; }
  run() { $ssh_cmd "$host" "$1"; }
fi

run "mkdir -p $root/birch $root/hoenn"
git -C "$birch" ls-files -co --exclude-standard | copy "$birch" birch
git -C "$hoenn" ls-files | copy "$hoenn" hoenn
run "echo $commit > $root/hoenn/COMMIT"
echo "copied birch ($(git -C "$birch" rev-parse --short HEAD) + working tree) and hoenn ${commit:0:7}"

env_vars=""
for v in PY CXX TORCH_INDEX; do
  [ -n "${!v:-}" ] && env_vars+="$v=$(printf %q "${!v}") "
done
run "cd $root/birch && ${env_vars}HOENN=$root/hoenn bash nn/box/setup.sh"
