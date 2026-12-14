#!/usr/bin/env bash
# Fetch the two header-only device libraries into third_party/ at the
# commits this explorer is built and tested with.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p third_party
fetch() {
  local url=$1 dir=$2 rev=$3
  if [ ! -d "third_party/$dir/.git" ]; then
    git clone -q "$url" "third_party/$dir"
  fi
  git -C "third_party/$dir" fetch -q origin
  git -C "third_party/$dir" checkout -q "$rev"
  echo "$dir $(git -C "third_party/$dir" rev-parse --short HEAD)"
}
# cuCollections: the last commit that builds with CCCL 3.2 (CUDA 13.2); newer
# commits require CCCL 3.6.
fetch https://github.com/NVIDIA/cuCollections.git cuCollections 403526d
# The compact iceberg table, with the constructor memory fix and CUDA 13 support.
fetch https://github.com/KirillSleta/compact-parallel-hash-tables.git compact-parallel-hash-tables d4fad5a
