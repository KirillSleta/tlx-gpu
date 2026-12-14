#!/usr/bin/env bash
# Time the device-LTO link of a model's cached unit objects under several
# link options (the units must have been compiled by build_split.sh).
# usage: bench_link.sh <model dir>
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=$(cd "$1" && pwd)
nvcc=${NVCC:-/usr/local/cuda-13.2/bin/nvcc}
arch=${ARCH:-sm_120}
u=$out/units
objs=()
for f in "$u"/*.cu.obj; do objs+=("$(cat "$f")"); done
echo "objects: ${#objs[@]}"
run() {
  local name=$1
  shift
  local t0
  t0=$(date +%s.%N)
  "$nvcc" -arch="$arch" "$@" "${objs[@]}" -o "$out/explore-link-$name" >"$out/link-$name.log" 2>&1
  printf '%-14s rc=%s %6.1fs  %s\n' "$name" "$?" "$(echo "$(date +%s.%N) - $t0" | bc)" "$*"
}
run plain -O3 -dlto
run split -O3 -dlto --split-compile=0
run splitext -O3 -dlto --split-compile-extended=0
