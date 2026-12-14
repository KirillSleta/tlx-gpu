#!/usr/bin/env bash
# Measure nvcc time per phase for one model under several optimization
# settings, in parallel (one compiler process each, they are single-threaded).
# usage: bench_build.sh <model dir>   -> bench/<variant>.{csv,log}, bench/summary
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=$(cd "$1" && pwd)
nvcc=${NVCC:-/usr/local/cuda-13.2/bin/nvcc}
arch=${ARCH:-sm_120}
b=$here/bench
mkdir -p "$b"
rm -f "$b"/summary "$b"/*.csv "$b"/*.log "$b"/explore-*
gen=()
[ -f "$out/orbit_gen.cuh" ] && gen=(-DORBIT_GEN_HEADER='"orbit_gen.cuh"')
variant() {
  local name=$1
  shift
  local t0
  t0=$(date +%s)
  "$nvcc" -arch="$arch" -std=c++17 --expt-relaxed-constexpr --expt-extended-lambda -I"$out" -I"$here/../cuco/include" \
    -DMODEL_HEADER='"model_dev.cuh"' "${gen[@]}" "$@" --time "$b/$name.csv" "$here/explore.cu" -o "$b/explore-$name" \
    >"$b/$name.log" 2>&1
  echo "$name rc=$? $(($(date +%s) - t0))s" >>"$b/summary"
}
variant O3 -O3 &
variant ptxasO1 -O3 -Xptxas -O1 &
variant ciccO1 -O3 -Xcicc -O1 &
variant bothO1 -O3 -Xcicc -O1 -Xptxas -O1 &
wait
cat "$b/summary"
for f in "$b"/*.csv; do
  echo "== $(basename "$f" .csv)"
  awk -F, 'NR > 1 {gsub(/"/, ""); t[$2] += $NF} END {for (k in t) printf "  %-12s %8.1f ms\n", k, t[k]}' "$f" | sort -k2 -n -r | head -6
done
