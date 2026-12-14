#!/usr/bin/env bash
# Build the GPU explorer of one model from separately compiled units
# (split_model.py).
# usage: build_split.sh <model dir>   -> <model dir>/explore-split
#
# Every unit (action, invariant, init, dispatch, canonicalizer, explorer) is
# compiled with `nvcc -dc` in parallel (JOBS, default: CPUs) into a
# content-addressed object cache: the key is the unit's text, the headers it
# includes, the flags and the nvcc version, so an unchanged unit is reused
# across builds and across models. Times per phase and the CPU time of all
# compiler processes go to <model dir>/split-build.log.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=$(cd "$here/../src" && pwd)
out=$(cd "$1" && pwd)
nvcc=${NVCC:-/usr/local/cuda-13.2/bin/nvcc}
arch=${ARCH:-native}
# cuCollections and the compact iceberg table: third_party/ (scripts/fetch-deps.sh).
cuco=${CUCO:-$here/../third_party/cuCollections}
# The compact iceberg table (header-only, MIT): built into the explorer when
# present, selected at run time with --dedup iceberg.
cpht=${CPHT:-$here/../third_party/compact-parallel-hash-tables/include}
jobs=${JOBS:-$(nproc)}
opt=${OPT:--O3}
# LTO=1: device link-time optimization (-dlto); the link then re-optimizes
# the whole program in one process. LTO=0 (default): each unit is compiled
# to machine code on its own, in parallel, and the link only joins them.
lto=${LTO:-0}
cache=${TLXGPU_CACHE:-$HOME/.cache/tlxgpu}/obj
mkdir -p "$cache"
log=$out/split-build.log
: >"$log"
t0=$(date +%s.%N)
tick=$(getconf CLK_TCK)
cpu_now() { awk '{print $16 + $17}' /proc/$$/stat; }
c0=$(cpu_now)

python3 "$here/split_model.py" "$out" >>"$log"
u=$out/units
cp "$out/tlx_abi_dev.h" "$u/"
gen=()
[ -f "$u/orbit.cuh" ] && gen=(-DORBIT_GEN_HEADER=1)
common=(-arch="$arch" "$opt" -std=c++20 --expt-relaxed-constexpr --expt-extended-lambda -dc)
link=(-arch="$arch" "$opt")
if [ "$lto" = 1 ]; then
  common+=(-dlto)
  link+=(-dlto --split-compile-extended=0)
fi

# One compile per unit; the explorer is a unit too (its key includes model.h).
units=()
for f in "$u"/*.cu; do units+=("$f"); done
units+=("$src/explore.cu")

compile() {
  local f=$1 key obj extra=()
  if [ "$f" = "$src/explore.cu" ]; then
    extra=(-DSPLIT_MODEL -I"$u" -I"$src" -I"$cuco/include" "${gen[@]}")
    [ -f "$cpht/iceberg.cuh" ] && extra+=(-DWITH_ICEBERG -I"$cpht")
    # EXPLORE_FLAGS: extra options of the explorer unit only (for example
    # -DFP_MIN_BLOCKS=4); part of its cache key through `extra`.
    read -r -a ef <<<"${EXPLORE_FLAGS:-}"
    extra+=("${ef[@]}")
    key=$( { printf '%s\n' "${common[@]}" "${extra[@]}"; "$nvcc" --version | tail -1; git -C "$cuco" rev-parse HEAD;
             cat "$f" "$src/orbit_dev.cuh" "$u/model.h" "$u/tlx_abi_dev.h"; if [ -f "$u/orbit.cuh" ]; then cat "$u/orbit.cuh"; fi
             if [ -f "$cpht/iceberg.cuh" ]; then cat "$cpht"/*; fi; } | sha256sum | cut -c1-24)
  else
    extra=(-I"$u")
    key=$( { printf '%s\n' "${common[@]}"; "$nvcc" --version | tail -1; cat "$f" "$u/common.cuh" "$u/tlx_abi_dev.h"; } | sha256sum | cut -c1-24)
  fi
  obj=$cache/$key.o
  if [ ! -f "$obj" ]; then
    local tmp
    tmp=$(mktemp "$cache/.tmp-XXXXXX.o")
    if ! "$nvcc" "${common[@]}" "${extra[@]}" "$f" -o "$tmp" >"$tmp.log" 2>&1; then
      echo "FAILED $(basename "$f")" >&2
      head -20 "$tmp.log" >&2
      rm -f "$tmp" "$tmp.log"
      return 1
    fi
    mv -f "$tmp" "$obj"
    rm -f "$tmp.log"
    echo "compiled $(basename "$f")" >>"$log"
  else
    echo "cached $(basename "$f")" >>"$log"
  fi
  echo "$obj" >"$u/$(basename "$f").obj"
}
export -f compile
export here u cache nvcc cuco
export common_s="${common[*]}" gen_s="${gen[*]}"

fail=0
for f in "${units[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$jobs" ]; do wait -n || fail=1; done
  compile "$f" &
done
while [ "$(jobs -rp | wc -l)" -gt 0 ]; do wait -n || fail=1; done
[ "$fail" = 0 ] || { echo "unit compilation failed" >&2; exit 2; }
t1=$(date +%s.%N)

objs=()
for f in "${units[@]}"; do objs+=("$(cat "$u/$(basename "$f").obj")"); done
"$nvcc" "${link[@]}" "${objs[@]}" -o "$out/explore-split" >"$out/split-link.log" 2>&1 \
  || { head -20 "$out/split-link.log" >&2; exit 2; }
t2=$(date +%s.%N)
cpu=$(echo "($(cpu_now) - $c0) / $tick" | bc -l)
printf 'LTO=%s units %d (compiled %d, cached %d): compile %.1fs, link %.1fs, total %.1fs; cpu %.1fs = %.1f cores avg\n' \
  "$lto" "${#units[@]}" "$(grep -c '^compiled' "$log")" "$(grep -c '^cached' "$log")" \
  "$(echo "$t1 - $t0" | bc)" "$(echo "$t2 - $t1" | bc)" "$(echo "$t2 - $t0" | bc)" \
  "$cpu" "$(echo "$cpu / ($t2 - $t0)" | bc -l)" | tee -a "$log"
