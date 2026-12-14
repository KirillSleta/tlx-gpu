#!/usr/bin/env bash
# CPU use of the device-LTO link: wall time against CPU time (user + sys) of
# nvcc and all its children, from /proc of this shell after `wait`.
# usage: cpu_link.sh <model dir> <name> <nvcc link options...>
set -uo pipefail
out=$(cd "$1" && pwd)
name=$2
shift 2
nvcc=${NVCC:-/usr/local/cuda-13.2/bin/nvcc}
objs=()
for f in "$out"/units/*.cu.obj; do objs+=("$(cat "$f")"); done
tick=$(getconf CLK_TCK)
read -r -a before < <(awk '{print $16, $17}' /proc/$$/stat)
t0=$(date +%s.%N)
"$nvcc" -arch="${ARCH:-sm_120}" "$@" "${objs[@]}" -o "$out/explore-cpu-$name" >"$out/cpu-$name.log" 2>&1
rc=$?
t1=$(date +%s.%N)
read -r -a after < <(awk '{print $16, $17}' /proc/$$/stat)
cpu=$(echo "(${after[0]} + ${after[1]} - ${before[0]} - ${before[1]}) / $tick" | bc -l)
wall=$(echo "$t1 - $t0" | bc -l)
printf '%-10s rc=%s wall %6.1fs, cpu %6.1fs, avg %.1f cores of %s  (%s)\n' "$name" "$rc" "$wall" "$cpu" "$(echo "$cpu / $wall" | bc -l)" "$(nproc)" "$*"
