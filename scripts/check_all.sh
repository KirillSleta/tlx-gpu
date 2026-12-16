#!/usr/bin/env bash
# On the GPU host: for every configuration, run tlx (-tlc) and the GPU
# explorer on the same model and compare the verdict and generated / distinct /
# depth. usage: check_all.sh <spec dir> <cfg name>...  (names without MC_ / .cfg)
#
# Phases: tlx one configuration at a time (it also writes the device code);
# the explorer of each model is built by build_split.sh (units compiled in
# parallel on all CPUs, object cache by content, so one model at a time);
# GPU runs one at a time.
# Environment: TLX (tlx binary), GPU (device index, default 0), FP_CAP,
# LEVEL_CAP and CAND_CAP (explorer table, level and candidate buffer sizes),
# HOST_LEVELS=1 to keep levels in host memory (cards with little free
# memory), DEDUP (explorer mode, default cuco: phases), ARCH (passed to
# build_split.sh), ORBIT=interp to canonicalize SYMMETRY with the table
# interpreter of src/orbit_dev.cuh instead of the code gen_orbit.py
# generates (the fallback path; its counts must match tlx too).
# The explorer writes the counterexample of a violation to out/<name>/gpu.trace,
# and tlx replays it with -gpu-trace on the exported layout (gpu-trace.out):
# the `trace` column is ok when tlx accepts every step and the invariant.
# Results (in the current directory, or WORK): results.tsv and
# out/<name>/{tlx.out,gpu.out,gpu-trace.out,split-build.log}.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# Results go to the current directory (WORK to override): out/<name>/, results.tsv.
work=${WORK:-$PWD}
spec=$1
shift
TLX=${TLX:?set TLX to a tlx binary built from the gpu branch of the fork (see README)}
gpu=${GPU:-0}
fp_cap=${FP_CAP:-1073741824}
level_cap=${LEVEL_CAP:-33554432}
cand_cap=${CAND_CAP:-8388608}
dedup=${DEDUP:-cuco}
# Two-pass expansion with the model's enabledness functions (default on),
# and the states per chunk copied from host memory.
expand_probe=${EXPAND_PROBE:-1}
stage_states=${STAGE_STATES:-1048576}
host_levels=${HOST_LEVELS:-0}
orbit_mode=${ORBIT:-gen}
case $orbit_mode in gen | interp) ;; *) echo "ORBIT must be gen or interp" >&2; exit 2 ;; esac
res=$work/results.tsv

verdict() {
  local v
  v=$(grep -oE 'Invariant [A-Za-z0-9_]+ is violated|Deadlock reached|No error has been found' "$1" | head -1)
  [ -z "$v" ] && v=$(grep -oE 'Error: .{0,60}' "$1" | head -1)
  echo "${v:-none}" | sed 's/ is violated//; s/No error has been found/ok/; s/^Invariant /violated /; s/Deadlock reached/deadlock/'
}
# 1 when the configuration checks deadlock (tlx's `checks` line in meta.txt).
deadlock_flag() {
  [ "$(awk '$1 == "checks" {print $2}' "$1/meta.txt" 2>/dev/null)" = deadlock ] && echo 1 || echo 0
}
counts() {
  local g d dp
  g=$(grep -oE '[0-9]+ states generated' "$1" | tail -1 | cut -d' ' -f1)
  d=$(grep -oE '[0-9]+ distinct states found' "$1" | tail -1 | cut -d' ' -f1)
  dp=$(grep -oE 'search is [0-9]+' "$1" | tail -1 | cut -d' ' -f3)
  printf '%s\t%s\t%s' "${g:--}" "${d:--}" "${dp:--}"
}

echo "== tlx" >&2
for name in "$@"; do
  out=$work/out/$name
  rm -rf "$out"
  mkdir -p "$out"
  cache=$(mktemp -d)
  t0=$(date +%s.%N)
  (cd "$spec" && TLX_GPU_EXPORT="$out" TLX_GPU_ENABLED_FNS=1 TLX_CACHE="$cache" TLX_NATIVE_SYNC=1 \
    "$TLX" check MC.tla -config "MC_$name.cfg" -tlc -workers "$(nproc)" -maxmem 24G >"$out/tlx.out" 2>&1)
  echo "$(date +%s.%N) - $t0" | bc >"$out/tlx.seconds"
  # The cache holds one model library per layout tlx tried (a layout miss
  # widens it and restarts) and the SYMMETRY canonicalizer library: the
  # model to run is the one that defines tlx_info with the final width,
  # which TLX_GPU_EXPORT writes to meta.txt.
  words=$(awk '$1 == "words" {print $2}' "$out/meta.txt" 2>/dev/null)
  model=
  for m in $(grep -l 'tlx_info' "$cache"/*/model.c 2>/dev/null); do
    grep -qE "tlx_spec_info info = \{TLX_ABI_VERSION, ${words:-x}," "$m" && model=$m
  done
  # A SYMMETRY the explorer cannot apply would make it count unreduced
  # states: such a configuration is skipped (no-gpu-code), not compared.
  if grep -q '^fp unsupported' "$out/meta.txt" 2>/dev/null; then
    model=
  fi
  # Invariants and deadlock only: a configuration with any other check is
  # skipped.
  case $(awk '$1 == "checks" {print $2}' "$out/meta.txt" 2>/dev/null) in
    invariants | deadlock) ;;
    *) model= ;;
  esac
  if [ -n "$model" ] && python3 "$here/c2cu.py" "$model" "$(dirname "$model")/tlx_abi.h" "$out" >"$out/c2cu.log" 2>&1; then
    [ -f "$out/orbit.bin" ] && [ "$orbit_mode" = gen ] &&
      python3 "$here/gen_orbit.py" "$out/orbit.bin" "$out/orbit_gen.cuh" >"$out/gen_orbit.log" 2>&1
  else
    touch "$out/no-gpu-code"
  fi
  rm -rf "$cache"
  echo "$name tlx $(cat "$out/tlx.seconds")s $(verdict "$out/tlx.out")" >&2
done

echo "== build (split units, object cache)" >&2
for name in "$@"; do
  out=$work/out/$name
  [ -f "$out/no-gpu-code" ] && continue
  "$here/build_split.sh" "$out" >"$out/build.log" 2>&1
  echo "$name build rc=$? $(tail -1 "$out/build.log")" >&2
done

echo "== gpu" >&2
printf 'config\ttlx_verdict\ttlx_gen\ttlx_dist\ttlx_depth\ttlx_s\tgpu_verdict\tgpu_gen\tgpu_dist\tgpu_depth\tgpu_s\tbuild_s\tmatch\ttrace\tdev_mib\tmin_free_mib\n' >"$res"
for name in "$@"; do
  out=$work/out/$name
  tv=$(verdict "$out/tlx.out")
  tc=$(counts "$out/tlx.out")
  ts=$(printf '%.1f' "$(cat "$out/tlx.seconds")")
  bs=$(grep -oE 'total [0-9.]+s' "$out/split-build.log" 2>/dev/null | tail -1 | grep -oE '[0-9.]+')
  if [ ! -x "$out/explore-split" ]; then
    why=build-failed
    [ -f "$out/no-gpu-code" ] && why=no-gpu-code
    printf '%s\t%s\t%s\t%s\t%s\t-\t-\t-\t-\t%s\tskip\t-\t-\t-\n' "$name" "$tv" "$tc" "$ts" "$why" "${bs:--}" >>"$res"
    continue
  fi
  orbit=-
  [ -f "$out/orbit.bin" ] && orbit=$out/orbit.bin
  trace=()
  [ "$dedup" != inline ] && trace=(--trace "$out/gpu.trace")
  rm -f "$out/gpu.trace"
  "$out/explore-split" "$orbit" --gpu "$gpu" --fp-capacity "$fp_cap" --level-capacity "$level_cap" \
    --host-levels "$host_levels" --cand-capacity "$cand_cap" --dedup "$dedup" --expand-probe "$expand_probe" \
    --stage-states "$stage_states" --deadlock "$(deadlock_flag "$out")" "${trace[@]}" >"$out/gpu.out" 2>&1
  grc=$?
  gv=$(verdict "$out/gpu.out")
  gc=$(counts "$out/gpu.out")
  gs=$(grep -oE 'GPU wall [0-9.]+' "$out/gpu.out" | awk '{print $3}')
  if [ "$tv" = "$gv" ] && [ "$tc" = "$gc" ]; then m=exact; elif [ "$tv" = "$gv" ]; then m=verdict-only; else m=DIFF; fi
  tr=-
  if [ -f "$out/gpu.trace" ]; then
    (cd "$spec" && "$TLX" check MC.tla -config "MC_$name.cfg" -compile -gpu-trace "$out/gpu.trace" "$out" \
      >"$out/gpu-trace.out" 2>&1)
    trc=$?
    if { [ $trc = 12 ] || [ $trc = 11 ]; } && grep -q 'The behavior up to this point is:' "$out/gpu-trace.out"; then
      tr=ok
    else
      tr=FAILED
    fi
  fi
  dm=$(grep -oE 'device memory: [0-9]+ MiB allocated' "$out/gpu.out" | grep -oE '[0-9]+' | head -1)
  mf=$(grep -oE 'least free during the run [0-9]+' "$out/gpu.out" | grep -oE '[0-9]+$')
  # A run that stopped without a verdict (device memory, another CUDA or
  # usage error, a runtime error in the model's code: exit 12 with
  # "Error N (...)") is a failure of the run, not a result.
  if [ "$grc" != 0 ] && [ "$gv" = none ]; then
    m=ERROR
    grep -qE 'out of device memory|cudaErrorMemoryAllocation' "$out/gpu.out" && m=OOM
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$tv" "$tc" "$ts" "$gv" "$gc" "${gs:--}" "${bs:--}" "$m" "$tr" "${dm:--}" "${mf:--}" >>"$res"
  echo "$name gpu ${gs:-?}s $m" >&2
done
column -t -s $'\t' "$res"
