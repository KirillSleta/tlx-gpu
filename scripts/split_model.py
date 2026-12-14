#!/usr/bin/env python3
"""Split a model's device code into separately compiled CUDA units.

usage: split_model.py <model dir>   (reads model_dev.cuh [orbit_gen.cuh], writes <model dir>/units/)

Units, each compiled with `nvcc -dc -dlto` on its own and linked with
`nvcc -dlto` (see build_split.sh):

  common.cuh      prelude, ABI, runtime helpers, constant tables, fn_*
                  helpers: included by every unit (static, one copy per unit)
  act_<i>.cu      one action:      __device__ int model_act_<i>(const uint64_t *s, unsigned long long parent)
  inv_<i>.cu      one invariant:   __device__ int model_inv_<i>(const uint64_t *s)
  init.cu         Init:            __device__ int model_init()
  dispatch.cu     __device__ int dev_action(const uint64_t *s, uint32_t a, unsigned long long parent),
                  dev_invariant(..), dev_init()
  orbit.cuh       the canonicalizer orb_canon_gen (only with orbit_gen.cuh);
                  a header of the explorer's unit, not a unit of its own,
                  so that it is inlined where every successor calls it
  model.h         host-visible constants: MODEL_WORDS, counts, names

A unit's text depends only on the code it holds, so an unchanged action
keeps its object in the build cache when another action of the spec
changes. Successors leave every unit through `gpu_emit`, defined in
explore.cu (extern __device__).
"""
import re
import sys
from pathlib import Path

d = Path(sys.argv[1])
src = (d / 'model_dev.cuh').read_text()
out = d / 'units'
out.mkdir(exist_ok=True)
for f in out.iterdir():
    f.unlink()

lines = src.split('\n')
fn_re = re.compile(r"^static __device__ (?:__noinline__ |inline )?int (act|inv|en)_(\d+)\(const tlx_host \*h, tlx_ctx \*cx, const uint64_t \*s0\) \{$")
init_re = re.compile(r'^static __device__ int init_fn\(const tlx_host \*h, tlx_ctx \*cx\) \{$')


def body_end(i):
    """Index of the closing `}` line of the top-level function starting at i."""
    j = i + 1
    while lines[j] != '}':
        j += 1
    return j


# Top-level functions to move out of the common part.
moved = {}  # (kind, idx) -> (start, end)
for i, ln in enumerate(lines):
    m = fn_re.match(ln)
    if m:
        moved[(m.group(1), int(m.group(2)))] = (i, body_end(i))
    elif init_re.match(ln):
        moved[('init', 0)] = (i, body_end(i))

disp = src.index('__device__ static int dev_action(')
tail = src[disp:]
words = int(re.search(r'#define MODEL_WORDS (\d+)u', tail).group(1))
n_act = int(re.search(r'#define MODEL_N_ACTIONS (\d+)u', tail).group(1))
n_inv = int(re.search(r'#define MODEL_N_INVARIANTS (\d+)u', tail).group(1))
names = '\n'.join(l for l in tail.split('\n') if l.startswith('static const char *model_'))
assert len([k for k in moved if k[0] == 'act']) == n_act, 'not every action found'
assert len([k for k in moved if k[0] == 'inv']) == n_inv, 'not every invariant found'

# Common part: everything before the dispatcher, minus the moved bodies.
drop = set()
for a, b in moved.values():
    drop.update(range(a, b + 1))
head_end = src[:disp].count('\n')
common = [l for i, l in enumerate(lines[:head_end]) if i not in drop]
common = '\n'.join(common)
common = common.replace(
    '__device__ static inline int tlx_emit_state(const tlx_host *h, tlx_ctx *cx,',
    'extern __device__ int gpu_emit(tlx_ctx *cx, const uint64_t *s1, uint32_t action, uint32_t words);\n'
    '__device__ static inline int tlx_emit_state(const tlx_host *h, tlx_ctx *cx,')
# Forward declarations of moved functions are not needed in other units;
# helpers (fn_*) stay, unused copies are dropped by the optimizer.
common = re.sub(r'(?m)^static __device__ (?:__noinline__ |inline )?int (?:act|inv|en)_\d+\([^;{]*\);\n', '', common)
(out / 'common.cuh').write_text(
    '#pragma once\n#include <stdint.h>\n#include <stddef.h>\n'
    '// Same layout as the explorer\'s tlx_ctx: the index of the state being\n'
    '// expanded, passed to gpu_emit for the trace log.\n'
    'struct tlx_ctx { unsigned long long parent; };\n' + common + '\n')


def unit(name, kind, idx, sig):
    a, b = moved[(kind, idx)]
    body = '\n'.join(lines[a:b + 1])
    text = ('#include "common.cuh"\n' + body + '\n' + sig + '\n')
    (out / f'{name}.cu').write_text(text)


# Enabledness functions (TLX_GPU_ENABLED_FNS): every action has one, or none.
has_en = any(k[0] == 'en' for k in moved)
assert not has_en or len([k for k in moved if k[0] == 'en']) == n_act, 'not every enabledness function found'
for i in range(n_act):
    unit(f'act_{i}', 'act', i,
         f'__device__ int model_act_{i}(const uint64_t *s, unsigned long long parent) '
         f'{{ tlx_ctx cx{{parent}}; return act_{i}(nullptr, &cx, s); }}')
    if has_en:
        unit(f'en_{i}', 'en', i,
             f'__device__ int model_en_{i}(const uint64_t *s) {{ tlx_ctx cx{{0}}; return en_{i}(nullptr, &cx, s); }}')
for i in range(n_inv):
    unit(f'inv_{i}', 'inv', i,
         f'__device__ int model_inv_{i}(const uint64_t *s) {{ return inv_{i}(nullptr, nullptr, s); }}')
unit('init', 'init', 0, '__device__ int model_init() { tlx_ctx cx{~0ULL}; return init_fn(nullptr, &cx); }')

dl = ['#include <stdint.h>', '#define TLX_UNSUPPORTED (-3)']
dl += [f'extern __device__ int model_act_{i}(const uint64_t *s, unsigned long long parent);' for i in range(n_act)]
dl += [f'extern __device__ int model_inv_{i}(const uint64_t *s);' for i in range(n_inv)]
dl += ['extern __device__ int model_init();',
       '__device__ int dev_action(const uint64_t *s, uint32_t a, unsigned long long parent) {', '  switch (a) {']
dl += [f'  case {i}: return model_act_{i}(s, parent);' for i in range(n_act)]
dl += ['  default: return TLX_UNSUPPORTED;', '  }', '}']
# dev_enabled: 1 / 0, or the action itself run as a probe when the model has
# no enabledness functions (the explorer then marks from its emits).
if has_en:
    dl += [f'extern __device__ int model_en_{i}(const uint64_t *s);' for i in range(n_act)]
    dl += ['__device__ int dev_enabled(const uint64_t *s, uint32_t a) {', '  switch (a) {']
    dl += [f'  case {i}: return model_en_{i}(s);' for i in range(n_act)]
    dl += ['  default: return TLX_UNSUPPORTED;', '  }', '}']
else:
    dl += ['__device__ int dev_enabled(const uint64_t *s, uint32_t a) { return TLX_UNSUPPORTED; }']
dl += ['__device__ int dev_invariant(const uint64_t *s, uint32_t i) {', '  switch (i) {']
dl += [f'  case {i}: return model_inv_{i}(s);' for i in range(n_inv)]
dl += ['  default: return TLX_UNSUPPORTED;', '  }', '}',
       '__device__ int dev_init() { return model_init(); }']
(out / 'dispatch.cu').write_text('\n'.join(dl) + '\n')

if (d / 'orbit_gen.cuh').exists():
    (out / 'orbit.cuh').write_text((d / 'orbit_gen.cuh').read_text())

(out / 'model.h').write_text(
    '#pragma once\n'
    f'#define MODEL_WORDS {words}u\n#define MODEL_N_ACTIONS {n_act}u\n#define MODEL_N_INVARIANTS {n_inv}u\n'
    f'#define MODEL_HAS_ENABLED {1 if has_en else 0}\n'
    + names + '\n')
print(f'units: {n_act} actions' + (' with enabledness' if has_en else '') + f', {n_inv} invariants, init, dispatch'
      + (', orbit' if (d / 'orbit_gen.cuh').exists() else '') + f'; {words} words')
