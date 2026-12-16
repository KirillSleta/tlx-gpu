#!/usr/bin/env python3
"""Turn a tlx-generated model.c (no host regions) into a CUDA translation unit.

usage: c2cu.py model.c tlx_abi.h out_dir

Writes out_dir/model_dev.cuh: every function `__device__`, constant tables in
`__device__ const` memory, the in-kernel probe block replaced by a device
`tlx_emit_state` that calls `gpu_emit` (defined by the explorer before the
include), and the tlx_abi.h host table types kept for the signatures.
"""
import re
import sys
from pathlib import Path

src, abi, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
s = src.read_text()
if re.search(r'h->(eval|elems|ref_op|ref_elems|mark|release)\(', s):
    sys.exit("model.c calls the host (mixed mode): not supported on the device")

# The probe / orbit block between `#ifdef TLX_ABI_H` and its `#endif`
# (in-kernel FpSet pre-filtering) is host-only; keep a device emit instead.
a = s.index('#ifdef TLX_ABI_H')
b = s.index('#endif', a) + len('#endif')
emit = '''
__device__ static inline int tlx_emit_state(const tlx_host *h, tlx_ctx *cx,
                                            const uint64_t *s1, uint32_t action,
                                            uint32_t words) {
  (void)h;
  return gpu_emit(cx, s1, action, words);
}
'''
s = s[:a] + emit + s[b:]

# Exported C ABI wrappers (tlx_next, tlx_next_all, ...) and the spec info are
# host entry points: the explorer calls act_N / inv_N through its own switch.
cut = s.index('static const char *act_names[]')
tail = s[cut:]
s = s[:cut]
act_names = re.search(r'static const char \*act_names\[\] = \{(.*?)\};', tail).group(1)
inv_names = re.search(r'static const char \*inv_names\[\] = \{(.*?)\};', tail).group(1)
n_act = len(re.findall(r'"[^"]*"', act_names))
n_inv = len(re.findall(r'"[^"]*"', inv_names))
words = int(re.search(r'tlx_spec_info info = \{TLX_ABI_VERSION, (\d+),', tail).group(1))

s = s.replace('#include "tlx_abi.h"', '#include "tlx_abi_dev.h"')
s = s.replace('#include <string.h>', '')
s = s.replace('__attribute__((noinline))', '__noinline__')
s = re.sub(r'^static (inline |__noinline__ )?', lambda m: 'static __device__ ' + (m.group(1) or ''), s, flags=re.M)
s = re.sub(r'^static __device__ (inline |__noinline__ )?const ', lambda m: 'static __device__ ' + (m.group(1) or '') + 'const ', s, flags=re.M)
s = s.replace('__builtin_popcountll(', '__popcll(')
s = re.sub(r'__builtin_ctzll\(', '__ctzll_dev(', s)
s = s.replace('__builtin_expect(', '__expect_dev(')

prelude = '''
#define memcmp tlx_memcmp
#define memcpy tlx_memcpy
#define memmove tlx_memmove
#define memset tlx_memset
// The generated code passes word arrays (uint64_t) and a size that is a
// constant multiple of 8 at each call site. These forms avoid comparing the
// two addresses to pick a copy direction and reading byte by byte, either of
// which can keep such arrays in local memory. Unaligned pointers and other
// sizes take the byte loops.
// Word-sized: 0 when equal, else the sign of the first differing word, which
// is all the callers test (== 0).
__device__ static inline int tlx_memcmp(const void *a, const void *b, size_t n) {
  if ((((uintptr_t)a | (uintptr_t)b | n) & 7) == 0) {
    const uint64_t *x = (const uint64_t *)a, *y = (const uint64_t *)b;
    for (size_t i = 0; i < n / 8; i++) if (x[i] != y[i]) return x[i] < y[i] ? -1 : 1;
    return 0;
  }
  const unsigned char *x = (const unsigned char *)a, *y = (const unsigned char *)b;
  for (size_t i = 0; i < n; i++) if (x[i] != y[i]) return x[i] < y[i] ? -1 : 1;
  return 0;
}
#ifndef TLX_MEMMOVE_WORDS
#define TLX_MEMMOVE_WORDS 64
#endif
// Overlap-safe without comparing addresses: all words are read before any is
// written (a size above TLX_MEMMOVE_WORDS words goes through the same
// buffer in pieces, in the direction that is safe for either overlap).
__device__ static inline void *tlx_memmove(void *d, const void *s, size_t n) {
  if ((((uintptr_t)d | (uintptr_t)s | n) & 7) == 0 && n / 8 <= TLX_MEMMOVE_WORDS) {
    uint64_t t[TLX_MEMMOVE_WORDS];
    const uint64_t *S = (const uint64_t *)s; uint64_t *D = (uint64_t *)d; size_t k = n / 8;
    for (size_t i = 0; i < k; i++) t[i] = S[i];
    for (size_t i = 0; i < k; i++) D[i] = t[i];
    return d;
  }
  unsigned char *D = (unsigned char *)d; const unsigned char *S = (const unsigned char *)s;
  if (D < S) for (size_t i = 0; i < n; i++) D[i] = S[i];
  else for (size_t i = n; i > 0; i--) D[i - 1] = S[i - 1];
  return d;
}
__device__ static inline void *tlx_memcpy(void *d, const void *s, size_t n) { return tlx_memmove(d, s, n); }
__device__ static inline void *tlx_memset(void *d, int c, size_t n) {
  if ((((uintptr_t)d | n) & 7) == 0 && c == 0) {
    uint64_t *D = (uint64_t *)d; for (size_t i = 0; i < n / 8; i++) D[i] = 0; return d;
  }
  unsigned char *D = (unsigned char *)d; for (size_t i = 0; i < n; i++) D[i] = (unsigned char)c; return d;
}
__device__ static inline int __ctzll_dev(unsigned long long x) { return __ffsll((long long)x) - 1; }
#define __expect_dev(x, y) (x)
'''
s = s.replace('#include <stdint.h>', '#include <stdint.h>\n#include <stddef.h>' + prelude, 1)

disp = ['__device__ static int dev_action(const tlx_host *h, tlx_ctx *cx, const uint64_t *s, uint32_t a) {',
        '  switch (a) {']
disp += [f'  case {i}: return act_{i}(h, cx, s);' for i in range(n_act)]
disp += ['  default: return TLX_UNSUPPORTED;', '  }', '}',
         '__device__ static int dev_invariant(const tlx_host *h, tlx_ctx *cx, const uint64_t *s, uint32_t i) {',
         '  switch (i) {']
disp += [f'  case {i}: return inv_{i}(h, cx, s);' for i in range(n_inv)]
disp += ['  default: return TLX_UNSUPPORTED;', '  }', '}',
         '__device__ static int dev_init(const tlx_host *h, tlx_ctx *cx) { return init_fn(h, cx); }',
         f'#define MODEL_WORDS {words}u', f'#define MODEL_N_ACTIONS {n_act}u', f'#define MODEL_N_INVARIANTS {n_inv}u',
         f'static const char *model_action_names[] = {{{act_names}}};',
         f'static const char *model_invariant_names[] = {{{inv_names}}};']
s += '\n' + '\n'.join(disp) + '\n'

a_ = abi.read_text()
a_ = re.sub(r'static inline (uint64_t tlx_(mix64|fp_words))', r'__host__ __device__ static inline \1', a_)
a_ = a_.replace('#include <stdint.h>', '#include <stdint.h>\n#define _Static_assert static_assert\n#define _Alignof alignof', 1)
out.mkdir(parents=True, exist_ok=True)
(out / 'tlx_abi_dev.h').write_text(a_)
(out / 'model_dev.cuh').write_text(s)
print(f'words={words} actions={n_act} invariants={n_inv}')
