// Device canonicalizer for a tlx SmallOrbitTable exported by TLX_GPU_EXPORT
// (`orbit.bin`, tokens of `SmallOrbitTable::export_tokens`). Bit-exact with
// `SmallOrbitTable::canonicalize`: the least permuted image in word order
// over the word groups, then the plan groups, pruning a permutation as soon
// as its image is greater than the best one.
#pragma once
#include <stdint.h>

#ifndef ORBIT_MAX_STATE_WORDS
#define ORBIT_MAX_STATE_WORDS 32
#endif

struct OrbitDev {
  uint32_t num_perms, layout_words, n_word_groups, n_plan_groups;
  const uint32_t *word_offsets;     // n_word_groups
  const tlx_word_perm *word_perms;  // n_word_groups * num_perms
  const tlx_shift_op *shifts;
  const tlx_byte_lut_op *lut8s;
  const uint8_t (*lut8_data)[256];
  const tlx_wide_atom_op *wide_ops;
  const uint64_t *wide_data;
  // plan groups: (off, words, first plan pc) per group; plans of one group
  // are consecutive, plan_pc[g * num_perms + p] = start of plan p.
  const uint32_t *pg_off, *pg_words;
  const uint32_t *plan_pc;
  const uint64_t *code;
};

__device__ static inline uint64_t orb_eval(const OrbitDev &o, const tlx_word_perm &wp, uint64_t src, uint64_t best,
                                           bool prune, bool *ok) {
  uint64_t acc = src & wp.fixed_mask;
  *ok = true;
  if (prune && acc > best) { *ok = false; return 0; }
  for (uint32_t i = 0; i < wp.shifts_len; i++) {
    const tlx_shift_op &sp = o.shifts[wp.shifts_off + i];
    uint64_t b = src & sp.src_mask;
    acc |= (sp.shift > 0) ? (b << (uint32_t)sp.shift) : (b >> (uint32_t)(-sp.shift));
  }
  if (wp.shifts_len && prune && acc > best) { *ok = false; return 0; }
  for (uint32_t i = 0; i < wp.lut8s_len; i++) {
    const tlx_byte_lut_op &lp = o.lut8s[wp.lut8s_off + i];
    uint8_t idx = (uint8_t)((src >> lp.src_shift) & lp.mask);
    acc |= ((uint64_t)o.lut8_data[lp.lut_idx][idx]) << lp.dst_shift;
    if (prune && acc > best) { *ok = false; return 0; }
  }
  for (uint32_t i = 0; i < wp.wide_len; i++) {
    const tlx_wide_atom_op &w = o.wide_ops[wp.wide_off + i];
    uint64_t idx = (src >> w.src_shift) & w.mask;
    if (idx < (uint64_t)w.data_len) acc |= o.wide_data[(uint64_t)w.data_offset + idx] << w.dst_shift;
    if (prune && acc > best) { *ok = false; return 0; }
  }
  return acc;
}

__device__ static inline uint64_t orb_bits(uint64_t w, uint64_t shift, uint64_t bits) {
  return (w >> shift) & ((1ULL << bits) - 1);
}

#ifndef ORBIT_MAX_PLAN_DEPTH
#define ORBIT_MAX_PLAN_DEPTH 16
#endif

// One leaf plan (Copy, Atom, Flat, Bitset) at `pc`; returns the pc after it.
__device__ static inline uint32_t orb_leaf(const uint64_t *code, uint32_t pc, uint64_t kind, const uint64_t *src,
                                           uint64_t *dst, bool ex) {
  switch (kind) {
  case 0: {  // Copy n
    uint64_t n = code[pc++];
    if (ex) for (uint64_t i = 0; i < n; i++) dst[i] = src[i];
    return pc;
  }
  case 1: {  // Atom len map..
    uint64_t len = code[pc++];
    if (ex) dst[0] = code[pc + src[0]];
    return pc + (uint32_t)len;
  }
  case 2: {  // Flat nops ops..
    uint64_t n = code[pc++];
    for (uint64_t k = 0; k < n; k++) {
      uint64_t op = code[pc++];
      if (op == 0) {
        uint64_t d = code[pc++], l = code[pc++];
        if (ex) for (uint64_t i = 0; i < l; i++) dst[d + i] = 0;
      } else if (op == 1) {
        uint64_t s = code[pc++], d = code[pc++], l = code[pc++];
        if (ex) for (uint64_t i = 0; i < l; i++) dst[d + i] = src[s + i];
      } else if (op == 2) {
        uint64_t s = code[pc++], d = code[pc++], l = code[pc++];
        if (ex) dst[d] = code[pc + src[s]];
        pc += (uint32_t)l;
      } else {
        uint64_t sw = code[pc++], ss = code[pc++], sb = code[pc++];
        uint64_t dw = code[pc++], ds = code[pc++], db = code[pc++];
        uint64_t v = ex ? orb_bits(src[sw], ss, sb) : 0, r;
        if (op == 3) {
          r = v;
        } else {
          uint64_t l = code[pc++];
          if (!ex) {
            r = 0;
          } else if (op == 4) {
            r = code[pc + v];
          } else {
            r = 0;
            uint64_t b = v;
            while (b) { uint64_t i = __ffsll((long long)b) - 1; b &= b - 1; r |= 1ULL << code[pc + i]; }
          }
          pc += (uint32_t)l;
        }
        if (ex) dst[dw] |= (r & ((1ULL << db) - 1)) << ds;
      }
    }
    return pc;
  }
  case 3: {  // Bitset words len map..
    uint64_t words = code[pc++], len = code[pc++];
    if (!ex) return pc + (uint32_t)len;
    for (uint64_t i = 0; i < words; i++) dst[i] = 0;
    for (uint64_t i = 0; i < words; i++) {
      uint64_t b = src[i];
      while (b) {
        uint64_t r = i * 64 + (__ffsll((long long)b) - 1);
        b &= b - 1;
        uint64_t t = code[pc + r];
        dst[t / 64] |= 1ULL << (t % 64);
      }
    }
    return pc + (uint32_t)len;
  }
  }
  return pc;
}

// Apply plan bytecode at `pc` to src -> dst (both relative to the value).
// Returns the pc after the plan. The containers (Slots, Union) are walked
// with an explicit stack: the recursive form returned wrong images in the
// split build (nvcc 13.2, sm_86, -dc) whenever more than one lane of a warp
// ran it, and right ones with -Xptxas -O0 or one lane per warp; the cause in
// the compiler was not established.
__device__ static uint32_t orb_apply(const uint64_t *code, uint32_t pc, const uint64_t *src, uint64_t *dst, bool ex) {
  struct Frame {
    const uint64_t *src;
    uint64_t *dst;
    uint64_t sel;     // Union: the tag of the value
    uint32_t left;    // children not started
    uint32_t arm;     // Union: index of the next arm
    uint8_t kind;     // 4 Slots, 5 Union
    bool ex;
  };
  Frame st[ORBIT_MAX_PLAN_DEPTH];
  int sp = 0;
  for (;;) {
    uint64_t kind = code[pc++];
    if (kind == 4) {  // Slots n (src dst plan)..
      if (sp == ORBIT_MAX_PLAN_DEPTH) __trap();
      st[sp++] = Frame{src, dst, 0, (uint32_t)code[pc++], 0, 4, ex};
    } else if (kind == 5) {  // Union words narms arms..
      uint64_t words = code[pc++], narms = code[pc++];
      if (ex) {
        for (uint64_t i = 0; i < words; i++) dst[i] = 0;
        dst[0] = src[0];
      }
      if (sp == ORBIT_MAX_PLAN_DEPTH) __trap();
      st[sp++] = Frame{src, dst, ex ? src[0] : 0, (uint32_t)narms, 0, 5, ex};
    } else {
      pc = orb_leaf(code, pc, kind, src, dst, ex);
    }
    // The next child to run, closing finished containers.
    for (;;) {
      if (sp == 0) return pc;
      Frame &f = st[sp - 1];
      if (f.left == 0) {
        sp--;
        continue;
      }
      f.left--;
      if (f.kind == 4) {
        uint64_t s = code[pc++], d = code[pc++];
        src = f.src + s;
        dst = f.dst + d;
        ex = f.ex;
      } else {
        src = f.src + 1;
        dst = f.dst + 1;
        ex = f.ex && f.arm == f.sel;
        f.arm++;
      }
      break;
    }
  }
}

// Canonical (least) image of `s` into `best`.
__device__ static void orb_canonicalize(const OrbitDev &o, const uint64_t *s, uint64_t *best) {
  uint64_t cand[ORBIT_MAX_STATE_WORDS];
  uint32_t W = o.layout_words;
  for (uint32_t i = 0; i < W; i++) best[i] = s[i];
  uint32_t P = o.num_perms, G = o.n_word_groups;
  uint32_t off0 = G ? o.word_offsets[0] : 0;
  uint64_t src0 = G ? s[off0] : 0;
  for (uint32_t p = 0; p < P; p++) {
    bool less = false, ok;
    if (G) {
      uint64_t best0 = best[off0];
      uint64_t c0 = orb_eval(o, o.word_perms[p], src0, best0, true, &ok);
      if (!ok) continue;
      less = c0 < best0;
      cand[off0] = c0;
      bool pruned = false;
      for (uint32_t g = 1; g < G; g++) {
        uint32_t off = o.word_offsets[g];
        const tlx_word_perm &wp = o.word_perms[g * P + p];
        uint64_t c;
        if (!less) {
          uint64_t b = best[off];
          c = orb_eval(o, wp, s[off], b, true, &ok);
          if (!ok) { pruned = true; break; }
          less = c < b;
        } else {
          c = orb_eval(o, wp, s[off], 0, false, &ok);
        }
        cand[off] = c;
      }
      if (pruned) continue;
    }
    bool pruned = false;
    for (uint32_t g = 0; g < o.n_plan_groups; g++) {
      uint32_t off = o.pg_off[g], w = o.pg_words[g];
      for (uint32_t i = 0; i < w; i++) cand[off + i] = 0;
      orb_apply(o.code, o.plan_pc[g * P + p], s + off, cand + off, true);
      if (!less) {
        int c = 0;
        for (uint32_t i = 0; i < w && c == 0; i++) {
          if (cand[off + i] != best[off + i]) c = cand[off + i] < best[off + i] ? -1 : 1;
        }
        if (c > 0) { pruned = true; break; }
        if (c < 0) less = true;
      }
    }
    if (pruned || !less) continue;
    for (uint32_t g = 0; g < G; g++) best[o.word_offsets[g]] = cand[o.word_offsets[g]];
    for (uint32_t g = 0; g < o.n_plan_groups; g++)
      for (uint32_t i = 0; i < o.pg_words[g]; i++) best[o.pg_off[g] + i] = cand[o.pg_off[g] + i];
  }
}
