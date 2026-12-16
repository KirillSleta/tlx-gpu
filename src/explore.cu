// GPU breadth-first explorer for a tlx-compiled TLA+ model.
//
// Built by scripts/build_split.sh with the model's units (scripts/split_model.py,
// -DSPLIT_MODEL); a single translation unit with -DMODEL_HEADER=\"model_dev.cuh\"
// also works (slower to build). See README.md.
// Run:   explore <orbit.bin|-> [--gpu N] [--fp-capacity N] [--level-capacity N]
//          [--host-levels 0|1] [--dedup inline|cuco|iceberg] [--cand-capacity N]
//          [--trace FILE] [--expand-probe 0|1] [--stage-states N] [--max-depth N]
//
// --expand-probe 1 (default in the phased modes): expand runs in two passes
// per chunk. Pass 1 marks the enabled (state, action) pairs: with the
// model's enabledness functions (en_<i>, TLX_GPU_ENABLED_FNS) when it has
// them, else by running the actions with their emits replaced by the mark.
// The marked pairs are compacted in action-major order and pass 2 runs only
// them. 0: one pass over all pairs.
//
// --dedup inline: every successor is fingerprinted, inserted into the cuco
// set and, if new, checked and queued inside the action kernel.
// --dedup cuco (default) | iceberg: phases per chunk of the level, each its
// own kernel:
// expand (actions only, successors to a candidate buffer), fingerprint,
// deduplicate (cuco set, or the compact parallel iceberg table of Hegeman,
// Woltgens, Wijs and Laarman, Euro-Par 2024, with 64-bit rows), and new
// (invariants, append to the next level). The iceberg table keys are the low
// 63 bits of the fingerprint (its key width is below 64 bits).
//
// Counterexample trace (phased modes): every new state records the index of
// its parent in the previous level and the action that produced it; the
// records of each level are kept in host memory. On an invariant violation
// the chain is followed back to an initial state and written to FILE
// (--trace) as text, one state per line from the initial state to the
// violating one: `<depth> <action index> <action name> <word0> ...
// <wordW-1>` (words in hex; `init -` for the initial state). The action
// index is that of tlx's generated code (act_<index>).
//
// Semantics follow TLC's breadth-first search as tlx reproduces it in -tlc
// mode: each state of a level is expanded by every action, every successor
// is counted as generated, its fingerprint (of the canonical representative
// under SYMMETRY) is inserted into the seen set, and new states are checked
// against every invariant and queued for the next level. Distinct states,
// generated states and the depth are what tlx reports. Fingerprints are
// tlx's (`tlx_fp_words` of the canonical words), so collision behavior is
// the same as tlx's, not TLC's.
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <chrono>
#include <functional>
#include <type_traits>
#include <string>
#include <vector>

#include <cuco/static_set.cuh>
#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#ifdef WITH_ICEBERG
#include "iceberg.cuh"
#endif

#ifdef SPLIT_MODEL
// Model code in separately compiled units (split_model.py): only the
// entry points and the host-visible constants are seen here.
#include "model.h"
// The index of the state being expanded (in its level), passed through the
// generated code to gpu_emit for the trace log. Same layout as in the units.
struct tlx_ctx { unsigned long long parent; };
#include "tlx_abi_dev.h"
#ifndef TLX_UNSUPPORTED
#define TLX_UNSUPPORTED (-3)
#endif
extern __device__ int dev_action(const uint64_t *s, uint32_t a, unsigned long long parent);
extern __device__ int dev_invariant(const uint64_t *s, uint32_t i);
extern __device__ int dev_init();
extern __device__ int dev_enabled(const uint64_t *s, uint32_t a);
#define DEV_ACTION(h, cx, s, a) dev_action(s, a, (cx)->parent)
#define DEV_INVARIANT(h, cx, s, i) dev_invariant(s, i)
#define DEV_INIT(h, cx) dev_init()
__device__ int gpu_emit(tlx_ctx *cx, const uint64_t *s1, uint32_t action, uint32_t words);
#include "orbit_dev.cuh"
#ifdef ORBIT_GEN_HEADER
// Every successor is canonicalized: compiled into this unit so that it is
// inlined into gpu_emit rather than called across units.
#include "orbit.cuh"
#endif
#else
struct tlx_ctx;
__device__ static inline int gpu_emit(tlx_ctx *cx, const uint64_t *s1, uint32_t action, uint32_t words);

#include MODEL_HEADER
#include "orbit_dev.cuh"
#ifdef ORBIT_GEN_HEADER
#include ORBIT_GEN_HEADER
#endif
#define DEV_ACTION dev_action
#define DEV_INVARIANT dev_invariant
#define DEV_INIT dev_init
#endif

#define W MODEL_WORDS
static_assert(W <= ORBIT_MAX_STATE_WORDS, "state wider than the canonicalizer buffer");

#define CK(x)                                                                                    \
  do {                                                                                           \
    cudaError_t e_ = (x);                                                                        \
    if (e_ != cudaSuccess) {                                                                     \
      fprintf(stderr, "CUDA %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
      exit(3);                                                                                   \
    }                                                                                            \
  } while (0)

struct IdHash {
  __host__ __device__ uint64_t operator()(uint64_t k) const { return k; }
};
using FpSet = cuco::static_set<uint64_t, cuco::extent<std::size_t>, cuda::thread_scope_device,
                               cuda::std::equal_to<uint64_t>, cuco::linear_probing<1, IdHash>>;
using FpRef = decltype(std::declval<FpSet &>().ref(cuco::op::insert));

// Per-launch device globals.
struct Ctx {
  OrbitDev orbit;
  int use_orbit;
  int mode;                // 0: inline dedup in gpu_emit; 2: append to the candidate buffer; 3: mark only
  uint8_t *mark;           // mode 3: per pair (action * mark_n + state - mark_base), 1 if it emitted
  unsigned long long mark_base, mark_n;
  uint64_t *cand;          // candidate successors, W words each (mode 2)
  unsigned long long *cand_from;  // per candidate: parent index << 16 | action (mode 2)
  unsigned long long *next_from;  // per next-level state: the same, copied from its candidate
  unsigned long long *cand_n;
  unsigned long long cand_cap;
  uint64_t *next;          // next-level buffer, W words per state
  unsigned long long *next_n;
  unsigned long long next_cap;
  unsigned long long *generated;
  unsigned long long *overflow;  // next buffer overflow (states lost: rerun with a bigger buffer)
  int *err;                // first error: 1 runtime error, 2 invariant violated, 3 unsupported, 4 deadlock
  uint64_t *err_state;     // the state (and, for invariant, its index in err_info)
  int *err_info;
  unsigned long long *err_from;  // parent << 16 | action of the violating candidate (phased); for a
                                 // deadlock, the index of the state in the level being expanded
};
__constant__ Ctx g;
// The set's device ref has no default constructor; it is trivially copyable
// (cuco), so its bytes are copied into raw constant storage.
__constant__ alignas(16) unsigned char g_set_raw[sizeof(FpRef)];
#define g_set (reinterpret_cast<const FpRef *>(g_set_raw))

#ifndef SPLIT_MODEL
struct tlx_ctx {
  unsigned long long parent;
};
#endif

__device__ static inline uint64_t canon_fp(const uint64_t *s) {
  if (!g.use_orbit) return tlx_fp_words(s, W);
  uint64_t best[W];
#ifdef ORBIT_GEN_HEADER
  orb_canon_gen(s, best);
#else
  orb_canonicalize(g.orbit, s, best);
#endif
  return tlx_fp_words(best, W);
}

__device__ static inline void set_error(int code, const uint64_t *s, int info) {
  if (atomicCAS(g.err, 0, code) == 0) {
    for (uint32_t i = 0; i < W; i++) g.err_state[i] = s[i];
    *g.err_info = info;
  }
}

#ifdef SPLIT_MODEL
__device__ int gpu_emit(tlx_ctx *cx, const uint64_t *s1, uint32_t action, uint32_t words) {
#else
__device__ static inline int gpu_emit(tlx_ctx *cx, const uint64_t *s1, uint32_t action, uint32_t words) {
#endif
  (void)words;
  if (g.mode == 3) {
    g.mark[(unsigned long long)action * g.mark_n + (cx->parent - g.mark_base)] = 1;
    return TLX_OK;
  }
  if (g.mode == 2) {
    // Over capacity the slot is not written: the host sees cand_n above the
    // capacity and reruns the chunk in smaller pieces (expand has no other
    // side effect).
    unsigned long long slot = atomicAdd(g.cand_n, 1ULL);
    if (slot < g.cand_cap) {
      uint64_t *d = g.cand + slot * W;
      for (uint32_t i = 0; i < W; i++) d[i] = s1[i];
      // 48 bits of parent index (levels below 2^48 states), 16 of action.
      // Init's generated code emits with action 0: an initial state is told
      // by its parent (~0, from k_init) and recorded with action 0xffff.
      g.cand_from[slot] = cx->parent == ~0ULL ? ~0ULL : (cx->parent << 16) | (action & 0xffff);
    }
    return TLX_OK;
  }
  (void)action;
  atomicAdd(g.generated, 1ULL);
  uint64_t fp = canon_fp(s1);
  if (fp == 0) fp = 1;  // 0 is the empty-slot sentinel, as tlx's FpSet maps it
  FpRef set = *g_set;  // insert is non-const; the copy shares the storage
  if (!set.insert(fp)) return TLX_OK;
  // A new state: check invariants here (TLC checks a state when it is added).
  for (uint32_t i = 0; i < MODEL_N_INVARIANTS; i++) {
    int r = DEV_INVARIANT(nullptr, nullptr, s1, i);
    if (r != 1) {
      set_error(r == 0 ? 2 : 1, s1, (int)i);
      return TLX_OK;
    }
  }
  unsigned long long slot = atomicAdd(g.next_n, 1ULL);
  if (slot >= g.next_cap) {
    atomicAdd(g.overflow, 1ULL);
    return TLX_OK;
  }
  uint64_t *d = g.next + slot * W;
  for (uint32_t i = 0; i < W; i++) d[i] = s1[i];
  return TLX_OK;
}

__global__ void k_init() {
  tlx_ctx cx{~0ULL};
  int r = DEV_INIT(nullptr, &cx);
  if (r < 0) {
    uint64_t z[W] = {0};
    set_error(r == TLX_UNSUPPORTED ? 3 : 1, z, -1);
  }
}

// One thread per (action, state), action-major: the 32 threads of a warp
// run the same action on 32 states, so the warp follows one action's code.
// (State-major put up to 32 different actions in one warp, run one after
// another.)
__global__ void k_expand(const uint64_t *cur, unsigned long long n, unsigned long long base) {
  unsigned long long t = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  unsigned long long total = n * MODEL_N_ACTIONS;
  for (; t < total; t += (unsigned long long)gridDim.x * blockDim.x) {
    if (*(volatile int *)g.err) return;
    unsigned long long si = t % n;
    uint32_t a = (uint32_t)(t / n);
    uint64_t s[W];
    for (uint32_t i = 0; i < W; i++) s[i] = cur[si * W + i];
    tlx_ctx cx{base + si};
    int r = DEV_ACTION(nullptr, &cx, s, a);
    if (r < 0) set_error(r == TLX_UNSUPPORTED ? 3 : 1, s, (int)a);
  }
}

// Pass 1 of --expand-probe with the model's enabledness functions: the mark
// of each (action, state) pair, without running the action.
__global__ void k_enabled(const uint64_t *cur, unsigned long long n, uint8_t *mark) {
#if defined(SPLIT_MODEL) && MODEL_HAS_ENABLED
  unsigned long long total = n * MODEL_N_ACTIONS;
  for (unsigned long long t = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; t < total;
       t += (unsigned long long)gridDim.x * blockDim.x) {
    if (*(volatile int *)g.err) return;
    unsigned long long si = t % n;
    uint32_t a = (uint32_t)(t / n);
    uint64_t s[W];
    for (uint32_t i = 0; i < W; i++) s[i] = cur[si * W + i];
    int r = dev_enabled(s, a);
    if (r < 0) {
      set_error(r == TLX_UNSUPPORTED ? 3 : 1, s, (int)a);
      return;
    }
    mark[t] = (uint8_t)(r != 0);
  }
#else
  (void)cur, (void)n, (void)mark;
#endif
}

// Pass 2 of --expand-probe: only the compacted pairs (index a * n + si).
__global__ void k_expand_pairs(const uint64_t *cur, unsigned long long n, unsigned long long base,
                               const unsigned long long *pairs, unsigned long long count) {
  for (unsigned long long t = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; t < count;
       t += (unsigned long long)gridDim.x * blockDim.x) {
    if (*(volatile int *)g.err) return;
    unsigned long long p = pairs[t];
    unsigned long long si = p % n;
    uint32_t a = (uint32_t)(p / n);
    uint64_t s[W];
    for (uint32_t i = 0; i < W; i++) s[i] = cur[si * W + i];
    tlx_ctx cx{base + si};
    int r = DEV_ACTION(nullptr, &cx, s, a);
    if (r < 0) set_error(r == TLX_UNSUPPORTED ? 3 : 1, s, (int)a);
  }
}

// Deadlock (with --deadlock): a state of the chunk none of whose (action,
// state) pairs is marked by pass 1 has no successor at all, as tlx and TLC
// define it (a stuttering or already-seen successor counts as one). Needs
// marks that are exact: the enabledness functions are checked against the
// actions by tlx (TLX_PARANOID), and the actions as probes mark what they emit.
__global__ void k_deadlock(const uint64_t *cur, unsigned long long n, unsigned long long base, const uint8_t *mark) {
  for (unsigned long long t = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; t < n;
       t += (unsigned long long)gridDim.x * blockDim.x) {
    bool any = false;
    for (uint32_t a = 0; a < MODEL_N_ACTIONS && !any; a++) any = mark[(unsigned long long)a * n + t] != 0;
    if (any) continue;
    if (atomicCAS(g.err, 0, 4) == 0) {
      for (uint32_t i = 0; i < W; i++) g.err_state[i] = cur[t * W + i];
      *g.err_info = -1;
      *g.err_from = base + t;
    }
    return;
  }
}

struct IsMarked {
  const uint8_t *mark;
  __host__ __device__ bool operator()(unsigned long long i) const { return mark[i] != 0; }
};

enum : uint8_t { DEDUP_FOUND = 0, DEDUP_NEW = 1, DEDUP_FULL = 2 };

// Phased mode: fingerprints of the candidates (the key of the dedup table:
// the full fingerprint for cuco, its low `width` bits for iceberg).
__global__ void k_fp(const uint64_t *cand, unsigned long long n, unsigned long long *fps, int width) {
  for (unsigned long long t = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; t < n;
       t += (unsigned long long)gridDim.x * blockDim.x) {
    uint64_t s[W];
    for (uint32_t i = 0; i < W; i++) s[i] = cand[t * W + i];
    uint64_t fp = canon_fp(s);
    if (width < 64) fp &= (1ULL << width) - 1;
    fps[t] = fp ? fp : 1;
  }
}

#ifdef ORBIT_GEN_HEADER
// k_fp with the generated canonicalizer that has a block barrier after each
// permutation (see gen_orbit.py), for a spec with SYMMETRY. A kernel of its
// own: with both canonicalizers in k_fp it needs 190 registers and a stack
// instead of 160 and none (one 19-word spec, sm_86). Every thread of the
// block runs the same number of rounds: a thread past the end canonicalizes
// candidate 0 and discards it.
__global__ void k_fp_sync(const uint64_t *cand, unsigned long long n, unsigned long long *fps, int width) {
  unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
  for (unsigned long long b = blockIdx.x * (unsigned long long)blockDim.x; b < n; b += stride) {
    unsigned long long t = b + threadIdx.x;
    bool live = t < n;
    uint64_t s[W], best[W];
    for (uint32_t i = 0; i < W; i++) s[i] = cand[(live ? t : 0) * W + i];
    orb_canon_gen_sync(s, best);
    if (!live) continue;
    uint64_t fp = tlx_fp_words(best, W);
    if (width < 64) fp &= (1ULL << width) - 1;
    fps[t] = fp ? fp : 1;
  }
}
#endif

__global__ void k_dedup_cuco(const unsigned long long *fps, unsigned long long n, uint8_t *res) {
  FpRef set = *g_set;
  for (unsigned long long t = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; t < n;
       t += (unsigned long long)gridDim.x * blockDim.x)
    res[t] = set.insert(fps[t]) ? DEDUP_NEW : DEDUP_FOUND;
}

#ifdef WITH_ICEBERG
__global__ void k_iceberg_res(const Result *r, unsigned long long n, uint8_t *res) {
  for (unsigned long long t = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; t < n;
       t += (unsigned long long)gridDim.x * blockDim.x)
    res[t] = r[t] == Result::PUT ? DEDUP_NEW : r[t] == Result::FOUND ? DEDUP_FOUND : DEDUP_FULL;
}
#endif

// Phased mode: new candidates are checked against every invariant and
// appended to the next level (as gpu_emit does inline). A state takes slot
// `slot` of the level (g.next_n) and is written to out + (slot - base) * W:
// out = g.next, base = 0 when the level is on the device; with the level in
// host memory, out is a device buffer that the host copies to the level at
// base after the kernel, so that no state crosses the bus one word at a time.
__global__ void k_new(const uint64_t *cand, const uint8_t *res, unsigned long long n, unsigned long long *full,
                      uint64_t *out, unsigned long long base, const unsigned long long *cand_from) {
  for (unsigned long long t = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; t < n;
       t += (unsigned long long)gridDim.x * blockDim.x) {
    if (res[t] == DEDUP_FULL) {
      atomicAdd(full, 1ULL);
      continue;
    }
    if (res[t] != DEDUP_NEW) continue;
    uint64_t s[W];
    for (uint32_t i = 0; i < W; i++) s[i] = cand[t * W + i];
    bool ok = true;
    for (uint32_t i = 0; i < MODEL_N_INVARIANTS && ok; i++) {
      int r = DEV_INVARIANT(nullptr, nullptr, s, i);
      if (r != 1) {
        if (atomicCAS(g.err, 0, r == 0 ? 2 : 1) == 0) {
          for (uint32_t k = 0; k < W; k++) g.err_state[k] = s[k];
          *g.err_info = (int)i;
          *g.err_from = cand_from[t];
        }
        ok = false;
      }
    }
    if (!ok) continue;
    unsigned long long slot = atomicAdd(g.next_n, 1ULL);
    if (slot >= g.next_cap) {
      atomicAdd(g.overflow, 1ULL);
      continue;
    }
    uint64_t *d = out + (slot - base) * W;
    for (uint32_t i = 0; i < W; i++) d[i] = s[i];
    g.next_from[slot] = cand_from[t];
  }
}

// ---------------------------------------------------------------- host side

static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static std::vector<uint64_t> read_tokens(const char *path) {
  std::vector<uint64_t> t;
  FILE *f = fopen(path, "rb");
  if (!f) {
    perror(path);
    exit(2);
  }
  uint64_t w;
  while (fread(&w, 8, 1, f) == 1) t.push_back(w);
  fclose(f);
  return t;
}

// Device memory the explorer allocated, by purpose (printed before the
// search, so that a run that fits says how much it took).
static size_t g_dev_bytes = 0;

template <typename T>
static void dev_alloc(T **p, size_t bytes, const char *what) {
  cudaError_t e = cudaMalloc((void **)p, bytes ? bytes : 8);
  if (e != cudaSuccess) {
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    fprintf(stderr,
            "out of device memory allocating %s (%zu MiB) with %zu MiB already allocated by the explorer and %zu MiB "
            "free of %zu MiB: lower --fp-capacity, --level-capacity (or --host-levels 1), --cand-capacity or "
            "--stage-states\n",
            what, bytes >> 20, g_dev_bytes >> 20, free_b >> 20, total_b >> 20);
    exit(6);
  }
  g_dev_bytes += bytes;
}

template <typename T>
static T *upload(const void *p, size_t bytes) {
  T *d = nullptr;
  CK(cudaMalloc(&d, bytes ? bytes : 8));
  if (bytes) CK(cudaMemcpy(d, p, bytes, cudaMemcpyHostToDevice));
  return d;
}

// Parse `export_tokens` and upload. Returns the plan-bytecode token count.
static OrbitDev load_orbit(const std::vector<uint64_t> &t) {
  size_t i = 0;
  OrbitDev o{};
  o.num_perms = (uint32_t)t[i++];
  o.layout_words = (uint32_t)t[i++];
  o.n_word_groups = (uint32_t)t[i++];
  o.n_plan_groups = (uint32_t)t[i++];
  if (o.layout_words != W) {
    fprintf(stderr, "orbit.bin is for %u words, the model has %u\n", o.layout_words, W);
    exit(2);
  }
  std::vector<uint32_t> wo(o.n_word_groups);
  for (auto &x : wo) x = (uint32_t)t[i++];
  o.word_offsets = upload<uint32_t>(wo.data(), wo.size() * 4);
  auto blob = [&](size_t &bytes) {
    bytes = (size_t)t[i++];
    const void *p = &t[i];
    i += (bytes + 7) / 8;
    return p;
  };
  size_t b;
  const void *p;
  p = blob(b);
  o.word_perms = upload<tlx_word_perm>(p, b);
  p = blob(b);
  o.shifts = upload<tlx_shift_op>(p, b);
  p = blob(b);
  o.lut8s = upload<tlx_byte_lut_op>(p, b);
  p = blob(b);
  o.lut8_data = (const uint8_t(*)[256])upload<uint8_t>(p, b);
  p = blob(b);
  o.wide_ops = upload<tlx_wide_atom_op>(p, b);
  p = blob(b);
  o.wide_data = upload<uint64_t>(p, b);
  // Plan groups: walk the bytecode to find each plan's start.
  std::vector<uint32_t> pg_off, pg_words, plan_pc;
  std::vector<uint64_t> code;
  std::function<void(size_t &)> skip = [&](size_t &k) {
    uint64_t kind = t[k++];
    switch (kind) {
    case 0: k += 1; break;
    case 1: { uint64_t len = t[k++]; k += len; break; }
    case 2: {
      uint64_t n = t[k++];
      for (uint64_t j = 0; j < n; j++) {
        uint64_t op = t[k++];
        if (op == 0) k += 2;
        else if (op == 1) k += 3;
        else if (op == 2) { k += 2; uint64_t l = t[k++]; k += l; }
        else if (op == 3) k += 6;
        else { k += 6; uint64_t l = t[k++]; k += l; }
      }
      break;
    }
    case 3: { k += 1; uint64_t len = t[k++]; k += len; break; }
    case 4: { uint64_t n = t[k++]; for (uint64_t j = 0; j < n; j++) { k += 2; skip(k); } break; }
    case 5: { k += 1; uint64_t n = t[k++]; for (uint64_t j = 0; j < n; j++) skip(k); break; }
    default: fprintf(stderr, "bad plan kind %lu at token %zu\n", (unsigned long)kind, k - 1); exit(2);
    }
  };
  size_t code_base = i;
  for (uint32_t gi = 0; gi < o.n_plan_groups; gi++) {
    pg_off.push_back((uint32_t)t[i++]);
    pg_words.push_back((uint32_t)t[i++]);
    for (uint32_t p2 = 0; p2 < o.num_perms; p2++) {
      plan_pc.push_back((uint32_t)(i - code_base));
      skip(i);
    }
  }
  if (i != t.size()) {
    fprintf(stderr, "orbit.bin: %zu trailing tokens\n", t.size() - i);
    exit(2);
  }
  code.assign(t.begin() + code_base, t.end());
  o.pg_off = upload<uint32_t>(pg_off.data(), pg_off.size() * 4);
  o.pg_words = upload<uint32_t>(pg_words.data(), pg_words.size() * 4);
  o.plan_pc = upload<uint32_t>(plan_pc.data(), plan_pc.size() * 4);
  o.code = upload<uint64_t>(code.data(), code.size() * 8);
  fprintf(stderr, "orbit: %u permutations, %u word groups, %u plan groups, %zu code tokens\n", o.num_perms,
          o.n_word_groups, o.n_plan_groups, code.size());
  return o;
}

int main(int argc, char **argv) {
  const char *orbit_path = argc > 1 ? argv[1] : "-";
  int dev = 0;
  unsigned long long fp_cap = 1ULL << 28, next_cap = 1ULL << 24;
  bool host_levels = false;
  int max_depth = 1 << 30;
  std::string dedup = "cuco";
  const char *trace_path = nullptr;
  int expand_probe = -1;  // -1: on in the phased modes
  bool check_deadlock = false;
  unsigned long long stage_states = 1ULL << 20;
  unsigned long long cand_cap = 1ULL << 25;
  for (int a = 2; a + 1 < argc; a += 2) {
    std::string k = argv[a];
    if (k == "--gpu") dev = atoi(argv[a + 1]);
    else if (k == "--fp-capacity") fp_cap = strtoull(argv[a + 1], nullptr, 10);
    else if (k == "--level-capacity") next_cap = strtoull(argv[a + 1], nullptr, 10);
    else if (k == "--host-levels") host_levels = atoi(argv[a + 1]) != 0;
    else if (k == "--max-depth") max_depth = atoi(argv[a + 1]);
    else if (k == "--dedup") dedup = argv[a + 1];
    else if (k == "--cand-capacity") cand_cap = strtoull(argv[a + 1], nullptr, 10);
    else if (k == "--trace") trace_path = argv[a + 1];
    else if (k == "--expand-probe") expand_probe = atoi(argv[a + 1]);
    else if (k == "--stage-states") stage_states = strtoull(argv[a + 1], nullptr, 10);
    else if (k == "--deadlock") check_deadlock = atoi(argv[a + 1]) != 0;
  }
  CK(cudaSetDevice(dev));
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, dev));
  fprintf(stderr, "device %d: %s, %zu MiB, %d SMs\n", dev, prop.name, prop.totalGlobalMem >> 20,
          prop.multiProcessorCount);
  // The generated code keeps per-call buffers on the stack.
  CK(cudaDeviceSetLimit(cudaLimitStackSize, 16384));

  auto t0 = std::chrono::steady_clock::now();
  // In iceberg mode the cuco set is not used: a minimal one keeps the code
  // paths uniform without its memory.
  size_t free_start = 0, total_b = 0;
  CK(cudaMemGetInfo(&free_start, &total_b));
  FpSet set{cuco::extent<std::size_t>{dedup == "iceberg" ? 1024 : fp_cap}, cuco::empty_key<uint64_t>{0}};
  {
    size_t free_now = 0;
    CK(cudaMemGetInfo(&free_now, &total_b));
    g_dev_bytes += free_start - free_now;  // the cuco set (and the context's first allocation)
  }
  Ctx h{};
  const bool phased = dedup != "inline";
  if (dedup != "inline" && dedup != "cuco" && dedup != "iceberg") {
    fprintf(stderr, "--dedup must be inline, cuco or iceberg\n");
    return 2;
  }
#ifdef WITH_ICEBERG
  // 64-bit rows, one cache line per bucket: 16 primary slots, 8 secondary,
  // 1/8 as many secondary buckets (the authors' recommendation). The cuco
  // set is not allocated in this mode; --fp-capacity is the number of
  // primary slots of the iceberg table instead.
  using IcebergTable = Iceberg<unsigned long long, 16, unsigned long long, 8>;
  const int ice_width = 63;
  IcebergTable *ice = nullptr;
  if (dedup == "iceberg") {
    int p_addr = 63 - __builtin_clzll(fp_cap) - 4;
    ice = new IcebergTable(ice_width, p_addr, p_addr - 3);
  }
#else
  if (dedup == "iceberg") {
    fprintf(stderr, "built without WITH_ICEBERG\n");
    return 2;
  }
#endif
  auto ref = set.ref(cuco::op::insert);
  static_assert(std::is_trivially_copyable_v<FpRef>);
  CK(cudaMemcpyToSymbol(g_set_raw, &ref, sizeof ref));
  h.use_orbit = strcmp(orbit_path, "-") != 0;
  if (h.use_orbit) h.orbit = load_orbit(read_tokens(orbit_path));
  uint64_t *buf[2];
  uint64_t *stage = nullptr;
  // States copied from host memory per chunk (--host-levels). With
  // --expand-probe a chunk holds stage_cap * actions pairs (a byte and an
  // index each): lower it to fit.
  unsigned long long stage_cap = stage_states;
  if (host_levels) {
    // Level buffers in pinned host memory, mapped into the device: a level
    // larger than the device memory left after the fingerprint set.
    for (int b = 0; b < 2; b++) {
      void *hp;
      CK(cudaHostAlloc(&hp, next_cap * W * 8, cudaHostAllocMapped));
      CK(cudaHostGetDevicePointer((void **)&buf[b], hp, 0));
    }
    dev_alloc(&stage, stage_cap * W * 8, "the level staging buffer");
  } else {
    dev_alloc(&buf[0], next_cap * W * 8, "level buffer 0");
    dev_alloc(&buf[1], next_cap * W * 8, "level buffer 1");
  }
  unsigned long long *fps = nullptr, *full_d = nullptr;
  uint8_t *dres = nullptr;
  void *ice_res = nullptr;
  if (phased) {
    dev_alloc(&h.cand, cand_cap * W * 8, "the candidate buffer");
    dev_alloc(&h.cand_from, cand_cap * 8, "the candidate parents");
    dev_alloc(&h.next_from, next_cap * 8, "the next-level parents");
    CK(cudaMalloc(&h.err_from, 8));
    CK(cudaMalloc(&h.cand_n, 8));
    dev_alloc(&fps, cand_cap * 8, "the candidate fingerprints");
    dev_alloc(&dres, cand_cap, "the candidate dedup results");
    CK(cudaMalloc(&full_d, 8));
    CK(cudaMemset(full_d, 0, 8));
#ifdef WITH_ICEBERG
    if (ice) dev_alloc(&ice_res, cand_cap * sizeof(Result), "the iceberg results");
#endif
    h.cand_cap = cand_cap;
  }
  CK(cudaMalloc(&h.next_n, 8));
  CK(cudaMalloc(&h.generated, 8));
  CK(cudaMalloc(&h.overflow, 8));
  CK(cudaMalloc(&h.err, 4));
  CK(cudaMalloc(&h.err_state, W * 8));
  CK(cudaMalloc(&h.err_info, 4));
  CK(cudaMemset(h.generated, 0, 8));
  CK(cudaMemset(h.overflow, 0, 8));
  CK(cudaMemset(h.err, 0, 4));
  h.next_cap = next_cap;
  fprintf(stderr, "fp set %llu slots (%llu MiB), level buffers 2 x %llu states (%llu MiB, %s)\n", fp_cap,
          fp_cap * 8 >> 20, next_cap, next_cap * W * 8 >> 20, host_levels ? "host" : "device");

  unsigned long long distinct = 0, generated = 0, overflow = 0, n = 0, generated_phased = 0;
  double phase_s[4] = {0, 0, 0, 0};
  double probe_s[3] = {0, 0, 0};
  // The least free device memory seen at a level boundary: other processes
  // on the card can take memory during the run.
  size_t min_free = 0;
  unsigned long long probe_pairs_total = 0, probe_enabled_total = 0, probe_cap = 0;
  uint8_t *probe_mark = nullptr;
  unsigned long long *probe_pairs = nullptr;
  if (expand_probe < 0) expand_probe = phased ? 1 : 0;
  if (expand_probe && !phased) {
    fprintf(stderr, "--expand-probe needs the phased mode\n");
    return 2;
  }
  if (check_deadlock && !expand_probe) {
    fprintf(stderr, "--deadlock needs --expand-probe 1 (deadlock is read from its marks)\n");
    return 2;
  }
  if (expand_probe) {
    // A chunk is at most stage_cap states (host levels) or a whole level.
    probe_cap = stage_states * MODEL_N_ACTIONS;
    dev_alloc(&probe_mark, probe_cap, "the pair marks (--expand-probe)");
    dev_alloc(&probe_pairs, probe_cap * 8, "the enabled pairs (--expand-probe)");
  }
  {
    size_t free_now = 0;
    CK(cudaMemGetInfo(&free_now, &total_b));
    fprintf(stderr, "device memory: %zu MiB allocated by the explorer, %zu MiB free of %zu MiB\n", g_dev_bytes >> 20,
            free_now >> 20, total_b >> 20);
    printf("device memory: %zu MiB allocated, %zu MiB free of %zu MiB\n", g_dev_bytes >> 20, free_now >> 20,
           total_b >> 20);
    min_free = free_now;
  }
  int depth = 0, err = 0;
  int cur = 0;
  int threads = 128, blocks = prop.multiProcessorCount * 16;
  // Phased mode: fingerprint, deduplicate and queue the `c` candidates in
  // h.cand (the next level is h.next, set by the caller).
  auto process_candidates = [&](unsigned long long c) {
    double p1 = now_s();
#ifdef ORBIT_GEN_HEADER
    if (h.use_orbit)
      k_fp_sync<<<blocks, threads>>>(h.cand, c, fps, dedup == "iceberg" ? 63 : 64);
    else
#endif
      k_fp<<<blocks, threads>>>(h.cand, c, fps, dedup == "iceberg" ? 63 : 64);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    double p2 = now_s();
    if (dedup == "cuco") {
      k_dedup_cuco<<<blocks, threads>>>(fps, c, dres);
    }
#ifdef WITH_ICEBERG
    else {
      ice->find_or_put(fps, fps + c, (Result *)ice_res, false);
      k_iceberg_res<<<blocks, threads>>>((const Result *)ice_res, c, dres);
    }
#endif
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    double p3 = now_s();
    if (!stage) {
      k_new<<<blocks, threads>>>(h.cand, dres, c, full_d, h.next, 0, h.cand_from);
      CK(cudaGetLastError());
      CK(cudaDeviceSynchronize());
    } else {
      // Level in host memory: the new states of at most stage_cap candidates
      // at a time go to `stage` (free once the chunk is expanded), then one
      // copy appends them to the level.
      for (unsigned long long i = 0; i < c; i += stage_cap) {
        unsigned long long k = c - i < stage_cap ? c - i : stage_cap, base, end;
        CK(cudaMemcpy(&base, h.next_n, 8, cudaMemcpyDeviceToHost));
        k_new<<<blocks, threads>>>(h.cand + i * W, dres + i, k, full_d, stage, base, h.cand_from + i);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(&end, h.next_n, 8, cudaMemcpyDeviceToHost));
        if (end > next_cap) end = next_cap;  // the rest overflowed: counted in h.overflow
        if (end > base) CK(cudaMemcpy(h.next + base * W, stage, (end - base) * W * 8, cudaMemcpyDefault));
      }
    }
    double p4 = now_s();
    phase_s[1] += p2 - p1;
    phase_s[2] += p3 - p2;
    phase_s[3] += p4 - p3;
    generated_phased += c;
  };
  // Init: initial states go to buf[0] (TLC, and tlx -tlc, count them as
  // generated too). In phased mode they pass the same dedup table as
  // successors, so that an initial state reached again is not new.
  h.next = buf[0];
  h.mode = phased ? 2 : 0;
  CK(cudaMemset(h.next_n, 0, 8));
  if (phased) CK(cudaMemset(h.cand_n, 0, 8));
  CK(cudaMemcpyToSymbol(g, &h, sizeof h));
  k_init<<<1, 1>>>();
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  if (phased) {
    unsigned long long c;
    CK(cudaMemcpy(&c, h.cand_n, 8, cudaMemcpyDeviceToHost));
    if (c > cand_cap) {
      fprintf(stderr, "more than %llu initial states: raise --cand-capacity\n", cand_cap);
      return 4;
    }
    process_candidates(c);
  }
  CK(cudaMemcpy(&n, h.next_n, 8, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(&err, h.err, 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(&generated, h.generated, 8, cudaMemcpyDeviceToHost));
  generated += generated_phased;
  distinct = n;
  if (n) depth = 1;
  // With --trace, every level is kept on the host: its states (W words
  // each) and their from records (parent index << 16 | action), level d at
  // index d-1. A violation is then walked back without re-running the
  // search; the cost is (8W + 8) bytes of host memory per distinct state.
  std::vector<std::vector<uint64_t>> state_log;
  std::vector<std::vector<unsigned long long>> from_log;
  auto keep_level = [&](const uint64_t *states, unsigned long long count) {
    if (!trace_path || !phased) return;
    count = count < next_cap ? count : next_cap;
    std::vector<unsigned long long> f(count);
    std::vector<uint64_t> st(count * W);
    if (count) {
      CK(cudaMemcpy(f.data(), h.next_from, count * 8, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(st.data(), states, count * W * 8, cudaMemcpyDefault));
    }
    from_log.push_back(std::move(f));
    state_log.push_back(std::move(st));
  };
  if (trace_path && !phased) {
    fprintf(stderr, "--trace needs --dedup cuco or iceberg\n");
    return 2;
  }
  if (!err) keep_level(buf[0], n);
  while (n > 0 && !err && depth < max_depth) {
    if (n > next_cap) n = next_cap;
    h.next = buf[cur ^ 1];
    CK(cudaMemset(h.next_n, 0, 8));
    CK(cudaMemcpyToSymbol(g, &h, sizeof h));
    if (phased) {
      // States per chunk: at most cand_cap successors fit, and a chunk
      // whose candidates overflow is split in half and redone.
      // Chunks of at most stage_states states also when levels are on the
      // device: the pair buffers of --expand-probe are sized for one chunk.
      unsigned long long per = stage ? stage_cap : (expand_probe && stage_states < n ? stage_states : n);
      for (unsigned long long off = 0; off < n && !err;) {
        unsigned long long m = n - off < per ? n - off : per;
        const uint64_t *src = buf[cur] + off * W;
        if (stage) {
          CK(cudaMemcpy(stage, src, m * W * 8, cudaMemcpyDefault));
          src = stage;
        }
        double p0 = now_s();
        CK(cudaMemset(h.cand_n, 0, 8));
        if (expand_probe) {
          // Pass 1: marks only. Pass 2: the marked pairs, emitting.
          unsigned long long pairs_n = m * MODEL_N_ACTIONS;
          if (pairs_n > probe_cap) {
            fprintf(stderr, "internal: %llu pairs in a chunk, buffers for %llu\n", pairs_n, probe_cap);
            return 5;
          }
          CK(cudaMemset(probe_mark, 0, pairs_n));
          h.mode = 3;
          h.mark = probe_mark;
          h.mark_base = off;
          h.mark_n = m;
          CK(cudaMemcpyToSymbol(g, &h, sizeof h));
#if defined(SPLIT_MODEL) && MODEL_HAS_ENABLED
          k_enabled<<<blocks, threads>>>(src, m, probe_mark);
#else
          k_expand<<<blocks, threads>>>(src, m, off);
#endif
          CK(cudaGetLastError());
          CK(cudaDeviceSynchronize());
          if (check_deadlock) {
            k_deadlock<<<blocks, threads>>>(src, m, off, probe_mark);
            CK(cudaGetLastError());
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(&err, h.err, 4, cudaMemcpyDeviceToHost));
            if (err) break;
          }
          double q1 = now_s();
          unsigned long long *end = thrust::copy_if(thrust::device, thrust::counting_iterator<unsigned long long>(0),
                                                    thrust::counting_iterator<unsigned long long>(pairs_n),
                                                    probe_pairs, IsMarked{probe_mark});
          unsigned long long enabled = end - probe_pairs;
          double q2 = now_s();
          h.mode = 2;
          CK(cudaMemcpyToSymbol(g, &h, sizeof h));
          k_expand_pairs<<<blocks, threads>>>(src, m, off, probe_pairs, enabled);
          CK(cudaGetLastError());
          CK(cudaDeviceSynchronize());
          double q3 = now_s();
          probe_s[0] += q1 - p0;
          probe_s[1] += q2 - q1;
          probe_s[2] += q3 - q2;
          probe_pairs_total += pairs_n;
          probe_enabled_total += enabled;
        } else {
          CK(cudaMemcpyToSymbol(g, &h, sizeof h));
          k_expand<<<blocks, threads>>>(src, m, off);
          CK(cudaGetLastError());
          CK(cudaDeviceSynchronize());
        }
        unsigned long long c;
        CK(cudaMemcpy(&c, h.cand_n, 8, cudaMemcpyDeviceToHost));
        if (c > cand_cap) {
          if (m == 1) {
            fprintf(stderr, "one state has more than %llu successors: raise --cand-capacity\n", cand_cap);
            return 4;
          }
          per = m / 2;
          continue;
        }
        phase_s[0] += now_s() - p0;
        process_candidates(c);
        CK(cudaMemcpy(&err, h.err, 4, cudaMemcpyDeviceToHost));
        off += m;
      }
      unsigned long long full;
      CK(cudaMemcpy(&full, full_d, 8, cudaMemcpyDeviceToHost));
      if (full) {
        fprintf(stderr, "iceberg table full (%llu keys): rerun with a larger --fp-capacity\n", full);
        return 4;
      }
    } else if (stage) {
      for (unsigned long long off = 0; off < n && !err; off += stage_cap) {
        unsigned long long m = n - off < stage_cap ? n - off : stage_cap;
        CK(cudaMemcpy(stage, buf[cur] + off * W, m * W * 8, cudaMemcpyDefault));
        k_expand<<<blocks, threads>>>(stage, m, off);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(&err, h.err, 4, cudaMemcpyDeviceToHost));
      }
    } else {
      k_expand<<<blocks, threads>>>(buf[cur], n, 0);
      CK(cudaGetLastError());
      CK(cudaDeviceSynchronize());
    }
    unsigned long long nn;
    CK(cudaMemcpy(&nn, h.next_n, 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&err, h.err, 4, cudaMemcpyDeviceToHost));
    // Inline mode counts in h.generated (Init included); phased mode
    // counts candidates on the host. The two are added, never mixed.
    CK(cudaMemcpy(&generated, h.generated, 8, cudaMemcpyDeviceToHost));
    generated += generated_phased;
    CK(cudaMemcpy(&overflow, h.overflow, 8, cudaMemcpyDeviceToHost));
    distinct += nn;
    if (nn) depth++;
    {
      size_t free_now = 0, total_now = 0;
      if (cudaMemGetInfo(&free_now, &total_now) == cudaSuccess && free_now < min_free) min_free = free_now;
    }
    // The level of the iteration that found a violation is not kept: the
    // violating state's parent is then in the last kept level.
    if (!err) keep_level(buf[cur ^ 1], nn);
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "level %d: %llu new, %llu distinct, %llu generated, %.1fs\n", depth, nn, distinct, generated, el);
    if (overflow) {
      fprintf(stderr, "level buffer overflow (%llu states lost): rerun with a larger --level-capacity\n", overflow);
      return 4;
    }
    if (distinct > fp_cap / 2) {
      fprintf(stderr, "fp set above half full (%llu of %llu): rerun with a larger --fp-capacity\n", distinct, fp_cap);
      return 4;
    }
    n = nn;
    cur ^= 1;
  }
  double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (err) {
    uint64_t s[W];
    int info;
    CK(cudaMemcpy(s, h.err_state, W * 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&info, h.err_info, 4, cudaMemcpyDeviceToHost));
    if (err == 2) printf("Invariant %s is violated.\n", model_invariant_names[info]);
    else if (err == 4) printf("Deadlock reached.\n");
    else printf("Error %d (%s %d).\n", err, err == 3 ? "unsupported in" : "runtime error in", info);
    printf("state:");
    for (uint32_t i = 0; i < W; i++) printf(" %016llx", (unsigned long long)s[i]);
    printf("\n");
    if (trace_path && (err == 2 || err == 4)) {
      // The violating state is a candidate of the level being built: its
      // parent is in the last kept level. A deadlocked state is a state of
      // the last kept level itself (at index err_from): its own from record
      // is there, and its parent one level up. Walk the parents back to
      // depth 1.
      unsigned long long from;
      CK(cudaMemcpy(&from, h.err_from, 8, cudaMemcpyDeviceToHost));
      size_t top = state_log.size();
      const uint64_t *last = s;
      if (err == 4) {
        unsigned long long idx = from;
        if (top == 0 || idx >= from_log[top - 1].size()) {
          fprintf(stderr, "trace: deadlocked state %llu outside the last level\n", idx);
          return 5;
        }
        top--;
        last = &state_log[top][idx * W];
        from = from_log[top][idx];
      }
      struct Step {
        const uint64_t *words;
        unsigned action;  // 0xffff: initial state
      };
      // A step's action is the one that produced that state: its own from
      // record (for the violating state, err_from).
      std::vector<Step> chain;
      // An initial state (from == ~0) has no parent: the trace is the state.
      chain.push_back({last, from == ~0ULL ? 0xffffu : (unsigned)(from & 0xffff)});
      unsigned long long parent = from >> 16;
      for (size_t d = from == ~0ULL ? 0 : top; d > 0; d--) {
        const auto &lvl = state_log[d - 1];
        const auto &fr = from_log[d - 1];
        if (parent >= fr.size()) {
          fprintf(stderr, "trace: parent %llu outside level %zu (%zu states)\n", parent, d, fr.size());
          return 5;
        }
        chain.push_back({&lvl[parent * W], (unsigned)(fr[parent] & 0xffff)});
        parent = fr[parent] >> 16;
      }
      if (chain.back().action != 0xffff) {
        fprintf(stderr, "trace: the chain does not end in an initial state\n");
        return 5;
      }
      FILE *tf = fopen(trace_path, "w");
      if (!tf) {
        perror(trace_path);
        return 5;
      }
      if (err == 2)
        fprintf(tf, "# tlx-gpu trace v1: words %u, invariant %s\n", W, model_invariant_names[info]);
      else
        fprintf(tf, "# tlx-gpu trace v1: words %u, deadlock\n", W);
      for (size_t k = chain.size(); k > 0; k--) {
        const Step &st = chain[k - 1];
        if (st.action == 0xffff)
          fprintf(tf, "%zu init -", chain.size() - k + 1);
        else
          fprintf(tf, "%zu %u %s", chain.size() - k + 1, st.action, model_action_names[st.action]);
        for (uint32_t i = 0; i < W; i++) fprintf(tf, " %016llx", (unsigned long long)st.words[i]);
        fprintf(tf, "\n");
      }
      fclose(tf);
      printf("Trace of %zu states written to %s\n", chain.size(), trace_path);
    }
  } else {
    printf("Model checking completed. No error has been found.\n");
  }
  printf("%llu states generated, %llu distinct states found, 0 states left on queue.\n", generated, distinct);
  printf("The depth of the complete state graph search is %d.\n", depth);
  printf("GPU wall %.1fs\n", el);
  printf("device memory: least free during the run %zu MiB\n", min_free >> 20);
  if (phased)
    printf("phases (%s): expand %.1fs, fingerprint %.1fs, dedup %.1fs, new %.1fs\n", dedup.c_str(), phase_s[0],
           phase_s[1], phase_s[2], phase_s[3]);
  if (expand_probe)
  {
#if defined(SPLIT_MODEL) && MODEL_HAS_ENABLED
    const char *how = "enabledness functions";
#else
    const char *how = "actions as probes";
#endif
    printf("expand probe: pass 1 (all %llu pairs, %s) %.1fs, compaction %.1fs, pass 2 (%llu enabled pairs, %.1f%%) %.1fs\n",
           probe_pairs_total, how, probe_s[0], probe_s[1], probe_enabled_total,
           100.0 * probe_enabled_total / (probe_pairs_total ? probe_pairs_total : 1), probe_s[2]);
  }
  // tlx's exit codes: 11 deadlock, 12 invariant violated (and other errors).
  return err == 4 ? 11 : err ? 12 : 0;
}
