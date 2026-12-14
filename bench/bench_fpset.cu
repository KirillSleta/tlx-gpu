// Fingerprint-set benchmark: the same stream of 64-bit state fingerprints,
// with duplicates in the ratio of a model-checking run, inserted into
//   - cuco::static_set (what explore.cu uses: one thread per key, linear
//     probing, 64-bit keys), and
//   - the compact parallel iceberg table of Hegeman, Woltgens, Wijs and
//     Laarman (Euro-Par 2024), batch find-or-put, with 32-bit slots (compact:
//     keys narrower than 64 bits) and 64-bit slots (full width).
// Each table reports throughput (find-or-puts per second), the number of
// keys it reported as new, FULL results, and its memory. The new-key count
// of every table must equal the exact distinct count of the stream it was
// given (keys masked to the table's key width).
//
// Build: nvcc -arch=sm_86 -O3 -std=c++20 --expt-relaxed-constexpr
//          -I<cuco>/include -I<cpht>/include bench_fpset.cu -o bench_fpset
// Run:   bench_fpset <log2 distinct> <ops per distinct> [gpu]
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <chrono>
#include <cuco/static_set.cuh>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

#include "iceberg.cuh"

#define CK(x)                                                                                    \
  do {                                                                                           \
    cudaError_t e_ = (x);                                                                        \
    if (e_ != cudaSuccess) {                                                                     \
      fprintf(stderr, "CUDA %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
      exit(3);                                                                                   \
    }                                                                                            \
  } while (0)

__host__ __device__ static inline uint64_t mix64(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

// Chunk `c` of the stream: key j is the fingerprint of one of `distinct`
// states, drawn pseudo-randomly, masked to `width` bits; 0 maps to 1 as in
// tlx (0 is the empty slot of both tables).
__global__ void k_gen(uint64_t *out, uint64_t n, uint64_t base, uint64_t distinct, int width) {
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
    uint64_t state = mix64(base + i + 0x9e3779b97f4a7c15ULL) % distinct;
    uint64_t fp = mix64(state ^ 0x5bd1e995ULL);
    if (width < 64) fp &= (1ULL << width) - 1;
    out[i] = fp ? fp : 1;
  }
}

struct IdHash {
  __host__ __device__ uint64_t operator()(uint64_t k) const { return k; }
};
using FpSet = cuco::static_set<uint64_t, cuco::extent<std::size_t>, cuda::thread_scope_device,
                               cuda::std::equal_to<uint64_t>, cuco::linear_probing<1, IdHash>>;

template <class Ref>
__global__ void k_cuco(Ref set, const uint64_t *keys, uint64_t n, unsigned long long *added) {
  unsigned long long local = 0;
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
    if (set.insert(keys[i])) local++;
  }
  if (local) atomicAdd(added, local);
}

__global__ void k_count(const Result *r, uint64_t n, unsigned long long *put, unsigned long long *full) {
  unsigned long long p = 0, f = 0;
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
    p += r[i] == Result::PUT;
    f += r[i] == Result::FULL;
  }
  if (p) atomicAdd(put, p);
  if (f) atomicAdd(full, f);
}

static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Exact number of distinct keys in the whole stream (masked to `width`).
static uint64_t exact_distinct(uint64_t ops, uint64_t chunk, uint64_t distinct, int width, uint64_t *buf) {
  thrust::device_vector<uint64_t> acc;
  for (uint64_t off = 0; off < ops; off += chunk) {
    uint64_t m = ops - off < chunk ? ops - off : chunk;
    k_gen<<<1024, 256>>>(buf, m, off, distinct, width);
    CK(cudaDeviceSynchronize());
    thrust::device_vector<uint64_t> v(buf, buf + m);
    thrust::sort(v.begin(), v.end());
    v.erase(thrust::unique(v.begin(), v.end()), v.end());
    size_t old = acc.size();
    acc.resize(old + v.size());
    thrust::copy(v.begin(), v.end(), acc.begin() + old);
    thrust::sort(acc.begin(), acc.end());
    acc.erase(thrust::unique(acc.begin(), acc.end()), acc.end());
  }
  return acc.size();
}

struct Row {
  const char *name;
  int width;
  double seconds;
  unsigned long long added, full;
  uint64_t exact;
  size_t bytes;
};

static void print(const Row &r, uint64_t ops) {
  printf("%-18s key %2d bits  %7.1f MiB  %7.3f s  %7.1f M ops/s  new %llu  exact %llu  full %llu  %s\n", r.name,
         r.width, r.bytes / 1048576.0, r.seconds, ops / r.seconds / 1e6, r.added, (unsigned long long)r.exact, r.full,
         (r.added == r.exact && r.full == 0) ? "OK" : "MISMATCH");
}

template <class Table>
static Row run_iceberg(const char *name, int width, uint8_t p_addr, uint8_t s_addr, size_t bytes, uint64_t ops,
                       uint64_t chunk, uint64_t distinct, uint64_t *buf, Result *res, unsigned long long *ctr,
                       uint64_t exact) {
  Table table(width, p_addr, s_addr);
  CK(cudaDeviceSynchronize());
  double t = 0;
  CK(cudaMemset(ctr, 0, 16));
  for (uint64_t off = 0; off < ops; off += chunk) {
    uint64_t m = ops - off < chunk ? ops - off : chunk;
    k_gen<<<1024, 256>>>(buf, m, off, distinct, width);
    CK(cudaDeviceSynchronize());
    double t0 = now();
    table.find_or_put(buf, buf + m, res, true);
    t += now() - t0;
    k_count<<<1024, 256>>>(res, m, ctr, ctr + 1);
  }
  unsigned long long c[2];
  CK(cudaMemcpy(c, ctr, 16, cudaMemcpyDeviceToHost));
  return {name, width, t, c[0], c[1], exact, bytes};
}

int main(int argc, char **argv) {
  int log_d = argc > 1 ? atoi(argv[1]) : 24;
  int ratio = argc > 2 ? atoi(argv[2]) : 10;
  int dev = argc > 3 ? atoi(argv[3]) : 0;
  CK(cudaSetDevice(dev));
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, dev));
  uint64_t distinct = 1ULL << log_d, ops = distinct * ratio, chunk = 1ULL << 25;
  printf("device %d %s; %llu distinct states, %llu find-or-puts (%d per state), chunks of %llu\n", dev, prop.name,
         (unsigned long long)distinct, (unsigned long long)ops, ratio, (unsigned long long)chunk);

  uint64_t *buf;
  Result *res;
  unsigned long long *ctr;
  CK(cudaMalloc(&buf, chunk * 8));
  CK(cudaMalloc(&res, chunk * sizeof(Result)));
  CK(cudaMalloc(&ctr, 16));

  // Same slot budget for every table: 2^(log_d+1) slots in the primary level
  // (load ~0.5, as explore.cu keeps its set at most half full); iceberg adds
  // a secondary level of 1/8 the slots with half the bucket size.
  uint8_t slots_log = log_d + 1;
  uint8_t p32 = slots_log - 5, s32 = slots_log - 3 - 4;
  int w32 = std::min(31 + p32, 30 + s32);
  // Exact distinct counts first, while no table holds device memory.
  uint64_t ex64 = exact_distinct(ops, chunk, distinct, 64, buf);
  uint64_t ex63 = exact_distinct(ops, chunk, distinct, 63, buf);
  uint64_t ex32 = exact_distinct(ops, chunk, distinct, w32, buf);
  {
    uint64_t cap = 1ULL << slots_log;
    FpSet set{cuco::extent<std::size_t>{cap}, cuco::empty_key<uint64_t>{0}};
    auto ref = set.ref(cuco::op::insert);
    double t = 0;
    CK(cudaMemset(ctr, 0, 16));
    for (uint64_t off = 0; off < ops; off += chunk) {
      uint64_t m = ops - off < chunk ? ops - off : chunk;
      k_gen<<<1024, 256>>>(buf, m, off, distinct, 64);
      CK(cudaDeviceSynchronize());
      double t0 = now();
      k_cuco<<<prop.multiProcessorCount * 16, 256>>>(ref, buf, m, ctr);
      CK(cudaDeviceSynchronize());
      t += now() - t0;
    }
    unsigned long long added;
    CK(cudaMemcpy(&added, ctr, 8, cudaMemcpyDeviceToHost));
    print({"cuco static_set", 64, t, added, 0, ex64, cap * 8}, ops);
  }
  // Compact: 32-bit rows. Primary buckets of 32 slots, secondary of 16, so
  // the key width is bounded by the remainder that fits a row:
  // primary 31 + p_addr bits, secondary 30 + s_addr bits.
  {
    size_t bytes = ((1ULL << p32) * 32 + (1ULL << s32) * 16) * 4;
    print(run_iceberg<Iceberg<uint32_t, 32, uint32_t, 16>>("iceberg 32-bit", w32, p32, s32, bytes, ops, chunk, distinct,
                                                             buf, res, ctr, ex32),
          ops);
  }
  // Full width: 64-bit rows, buckets of 16 / 8 slots (one cache line), keys of 63 bits.
  {
    uint8_t p_addr = slots_log - 4, s_addr = slots_log - 3 - 3;
    size_t bytes = ((1ULL << p_addr) * 16 + (1ULL << s_addr) * 8) * 8;
    print(run_iceberg<Iceberg<unsigned long long, 16, unsigned long long, 8>>("iceberg 64-bit", 63, p_addr, s_addr, bytes,
                                                                             ops, chunk, distinct, buf, res, ctr, ex63),
          ops);
  }
  return 0;
}
