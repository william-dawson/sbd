/**
@file sbd/chemistry/tpb/mult_gather_thrust.h
@brief Bra-driven gather kernels for the TPB Hamiltonian multiply (Thrust/CUDA, enabled with SBD_USE_GATHER_MULT)

One thread owns one bra determinant (ia, ib) of a task's bra block and gathers over the alpha and
beta excitations into it, so the result needs no atomics and no determinant array. The matrix
element is assembled from per-excitation tables instead of being re-derived from the bit strings:

  alpha-beta   sign * (a_out a_in | b_out b_in)
               sign = sigma_a * sigma_b * (-1)^(eps(bra) + eps(ket))
  single       sign * (F[e] + NB[pair][other-spin string])
  double       sign * V[e]   (V carries the excitation's own sign)

The sign factorizations reproduce SBD's interleaved-layout parity() and TwoExcite() exactly.

TpbGather::build() verifies what the tables assume; when a check fails the path switches itself off
and the kernels in mult_thrust.h run unchanged. Supported: real integrals, spin-symmetric or, in a
-D_UHF build, spin-dependent; at most 62 orbitals, one electron count per string set, strings in
SBD's bit layout, fewer than 2^31 strings per set.
*/
#ifndef SBD_CHEMISTRY_TPB_MULT_GATHER_THRUST_H
#define SBD_CHEMISTRY_TPB_MULT_GATHER_THRUST_H

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

namespace sbd {

// Host bit helpers (nvc++ 26.3 ICEs on __builtin_popcountll in this code).
static inline int gather_popc(uint64_t v) {
  v = v - ((v >> 1) & 0x5555555555555555ULL);
  v = (v & 0x3333333333333333ULL) + ((v >> 2) & 0x3333333333333333ULL);
  v = (v + (v >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
  return int((v * 0x0101010101010101ULL) >> 56);
}
static inline int gather_ctz(uint64_t v) { return gather_popc((v & (~v + 1)) - 1); }

__host__ __device__ inline double gather_pk(const double *pk, size_t ij, size_t kl) {
  const size_t hi = ij > kl ? ij : kl, lo = ij > kl ? kl : ij;
  return pk[hi * (hi + 1) / 2 + lo];
}
// (p, q), p >= q, of a pair index
__host__ __device__ inline void gather_unpair(size_t pq, int &p, int &q) {
  size_t a = 0;
  while ((a + 1) * (a + 2) / 2 <= pq) ++a;
  p = int(a);
  q = int(pq - a * (a + 1) / 2);
}

// Parity of a 64-bit mask. nvc++ turns __popcll(m) & 1 into a long xor fold; one POPC of lo ^ hi is shorter.
__device__ __forceinline__ uint32_t gather_parity(uint64_t m) {
  uint32_t r;
  asm("popc.b32 %0, %1;" : "=r"(r) : "r"(uint32_t(m) ^ uint32_t(m >> 32)));
  return r & 1u;
}

// bra block [bA0,bA1) x [bB0,bB1), ket block [kA0,kA1) x [kB0,kB1) of one task
struct GatherRange {
  uint32_t bA0, bA1, bB0, bB1, kA0, kA1, kB0, kB1;
};

// ---- gather kernels ---------------------------------------------------------------------------
// Flat parameter lists and no templates: nvc++ 26.3 hits internal compiler errors on a templated
// kernel taking a nested struct by value.
__device__ inline uint32_t gather_lower_nb(const uint2 *p, uint32_t lo, uint32_t hi, uint32_t k) {
  while (lo < hi) {
    const uint32_t m = (lo + hi) >> 1;
    if (p[m].x < k) lo = m + 1; else hi = m;
  }
  return lo;
}
__device__ inline uint32_t gather_lower_u32(const uint32_t *p, uint32_t lo, uint32_t hi, uint32_t k) {
  while (lo < hi) {
    const uint32_t m = (lo + hi) >> 1;
    if (p[m] < k) lo = m + 1; else hi = m;
  }
  return lo;
}

// Launch geometry, same convention as SBD_TPB_BLOCK_SIZE / SBD_TPB_MIN_BLOCKS_PER_SM in mult_thrust.h.
// The alpha-beta kernel carries __launch_bounds__ because the compiler's own register allocation is poor for it.
//   SBD_GATHER_TILE_BLOCK_SIZE / _MIN_BLOCKS_PER_SM  alpha-beta kernel
//   SBD_GATHER_BLOCK_SIZE                            single and double excitation kernels
//   SBD_GATHER_TILE_ROWS                             bras per thread in the alpha-beta kernel
//   SBD_GATHER_XB                                    alpha neighbours per staging round (1 or 2)
#ifndef SBD_GATHER_TILE_BLOCK_SIZE
  #define SBD_GATHER_TILE_BLOCK_SIZE 512
#endif
#ifndef SBD_GATHER_TILE_MIN_BLOCKS_PER_SM
  #define SBD_GATHER_TILE_MIN_BLOCKS_PER_SM 2
#endif
#ifndef SBD_GATHER_BLOCK_SIZE
  #define SBD_GATHER_BLOCK_SIZE 128
#endif
#ifndef SBD_GATHER_XB
  #define SBD_GATHER_XB 2
#endif
#ifndef SBD_GATHER_TILE_ROWS
  #define SBD_GATHER_TILE_ROWS 8
#endif
static_assert(SBD_GATHER_TILE_BLOCK_SIZE % 32 == 0 && SBD_GATHER_TILE_BLOCK_SIZE <= 1024,
              "SBD_GATHER_TILE_BLOCK_SIZE must be a multiple of 32 up to 1024");
static_assert(SBD_GATHER_BLOCK_SIZE % 32 == 0 && SBD_GATHER_BLOCK_SIZE <= 1024,
              "SBD_GATHER_BLOCK_SIZE must be a multiple of 32 up to 1024");
static_assert(SBD_GATHER_TILE_MIN_BLOCKS_PER_SM >= 1,
              "minimum blocks per SM must be at least 1");
static_assert(SBD_GATHER_TILE_ROWS >= 1, "SBD_GATHER_TILE_ROWS must be positive");

#define SBD_GATHER_PARAMS                                                                        \
  size_t first, size_t count, const uint64_t *list, uint32_t bA0, uint32_t bA1, uint32_t bB0,       \
      uint32_t bB1, uint32_t kA0, uint32_t kA1, uint32_t kB0, uint32_t kB1, size_t blkB, double rcpB, \
      size_t kS, const double *T, double *Wb

// Bra of this thread: from the support list, or decoded from the dense block index.
#define SBD_GATHER_DECODE                                                                               \
  size_t g = size_t(blockIdx.x) * blockDim.x + threadIdx.x;                                         \
  if (g >= count) return;                                                                           \
  g += first;                                                                                       \
  uint32_t ia, ib;                                                                                  \
  if (list) {                                                                                       \
    const uint64_t e_ = list[g];                                                                    \
    ia = uint32_t(e_ >> 32);                                                                        \
    ib = uint32_t(e_);                                                                              \
    if (ia < bA0 || ia >= bA1 || ib < bB0 || ib >= bB1) return;                                     \
  } else {                                                                                          \
    size_t q_ = size_t(double(g) * rcpB);                                                           \
    long long rr_ = static_cast<long long>(g - q_ * blkB);                                          \
    if (rr_ < 0) { --q_; rr_ += static_cast<long long>(blkB); }                                     \
    else if (static_cast<size_t>(rr_) >= blkB) { ++q_; rr_ -= static_cast<long long>(blkB); }       \
    ia = bA0 + uint32_t(q_);                                                                        \
    ib = bB0 + uint32_t(rr_);                                                                       \
  }                                                                                                 \
  double acc = 0.0;

#define SBD_GATHER_STORE if (acc != 0.0) Wb[size_t(ia - bA0) * blkB + (ib - bB0)] += acc;

// single alpha: own = alpha set, other-spin string = beta string ib
__global__ void gather_sa_kernel(SBD_GATHER_PARAMS, size_t nA, const uint32_t *offA, const uint2 *nbA,
                                 const double *FA, const uint64_t *RsA, size_t nB, const uint64_t *Sb,
                                 const double *NBb) {
  SBD_GATHER_DECODE
  if (ib < kB0 || ib >= kB1) return;
  uint32_t x0 = offA[ia], x1 = offA[ia + 1];
  if (kA0 != 0 || kA1 < nA) { x0 = gather_lower_nb(nbA, x0, x1, kA0); x1 = gather_lower_nb(nbA, x0, x1, kA1); }
  const uint64_t So = Sb[ib];
  for (uint32_t e = x0; e < x1; ++e) {
    const uint2 en = nbA[e];
    const double tv = T[size_t(en.x - kA0) * kS + (ib - kB0)];
    if (tv == 0.0) continue;
    const double val = FA[e] + NBb[size_t(en.y & 0x7fffffffu) * nB + ib];
    const uint32_t sg = (en.y >> 31) ^ gather_parity(So & RsA[e]);
    acc += sg ? -val * tv : val * tv;
  }
  SBD_GATHER_STORE
}

__global__ void gather_da_kernel(SBD_GATHER_PARAMS, size_t nA, const uint32_t *doffA, const uint32_t *dketA,
                                 const double *VA, const uint64_t *dRaA,
                                 const uint64_t *Sb) {
  SBD_GATHER_DECODE
  if (ib < kB0 || ib >= kB1) return;
  uint32_t x0 = doffA[ia], x1 = doffA[ia + 1];
  if (kA0 != 0 || kA1 < nA) { x0 = gather_lower_u32(dketA, x0, x1, kA0); x1 = gather_lower_u32(dketA, x0, x1, kA1); }
  const uint64_t So = Sb[ib];
  for (uint32_t e = x0; e < x1; ++e) {
    const double tv = T[size_t(dketA[e] - kA0) * kS + (ib - kB0)];
    if (tv == 0.0) continue;
    const uint32_t sg = gather_parity(So & dRaA[e]);   // the excitation's own sign is folded into VA
    acc += sg ? -VA[e] * tv : VA[e] * tv;
  }
  SBD_GATHER_STORE
}


// ---- beta terms and the shared-memory alpha-beta tile ------------------------------------------
// Beta terms run ib-major on a transposed copy of T, so a warp shares one beta list and the T read is
// coalesced along ia (the alpha terms already behave that way).
#define SBD_GATHER_PARAMS_T                                                                              \
  size_t first, size_t count, const uint64_t *list, uint32_t bA0, uint32_t bA1, uint32_t bB0,       \
      uint32_t bB1, uint32_t kA0, uint32_t kA1, uint32_t kB0, uint32_t kB1, size_t blkA, size_t blkB, \
      double rcpA, size_t kAs, const double *Tt, double *Wb

#define SBD_GATHER_DECODE_T                                                                             \
  size_t g = size_t(blockIdx.x) * blockDim.x + threadIdx.x;                                         \
  if (g >= count) return;                                                                           \
  g += first;                                                                                       \
  uint32_t ia, ib;                                                                                  \
  if (list) {                                                                                       \
    const uint64_t e_ = list[g];                                                                    \
    ib = uint32_t(e_ >> 32);                                                                        \
    ia = uint32_t(e_);                                                                              \
    if (ia < bA0 || ia >= bA1 || ib < bB0 || ib >= bB1) return;                                     \
  } else {                                                                                          \
    size_t q_ = size_t(double(g) * rcpA);                                                           \
    long long rr_ = static_cast<long long>(g - q_ * blkA);                                          \
    if (rr_ < 0) { --q_; rr_ += static_cast<long long>(blkA); }                                     \
    else if (static_cast<size_t>(rr_) >= blkA) { ++q_; rr_ -= static_cast<long long>(blkA); }       \
    ib = bB0 + uint32_t(q_);                                                                        \
    ia = bA0 + uint32_t(rr_);                                                                       \
  }                                                                                                 \
  double acc = 0.0;

__global__ void gather_transpose_kernel(const double *T, double *Tt, size_t rows, size_t cols) {
  __shared__ double tile[32][33];
  size_t x = size_t(blockIdx.x) * 32 + threadIdx.x, y = size_t(blockIdx.y) * 32 + threadIdx.y;
  for (int j = 0; j < 32; j += 8)
    if (x < cols && y + j < rows) tile[threadIdx.y + j][threadIdx.x] = T[(y + j) * cols + x];
  __syncthreads();
  x = size_t(blockIdx.y) * 32 + threadIdx.x;
  y = size_t(blockIdx.x) * 32 + threadIdx.y;
  for (int j = 0; j < 32; j += 8)
    if (x < rows && y + j < cols) Tt[(y + j) * rows + x] = tile[threadIdx.x][threadIdx.y + j];
}

__global__ void gather_sbt_kernel(SBD_GATHER_PARAMS_T, size_t nB, const uint32_t *offB, const uint2 *nbB,
                                  const double *FB, const uint64_t *RsB, size_t nA, const uint64_t *Sa,
                                  const double *NBa) {
  SBD_GATHER_DECODE_T
  if (ia < kA0 || ia >= kA1) return;
  uint32_t x0 = offB[ib], x1 = offB[ib + 1];
  if (kB0 != 0 || kB1 < nB) { x0 = gather_lower_nb(nbB, x0, x1, kB0); x1 = gather_lower_nb(nbB, x0, x1, kB1); }
  const uint64_t So = Sa[ia];
  for (uint32_t e = x0; e < x1; ++e) {
    const uint2 en = nbB[e];
    const double tv = Tt[size_t(en.x - kB0) * kAs + (ia - kA0)];
    if (tv == 0.0) continue;
    const double val = FB[e] + NBa[size_t(en.y & 0x7fffffffu) * nA + ia];
    const uint32_t sg = (en.y >> 31) ^ gather_parity(So & RsB[e]);
    acc += sg ? -val * tv : val * tv;
  }
  if (acc != 0.0) Wb[size_t(ia - bA0) * blkB + (ib - bB0)] += acc;
}

__global__ void gather_dbt_kernel(SBD_GATHER_PARAMS_T, size_t nB, const uint32_t *doffB, const uint32_t *dketB,
                                  const double *VB, const uint64_t *dRbB,
                                  const uint64_t *Sa) {
  SBD_GATHER_DECODE_T
  if (ia < kA0 || ia >= kA1) return;
  uint32_t x0 = doffB[ib], x1 = doffB[ib + 1];
  if (kB0 != 0 || kB1 < nB) { x0 = gather_lower_u32(dketB, x0, x1, kB0); x1 = gather_lower_u32(dketB, x0, x1, kB1); }
  const uint64_t So = Sa[ia];
  for (uint32_t e = x0; e < x1; ++e) {
    const double tv = Tt[size_t(dketB[e] - kB0) * kAs + (ia - kA0)];
    if (tv == 0.0) continue;
    const uint32_t sg = gather_parity(So & dRbB[e]);   // the excitation's own sign is folded into VB
    acc += sg ? -VB[e] * tv : VB[e] * tv;
  }
  if (acc != 0.0) Wb[size_t(ia - bA0) * blkB + (ib - bB0)] += acc;
}

// ---- alpha-beta: one block per alpha string -------------------------------------------------------
// A block owns alpha string ia (cyclic over the Hamiltonian ranks) and computes its bras: all of them in degree order
// (permB, sorted ELL, stride blkB) or only the live ones of a sector support (list entries [l0, l1), ELL stride nB).
// For each alpha neighbour the T row is staged in shared memory with the ket parity folded in, together with the
// integral row, when that is the cheaper way to read it: staging moves kS doubles once (kS * 8 / 32 coalesced sectors),
// the direct path gathers about nlive * degB scattered 32-byte sectors. Dense blocks therefore stage and sparse ones
// gather, with no threshold to tune. Each thread carries SBD_GATHER_TILE_ROWS bras.
__device__ inline uint32_t gather_lower_u64(const uint64_t *p, uint32_t lo, uint32_t hi, uint64_t k) {
  while (lo < hi) {
    const uint32_t m = (lo + hi) >> 1;
    if (p[m] < k) lo = m + 1; else hi = m;
  }
  return lo;
}
__global__ void __launch_bounds__(SBD_GATHER_TILE_BLOCK_SIZE, SBD_GATHER_TILE_MIN_BLOCKS_PER_SM)
gather_ab_kernel(size_t rank, size_t nrank, const uint64_t *list, const uint32_t *list_off, const uint32_t *permB, size_t ellStride,
                      uint32_t bA0, uint32_t bA1, uint32_t bB0, uint32_t bB1, uint32_t kA0, uint32_t kA1,
                      uint32_t kB0, uint32_t kB1, size_t blkB, size_t kS, const double *T, double *Wb,
                      size_t nA, const uint64_t *epsA, const uint32_t *offA, const uint2 *nbA, size_t nB,
                      const uint64_t *Sb, const uint32_t *offB, const uint2 *nbB, const uint2 *ellB,
                      const double *I2pk, size_t npair, const double *I2sq, uint32_t psh, float degB, int can_stage, uint32_t xb, uint32_t kc) {
  // xb staged T chunks (kc each), then xb integral rows
  extern __shared__ double sm[];
  const uint32_t ia = bA0 + uint32_t(rank) + uint32_t(blockIdx.x) * uint32_t(nrank);
  if (ia >= bA1) return;
  uint32_t l0 = 0, l1 = uint32_t(blkB);
  if (list) {
    l0 = list_off[ia]; l1 = list_off[ia + 1];
    if (bB0 != 0 || bB1 < nB) {
      l0 = gather_lower_u64(list, l0, l1, (uint64_t(ia) << 32) | bB0);
      l1 = gather_lower_u64(list, l0, l1, (uint64_t(ia) << 32) | bB1);
    }
  }
  if (l0 >= l1) return;
  const uint32_t nlive = l1 - l0;
  const bool stage = can_stage && float(nlive) * degB * 32.0f > float(kS) * 8.0f;   // block-uniform
  uint32_t xa0 = offA[ia], xa1 = offA[ia + 1];
  if (kA0 != 0 || kA1 < nA) { xa0 = gather_lower_nb(nbA, xa0, xa1, kA0); xa1 = gather_lower_nb(nbA, xa0, xa1, kA1); }
  const uint64_t eia = epsA[ia];
  const uint32_t per = blockDim.x * SBD_GATHER_TILE_ROWS;
  for (uint32_t c0 = 0; c0 < nlive; c0 += per) {
    uint32_t ibr[SBD_GATHER_TILE_ROWS], col[SBD_GATHER_TILE_ROWS], xb0[SBD_GATHER_TILE_ROWS], n[SBD_GATHER_TILE_ROWS], par[SBD_GATHER_TILE_ROWS];
    double acc[SBD_GATHER_TILE_ROWS];
#pragma unroll
    for (int r = 0; r < SBD_GATHER_TILE_ROWS; ++r) {
      const uint32_t c = c0 + threadIdx.x + uint32_t(r) * blockDim.x;
      acc[r] = 0.0; ibr[r] = 0; col[r] = 0; xb0[r] = 0; n[r] = 0; par[r] = 0;
      if (c < nlive) {
        // a support list keeps its own order; the dense range runs in degree order so a warp's loops are equally long
        const uint32_t ib = list ? uint32_t(list[l0 + c]) : permB[c];
        uint32_t b0 = offB[ib], b1 = offB[ib + 1];
        if (kB0 != 0 || kB1 < nB) { b0 = gather_lower_nb(nbB, b0, b1, kB0); b1 = gather_lower_nb(nbB, b0, b1, kB1); }
        ibr[r] = ib; col[r] = list ? ib : c; xb0[r] = b0 - offB[ib]; n[r] = b1 > b0 ? b1 - b0 : 0;
        par[r] = gather_parity(eia & Sb[ib]);
      }
    }
    if (stage) {
      // ket chunks [lo, hi): a row's entries are sorted by ket, so each chunk is a contiguous run of len[r] entries
      // and xb0[r] / n[r] track the rest. The search stays outside the neighbour loop to keep its bounds fixed.
      for (uint32_t lo = 0; lo < uint32_t(kS); lo += kc) {
        const uint32_t hi = min(uint32_t(kS), lo + kc);
        uint32_t len[SBD_GATHER_TILE_ROWS];
#pragma unroll
        for (int r = 0; r < SBD_GATHER_TILE_ROWS; ++r) {
          const uint32_t b = offB[ibr[r]] + xb0[r];
          len[r] = (hi >= uint32_t(kS) || n[r] == 0) ? n[r] : gather_lower_nb(nbB, b, b + n[r], kB0 + hi) - b;
        }
        for (uint32_t x = xa0; x < xa1;) {
          // xb alpha neighbours per staging round: each ELL entry is loaded once and used for all of them
          const uint32_t nx = (xb == 2 && x + 1 < xa1) ? 2 : 1;
          __syncthreads();
          for (uint32_t b = 0; b < nx; ++b) {
            const uint2 ea = nbA[x + b];
            const double *Trow = T + size_t(ea.x - kA0) * kS;
            const uint64_t em = epsA[ea.x];
            double *dT = sm + size_t(b) * kc, *dG = sm + size_t(xb) * kc + size_t(b) * npair;
            for (uint32_t j = lo + threadIdx.x; j < hi; j += blockDim.x) {
              const double v = Trow[j];
              dT[j - lo] = gather_parity(em & Sb[kB0 + j]) ? -v : v;
            }
#ifdef _UHF
            const double *Gr = I2sq + (size_t(ea.y & 0x7fffffffu) << psh);   // (alpha pair | beta pair) has no packed form
            for (size_t j = threadIdx.x; j < npair; j += blockDim.x) dG[j] = Gr[j];
#else
            for (size_t j = threadIdx.x; j < npair; j += blockDim.x) dG[j] = gather_pk(I2pk, ea.y & 0x7fffffffu, j);
#endif
          }
          __syncthreads();
          const uint32_t off = kB0 + lo;   // shared index of ket q is q - off
          const double *sT0 = sm, *sG0 = sm + size_t(xb) * kc;
          const uint32_t s0 = nbA[x].y >> 31;
          if (nx == 2) {
            const double *sT1 = sm + kc, *sG1 = sG0 + npair;
            const uint32_t s1 = nbA[x + 1].y >> 31;
#pragma unroll
            for (int r = 0; r < SBD_GATHER_TILE_ROWS; ++r) {
              const uint2 *pe = ellB + (size_t(xb0[r]) * ellStride + col[r]);
              double a0 = 0.0, a1 = 0.0;
              for (uint32_t k = 0; k < len[r]; ++k) {
                const uint2 eb = pe[size_t(k) * ellStride];
                const uint32_t q = eb.x - off, pr = eb.y & 0x7fffffffu;
                const double t0 = sT0[q], v0 = sG0[pr], t1 = sT1[q], v1 = sG1[pr];   // no zero test (shared operands)
                a0 += (eb.y >> 31) ? -v0 * t0 : v0 * t0;
                a1 += (eb.y >> 31) ? -v1 * t1 : v1 * t1;
              }
              acc[r] += (s0 ^ par[r]) ? -a0 : a0;
              acc[r] += (s1 ^ par[r]) ? -a1 : a1;
            }
          } else {
#pragma unroll
            for (int r = 0; r < SBD_GATHER_TILE_ROWS; ++r) {
              const uint2 *pe = ellB + (size_t(xb0[r]) * ellStride + col[r]);
              double a = 0.0;
              for (uint32_t k = 0; k < len[r]; ++k) {
                const uint2 eb = pe[size_t(k) * ellStride];
                const double tv = sT0[eb.x - off], v = sG0[eb.y & 0x7fffffffu];
                a += (eb.y >> 31) ? -v * tv : v * tv;
              }
              acc[r] += (s0 ^ par[r]) ? -a : a;
            }
          }
          x += nx;
        }
#pragma unroll
        for (int r = 0; r < SBD_GATHER_TILE_ROWS; ++r) { xb0[r] += len[r]; n[r] -= len[r]; }
      }
    } else {
      for (uint32_t x = xa0; x < xa1;) {
        const uint2 ea = nbA[x];
        const uint32_t sgn0 = ea.y >> 31, ij = ea.y & 0x7fffffffu;
        const double *Trow = T + size_t(ea.x - kA0) * kS;
        const uint64_t em = epsA[ea.x];
        const double *Irow = I2sq + (size_t(ij) << psh);
#pragma unroll
        for (int r = 0; r < SBD_GATHER_TILE_ROWS; ++r) {
          const uint2 *pe = ellB + (size_t(xb0[r]) * ellStride + col[r]);
          double a = 0.0;
          for (uint32_t k = 0; k < n[r]; ++k) {
            const uint2 eb = pe[size_t(k) * ellStride];
            const double tv = Trow[eb.x - kB0];
            if (tv == 0.0) continue;
            const double v = Irow[eb.y & 0x7fffffffu];
            a += ((eb.y >> 31) ^ gather_parity(em & Sb[eb.x])) ? -v * tv : v * tv;
          }
          acc[r] += (sgn0 ^ par[r]) ? -a : a;
        }
        ++x;
      }
    }
#pragma unroll
    for (int r = 0; r < SBD_GATHER_TILE_ROWS; ++r)
      if (acc[r] != 0.0) Wb[size_t(ia - bA0) * blkB + (ibr[r] - bB0)] += acc[r];
  }
}

// ---- setup kernels -----------------------------------------------------------------------------
template <class I1T, class I2T>
__global__ void gather_single_setup(size_t n, const uint64_t *S, const uint32_t *off, const uint2 *nb,
                                    I1T I1, I2T I2, int sp, double *Fs, uint64_t *Ra, uint64_t *Rb) {
  const size_t x = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (x >= n) return;
  const uint64_t sx = S[x];
  for (uint32_t e = off[x]; e < off[x + 1]; ++e) {
    const uint64_t sy = S[nb[e].x];
    const int i = __ffsll(sx & ~sy) - 1, a = __ffsll(sy & ~sx) - 1;
    const int lo = i < a ? i : a, hi = i < a ? a : i;
    double f = I1.Value(2 * a + sp, 2 * i + sp);
    for (uint64_t m = sx; m; m &= m - 1) {
      const int r = __ffsll(m) - 1;
      f += I2.Value(2 * a + sp, 2 * i + sp, 2 * r + sp, 2 * r + sp) - I2.Value(2 * a + sp, 2 * r + sp, 2 * r + sp, 2 * i + sp);
    }
    Fs[e] = f;
    Ra[e] = ((uint64_t(1) << hi) - 1) & ~((uint64_t(1) << lo) - 1);
    Rb[e] = ((uint64_t(1) << (hi + 1)) - 1) & ~((uint64_t(1) << (lo + 1)) - 1);
  }
}

// NB of a string set of spin sp: Coulomb field of its strings on a pair of the other spin
template <class I2T>
__global__ void gather_nb_setup(size_t n, size_t npair, const uint64_t *S, I2T I2, int sp, double *NB) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n * npair) return;
  const size_t pair = idx / n, z = idx % n;
  int p, q;
  gather_unpair(pair, p, q);
  double acc = 0.0;
  for (uint64_t m = S[z]; m; m &= m - 1) {
    const int r = __ffsll(m) - 1;
    acc += I2.Value(2 * p + 1 - sp, 2 * q + 1 - sp, 2 * r + sp, 2 * r + sp);
  }
  NB[idx] = acc;
}

template <class I2T>
__global__ void gather_double_setup(size_t m, const uint32_t *orb, const uint32_t *sig, I2T I2, int sp, double *V) {
  const size_t e = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= m) return;
  const uint32_t o = orb[e];
  const int I = 2 * (o & 255) + sp, J = 2 * ((o >> 8) & 255) + sp, A = 2 * ((o >> 16) & 255) + sp, B = 2 * ((o >> 24) & 255) + sp;
  const double v = I2.Value(A, I, B, J) - I2.Value(A, J, B, I);
  V[e] = sig[e] ? -v : v;
}

// square integral table for gather_ab_kernel: row ij (alpha pair) holds (ij|kl) at column kl (beta pair), rows padded to P = 2^psh
template <class I2T>
__global__ void gather_i2sq_setup(size_t npair, uint32_t psh, I2T I2, double *out) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x, P = size_t(1) << psh;
  if (idx >= npair * P) return;
  const size_t ij = idx >> psh, kl = idx & (P - 1);
  if (kl >= npair) { out[idx] = 0.0; return; }
  int i, j, k, l;
  gather_unpair(ij, i, j);
  gather_unpair(kl, k, l);
  out[idx] = I2.Value(2 * i, 2 * j, 2 * k + 1, 2 * l + 1);
}

template <class I1T>
__global__ void gather_i1_check(size_t norb, I1T I1, double *maxdiff) {
  const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= norb * norb) return;
  const size_t a = k / norb, i = k % norb;
  const double d = I1.Value(int(2 * a), int(2 * i)) - I1.Value(int(2 * a + 1), int(2 * i + 1));
  if (d != 0.0) maxdiff[0] = 1.0;
}

struct GatherDegree {
  const uint32_t *off;
  __host__ __device__ uint32_t operator()(uint32_t ib) const { return off[ib + 1] - off[ib]; }
};

// ELLPACK copy of the single-excitation lists with the bras in sorted order: entry k of the bra at sorted position c lives at [k * m + c]
__global__ void gather_sorted_ell_fill(uint32_t m, const uint32_t *perm, const uint32_t *off, const uint2 *nb, uint2 *out) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= m) return;
  const uint32_t ib = perm[c], x0 = off[ib], d = off[ib + 1] - x0;
  for (uint32_t k = 0; k < d; ++k) out[size_t(k) * m + c] = nb[x0 + k];
}

// ---- host-side tables ---------------------------------------------------------------------------
struct GatherSet {
  size_t n = 0;
  thrust::device_vector<uint64_t> S, eps, Rs_a, Rs_b, dRa, dRb;
  thrust::device_vector<uint32_t> off, nb, doff, dket;
  thrust::device_vector<double> F, NB, V;
  thrust::device_vector<uint32_t> ell;   // 2 words per entry: (ket, ent), column-major so lanes coalesce

  const uint2 *ellp() const { return reinterpret_cast<const uint2 *>(thrust::raw_pointer_cast(ell.data())); }
  const uint64_t *Sp() const { return thrust::raw_pointer_cast(S.data()); }
  const uint64_t *epsp() const { return thrust::raw_pointer_cast(eps.data()); }
  const uint32_t *offp() const { return thrust::raw_pointer_cast(off.data()); }
  const uint2 *nbp() const { return reinterpret_cast<const uint2 *>(thrust::raw_pointer_cast(nb.data())); }

  template <class I1T, class I2T>
  void build(const std::vector<uint64_t> &str, size_t norb, const I1T &I1, const I2T &I2,
             int sp) {   // sp: spin of this set, 0 alpha, 1 beta
    n = str.size();
    // single-excitation graph (CSR over bra strings, entries sorted by ket) and eps masks
    std::vector<uint32_t> o(n + 1, 0), nbh;
    std::vector<uint64_t> epsh(n, 0);
    for (size_t xi = 0; xi < n; ++xi) {
      const uint64_t x = str[xi];
      for (size_t v = 0; v < norb; ++v)
        if (gather_popc(x >> (v + 1)) & 1) epsh[xi] |= uint64_t(1) << v;
      for (size_t yi = 0; yi < n; ++yi) {
        const uint64_t y = str[yi];
        if (xi == yi || gather_popc(x ^ y) != 2) continue;
        const uint64_t cr = x & ~y, an = y & ~x;
        const int i = gather_ctz(cr), a = gather_ctz(an);
        const int lo = std::min(i, a), hi = std::max(i, a);
        const uint64_t between = ((uint64_t(1) << hi) - 1) & ~((uint64_t(1) << (lo + 1)) - 1);
        const uint32_t sg = gather_popc(x & between) & 1;
        nbh.push_back(uint32_t(yi));
        nbh.push_back((uint32_t(hi) * (hi + 1) / 2 + lo) | (sg << 31));
      }
      o[xi + 1] = uint32_t(nbh.size() / 2);
    }
    S.assign(str.begin(), str.end());
    eps.assign(epsh.begin(), epsh.end());
    off.assign(o.begin(), o.end());
    nb.assign(nbh.begin(), nbh.end());
    const size_t m = nbh.size() / 2;
    const size_t npair = norb * (norb + 1) / 2;
    {   // ELLPACK copy: entry k of string i at [k * n + i]
      size_t K = 0;
      for (size_t i = 0; i < n; ++i) K = std::max<size_t>(K, o[i + 1] - o[i]);
      std::vector<uint32_t> e(std::max<size_t>(2 * K * n, 2), 0);
      for (size_t i = 0; i < n; ++i)
        for (uint32_t k = 0; k < o[i + 1] - o[i]; ++k) {
          e[2 * (size_t(k) * n + i)] = nbh[2 * (o[i] + k)];
          e[2 * (size_t(k) * n + i) + 1] = nbh[2 * (o[i] + k) + 1];
        }
      ell.assign(e.begin(), e.end());
    }
    {   // single excitations
      F.resize(std::max<size_t>(m, 1)); Rs_a.resize(std::max<size_t>(m, 1)); Rs_b.resize(std::max<size_t>(m, 1));
      gather_single_setup<<<(n + 127) / 128, 128>>>(n, thrust::raw_pointer_cast(S.data()), thrust::raw_pointer_cast(off.data()),
          reinterpret_cast<const uint2 *>(thrust::raw_pointer_cast(nb.data())), I1, I2, sp,
          thrust::raw_pointer_cast(F.data()), thrust::raw_pointer_cast(Rs_a.data()), thrust::raw_pointer_cast(Rs_b.data()));
      NB.resize(n * npair);
      gather_nb_setup<<<(n * npair + 255) / 256, 256>>>(n, npair, thrust::raw_pointer_cast(S.data()), I2, sp, thrust::raw_pointer_cast(NB.data()));
    }
    {   // double excitations
      auto mid = [](int lo, int hi) { return hi - lo > 1 ? (((uint64_t(1) << hi) - 1) & ~((uint64_t(1) << (lo + 1)) - 1)) : uint64_t(0); };
      auto rng_a = [](int lo, int hi) { return ((uint64_t(1) << hi) - 1) & ~((uint64_t(1) << lo) - 1); };
      auto rng_b = [](int lo, int hi) { return ((uint64_t(1) << (hi + 1)) - 1) & ~((uint64_t(1) << (lo + 1)) - 1); };
      std::vector<uint32_t> d_off(n + 1, 0), ket, sig, orb;
      std::vector<uint64_t> ra, rb;
      for (size_t xi = 0; xi < n; ++xi) {
        const uint64_t x = str[xi];
        for (size_t yi = 0; yi < n; ++yi) {
          const uint64_t y = str[yi];
          if (xi == yi || gather_popc(x ^ y) != 4) continue;
          const uint64_t cr = x & ~y, an = y & ~x;
          if (gather_popc(cr) != 2) continue;
          const int I = gather_ctz(cr), J = gather_ctz(cr & (cr - 1));
          const int A = gather_ctz(an), B = gather_ctz(an & (an - 1));
          const int l1 = std::min(I, A), h1 = std::max(I, A), l2 = std::min(J, B), h2 = std::max(J, B);
          uint32_t sg = (gather_popc(x & mid(l1, h1)) + gather_popc(x & mid(l2, h2))) & 1;
          if (A > J || B < I) sg ^= 1;
          ket.push_back(uint32_t(yi));
          sig.push_back(sg);
          orb.push_back(uint32_t(I) | (uint32_t(J) << 8) | (uint32_t(A) << 16) | (uint32_t(B) << 24));
          ra.push_back(rng_a(l1, h1) ^ rng_a(l2, h2));
          rb.push_back(rng_b(l1, h1) ^ rng_b(l2, h2));
        }
        d_off[xi + 1] = uint32_t(ket.size());
      }
      doff.assign(d_off.begin(), d_off.end());
      dket.assign(ket.begin(), ket.end());
      thrust::device_vector<uint32_t> dsig(sig.begin(), sig.end());   // the excitation's own sign goes into V
      dRa.assign(ra.begin(), ra.end());
      dRb.assign(rb.begin(), rb.end());
      thrust::device_vector<uint32_t> dorb(orb.begin(), orb.end());
      V.resize(std::max<size_t>(ket.size(), 1));
      gather_double_setup<<<(ket.size() + 255) / 256, 256>>>(ket.size(), thrust::raw_pointer_cast(dorb.data()),
                                                             thrust::raw_pointer_cast(dsig.data()), I2, sp,
                                                             thrust::raw_pointer_cast(V.data()));
    }
    cudaDeviceSynchronize();
  }
};

class TpbGather {
public:
  bool ok = false;
  GatherSet A, B;
  bool shared = false;
  thrust::device_vector<uint64_t> list, list_t;   // (ia << 32 | ib) sorted by ia / (ib << 32 | ia) sorted by ib
  thrust::device_vector<uint32_t> list_off;       // per alpha string start into `list`
  thrust::device_vector<double> Tt;               // transposed ket block for the beta terms
  bool has_list = false;
  int smem_limit = 200 * 1024;                    // dynamic shared memory the tile kernel may request
  int smem_sm_ = 0;                               // shared memory per SM (queried once)
  struct SortedBras {                             // beta bras of one rank's block ordered by degree, with their ELLPACK table
    uint32_t b0 = 0, b1 = 0;
    thrust::device_vector<uint32_t> perm;
    thrust::device_vector<uint32_t> ell;          // 2 words per entry
  };
  std::vector<SortedBras> sorted_;

  const SortedBras &sorted_bras(const GatherSet &SB, uint32_t b0, uint32_t b1) {
    for (const auto &e : sorted_)
      if (e.b0 == b0 && e.b1 == b1) return e;
    sorted_.emplace_back();
    SortedBras &e = sorted_.back();
    e.b0 = b0; e.b1 = b1;
    const uint32_t m = b1 - b0;
    e.perm.resize(std::max<uint32_t>(m, 1));
    thrust::device_vector<uint32_t> key(std::max<uint32_t>(m, 1));
    thrust::sequence(e.perm.begin(), e.perm.begin() + m, b0);
    thrust::transform(thrust::device, e.perm.begin(), e.perm.begin() + m, key.begin(), GatherDegree{SB.offp()});
    thrust::stable_sort_by_key(thrust::device, key.begin(), key.begin() + m, e.perm.begin());
    const uint32_t K = m ? uint32_t(key[m - 1]) : 0;
    e.ell.assign(std::max<size_t>(2 * size_t(K) * m, 2), 0);
    if (m) gather_sorted_ell_fill<<<(m + 127) / 128, 128>>>(m, thrust::raw_pointer_cast(e.perm.data()), SB.offp(), SB.nbp(),
                                                            reinterpret_cast<uint2 *>(thrust::raw_pointer_cast(e.ell.data())));
    cudaDeviceSynchronize();
    return e;
  }
  const double *I2pk = nullptr;
  size_t norb_ = 0;
  uint32_t psh_ = 0;
  thrust::device_vector<double> I2sq;             // square integral table, rows padded to 2^psh_ (gather_ab_kernel)

  template <class I1T, class I2T>
  bool build(const std::vector<uint64_t> &as, const std::vector<uint64_t> &bs, size_t norb, const I1T &I1,
             const I2T &I2, const double *I2pk_dev) {
    ok = false;
    auto fail = [&](const char *why) { std::cout << " SBD gather path disabled: " << why << std::endl; return false; };
    if (norb > 62) return fail("more than 62 orbitals");
    if (as.empty() || bs.empty() || as.size() >= (size_t(1) << 31) || bs.size() >= (size_t(1) << 31)) return fail("string count");
    for (const auto *set : {&as, &bs}) {
      const int ne = gather_popc((*set)[0]);
      for (uint64_t s : *set)
        if (gather_popc(s) != ne || (norb < 64 && (s >> norb) != 0)) return fail("strings with differing electron count or bits beyond norb");
    }
#ifdef _UHF
    shared = false;   // the tables differ by spin even for equal string lists
#else
    thrust::device_vector<double> flag(1, 0.0);
    gather_i1_check<<<(norb * norb + 127) / 128, 128>>>(norb, I1, thrust::raw_pointer_cast(flag.data()));
    cudaDeviceSynchronize();
    if (double(flag[0]) != 0.0) return fail("one-body integrals are not spin symmetric");
    shared = (as == bs);
#endif
    I2pk = I2pk_dev;   // packed layout, read by the restricted alpha-beta kernel only
    norb_ = norb;
    {
      const size_t npair = norb * (norb + 1) / 2;
      psh_ = 0;
      while ((size_t(1) << psh_) < npair) ++psh_;
      I2sq.resize(npair << psh_);
      gather_i2sq_setup<<<((npair << psh_) + 255) / 256, 256>>>(npair, psh_, I2, thrust::raw_pointer_cast(I2sq.data()));
    }
    A.build(as, norb, I1, I2, 0);
    if (!shared) B.build(bs, norb, I1, I2, 1);
    ok = true;
    std::cout << " SBD gather tables: alpha strings " << as.size() << (shared ? " (shared with beta)" : "")
              << ", beta strings " << bs.size() << ", single entries " << A.nb.size() / 2
              << ", double entries " << A.dket.size() << std::endl;
    return true;
  }

  // Restrict every term to the listed bras: l sorted ascending, packed (ia << 32 | ib). Valid when the
  // output rows outside the list are discarded and the input is zero outside it.
  void set_live_determinants(const std::vector<uint64_t> &l) {
    list.assign(l.begin(), l.end());
    std::vector<uint32_t> off(A.n + 1, 0);
    for (uint64_t e : l) ++off[(e >> 32) + 1];
    for (size_t i = 0; i < A.n; ++i) off[i + 1] += off[i];
    list_off.assign(off.begin(), off.end());
    std::vector<uint64_t> t(l.size());
    for (size_t i = 0; i < l.size(); ++i) t[i] = (l[i] << 32) | (l[i] >> 32);
    std::sort(t.begin(), t.end());
    list_t.assign(t.begin(), t.end());
    has_list = true;
  }

  bool apply(int term, const GatherRange &r, const thrust::device_vector<double> &T,
             thrust::device_vector<double> &Wb, int rank, int size) {
    if (!ok || term < 0 || term > 4) return false;
    const GatherSet &SA = A, &SB = shared ? A : B;
    // the ket block must contain what each term indexes: alpha terms keep beta fixed and vice versa
    if ((term == 1 || term == 2) && (r.bB0 < r.kB0 || r.bB1 > r.kB1)) return false;
    if ((term == 3 || term == 4) && (r.bA0 < r.kA0 || r.bA1 > r.kA1)) return false;
    const size_t blkA = r.bA1 - r.bA0, blkB = r.bB1 - r.bB0, kS = r.kB1 - r.kB0, kAs = r.kA1 - r.kA0;
    const double rcpB = blkB ? 1.0 / double(blkB) : 0.0, rcpA = blkA ? 1.0 / double(blkA) : 0.0;
    const uint64_t *lp = has_list ? thrust::raw_pointer_cast(list.data()) : nullptr;
    const double *Tp = thrust::raw_pointer_cast(T.data());
    double *Wp = thrust::raw_pointer_cast(Wb.data());
    constexpr int BS = SBD_GATHER_BLOCK_SIZE;

    if (term == 0) {                              // alpha-beta: one block per alpha string, dense or over the support
      const size_t iaN = blkA, cnt = iaN > size_t(rank) ? (iaN - rank + size - 1) / size : 0;
      if (cnt == 0) return true;
      const size_t npair = size_t(norb_) * (norb_ + 1) / 2;
      if (smem_sm_ == 0) { int dev = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&smem_sm_, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev); }
      // stage the ket range in the fewest equal chunks that keep SBD_GATHER_TILE_MIN_BLOCKS_PER_SM blocks per SM, sized for two alpha
      // neighbours per round when they fit (SBD_GATHER_XB caps it); a single chunk is whole-row staging
      const size_t cap = size_t(smem_sm_) / SBD_GATHER_TILE_MIN_BLOCKS_PER_SM - 1024;     // bytes per block
      auto room = [&](uint32_t nx) -> size_t {                                           // kets per chunk at nx neighbours per round
        const size_t per = cap / (nx * sizeof(double));
        return per > npair ? per - npair : 0;
      };
      uint32_t xb = SBD_GATHER_XB > 1 && room(2) >= 1024 ? 2 : 1;
      size_t kmax = room(xb);
      if (kmax < 1024) kmax = kS;                                                          // integral row leaves no room: one block per SM
      const size_t m = (kS + kmax - 1) / kmax;
      uint32_t kc = uint32_t((kS + m - 1) / m);
      size_t smem = xb * (size_t(kc) + npair) * sizeof(double);
      const int can_stage = smem <= size_t(smem_limit);
      if (can_stage) cudaFuncSetAttribute(gather_ab_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
      const float degB = float(SB.nb.size() / 2) / float(SB.n);
      const uint32_t *perm = nullptr, *loff = nullptr;
      const uint2 *ell = SB.ellp();
      size_t stride = SB.n;
      if (!has_list) {
        const SortedBras &sb = sorted_bras(SB, r.bB0, r.bB1);
        perm = thrust::raw_pointer_cast(sb.perm.data());
        ell = reinterpret_cast<const uint2 *>(thrust::raw_pointer_cast(sb.ell.data()));
        stride = blkB;
      } else {
        loff = thrust::raw_pointer_cast(list_off.data());
      }
      gather_ab_kernel<<<dim3(cnt), SBD_GATHER_TILE_BLOCK_SIZE, can_stage ? smem : 0>>>(size_t(rank), size_t(size), lp, loff, perm,
          stride, r.bA0, r.bA1, r.bB0, r.bB1, r.kA0, r.kA1, r.kB0, r.kB1, blkB, kS, Tp, Wp, SA.n, SA.epsp(), SA.offp(), SA.nbp(),
          SB.n, SB.Sp(), SB.offp(), SB.nbp(), ell, I2pk, npair, thrust::raw_pointer_cast(I2sq.data()), psh_, degB, can_stage, xb, kc);
      cudaDeviceSynchronize();
      return true;
    }
    if (term == 3 || term == 4) {   // beta terms: transposed T, ib-major bras
      const size_t total = has_list ? list_t.size() : blkA * blkB;
      const size_t chunk = (total + size - 1) / size;
      const size_t first = std::min(total, chunk * size_t(rank));
      const size_t count = std::min(chunk, total - first);
      if (count == 0) return true;
      if (Tt.size() < kAs * kS) Tt.resize(kAs * kS);
      double *Ttp = thrust::raw_pointer_cast(Tt.data());
      gather_transpose_kernel<<<dim3((kS + 31) / 32, (kAs + 31) / 32), dim3(32, 8)>>>(Tp, Ttp, kAs, kS);
      const uint64_t *lt = has_list ? thrust::raw_pointer_cast(list_t.data()) : nullptr;
      const dim3 grid((count + BS - 1) / BS);
#define SBD_GATHER_ARGS_T first, count, lt, r.bA0, r.bA1, r.bB0, r.bB1, r.kA0, r.kA1, r.kB0, r.kB1, blkA, blkB, rcpA, kAs, Ttp, Wp
      if (term == 3)
        gather_sbt_kernel<<<grid, BS>>>(SBD_GATHER_ARGS_T, SB.n, SB.offp(), SB.nbp(), thrust::raw_pointer_cast(SB.F.data()),
                                        thrust::raw_pointer_cast(SB.Rs_b.data()), SA.n, SA.Sp(),
                                        thrust::raw_pointer_cast(SA.NB.data()));
      else
        gather_dbt_kernel<<<grid, BS>>>(SBD_GATHER_ARGS_T, SB.n, thrust::raw_pointer_cast(SB.doff.data()),
                                        thrust::raw_pointer_cast(SB.dket.data()),
                                        thrust::raw_pointer_cast(SB.V.data()), thrust::raw_pointer_cast(SB.dRb.data()), SA.Sp());
#undef SBD_GATHER_ARGS_T
      cudaDeviceSynchronize();
      return true;
    }
    const size_t total = has_list ? list.size() : size_t(r.bA1 - r.bA0) * blkB;
    const size_t chunk = (total + size - 1) / size;
    const size_t first = std::min(total, chunk * size_t(rank));
    const size_t count = std::min(chunk, total - first);
    if (count == 0) return true;
    const dim3 grid((count + BS - 1) / BS);
#define SBD_GATHER_ARGS first, count, lp, r.bA0, r.bA1, r.bB0, r.bB1, r.kA0, r.kA1, r.kB0, r.kB1, blkB, rcpB, kS, Tp, Wp
    switch (term) {
      case 1:
        gather_sa_kernel<<<grid, BS>>>(SBD_GATHER_ARGS, SA.n, SA.offp(), SA.nbp(), thrust::raw_pointer_cast(SA.F.data()),
                                       thrust::raw_pointer_cast(SA.Rs_a.data()), SB.n, SB.Sp(),
                                       thrust::raw_pointer_cast(SB.NB.data()));
        break;
      default:
        gather_da_kernel<<<grid, BS>>>(SBD_GATHER_ARGS, SA.n, thrust::raw_pointer_cast(SA.doff.data()),
                                       thrust::raw_pointer_cast(SA.dket.data()),
                                       thrust::raw_pointer_cast(SA.V.data()), thrust::raw_pointer_cast(SA.dRa.data()), SB.Sp());
        break;
    }
#undef SBD_GATHER_ARGS
    cudaDeviceSynchronize();
    return true;
  }
};

} // namespace sbd

#endif
