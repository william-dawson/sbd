/**
@file sbd/chemistry/tpb/gather.h
@brief Bra-driven gather kernels for the TPB Hamiltonian multiply (opt-in, SBD_TUNE_MODE bits 8..128)

One thread owns one bra determinant (ia, ib) of a task's bra block and gathers over the alpha and
beta excitations into it, so the result needs no atomics and no determinant array. The matrix
element is assembled from per-excitation tables instead of re-deriving it from the bit strings:

  alpha-beta   sign * (a_out a_in | b_out b_in)
               sign = sigma_a * sigma_b * (-1)^(eps(bra) + eps(ket))
  single       sign * (F[e] + NB[pair][other-spin string])
  double       sign * V[e]

The sign factorizations reproduce SBD's interleaved-layout parity()/TwoExcite() exactly (checked
against a literal port in report/sbd-gpu-tuning/scripts/sign_test*.py and in-app by SBD_TUNE_CHECK).

Everything the tables assume is verified in TpbGather::build(); on any failure the path switches
itself off and the original kernels run. Supported: real, spin-symmetric (restricted) integrals,
at most 62 orbitals, one electron count per string set, strings in SBD's bit layout.
*/
#ifndef SBD_CHEMISTRY_TPB_GATHER_H
#define SBD_CHEMISTRY_TPB_GATHER_H

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

namespace sbd {

// Host bit helpers (nvc++ 26.3 ICEs on __builtin_popcountll in this code).
static inline int gather_popc(uint64_t v) {
  v = v - ((v >> 1) & 0x5555555555555555ULL);
  v = (v & 0x3333333333333333ULL) + ((v >> 2) & 0x3333333333333333ULL);
  v = (v + (v >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
  return int((v * 0x0101010101010101ULL) >> 56);
}
static inline int gather_ctz(uint64_t v) { return gather_popc((v & (~v + 1)) - 1); }

__host__ __device__ inline size_t gather_pair(size_t p, size_t q) {
  return p > q ? p * (p + 1) / 2 + q : q * (q + 1) / 2 + p;
}
__host__ __device__ inline double gather_pk(const double *pk, size_t ij, size_t kl) {
  const size_t hi = ij > kl ? ij : kl, lo = ij > kl ? kl : ij;
  return pk[hi * (hi + 1) / 2 + lo];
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

// ---- tuning knobs (override with -D at build time) ----
#ifndef GATHER_TILE_R
#define GATHER_TILE_R 8           // bras per thread in the shared-memory alpha-beta tile
#endif
// Launch bounds are on by default: they cap the register allocation of the two hot alpha-beta kernels (tile: 64 registers, non-tile: 64) and were measured
// 9-46% faster on the tile kernel and 6-12% on the non-tile one on every nvhpc release from 26.3 to 26.11 (report/sbd-gpu-tuning, section 11).
// Build with -DGATHER_TILE_NOLB / -DGATHER_AB_NOLB to return to the compiler's own allocation.
#ifndef GATHER_TILE_BLOCK
#define GATHER_TILE_BLOCK 512     // threads per block of the tile kernel
#endif
#ifndef GATHER_TILE_MINB
#define GATHER_TILE_MINB 2        // min blocks per SM (tile kernel)
#endif
#ifndef GATHER_TILE_NOLB
#define GATHER_TILE_LB __launch_bounds__(GATHER_TILE_BLOCK, GATHER_TILE_MINB)
#else
#define GATHER_TILE_LB
#endif
#ifndef GATHER_AB_BS
#define GATHER_AB_BS 128          // block size of the non-tile alpha-beta kernel
#endif
#ifndef GATHER_AB_MINB
#define GATHER_AB_MINB 6          // min blocks per SM for the non-tile alpha-beta kernel
#endif
#ifndef GATHER_AB_NOLB
#define GATHER_AB_LB __launch_bounds__(GATHER_AB_BS, GATHER_AB_MINB)
#else
#define GATHER_AB_LB
#endif
#ifndef GATHER_SS_BS
#define GATHER_SS_BS 128          // block size of the single/double kernels
#endif
#ifndef GATHER_SS_MINB
#define GATHER_SS_MINB 1          // min blocks per SM for the single/double kernels, used only with -DGATHER_SS_LBOUND
#endif
#ifdef GATHER_SS_LBOUND
#define GATHER_SS_LB __launch_bounds__(GATHER_SS_BS, GATHER_SS_MINB)
#else
#define GATHER_SS_LB
#endif
#ifndef GATHER_AB_UNROLL
#define GATHER_AB_UNROLL 0        // > 0: #pragma unroll N on the non-tile alpha-beta inner loop
#endif
#define GATHER_STR2(x) #x
#define GATHER_STR(x) GATHER_STR2(x)
#if GATHER_AB_UNROLL > 0
#define GATHER_AB_PRAGMA _Pragma(GATHER_STR(unroll GATHER_AB_UNROLL))
#else
#define GATHER_AB_PRAGMA
#endif
#ifdef GATHER_USE_RESTRICT
#define GR __restrict__
#else
#define GR
#endif

#define GATHER_COMMON_PARAMS                                                                        \
  size_t first, size_t count, const uint64_t *list, uint32_t bA0, uint32_t bA1, uint32_t bB0,       \
      uint32_t bB1, uint32_t kA0, uint32_t kA1, uint32_t kB0, uint32_t kB1, size_t blkB, double rcpB, \
      size_t kS, const double * GR T, double * GR Wb

// Bra of this thread: from the support list, or decoded from the dense block index.
#define GATHER_DECODE                                                                               \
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

#define GATHER_STORE if (acc != 0.0) Wb[size_t(ia - bA0) * blkB + (ib - bB0)] += acc;

__global__ void GATHER_AB_LB gather_ab_kernel(GATHER_COMMON_PARAMS, size_t nA, const uint64_t *Sa, const uint64_t * GR epsA,
                                 const uint32_t * GR offA, const uint2 * GR nbA, size_t nB, const uint64_t * GR Sb,
                                 const uint32_t * GR offB, const uint2 *nbB, const uint2 * GR ellB, const double * GR I2) {
  GATHER_DECODE
  uint32_t xa0 = offA[ia], xa1 = offA[ia + 1], xb0 = offB[ib], xb1 = offB[ib + 1];
  if (kA0 != 0 || kA1 < nA) { xa0 = gather_lower_nb(nbA, xa0, xa1, kA0); xa1 = gather_lower_nb(nbA, xa0, xa1, kA1); }
  if (kB0 != 0 || kB1 < nB) { xb0 = gather_lower_nb(nbB, xb0, xb1, kB0); xb1 = gather_lower_nb(nbB, xb0, xb1, kB1); }
  const uint32_t bra_par = __popcll(epsA[ia] & Sb[ib]) & 1u;
  for (uint32_t x = xa0; x < xa1; ++x) {
    const uint2 ea = nbA[x];
    const double *Trow = T + size_t(ea.x - kA0) * kS;
    const uint64_t em = epsA[ea.x];
    const uint32_t sgnA = (ea.y >> 31) ^ bra_par, ij = ea.y & 0x7fffffffu;
    GATHER_AB_PRAGMA
    for (uint32_t y = xb0; y < xb1; ++y) {
      const uint2 eb = ellB[size_t(y - offB[ib]) * nB + ib];
      const double tv = Trow[eb.x - kB0];
      if (tv == 0.0) continue;
      const double v = gather_pk(I2, ij, eb.y & 0x7fffffffu);
      const uint32_t sg = sgnA ^ (eb.y >> 31) ^ (__popcll(em & Sb[eb.x]) & 1u);
      acc += sg ? -v * tv : v * tv;
    }
  }
  GATHER_STORE
}

// single alpha: own = alpha set, other-spin string = beta string ib
__global__ void GATHER_SS_LB gather_sa_kernel(GATHER_COMMON_PARAMS, size_t nA, const uint32_t *offA, const uint2 *nbA,
                                 const double *FA, const uint64_t *RsA, size_t nB, const uint64_t *Sb,
                                 const double *NBb) {
  GATHER_DECODE
  if (ib < kB0 || ib >= kB1) return;
  uint32_t x0 = offA[ia], x1 = offA[ia + 1];
  if (kA0 != 0 || kA1 < nA) { x0 = gather_lower_nb(nbA, x0, x1, kA0); x1 = gather_lower_nb(nbA, x0, x1, kA1); }
  const uint64_t So = Sb[ib];
  for (uint32_t e = x0; e < x1; ++e) {
    const uint2 en = nbA[e];
    const double tv = T[size_t(en.x - kA0) * kS + (ib - kB0)];
    if (tv == 0.0) continue;
    const double val = FA[e] + NBb[size_t(en.y & 0x7fffffffu) * nB + ib];
    const uint32_t sg = (en.y >> 31) ^ (__popcll(So & RsA[e]) & 1u);
    acc += sg ? -val * tv : val * tv;
  }
  GATHER_STORE
}

// single beta: own = beta set, other-spin string = alpha string ia
__global__ void GATHER_SS_LB gather_sb_kernel(GATHER_COMMON_PARAMS, size_t nB, const uint32_t *offB, const uint2 *nbB,
                                 const double *FB, const uint64_t *RsB, size_t nA, const uint64_t *Sa,
                                 const double *NBa) {
  GATHER_DECODE
  if (ia < kA0 || ia >= kA1) return;
  uint32_t x0 = offB[ib], x1 = offB[ib + 1];
  if (kB0 != 0 || kB1 < nB) { x0 = gather_lower_nb(nbB, x0, x1, kB0); x1 = gather_lower_nb(nbB, x0, x1, kB1); }
  const uint64_t So = Sa[ia];
  const double *Trow = T + size_t(ia - kA0) * kS;
  for (uint32_t e = x0; e < x1; ++e) {
    const uint2 en = nbB[e];
    const double tv = Trow[en.x - kB0];
    if (tv == 0.0) continue;
    const double val = FB[e] + NBa[size_t(en.y & 0x7fffffffu) * nA + ia];
    const uint32_t sg = (en.y >> 31) ^ (__popcll(So & RsB[e]) & 1u);
    acc += sg ? -val * tv : val * tv;
  }
  GATHER_STORE
}

__global__ void GATHER_SS_LB gather_da_kernel(GATHER_COMMON_PARAMS, size_t nA, const uint32_t *doffA, const uint32_t *dketA,
                                 const uint32_t *dsigA, const double *VA, const uint64_t *dRaA,
                                 const uint64_t *Sb) {
  GATHER_DECODE
  if (ib < kB0 || ib >= kB1) return;
  uint32_t x0 = doffA[ia], x1 = doffA[ia + 1];
  if (kA0 != 0 || kA1 < nA) { x0 = gather_lower_u32(dketA, x0, x1, kA0); x1 = gather_lower_u32(dketA, x0, x1, kA1); }
  const uint64_t So = Sb[ib];
  for (uint32_t e = x0; e < x1; ++e) {
    const double tv = T[size_t(dketA[e] - kA0) * kS + (ib - kB0)];
    if (tv == 0.0) continue;
    const uint32_t sg = dsigA[e] ^ (__popcll(So & dRaA[e]) & 1u);
    acc += sg ? -VA[e] * tv : VA[e] * tv;
  }
  GATHER_STORE
}

__global__ void GATHER_SS_LB gather_db_kernel(GATHER_COMMON_PARAMS, size_t nB, const uint32_t *doffB, const uint32_t *dketB,
                                 const uint32_t *dsigB, const double *VB, const uint64_t *dRbB,
                                 const uint64_t *Sa) {
  GATHER_DECODE
  if (ia < kA0 || ia >= kA1) return;
  uint32_t x0 = doffB[ib], x1 = doffB[ib + 1];
  if (kB0 != 0 || kB1 < nB) { x0 = gather_lower_u32(dketB, x0, x1, kB0); x1 = gather_lower_u32(dketB, x0, x1, kB1); }
  const uint64_t So = Sa[ia];
  const double *Trow = T + size_t(ia - kA0) * kS;
  for (uint32_t e = x0; e < x1; ++e) {
    const double tv = Trow[dketB[e] - kB0];
    if (tv == 0.0) continue;
    const uint32_t sg = dsigB[e] ^ (__popcll(So & dRbB[e]) & 1u);
    acc += sg ? -VB[e] * tv : VB[e] * tv;
  }
  GATHER_STORE
}


// ---- V5: transposed beta terms and the shared-memory alpha-beta tile ----------------------------
// Beta terms run ib-major on a transposed copy of T, so a warp shares one beta list and the T read is
// coalesced along ia (the alpha terms already behave that way).
#define GATHER_PARAMS_T                                                                              \
  size_t first, size_t count, const uint64_t *list, uint32_t bA0, uint32_t bA1, uint32_t bB0,       \
      uint32_t bB1, uint32_t kA0, uint32_t kA1, uint32_t kB0, uint32_t kB1, size_t blkA, size_t blkB, \
      double rcpA, size_t kAs, const double *Tt, double *Wb

#define GATHER_DECODE_T                                                                             \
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

__global__ void GATHER_SS_LB gather_sbt_kernel(GATHER_PARAMS_T, size_t nB, const uint32_t *offB, const uint2 *nbB,
                                  const double *FB, const uint64_t *RsB, size_t nA, const uint64_t *Sa,
                                  const double *NBa) {
  GATHER_DECODE_T
  if (ia < kA0 || ia >= kA1) return;
  uint32_t x0 = offB[ib], x1 = offB[ib + 1];
  if (kB0 != 0 || kB1 < nB) { x0 = gather_lower_nb(nbB, x0, x1, kB0); x1 = gather_lower_nb(nbB, x0, x1, kB1); }
  const uint64_t So = Sa[ia];
  for (uint32_t e = x0; e < x1; ++e) {
    const uint2 en = nbB[e];
    const double tv = Tt[size_t(en.x - kB0) * kAs + (ia - kA0)];
    if (tv == 0.0) continue;
    const double val = FB[e] + NBa[size_t(en.y & 0x7fffffffu) * nA + ia];
    const uint32_t sg = (en.y >> 31) ^ (__popcll(So & RsB[e]) & 1u);
    acc += sg ? -val * tv : val * tv;
  }
  if (acc != 0.0) Wb[size_t(ia - bA0) * blkB + (ib - bB0)] += acc;
}

__global__ void GATHER_SS_LB gather_dbt_kernel(GATHER_PARAMS_T, size_t nB, const uint32_t *doffB, const uint32_t *dketB,
                                  const uint32_t *dsigB, const double *VB, const uint64_t *dRbB,
                                  const uint64_t *Sa) {
  GATHER_DECODE_T
  if (ia < kA0 || ia >= kA1) return;
  uint32_t x0 = doffB[ib], x1 = doffB[ib + 1];
  if (kB0 != 0 || kB1 < nB) { x0 = gather_lower_u32(dketB, x0, x1, kB0); x1 = gather_lower_u32(dketB, x0, x1, kB1); }
  const uint64_t So = Sa[ia];
  for (uint32_t e = x0; e < x1; ++e) {
    const double tv = Tt[size_t(dketB[e] - kB0) * kAs + (ia - kA0)];
    if (tv == 0.0) continue;
    const uint32_t sg = dsigB[e] ^ (__popcll(So & dRbB[e]) & 1u);
    acc += sg ? -VB[e] * tv : VB[e] * tv;
  }
  if (acc != 0.0) Wb[size_t(ia - bA0) * blkB + (ib - bB0)] += acc;
}

// alpha-beta with a shared-memory tile: one block owns alpha string ia (cyclic over the Hamiltonian
// ranks); for every alpha neighbour ja it stages T[ja, :] with the ket parity folded in, and the
// integral row (ij|.), so the per-thread beta loop reads shared memory only. Each thread carries
// GATHER_TILE_R bras so the staging cost is amortised over blockDim * R bras per pass.
__global__ void GATHER_TILE_LB gather_ab_smem_kernel(size_t rank, size_t nrank, const uint64_t *list, const uint32_t *listOff,
                                      uint32_t bA0, uint32_t bA1, uint32_t bB0, uint32_t bB1, uint32_t kA0,
                                      uint32_t kA1, uint32_t kB0, uint32_t kB1, size_t blkB, size_t kS,
                                      const double * GR T, double * GR Wb, size_t nA, const uint64_t *Sa,
                                      const uint64_t * GR epsA, const uint32_t * GR offA, const uint2 * GR nbA, size_t nB,
                                      const uint64_t * GR Sb, const uint32_t * GR offB, const uint2 *nbBt,
                                      const uint2 * GR ellB, const double * GR I2, size_t npair) {
  extern __shared__ double sm[];
  double *sT = sm;
  double *sG = sm + kS;
  const uint32_t ia = bA0 + uint32_t(rank) + uint32_t(blockIdx.x) * uint32_t(nrank);
  if (ia >= bA1) return;
  const uint32_t lo = list ? listOff[ia] : 0;
  const uint32_t nbra = list ? (listOff[ia + 1] - lo) : uint32_t(blkB);
  uint32_t xa0 = offA[ia], xa1 = offA[ia + 1];
  if (kA0 != 0 || kA1 < nA) { xa0 = gather_lower_nb(nbA, xa0, xa1, kA0); xa1 = gather_lower_nb(nbA, xa0, xa1, kA1); }
  const uint32_t per = blockDim.x * GATHER_TILE_R;
  for (uint32_t c0 = 0; c0 < nbra; c0 += per) {
    uint32_t ibr[GATHER_TILE_R], xb0[GATHER_TILE_R], xb1[GATHER_TILE_R], par[GATHER_TILE_R], base[GATHER_TILE_R];
    double acc[GATHER_TILE_R];
#pragma unroll
    for (int r = 0; r < GATHER_TILE_R; ++r) {
      const uint32_t c = c0 + threadIdx.x + uint32_t(r) * blockDim.x;
      acc[r] = 0.0; xb0[r] = 0; xb1[r] = 0; par[r] = 0; ibr[r] = 0; base[r] = 0;
      bool valid = c < nbra;
      uint32_t ib = 0;
      if (valid) {
        ib = list ? uint32_t(list[lo + c]) : bB0 + c;
        valid = ib >= bB0 && ib < bB1;
      }
      if (valid) {
        ibr[r] = ib;
        xb0[r] = offB[ib]; xb1[r] = offB[ib + 1]; base[r] = xb0[r];
        if (kB0 != 0 || kB1 < nB) { xb0[r] = gather_lower_nb(nbBt, xb0[r], xb1[r], kB0); xb1[r] = gather_lower_nb(nbBt, xb0[r], xb1[r], kB1); }
        par[r] = __popcll(epsA[ia] & Sb[ib]) & 1u;
        xb1[r] = xb1[r] > xb0[r] ? xb1[r] : xb0[r];
      }
    }
    for (uint32_t x = xa0; x < xa1; ++x) {
      const uint2 ea = nbA[x];
      __syncthreads();
      const double *Trow = T + size_t(ea.x - kA0) * kS;
      const uint64_t em = epsA[ea.x];
      for (size_t j = threadIdx.x; j < kS; j += blockDim.x) {
        const double v = Trow[j];
        sT[j] = (__popcll(em & Sb[kB0 + j]) & 1u) ? -v : v;
      }
      const uint32_t ij = ea.y & 0x7fffffffu;
      for (size_t j = threadIdx.x; j < npair; j += blockDim.x) sG[j] = gather_pk(I2, ij, j);
      __syncthreads();
      const uint32_t sgn0 = ea.y >> 31;
#pragma unroll
      for (int r = 0; r < GATHER_TILE_R; ++r) {
        const uint32_t sgnA = sgn0 ^ par[r];
        double a = 0.0;
        for (uint32_t y = xb0[r]; y < xb1[r]; ++y) {
          const uint2 eb = ellB[size_t(y - base[r]) * nB + ibr[r]];
          const double tv = sT[eb.x - kB0];
          if (tv == 0.0) continue;
          const double v = sG[eb.y & 0x7fffffffu];
          a += (sgnA ^ (eb.y >> 31)) ? -v * tv : v * tv;
        }
        acc[r] += a;
      }
    }
#pragma unroll
    for (int r = 0; r < GATHER_TILE_R; ++r)
      if (xb1[r] > xb0[r] && acc[r] != 0.0) Wb[size_t(ia - bA0) * blkB + (ibr[r] - bB0)] += acc[r];
    __syncthreads();
  }
}

// ---- setup kernels -----------------------------------------------------------------------------
template <class I1T, class I2T>
__global__ void gather_single_setup(size_t n, const uint64_t *S, const uint32_t *off, const uint2 *nb,
                                    I1T I1, I2T I2, double *Fs, uint64_t *Ra, uint64_t *Rb) {
  const size_t x = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (x >= n) return;
  const uint64_t sx = S[x];
  for (uint32_t e = off[x]; e < off[x + 1]; ++e) {
    const uint64_t sy = S[nb[e].x];
    const int i = __ffsll(sx & ~sy) - 1, a = __ffsll(sy & ~sx) - 1;
    const int lo = i < a ? i : a, hi = i < a ? a : i;
    double f = I1.Value(2 * a, 2 * i);
    for (uint64_t m = sx; m; m &= m - 1) {
      const int r = __ffsll(m) - 1;
      f += I2.Value(2 * a, 2 * i, 2 * r, 2 * r) - I2.Value(2 * a, 2 * r, 2 * r, 2 * i);
    }
    Fs[e] = f;
    Ra[e] = ((uint64_t(1) << hi) - 1) & ~((uint64_t(1) << lo) - 1);
    Rb[e] = ((uint64_t(1) << (hi + 1)) - 1) & ~((uint64_t(1) << (lo + 1)) - 1);
  }
}

__global__ void gather_nb_setup(size_t n, size_t npair, const uint64_t *S, const double *I2pk, double *NB) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n * npair) return;
  const size_t pair = idx / n, z = idx % n;
  double acc = 0.0;
  for (uint64_t m = S[z]; m; m &= m - 1) {
    const size_t r = __ffsll(m) - 1;
    acc += gather_pk(I2pk, pair, r * (r + 1) / 2 + r);
  }
  NB[idx] = acc;
}

__global__ void gather_double_setup(size_t m, const uint32_t *orb, const double *I2pk, double *V) {
  const size_t e = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= m) return;
  const uint32_t o = orb[e];
  const size_t I = o & 255, J = (o >> 8) & 255, A = (o >> 16) & 255, B = (o >> 24) & 255;
  V[e] = gather_pk(I2pk, gather_pair(A, I), gather_pair(B, J)) - gather_pk(I2pk, gather_pair(A, J), gather_pair(B, I));
}

template <class I1T>
__global__ void gather_i1_check(size_t norb, I1T I1, double *maxdiff) {
  const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= norb * norb) return;
  const size_t a = k / norb, i = k % norb;
  const double d = I1.Value(int(2 * a), int(2 * i)) - I1.Value(int(2 * a + 1), int(2 * i + 1));
  if (d != 0.0) maxdiff[0] = 1.0;
}

// ---- host-side tables ---------------------------------------------------------------------------
struct GatherSet {
  size_t n = 0;
  thrust::device_vector<uint64_t> S, eps, Rs_a, Rs_b, dRa, dRb;
  thrust::device_vector<uint32_t> off, nb, doff, dket, dsig;
  thrust::device_vector<double> F, NB, V;
  thrust::device_vector<uint32_t> ell;   // 2 words per entry: (ket, ent), column-major so lanes coalesce

  const uint2 *ellp() const { return reinterpret_cast<const uint2 *>(thrust::raw_pointer_cast(ell.data())); }
  const uint64_t *Sp() const { return thrust::raw_pointer_cast(S.data()); }
  const uint64_t *epsp() const { return thrust::raw_pointer_cast(eps.data()); }
  const uint32_t *offp() const { return thrust::raw_pointer_cast(off.data()); }
  const uint2 *nbp() const { return reinterpret_cast<const uint2 *>(thrust::raw_pointer_cast(nb.data())); }

  template <class I1T, class I2T>
  void build(const std::vector<uint64_t> &str, size_t norb, const I1T &I1, const I2T &I2,
             const double *I2pk, bool singles, bool doubles) {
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
    if (singles) {
      F.resize(std::max<size_t>(m, 1)); Rs_a.resize(std::max<size_t>(m, 1)); Rs_b.resize(std::max<size_t>(m, 1));
      gather_single_setup<<<(n + 127) / 128, 128>>>(n, thrust::raw_pointer_cast(S.data()), thrust::raw_pointer_cast(off.data()),
          reinterpret_cast<const uint2 *>(thrust::raw_pointer_cast(nb.data())), I1, I2,
          thrust::raw_pointer_cast(F.data()), thrust::raw_pointer_cast(Rs_a.data()), thrust::raw_pointer_cast(Rs_b.data()));
      NB.resize(n * npair);
      gather_nb_setup<<<(n * npair + 255) / 256, 256>>>(n, npair, thrust::raw_pointer_cast(S.data()), I2pk, thrust::raw_pointer_cast(NB.data()));
    }
    if (doubles) {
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
      dsig.assign(sig.begin(), sig.end());
      dRa.assign(ra.begin(), ra.end());
      dRb.assign(rb.begin(), rb.end());
      thrust::device_vector<uint32_t> dorb(orb.begin(), orb.end());
      V.resize(std::max<size_t>(ket.size(), 1));
      gather_double_setup<<<(ket.size() + 255) / 256, 256>>>(ket.size(), thrust::raw_pointer_cast(dorb.data()), I2pk,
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
  int smem_limit = 200 * 1024;
  int force_smem = -1, force_bt = -1;   // SBD_GATHER_SMEM / SBD_GATHER_BT: 0/1 to force, unset = automatic
  const double *I2pk = nullptr;
  size_t norb_ = 0;

  template <class I1T, class I2T>
  bool build(const std::vector<uint64_t> &as, const std::vector<uint64_t> &bs, size_t norb, const I1T &I1,
             const I2T &I2, const double *I2pk_dev, int mode) {
    ok = false;
    auto fail = [&](const char *why) { std::cout << " SBD gather path disabled: " << why << std::endl; return false; };
    if (norb > 62) return fail("more than 62 orbitals");
    if (as.empty() || bs.empty() || as.size() >= (size_t(1) << 31) || bs.size() >= (size_t(1) << 31)) return fail("string count");
    for (const auto *set : {&as, &bs}) {
      const int ne = gather_popc((*set)[0]);
      for (uint64_t s : *set)
        if (gather_popc(s) != ne || (norb < 64 && (s >> norb) != 0)) return fail("strings with differing electron count or bits beyond norb");
    }
    thrust::device_vector<double> flag(1, 0.0);
    gather_i1_check<<<(norb * norb + 127) / 128, 128>>>(norb, I1, thrust::raw_pointer_cast(flag.data()));
    cudaDeviceSynchronize();
    if (double(flag[0]) != 0.0) return fail("one-body integrals are not spin symmetric");
    I2pk = I2pk_dev;
    norb_ = norb;
    if (const char *e = std::getenv("SBD_GATHER_SMEM")) force_smem = std::atoi(e);
    if (const char *e = std::getenv("SBD_GATHER_BT")) force_bt = std::atoi(e);
    const bool singles = mode & (16 | 64), doubles = mode & (32 | 128);
    shared = (as == bs);
    A.build(as, norb, I1, I2, I2pk, singles, doubles);
    if (!shared) B.build(bs, norb, I1, I2, I2pk, singles, doubles);
    ok = true;
    std::cout << " SBD gather tables: alpha strings " << as.size() << (shared ? " (shared with beta)" : "")
              << ", beta strings " << bs.size() << ", single entries " << A.nb.size() / 2
              << ", double entries " << A.dket.size() << std::endl;
    return true;
  }

  void set_support(const std::vector<uint64_t> &l) {     // l sorted ascending, packed (ia << 32 | ib)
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
    constexpr int BS = GATHER_SS_BS, BSAB = GATHER_AB_BS;

    if (term == 0) {                              // shared-memory tile when the row fits
      const size_t npair = size_t(norb_) * (norb_ + 1) / 2;
      const size_t smem = (kS + npair) * sizeof(double);
      // the register-tiled staging wins on dense vectors and loses on a sparse sector support
      const bool want_smem = force_smem >= 0 ? force_smem != 0 : !has_list;
      if (want_smem && smem <= size_t(smem_limit) && blkA > 0) {
        const size_t iaN = blkA, cnt = iaN > size_t(rank) ? (iaN - rank + size - 1) / size : 0;
        if (cnt == 0) return true;
        cudaFuncSetAttribute(gather_ab_smem_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
        gather_ab_smem_kernel<<<dim3(cnt), GATHER_TILE_BLOCK, smem>>>(size_t(rank), size_t(size), lp,
            has_list ? thrust::raw_pointer_cast(list_off.data()) : nullptr, r.bA0, r.bA1, r.bB0, r.bB1, r.kA0, r.kA1,
            r.kB0, r.kB1, blkB, kS, Tp, Wp, SA.n, SA.Sp(), SA.epsp(), SA.offp(), SA.nbp(), SB.n, SB.Sp(), SB.offp(),
            SB.nbp(), SB.ellp(), I2pk, npair);
        cudaDeviceSynchronize();
        return true;
      }
    }
    if ((term == 3 || term == 4) && (force_bt < 0 || force_bt != 0)) {   // beta terms: transposed T, ib-major bras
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
#define GATHER_ARGS_T first, count, lt, r.bA0, r.bA1, r.bB0, r.bB1, r.kA0, r.kA1, r.kB0, r.kB1, blkA, blkB, rcpA, kAs, Ttp, Wp
      if (term == 3)
        gather_sbt_kernel<<<grid, BS>>>(GATHER_ARGS_T, SB.n, SB.offp(), SB.nbp(), thrust::raw_pointer_cast(SB.F.data()),
                                        thrust::raw_pointer_cast(SB.Rs_b.data()), SA.n, SA.Sp(),
                                        thrust::raw_pointer_cast(SA.NB.data()));
      else
        gather_dbt_kernel<<<grid, BS>>>(GATHER_ARGS_T, SB.n, thrust::raw_pointer_cast(SB.doff.data()),
                                        thrust::raw_pointer_cast(SB.dket.data()), thrust::raw_pointer_cast(SB.dsig.data()),
                                        thrust::raw_pointer_cast(SB.V.data()), thrust::raw_pointer_cast(SB.dRb.data()), SA.Sp());
#undef GATHER_ARGS_T
      cudaDeviceSynchronize();
      return true;
    }
    const size_t total = has_list ? list.size() : size_t(r.bA1 - r.bA0) * blkB;
    const size_t chunk = (total + size - 1) / size;
    const size_t first = std::min(total, chunk * size_t(rank));
    const size_t count = std::min(chunk, total - first);
    if (count == 0) return true;
    const dim3 grid((count + BS - 1) / BS);
#define GATHER_ARGS first, count, lp, r.bA0, r.bA1, r.bB0, r.bB1, r.kA0, r.kA1, r.kB0, r.kB1, blkB, rcpB, kS, Tp, Wp
    switch (term) {
      case 0:
        gather_ab_kernel<<<dim3((count + BSAB - 1) / BSAB), BSAB>>>(GATHER_ARGS, SA.n, SA.Sp(), SA.epsp(), SA.offp(), SA.nbp(), SB.n, SB.Sp(),
                                       SB.offp(), SB.nbp(), SB.ellp(), I2pk);
        break;
      case 1:
        gather_sa_kernel<<<grid, BS>>>(GATHER_ARGS, SA.n, SA.offp(), SA.nbp(), thrust::raw_pointer_cast(SA.F.data()),
                                       thrust::raw_pointer_cast(SA.Rs_a.data()), SB.n, SB.Sp(),
                                       thrust::raw_pointer_cast(SB.NB.data()));
        break;
      case 2:
        gather_da_kernel<<<grid, BS>>>(GATHER_ARGS, SA.n, thrust::raw_pointer_cast(SA.doff.data()),
                                       thrust::raw_pointer_cast(SA.dket.data()), thrust::raw_pointer_cast(SA.dsig.data()),
                                       thrust::raw_pointer_cast(SA.V.data()), thrust::raw_pointer_cast(SA.dRa.data()), SB.Sp());
        break;
      case 3:
        gather_sb_kernel<<<grid, BS>>>(GATHER_ARGS, SB.n, SB.offp(), SB.nbp(), thrust::raw_pointer_cast(SB.F.data()),
                                       thrust::raw_pointer_cast(SB.Rs_b.data()), SA.n, SA.Sp(),
                                       thrust::raw_pointer_cast(SA.NB.data()));
        break;
      default:
        gather_db_kernel<<<grid, BS>>>(GATHER_ARGS, SB.n, thrust::raw_pointer_cast(SB.doff.data()),
                                       thrust::raw_pointer_cast(SB.dket.data()), thrust::raw_pointer_cast(SB.dsig.data()),
                                       thrust::raw_pointer_cast(SB.V.data()), thrust::raw_pointer_cast(SB.dRb.data()), SA.Sp());
        break;
    }
#undef GATHER_ARGS
    cudaDeviceSynchronize();
    return true;
  }
};

} // namespace sbd

#endif
