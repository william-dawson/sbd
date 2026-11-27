// Env-gated phase timers (SBD_PHASE_TIMERS=1): device-synchronised wall-clock buckets for Davidson (lane 0)
// and for the multiply (lane 1). Off by default: every call is one branch on a cached flag.
#ifndef SBD_PHASE_TIMER_H
#define SBD_PHASE_TIMER_H
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mpi.h>
#if defined(__CUDACC__)
#include <cuda_runtime.h>
#define SBD_PT_SYNC() cudaDeviceSynchronize()
#elif defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define SBD_PT_SYNC() hipDeviceSynchronize()
#else
#define SBD_PT_SYNC() ((void)0)
#endif
namespace sbd {
struct PhaseTimer {
  static constexpr int N = 16;
  static inline double acc[N] = {};
  static inline std::chrono::high_resolution_clock::time_point last[2];
  static bool on() { static const bool v = std::getenv("SBD_PHASE_TIMERS") != nullptr; return v; }
  static void begin(int lane) { if (!on()) return; SBD_PT_SYNC(); last[lane] = std::chrono::high_resolution_clock::now(); }
  static void mark(int lane, int i) {
    if (!on()) return;
    SBD_PT_SYNC();
    auto t = std::chrono::high_resolution_clock::now();
    acc[i] += std::chrono::duration<double>(t - last[lane]).count();
    last[lane] = t;
  }
  static void report() {
    if (!on()) return;
    static const char *name[N] = {"davidson: multiply (H*x incl. fill)", "davidson: inner products H=C^T HC", "davidson: small LAPACK eig",
      "davidson: W,R updates (axpy)", "davidson: allreduce W,R + scale", "davidson: normalize W,R", "davidson: correction + Gram-Schmidt",
      "davidson: bookkeeping", "mult: slide copy + Wb init", "mult: slide sync wait", "mult: final allreduce of Wb",
      "mult: alpha-beta tasks", "mult: beta tasks (single+double)", "mult: alpha tasks (single+double)", "", ""};
    double mx[N]; MPI_Allreduce(acc, mx, N, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    int r; MPI_Comm_rank(MPI_COMM_WORLD, &r);
    if (r == 0) for (int i = 0; i < N; i++) if (name[i][0]) std::printf(" PHASE %-40s rank0 %10.4f  max %10.4f\n", name[i], acc[i], mx[i]);
  }
};
}
#endif
