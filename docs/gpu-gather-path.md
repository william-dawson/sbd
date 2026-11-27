# Bra-driven gather path for the TPB Hamiltonian multiply (Thrust/CUDA)

`include/sbd/chemistry/tpb/gather.h` replaces the per-pair kernels of `MultTPBThrust::run` with kernels
in which one thread owns one bra determinant and gathers over the excitations that reach it. There are no
atomics and no `det_I` array, and matrix elements come from per-excitation tables instead of being rebuilt
from bit strings. The signs reproduce SBD's own `parity()`/`TwoExcite()` exactly.

## Enabling

Off by default; the original kernels run unchanged. Set `SBD_TUNE_MODE` in the environment of every rank:

| value | meaning |
|---|---|
| `248` (= 255 without the legacy bits) | alpha-beta, single/double alpha, single/double beta all through the gather path |
| 8, 16, 32, 64, 128 | alpha-beta, single-alpha, double-alpha, single-beta, double-beta individually |
| unset / `0` | original kernels |

`SBD_GATHER_SMEM` (0/1) and `SBD_GATHER_BT` (0/1) force the shared-memory alpha-beta tile and the transposed beta
terms; the defaults pick them per workload.

## What it assumes (checked at build time, falls back to the original kernels otherwise)

real spin-symmetric integrals, at most 62 orbitals, one electron count per string set, strings that fit the
SBD bit layout, fewer than 2^31 strings. Not tested: alpha set different from the beta set, other spin
multiplicities, more than 2 nodes.

## Launch bounds and toolchains

The two alpha-beta kernels carry `__launch_bounds__` (tile kernel: 512 threads, 2 blocks per SM; non-tile kernel: 128 threads, 6 blocks per SM), which caps their register
allocation. Measured on nvhpc 26.3-26.11 this takes the dense alpha-beta kernel from 6.5 s to 3.7 s on the older releases (26.11 already allocated better: 4.0 s to 3.7 s) and the
sector one by 6%. Override with `-DGATHER_TILE_NOLB`, `-DGATHER_AB_NOLB`, or set `GATHER_TILE_BLOCK`, `GATHER_TILE_MINB`, `GATHER_AB_BS`, `GATHER_AB_MINB`, `GATHER_SS_BS`
(and `-DGATHER_SS_LBOUND -DGATHER_SS_MINB=6` for the single/double kernels, worth about 1%). The tile width `GATHER_TILE_R` = 8 is a sharp optimum (4, 6, 10 and 16 are slower).
On nvhpc 26.11 the CUDA 12.9 toolkit (`-DSBD_GPU_ARCH=cc100,cuda12.9`) is a further 2-12% on the sector alpha-beta and the single/double kernels.

## Phase timers

`SBD_PHASE_TIMERS=1` prints device-synchronised wall-clock buckets for each Davidson phase and for the
multiply's parts (`include/sbd/chemistry/tpb/phase_timer.h`). It perturbs overlap slightly; take headline
numbers from a run without it.

Measurements, validation procedure and the campaign log live in the benchmarking repository
(`report/sbd-gpu-tuning/` of RIKEN-RCCS/block1-eeas).
