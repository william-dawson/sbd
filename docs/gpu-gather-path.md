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

## Phase timers

`SBD_PHASE_TIMERS=1` prints device-synchronised wall-clock buckets for each Davidson phase and for the
multiply's parts (`include/sbd/chemistry/tpb/phase_timer.h`). It perturbs overlap slightly; take headline
numbers from a run without it.

Measurements, validation procedure and the campaign log live in the benchmarking repository
(`report/sbd-gpu-tuning/` of RIKEN-RCCS/block1-eeas).
