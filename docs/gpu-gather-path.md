# Bra-driven gather multiply for the TPB Thrust path

`include/sbd/chemistry/tpb/mult_gather_thrust.h` replaces the per-pair kernels of `MultTPBThrust::run` with kernels in which one thread owns one
bra determinant and gathers over the excitations that reach it. There are no atomics and no `det_I` array, and matrix elements come from
per-excitation tables instead of being rebuilt from bit strings. The signs reproduce SBD's own `parity()` and `TwoExcite()` exactly, so the
energies agree with the original kernels to rounding.

## Enabling

Configure with `-DSBD_USE_GATHER_MULT=ON` (Thrust backend). The path is then used by default; set `SBD_GATHER_MULT=0` in the environment to run the
original kernels from the same binary. Without the option nothing changes: the header is not included and `gather_apply` is a stub that returns false.

The path checks what its tables assume when `MultTPBThrust::Init` builds them, prints ` SBD gather path disabled: <reason>` and leaves the
original kernels in charge if a check fails. Supported: real spin-symmetric integrals, at most 62 orbitals, one electron count per string set,
fewer than 2^31 strings per set. Beyond 62 orbitals the original kernels run. Alpha and beta sets may differ in content, length and electron count.

## Interface for projected inputs

When the input vector is known to vanish outside a set of determinants and the output rows outside it are discarded (a symmetry-projected selected-CI
overlay, for example), `MultTPBThrust::set_live_determinants(bras)` restricts every term to those bras (ascending, packed `ia << 32 | ib`).
`set_gather_enabled(false/true)` switches the path off and on between calls, which is how a caller can compare against the original kernels.

## Alpha-beta kernel

One block owns one alpha string and computes its bras: all of them in degree order, or only the live ones when a support list is set. For each alpha
neighbour the block either stages the T row and the integral row in shared memory or reads T directly from global memory, whichever moves fewer
32-byte sectors (`kS * 8 / 32` coalesced against roughly `live bras * beta degree` scattered). Dense blocks stage and sparse ones gather, so the same
kernel serves a full product space and a sparse sector support without a threshold.

The rank's ket range `kS` is staged in the fewest equal chunks that keep `SBD_GATHER_TILE_MIN_BLOCKS_PER_SM` blocks on an SM, sized so that two alpha
neighbours share a staging round (`SBD_GATHER_XB`) when they fit; a range that fits is a single chunk. Any adet x bdet layout therefore stages.

## Wavefunction exchange

With `SBD_USE_NCCL` the 2-D slide of the multiply uses `ncclSend`/`ncclRecv` on `b_nccl_comm`, for the original kernels too, so layouts with
adet x bdet larger than a node work where MPI cannot send device buffers between nodes. The correlation (RDM) code still uses the MPI slide.

## Launch geometry

The alpha-beta kernel carries `__launch_bounds__` (512 threads x 2 blocks per SM, which caps its register allocation at 64). The values are macros with the `SBD_TPB_BLOCK_SIZE` convention
(`SBD_GATHER_TILE_BLOCK_SIZE`, `SBD_GATHER_TILE_MIN_BLOCKS_PER_SM`, `SBD_GATHER_BLOCK_SIZE`, `SBD_GATHER_TILE_ROWS`, `SBD_GATHER_XB`).

## Validation

SBD's test suite does not exercise the Thrust multiply. The path was validated by energy against the original kernels on H2O (1 to 32 GPUs, adet/bdet layouts
1x1x1 to 1x4x1), on open shells and unequal string sets against PySCF FCI, on converged selected-CI runs up to 1.4e10 determinants
(16 GPUs) and, through a projection overlay, by comparing the reduced `H*x` with the original kernels (relative difference about 1e-15).
The benchmarking repository (`report/sbd-gpu-tuning/` of RIKEN-RCCS/block1-eeas) has the measurements and the procedure.
