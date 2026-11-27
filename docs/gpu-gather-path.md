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
fewer than 2^31 strings per set. Not exercised: alpha set different from the beta set, other spin multiplicities, more than two nodes.

## Interface for projected inputs

When the input vector is known to vanish outside a set of determinants and the output rows outside it are discarded (a symmetry-projected selected-CI
overlay, for example), `MultTPBThrust::set_live_determinants(bras)` restricts every term to those bras (ascending, packed `ia << 32 | ib`).
`set_gather_enabled(false/true)` switches the path off and on between calls, which is how a caller can compare against the original kernels.

## Launch geometry

The two alpha-beta kernels carry `__launch_bounds__`, which caps their register allocation at 64: tile kernel 512 threads x 2 blocks per SM,
non-tile kernel 128 threads x 6 blocks per SM. Measured on nvhpc 26.3 through 26.11 this is 9-46% faster on the dense tile kernel and 6-12% on the sparse one.
The values are macros with the `SBD_TPB_BLOCK_SIZE` convention (`SBD_GATHER_TILE_BLOCK_SIZE`, `SBD_GATHER_TILE_MIN_BLOCKS_PER_SM`,
`SBD_GATHER_AB_BLOCK_SIZE`, `SBD_GATHER_AB_MIN_BLOCKS_PER_SM`, `SBD_GATHER_BLOCK_SIZE`, `SBD_GATHER_TILE_ROWS`). The tile width 8 is a sharp optimum.

## Validation

SBD's test suite does not exercise the Thrust multiply. The path was validated by energy against the original kernels on H2O (1 to 32 GPUs, adet/bdet layouts
1x1x1 to 1x4x1) and, through a projection overlay, by comparing the reduced `H*x` with the original kernels (relative difference about 1e-15).
The benchmarking repository (`report/sbd-gpu-tuning/` of RIKEN-RCCS/block1-eeas) has the measurements and the procedure.
