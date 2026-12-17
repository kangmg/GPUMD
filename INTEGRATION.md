# Upstream integration: 2026-12-17

Base: upstream `brucefan1983/GPUMD` `30acf2cf` (past `v5.9.1`, `Merge pull request #2025 from brucefan1983/fix-nep-neighbor-limits`).
Fork base: `origin/master` `c90676f28f5089c859bb33e9c4679376f7f179d8`.
Branch: `integrate/upstream-20261217` (worktree `/home/kangmg/.local/opt/GPUMD-upstream-20261217`).

The original checkout (`/home/kangmg/.local/opt/GPUMD`, `master` @ `a0cb5679`) and installed symlinks (`~/.local/bin/{gpumd,nep}`) remain **unchanged** so `nepstill` continues working without disruption.

## Patch disposition

1. **WSL2 `compute_extrapolation` managed-memory fix (`src/measure/extrapolation.{cu,cuh}`)** — **DROPPED (superseded by upstream).**
   Upstream commits `e8dc7498`, `72fafd5d`, `ae23c94a`, and `0f123921` moved the files to `src/measure/extrapolation/extrapolation.{cu,cuh}`, eliminated every remaining `Memory_Type::managed` allocation across `src/` (0 occurrences remain), and added stricter ASI dimension/finiteness validation. `git diff upstream/master..HEAD -- src/` is empty.
2. **`torchnep/` + `.github/workflows/torchnep-{test,publish}.yml`** — **PRESERVED.**
   Upstream `brucefan1983/GPUMD` still does not include `torchnep/` (PR #1574). All library code under `torchnep/torchnep/` is bit-for-bit identical to `origin/master` (`c90676f2`).
   Because upstream PR #1771 moved `tests_pytest/` to `tests/pytest/` and PR #1879 converted its `qnep_mode2_*.txt` fixtures to `format_version 1`, the two legacy `nep4_charge2` test fixtures were vendored into `torchnep/tests/data/qnep_mode2_{water,BaTiO3}_legacy.txt`, test/benchmark/workflow paths were updated to `tests/pytest/`, and `torchnep/tests/test_qnep_gpumd.py::run_gpumd_case` converts legacy models through `potentials/nep/nep_model_converter.py` when invoking `gpumd`.

## Major upstream additions since fork base (`5f764400` -> `30acf2cf`)

- **ReaxFF with QEq** (PR #1961, #2024): `potential reaxff.txt` wrapping standard van Duin `ffield.reax` files, FP32 (`precision single`, default) or FP64 (`precision double`), dynamic QEq (`qeq 1`, dual Jacobi-preconditioned CG with 4th-order charge extrapolation) or fixed charges, optional low-gradient dispersion (`lgvdw 1`), real-time charge output via `dump_xyz ... charge`, and total virial for pressure/NPT. Constraints: periodic box thickness >= `2 * (nonb_cut + 1.0)` Å, no `add_efield`, standalone potential only, per-atom virial is not exact microscopic heat flux.
- **Native reaction/structure analysis**: `compute_react_count` (PR #1921), `compute_cluster` (PR #1975), `compute_cna` (PR #1969), `compute_sro` (PR #1955), native powder XRD (PR #1910).
- **Sampling & potentials**: GCMC (PR #1980), REMD-NPT (PR #1897), `qnep3` self-energy correction (PR #1860), MEAM-CUDA (PR #1940), DFT-D3 zero damping (PR #1935), NEP-spin.
- **NEP trainer & licensing**: NVRTC static JIT compilation for `nep`, `format_version 1` `nep.txt` (PR #1879), changed `nep` defaults (`basis_size 8 8`, `lambda_f 2.0`, `lambda_v 0.2`, PR #1953), LGPL-3.0-or-later relicensing (PR #1814).

## Build and verification

From `/home/kangmg/.local/opt/GPUMD-upstream-20261217/src`:

```sh
make -j4 gpumd nep gnep CC=/usr/local/cuda-12.6/bin/nvcc CUDA_ARCH=-arch=sm_86
```

- Build passed (exit 0, 2m58s) on CUDA 12.6 / `sm_86` (RTX 3080).
- Binary SHA256s:
  - `src/gpumd`: `e25051611e7b944194a75cbe5272379504eefe834c9f1d464569a4098189d89a`
  - `src/nep`: `271a5ea5c7f7bb6c6c31f7fe731aebd16836f2f919170bb7579be7d9d7230cbe`
  - `src/gnep`: `2f8ce36bb2dd83fa6487df2961ac458a9c2aa8879a1547af731c2151ed31f190`
- `torchnep` CPU pytest (`CUDA_VISIBLE_DEVICES=`): **280 passed, 8 skipped** (0 failed).
- `potentials/nep/nep_model_converter.py`: verified exit 0 on legacy `nep4`, `nep4_zbl` (universal and flexible), `nep4` multicut, and `torchnep.qnep` `nep4_charge2` exports; verified `diff -w` = 0 lines against upstream's converted `tests/pytest/fixtures/models/qnep_mode2_{water,BaTiO3}.txt`.
- **GPU runtime qualification pending**: GPU 0 was continuously occupied by another workload (10.9–11.9 GiB / 12.3 GiB VRAM, 51–100% utilization), so no live GPU MD/ReaxFF/extrapolation/qNEP parity run was executed per host single-GPU policy.

## Deployment blockers (before replacing `~/.local/bin/{gpumd,nep}` or `nepstill` pins)

Do **not** replace `/home/kangmg/.local/opt/GPUMD` (`a0cb5679`) or update `nepstill`'s `_GPUMD_REF`/`DEFAULT_GPUMD_REF`/`GPUMD_REF` until these breaking changes are addressed in `nepstill` and its dependencies:

1. **Legacy `nep4` `nep.txt` support was dropped (PR #1879).**
   Upstream `gpumd` and `nep` now require `format_version 1` (`nep <N> <elems>`, `format_version 1`, `model <name>`, channel-major `c_ij`, `@ parameters`, `@ q_scaler`).
   - `calorine==3.5` (`CPUNEP`, `read_model`) **fails** (`OSError: Failed to parse line 5`) on `format_version 1` files.
   - `torchnep` (and `nepstill` parsers in `active_set.py`, `harness/nep_widen.py`, `samplers/skmd/backends.py`, `train/nep.py`) still read/write legacy `nep4*` format. Existing legacy models must be converted with `potentials/nep/nep_model_converter.py` to run under the new `gpumd`.
2. **`dump_exyz` was removed (PR #1646).**
   `nepstill/active_learning/gpumd_protocol.py` must migrate to `dump_xyz <stride> dump.xyz velocity force` (confirmed `dump_xyz` outputs `vel:R:3` in Å/fs via `1.0 / TIME_UNIT_CONVERSION` and `forces:R:3` in eV/Å, matching `gpumd_io.py`).
3. **`compute_extrapolation` now requires `nep_file <path>`.**
   `gpumd_protocol.py` currently omits `nep_file nep.txt`.
4. **`active` syntax changed (PR #2014).**
   Multiple `potential` lines now require `potential_mode sum|average` and cannot be paired with `active`. `gpumd_protocol.py::_write_active_run_in` must switch to a single `potential <nep0>` plus `active <interval> 0 0 0 <threshold> <nep1> [<nep2> ...]`.
5. **Upstream `gnep` (`src/main_gnep/fitness.cu`) still writes legacy `nep5`/`nep5_zbl`**, which upstream `gpumd` (`format_version 1` only) and `nep_model_converter.py` do not accept.
6. **ReaxFF can be used immediately via the standalone binary** `/home/kangmg/.local/opt/GPUMD-upstream-20261217/src/gpumd` without affecting `nepstill` or `~/.local/bin/gpumd`.
