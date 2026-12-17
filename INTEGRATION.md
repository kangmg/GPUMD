# Upstream integration: 2026-12-17

Base: upstream `brucefan1983/GPUMD` `30acf2cf` (past `v5.9.1`, `Merge pull request #2025 from brucefan1983/fix-nep-neighbor-limits`).
Fork base: `origin/master` `c90676f28f5089c859bb33e9c4679376f7f179d8`.
Branch: `integrate/upstream-20261217` (worktree `/home/kangmg/.local/opt/GPUMD-upstream-20261217`).

The original checkout (`/home/kangmg/.local/opt/GPUMD`, `master` @ `a0cb5679`) and installed symlinks (`~/.local/bin/{gpumd,nep}`) remain **unchanged** so `nepstill` continues working without disruption.

## Patch disposition

All local fork branches and worktrees were audited against `origin/master` (`c90676f2`) and `upstream/master` (`30acf2cf`), including `/home/kangmg/.local/opt/GPUMD` (`master` @ `a0cb5679`), `/home/kangmg/.local/opt/GPUMD-upstream-20260911` (`integrate/upstream-20260911-wsl2`), `/home/kangmg/projects/GPUMD-worktrees/{qnep-native-review-20260918,qnep-nepstill-review-20260917,torchnep-update-20260915}`, and local branches `add-torchnep`, `feat/qnep-mode2-training-20260916`, `feat/qnep-mode2-20260915`, `fix/wsl2-extrapolation-managed-memory`, and `update/torchnep-20260915`. Every active fork branch is an ancestor of `origin/master` (`c90676f2`); only the historical `torchnep-pr` snapshot (`71190e2d`, superseded by `1.0.5a1+qnep3`) lies outside `origin/master`.

1. **WSL2 `compute_extrapolation` managed-memory fix (`src/measure/extrapolation.{cu,cuh}`)** — **DROPPED (superseded by upstream and runtime-verified on WSL2 RTX 3080).**
   Upstream commits `e8dc7498`, `72fafd5d`, `ae23c94a`, and `0f123921` moved the files to `src/measure/extrapolation/extrapolation.{cu,cuh}`, eliminated every remaining `Memory_Type::managed` / `cudaMallocManaged` allocation across `src/` (0 occurrences remain), and added stricter ASI dimension/finiteness validation. `git diff upstream/master..HEAD -- src/` is empty.
2. **`torchnep/` + `.github/workflows/torchnep-{test,publish}.yml`** — **PRESERVED.**
   Upstream `brucefan1983/GPUMD` still does not include `torchnep/` (PR #1574). All library code under `torchnep/torchnep/` is bit-for-bit identical to `origin/master` (`c90676f2`).
   Because upstream PR #1771 moved `tests_pytest/` to `tests/pytest/` and PR #1879 converted its `qnep_mode2_*.txt` fixtures to `format_version 1`, the two legacy `nep4_charge2` test fixtures were vendored into `torchnep/tests/data/qnep_mode2_{water,BaTiO3}_legacy.txt`, test/benchmark/workflow paths were updated to `tests/pytest/`, and `torchnep/tests/test_qnep_gpumd.py::run_gpumd_case` converts legacy models through `potentials/nep/nep_model_converter.py` when invoking upstream `gpumd` while automatically falling back to the legacy model if `GPUMD_QNEP_BINARY` points to a pre-`format_version 1` binary.

## Major upstream additions since fork base (`5f764400` -> `30acf2cf`)

- **ReaxFF with QEq** (PR #1961, #2024): `potential reaxff.txt` wrapping standard van Duin `ffield.reax` files, FP32 (`precision single`, default) or FP64 (`precision double`), dynamic QEq (`qeq 1`, dual Jacobi-preconditioned CG with 4th-order charge extrapolation) or fixed charges, optional low-gradient dispersion (`lgvdw 1`), real-time charge output via `dump_xyz ... charge`, and total virial for pressure/NPT. Constraints: periodic box thickness >= `2 * (nonb_cut + 1.0)` Å, no `add_efield`, standalone potential only, per-atom virial is not exact microscopic heat flux.
- **Native reaction/structure analysis**: `compute_react_count` (PR #1921), `compute_cluster` (PR #1975), `compute_cna` (PR #1969), `compute_sro` (PR #1955), native powder XRD (PR #1910).
- **Sampling & potentials**: GCMC (PR #1980), REMD-NPT (PR #1897), `qnep3` self-energy correction (PR #1860), MEAM-CUDA (PR #1940), DFT-D3 zero damping (PR #1935), NEP-spin.
- **NEP trainer & licensing**: NVRTC static JIT compilation for `nep`, `format_version 1` `nep.txt` and `nep_restart` (PR #1879), changed `nep` defaults (`basis_size 8 8`, `n_max 6 6`, `cutoff 8 4`, `lambda_f 2.0`, `lambda_v 0.2`, PR #1953), `model <name>` replacing `charge_mode`/`model_type`/`vdw` (`4dd81b59`), `force_weight` replacing `type_weight` (`4e7b2595`/`d126fce4`), LGPL-3.0-or-later relicensing (PR #1814).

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
- **Live RTX 3080 WSL2 GPU qualification (serialized with `flock ~/.nepstill/slots/gpu.lock`):**
  - **ReaxFF (`ffield.reax.cho`, 23-atom C3H14O6, 25 Å box):**
    - FP64 analytic vs central finite-difference forces (`h = 1e-5` Å): `max err = 2.29e-7 eV/Å` (O/H atoms `5.4e-11`–`1.4e-9 eV/Å`).
    - FP64 `tabulate 4096` vs analytic (`tabulate 0`): `ΔE = -1.26e-10 eV`, `max|ΔF| = 2.61e-8 eV/Å`.
    - FP32 (`precision single`) vs FP64 (`precision double`): `ΔE = -1.57e-5 eV`, `max|ΔF| = 3.29e-4 eV/Å`, `max|Δq| = 2.38e-7 e`.
    - Cross-check vs `/usr/bin/lmp_gpu` (`pair_style reaxff` + `fix qeq/reaxff`, using `EV_TO_KCAL_D = 23.060549`): force `RMSE = 5.21e-5 eV/Å` (`max|ΔF| = 2.14e-4 eV/Å`), QEq `max|Δq| = 7.20e-5 e` (`Σq = -4.8e-8 e`).
    - `minimize fire` + 500-step NVE (`dt = 0.1` fs, 300 K, FP64): `max|ΔE_tot| = 2.39e-4 eV` (`1.19e-5 eV/atom`).
    - Verified `lgvdw 1` (`ffield.reax.lg`), transition-metal oxide parameter sets (`ffield.reax.{ZnOH,V_O_C_H,Fe_O_C_H}`), `compute_react_count` (`react.{bond,coord,species}.out`), and clean input rejection for box thickness `< 22` Å and `add_efield`.
  - **WSL2 `compute_extrapolation` GPU parity (64-atom Si NEP4, `B_size = 170`):**
    - Upstream `30acf2cf` vs old WSL2-patched `a0cb5679`: `0.000e+00` per-atom max difference (`max_gamma = 46.671815`), `6.22e-5` relative diff vs `nepstill` Python `B_projection`, `gamma_high` early termination works, zero WSL2 segfault.
  - **`torchnep` GPU + `GPUMD_QNEP_BINARY` suite:**
    - Full `torchnep/tests` on CUDA with `GPUMD_QNEP_BINARY=.../src/gpumd`: **324 passed, 2 skipped** (0 failed, prior to adding the CPU fallback regression test below).
    - `torchnep/tests/test_qnep_gpumd.py` passes (6/6, including the fallback regression test) against **both** the new upstream `30acf2cf` binary (water `ΔE = 1.79e-5 eV`, `max|ΔF| = 1.62e-5 eV/Å`; BaTiO3 `ΔE = 1.11e-6 eV`, `max|ΔF| = 5.98e-6 eV/Å`) **and** the legacy-`nep4` binary (`/home/kangmg/.local/opt/GPUMD-upstream-20260911/src/gpumd`, `17dbf2c2`) via automatic legacy fallback. (The older v5.5 `a0cb5679` binary predates PR #1646's `dump_xyz` syntax.)
    - Full CPU-only `torchnep` pytest from `torchnep/` (`CUDA_VISIBLE_DEVICES=`, `TEST_DEVICE=cpu`): **281 passed, 8 skipped** (0 failed).
  - **Upstream `nep` NVRTC static JIT & `tests/pytest/`:**
    - `nep` training ran on GPU with both `nep_compile on` (`Compile specialized NEP training kernels with NVRTC (sm_86)`) and `nep_compile off`, emitting `format_version 1` `nep.txt`, `nep_restart`, and `# format_version 1` `loss.out` (verified readable by `calorine.nep.read_loss`).
    - Upstream `tests/pytest/{test_nep_seed,test_nep_train_outputs,test_box_validation,test_input_validation,test_model_validation,test_run_compatibility}.py`: **83 passed, 2 skipped, 0 failed**.
- `potentials/nep/nep_model_converter.py`: verified exit 0 on legacy `nep4`, `nep4_zbl` (universal and flexible), `nep4` multicut, and `torchnep.qnep` `nep4_charge2` exports; verified `diff -w` = 0 lines against upstream's converted `tests/pytest/fixtures/models/qnep_mode2_{water,BaTiO3}.txt`.

## Deployment blockers (before replacing `~/.local/bin/{gpumd,nep}` or `nepstill` pins)

Do **not** replace `/home/kangmg/.local/opt/GPUMD` (`a0cb5679`) or update `nepstill`'s `_GPUMD_REF`/`DEFAULT_GPUMD_REF`/`GPUMD_REF` until these breaking changes are addressed in `nepstill` and its dependencies:

1. **Legacy `nep4` `nep.txt` support was dropped (PR #1879).**
   Upstream `gpumd` and `nep` now require `format_version 1` (`nep <N> <elems>`, `format_version 1`, `model <name>`, channel-major `c_ij`, `@ parameters`, `@ q_scaler`).
   - `calorine==3.5` (`CPUNEP`, `GPUNEP`, and `read_model`) **fails** (`OSError: Failed to parse line 5`) on `format_version 1` files (`calorine.nep.read_loss` still parses the new `# format_version 1` `loss.out`).
   - `torchnep` (and `nepstill` parsers in `active_set.py`, `harness/nep_widen.py`, `samplers/skmd/backends.py`, `train/nep.py`) still read/write legacy `nep4*` format. Existing legacy models must be converted with `potentials/nep/nep_model_converter.py` to run under the new `gpumd`.
2. **`nep.restart` format changed (PR #1879).**
   New `nep.restart` adds `nep_restart`, `energy_reference`, and `parameters` header lines and reorders `c_ij` to channel-major. `nepstill` warm-starts (`active_learning/committee.py`) and `fine_tune` runs (`train/nep.py`, including NEP89 foundation) cannot reuse legacy bare 2-column `mu sigma` restarts unless converted with `nep_model_converter.py --restart ... --restart-output ...`.
3. **`nep.in` keywords `charge_mode`, `model_type`, `vdw`, and `type_weight` were removed (`4dd81b59`, `4e7b2595`, `d126fce4`).**
   Upstream `nep` rejects `charge_mode` (must use `model qnep1|qnep2|qnep3`) and `type_weight` (replaced by per-atom `force_weight` in `train.xyz`). `nepstill`'s `active_learning/md_distillation.py`, `train/qnep.py`, `train/torchnep.py`, and `examples/compare_charge_nep.py` still pass `charge_mode`.
4. **`dump_exyz` was removed (PR #1646).**
   `nepstill/active_learning/gpumd_protocol.py` (as well as `examples/run_liwnbo_md.sh` and `tests/fixtures/md_distill_v2/bin/gpumd`) must migrate to `dump_xyz <stride> dump.xyz velocity force` (confirmed `dump_xyz` outputs `vel:R:3` in Å/fs via `1.0 / TIME_UNIT_CONVERSION` and `forces:R:3` in eV/Å, matching `gpumd_io.py`).
5. **`compute_extrapolation` now requires `nep_file <path>`.**
   `gpumd_protocol.py` currently omits `nep_file nep.txt`.
6. **`active` syntax changed (PR #2014).**
   Multiple `potential` lines now require `potential_mode sum|average` and cannot be paired with `active`. `gpumd_protocol.py::_write_active_run_in` must switch to a single `potential <nep0>` plus `active <interval> 0 0 0 <threshold> <nep1> [<nep2> ...]`.
7. **Upstream `gnep` (`src/main_gnep/fitness.cu`) still writes legacy `nep5`/`nep5_zbl`**, which upstream `gpumd` (`format_version 1` only) rejects with `illegal potential model` (verified live) and `nep_model_converter.py` does not accept.
8. **Modal CUDA 12.4 image compatibility unverified:** `src/nepstill/modal_app.py` and `train/modal_backend.py` build `nep` on `nvidia/cuda:12.4.1-devel-ubuntu22.04`; upstream `src/makefile` now links `nep` against `-lnvrtc_static -lnvrtc-builtins_static -lnvptxcompiler_static`, which must be verified in that container before bumping `GPUMD_REF`.
9. **ReaxFF can be used immediately via the standalone binary** `/home/kangmg/.local/opt/GPUMD-upstream-20261217/src/gpumd` without affecting `nepstill` or `~/.local/bin/gpumd`.
