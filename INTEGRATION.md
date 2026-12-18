# Upstream integration: 2026-12-17 / 2026-12-18

Base: upstream `brucefan1983/GPUMD` `27539d6b` (past `v5.9.1`, `Merge pull request #2027 from brucefan1983/remove-gpu-trap`).
Fork base: `origin/master` `c90676f28f5089c859bb33e9c4679376f7f179d8`.
TorchNEP upstream base: `mushroomfire/torchnep` `1025ea3` (`v1.0.7` + PR #33/#34), integrated as `1.0.7+qnep4`.
Branch: `integrate/upstream-20261217` (worktree `/home/kangmg/.local/opt/GPUMD-upstream-20261217`).

The original checkout (`/home/kangmg/.local/opt/GPUMD`, `master` @ `a0cb5679`) and installed symlinks (`~/.local/bin/{gpumd,nep}`) remain **unchanged** so `nepstill` (`main`) continues working without disruption.

## Patch disposition

All local fork branches and worktrees were audited against `origin/master` (`c90676f2`) and `upstream/master` (`27539d6b`), including `/home/kangmg/.local/opt/GPUMD` (`master` @ `a0cb5679`), `/home/kangmg/.local/opt/GPUMD-upstream-20260911` (`integrate/upstream-20260911-wsl2`), `/home/kangmg/projects/GPUMD-worktrees/{qnep-native-review-20260918,qnep-nepstill-review-20260917,torchnep-update-20260915}`, and local branches `add-torchnep`, `feat/qnep-mode2-training-20260916`, `feat/qnep-mode2-20260915`, `fix/wsl2-extrapolation-managed-memory`, and `update/torchnep-20260915`. Every active fork branch is an ancestor of `origin/master` (`c90676f2`); only the historical `torchnep-pr` snapshot (`71190e2d`, superseded by `1.0.5a1+qnep3` / `1.0.7+qnep4`) lies outside `origin/master`.

1. **WSL2 `compute_extrapolation` managed-memory fix (`src/measure/extrapolation.{cu,cuh}`)** — **DROPPED (superseded by upstream and runtime-verified on WSL2 RTX 3080).**
   Upstream commits `e8dc7498`, `72fafd5d`, `ae23c94a`, and `0f123921` moved the files to `src/measure/extrapolation/extrapolation.{cu,cuh}`, eliminated every remaining `Memory_Type::managed` / `cudaMallocManaged` allocation across `src/` (0 occurrences remain), and added stricter ASI dimension/finiteness validation. `git diff upstream/master..HEAD -- src/` is empty.
2. **`torchnep/` + `.github/workflows/torchnep-{test,publish}.yml`** — **PRESERVED AND UPGRADED (`1.0.5a1+qnep3` -> `1.0.7+qnep4`).**
   Upstream `brucefan1983/GPUMD` still does not include `torchnep/` (PR #1574), and upstream `mushroomfire/torchnep` (`1025ea3`, v1.0.7 + PR #33/#34) still has neither `qnep/` nor GPUMD `format_version 1` support.
   - Synced core `torchnep/` from `mushroomfire/torchnep@1025ea3` (typewise ZBL cutoff cap PR #29, float64 constant tables & CUDA float64 training fix, per-frame `weight=` support, `torchnep.extrapolation`, no-compiler GPU handling `_runtime.py`, `slim_types` fixes, strict `nep.in` validation, sharded error abort PR #33, docs).
   - Preserved all fork additions (`torchnep/qnep/`, `early_stop_patience` alias, `QNEP_REFERENCE.md`, `QNEP_PERFORMANCE.md`, `benchmarks/qnep/`, `tests/test_qnep_*.py`, `tests/test_fork_compatibility.py`, vendored legacy fixtures in `tests/data/qnep_mode2_{water,BaTiO3}_legacy.txt`).
   - Added native GPUMD `format_version 1` support (`torchnep/nep_format.py`) across `NEPCalculator`, `NEPModel` (with non-persistent `energy_reference` buffer preserving `strict=True` legacy checkpoint loading), `NEPModel.save_nep_txt(..., format_version=0|1)`, `QNEPModel`, `load_gpumd_reference`, and `export_gpumd(..., format_version=0|1)`.
   - Added `model` (`nep`, `qnep1`, `qnep2`, `qnep3`) alongside legacy `charge_mode` in `torchnep/data.py` (`NEP_IN_KEYWORDS` and `docs/guide/nep-in.md`), rejecting conflicting combinations and routing `qnep` runs cleanly to `torchnep.qnep`.

## Major upstream additions since fork base (`5f764400` -> `27539d6b`)

- **ReaxFF with QEq** (PR #1961, #2024): `potential reaxff.txt` wrapping standard van Duin `ffield.reax` files, FP32 (`precision single`, default) or FP64 (`precision double`), dynamic QEq (`qeq 1`, dual Jacobi-preconditioned CG with 4th-order charge extrapolation) or fixed charges, optional low-gradient dispersion (`lgvdw 1`), real-time charge output via `dump_xyz ... charge`, and total virial for pressure/NPT. Constraints: periodic box thickness >= `2 * (nonb_cut + 1.0)` Å, no `add_efield`, standalone potential only, per-atom virial is not exact microscopic heat flux.
- **Native reaction/structure analysis**: `compute_react_count` (PR #1921), `compute_cluster` (PR #1975), `compute_cna` (PR #1969), `compute_sro` (PR #1955), native powder XRD (PR #1910).
- **Sampling & potentials**: GCMC (PR #1980), REMD-NPT (PR #1897), `qnep3` self-energy correction (PR #1860), MEAM-CUDA (PR #1940), DFT-D3 zero damping (PR #1935), NEP-spin, removal of explicit GPU traps (PR #2027).
- **NEP trainer & licensing**: NVRTC static JIT compilation for `nep`, `format_version 1` `nep.txt` and `nep_restart` (PR #1879), changed `nep` defaults (`basis_size 8 8`, `n_max 6 6`, `cutoff 8 4`, `lambda_f 2.0`, `lambda_v 0.2`, PR #1953), `model <name>` replacing `charge_mode`/`model_type`/`vdw` (`4dd81b59`), `force_weight` replacing `type_weight` (`4e7b2595`/`d126fce4`), LGPL-3.0-or-later relicensing (PR #1814).

## Build and verification

From `/home/kangmg/.local/opt/GPUMD-upstream-20261217/src`:

```sh
make -j4 gpumd nep gnep CC=/usr/local/cuda-12.6/bin/nvcc CUDA_ARCH=-arch=sm_86
```

- Build passed (exit 0) on CUDA 12.6 / `sm_86` (RTX 3080) at upstream `27539d6b` (PR #2027).
- Binary SHA256s (`27539d6b`):
  - `src/gpumd`: `e373f3a095f442f814492a404ac2e8bda34fd322a96fa15a5dacbf4f9817a878`
  - `src/nep`: `25bfcbaa401b0064800527f2435d10b3a3003704b8fe146e146053218001069d`
  - `src/gnep`: `bac6321005b52df950ef96702ef7fdb8720538a5cd1ebb7e2f7d00f3c049187b`
- **Live RTX 3080 WSL2 GPU qualification (serialized with `flock ~/.nepstill/slots/gpu.lock`):**
  - **`torchnep` (`1.0.7+qnep4`) full CPU + lint + live GPU parity against `27539d6b`:**
    - `ruff check .` in `torchnep/`: passed (0 errors).
    - Full CPU-only `torchnep/tests` (`CUDA_VISIBLE_DEVICES=`, `TEST_DEVICE=cpu`): **598 passed, 41 skipped, 0 failed**.
    - Live GPU parity (`tests/test_nep_format_v1.py` + `tests/test_qnep_gpumd.py` with `GPUMD_QNEP_BINARY=.../src/gpumd`): **11 passed, 0 failed** (covers native `format_version 1` NEP/ZBL/multicut/`energy_reference`/`qnep2` round-trip and direct GPUMD energy/force/virial/charge parity, plus legacy fallback).
  - **Upstream `tests/pytest/` on `27539d6b`:**
    - `tests/pytest/{test_nep_seed,test_nep_train_outputs,test_model_validation,test_run_compatibility}.py`: **61 passed, 0 failed** (and previously **83 passed, 2 skipped, 0 failed** including `test_box_validation` and `test_input_validation` at `30acf2cf`).
  - **ReaxFF (`ffield.reax.cho`, 23-atom C3H14O6, 25 Å box, qualified at `30acf2cf`):**
    - FP64 analytic vs central finite-difference forces (`h = 1e-5` Å): `max err = 2.29e-7 eV/Å` (O/H atoms `5.4e-11`–`1.4e-9 eV/Å`).
    - FP64 `tabulate 4096` vs analytic (`tabulate 0`): `ΔE = -1.26e-10 eV`, `max|ΔF| = 2.61e-8 eV/Å`.
    - FP32 (`precision single`) vs FP64 (`precision double`): `ΔE = -1.57e-5 eV`, `max|ΔF| = 3.29e-4 eV/Å`, `max|Δq| = 2.38e-7 e`.
    - Cross-check vs `/usr/bin/lmp_gpu` (`pair_style reaxff` + `fix qeq/reaxff`, using `EV_TO_KCAL_D = 23.060549`): force `RMSE = 5.21e-5 eV/Å` (`max|ΔF| = 2.14e-4 eV/Å`), QEq `max|Δq| = 7.20e-5 e` (`Σq = -4.8e-8 e`).
    - `minimize fire` + 500-step NVE (`dt = 0.1` fs, 300 K, FP64): `max|ΔE_tot| = 2.39e-4 eV` (`1.19e-5 eV/atom`).
    - Verified `lgvdw 1` (`ffield.reax.lg`), transition-metal oxide parameter sets (`ffield.reax.{ZnOH,V_O_C_H,Fe_O_C_H}`), `compute_react_count` (`react.{bond,coord,species}.out`), and clean input rejection for box thickness `< 22` Å and `add_efield`.
  - **WSL2 `compute_extrapolation` GPU parity (64-atom Si NEP4, `B_size = 170`):**
    - Upstream vs old WSL2-patched `a0cb5679`: `0.000e+00` per-atom max difference (`max_gamma = 46.671815`), `6.22e-5` relative diff vs `nepstill` Python `B_projection`, `gamma_high` early termination works, zero WSL2 segfault.
  - **Upstream `nep` NVRTC static JIT:**
    - `nep` training ran on GPU with both `nep_compile on` (`Compile specialized NEP training kernels with NVRTC (sm_86)`) and `nep_compile off`, emitting `format_version 1` `nep.txt`, `nep_restart`, and `# format_version 1` `loss.out` (readable by `calorine.nep.read_loss`).
- `potentials/nep/nep_model_converter.py`: verified exit 0 on legacy `nep4`, `nep4_zbl` (universal and flexible), `nep4` multicut, and `torchnep.qnep` `nep4_charge2` exports; verified `diff -w` = 0 lines against upstream's converted `tests/pytest/fixtures/models/qnep_mode2_{water,BaTiO3}.txt`.

## Compatibility status with `nepstill`

The breaking changes introduced by upstream GPUMD (`30acf2cf` / `27539d6b`) are tracked and addressed in the paired `nepstill` integration branch (`integrate/gpumd-upstream-20261218`):

1. **Legacy `nep4` `nep.txt` dropped (PR #1879):** Resolved in both `torchnep` (`1.0.7+qnep4`, `torchnep/nep_format.py`) and `nepstill` (`nepstill/train/nep_format.py`: lossless converter between legacy `nep4*`, `gnep` `nep5*`, and `format_version 1`, plus content-addressed `calorine_model_path` + per-species `energy_reference` in `VariableSizeCPUNEP` since `calorine==3.5` and `4.1` still only read legacy `nep4*`).
2. **`nep.restart` format changed (PR #1879):** Resolved in `nepstill` (`convert_restart_to_v1` applied in `train/nep.py` and `active_learning/committee.py`).
3. **`nep.in` removed `charge_mode`, `model_type`, `vdw`, `type_weight`:** Resolved in `torchnep` (`model` keyword accepted alongside legacy `charge_mode`) and `nepstill` (`translate_nep_in_overrides` + clean `nep.in` writer).
4. **`dump_exyz` removed (PR #1646):** Resolved in `nepstill` (`dump_xyz <stride> dump.xyz velocity force`).
5. **`compute_extrapolation` requires `nep_file <path>`:** Resolved in `nepstill` (`gpumd_protocol.py` emits `nep_file nep.txt`).
6. **`active` syntax changed (PR #2014):** Resolved in `nepstill` (`gpumd_protocol.py::_write_active_run_in` emits single `potential <nep0>` + `active <interval> 0 0 0 <threshold> <nep1> ...`).
7. **Upstream `gnep` still writes legacy `nep5`/`nep5_zbl`:** Resolved in `nepstill` (`parse_nep_model` converts `nep5` per-type `b1_t` to `format_version 1` `energy_reference[t] = -b1_t`, `b1 = 0.0`).
8. **Modal CUDA 12.4 image build (`-lnvrtc_static`):** `nepstill`'s `modal_app.py` and `modal_backend.py` pass `CC=nvcc` and pin this integration branch commit; remote Modal image build still requires pushing `integrate/upstream-20261217` (or merging to `kangmg/GPUMD` `master`) and verifying on Modal when ready.
9. **Rollout order:** Keep `/home/kangmg/.local/opt/GPUMD` (`a0cb5679`) and `~/.local/bin/{gpumd,nep}` untouched until ready to switch both `kangmg/GPUMD` and `nepstill` together. ReaxFF can already be used via `/home/kangmg/.local/opt/GPUMD-upstream-20261217/src/gpumd`.
