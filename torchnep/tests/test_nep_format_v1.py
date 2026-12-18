"""Tests for upstream GPUMD format_version 1 read/write/parity and model keyword support."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.io import read, write

from torchnep.compiled_autograd import CompiledAutogradForce
from torchnep.data import parse_nep_in
from torchnep.model import NEPModel, slim_model
from torchnep.nep import NEPCalculator
from torchnep.nep_format import (
    FLOAT32_MIN_SUBNORMAL,
    flush_float32_underflow,
    format_v1_header_and_blocks,
    is_format_version_1,
    parse_nep_txt,
)
from torchnep.qnep import (
    QNEPConfig,
    QNEPModel,
    QNEPStructure,
    load_gpumd_reference,
)
from torchnep.qnep.gpumd_export import export_gpumd
from torchnep.train import train_nep

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_WATER_V1 = ROOT / "tests/pytest/fixtures/models/qnep_mode2_water.txt"
WATER_XYZ = ROOT / "tests/pytest/fixtures/structures/water-nat63-from-md.xyz"


def _tiny_config(**extra):
    cfg = {
        "num_types": 2,
        "type_names": ["H", "O"],
        "cutoff_radial": 5.0,
        "cutoff_angular": 3.5,
        "cutoff_radial_per_type": None,
        "cutoff_angular_per_type": None,
        "n_max_radial": 2,
        "n_max_angular": 2,
        "basis_size_radial": 4,
        "basis_size_angular": 4,
        "l_max": [2, 0, 0],
        "neuron": 6,
    }
    cfg.update(extra)
    return cfg


def _tiny_atoms() -> Atoms:
    return Atoms(
        symbols=["H", "O", "H", "O"],
        positions=[
            [0.0, 0.0, 0.0],
            [0.95, 0.1, 0.0],
            [1.9, 0.9, 0.2],
            [2.7, 1.5, 0.4],
        ],
        cell=[8.0, 8.0, 8.0],
        pbc=True,
    )


def test_format_v1_roundtrip_with_energy_reference_and_zbl(tmp_path: Path) -> None:
    torch.manual_seed(7)
    cfg = _tiny_config(zbl=2.0, typewise_cutoff_zbl_factor=0.7)
    model = NEPModel(cfg).double()
    with torch.no_grad():
        model.energy_reference.copy_(torch.tensor([-3.25, -7.5], dtype=torch.float64))

    v1_path = tmp_path / "nep_v1.txt"
    model.save_nep_txt(str(v1_path), 64, 64)
    assert is_format_version_1(v1_path)

    parsed = parse_nep_txt(v1_path)
    assert parsed.format_version == 1
    assert parsed.model_name == "nep"
    assert parsed.has_zbl and parsed.zbl_typewise_factor == pytest.approx(0.7)
    np.testing.assert_allclose(parsed.energy_reference, [-3.25, -7.5])

    # Load into fresh NEPModel and NEPCalculator
    reloaded = NEPModel(cfg).double()
    reloaded.load_weights_from_nep_txt(str(v1_path))
    calc = NEPCalculator(str(v1_path), dtype=torch.float64, device="cpu")
    atoms = _tiny_atoms()
    res = calc.compute(atoms.get_chemical_symbols(), atoms.positions, atoms.cell.array)

    # Compare against model.compute_properties directly
    from torchnep.neighbor import build_neighbor_list

    pi, pj, rij = build_neighbor_list(
        atoms.positions, atoms.cell.array, 5.0, device=torch.device("cpu"), dtype=torch.float64
    )
    dij = torch.norm(rij, dim=-1)
    at = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    out = reloaded.compute_properties(
        rij[dij < 5.0],
        rij[dij < 3.5],
        pi[dij < 5.0],
        pj[dij < 5.0],
        pi[dij < 3.5],
        pj[dij < 3.5],
        at,
        len(atoms),
        torch.zeros(len(atoms), dtype=torch.long),
        1,
        need_forces=True,
    )
    np.testing.assert_allclose(res["energy"].numpy(), out["Ei"].detach().numpy(), atol=1e-9)
    np.testing.assert_allclose(res["forces"].numpy(), out["forces"].detach().numpy(), atol=1e-9)

    # Distinct per-type energy_reference must be refused by legacy format_version=0
    with pytest.raises(ValueError, match="distinct per-type energy_reference"):
        reloaded.save_nep_txt(str(tmp_path / "legacy_fail.txt"), 64, 64, format_version=0)

    # Slimming preserves per-type energy_reference
    slim = slim_model(reloaded, ["O"])
    assert slim.energy_reference.tolist() == pytest.approx([-7.5])


def test_format_v1_multicut_and_uniform_eref_folding(tmp_path: Path) -> None:
    torch.manual_seed(11)
    cfg = _tiny_config(
        cutoff_radial=5.5,
        cutoff_angular=3.8,
        cutoff_radial_per_type=[5.0, 5.5],
        cutoff_angular_per_type=[3.2, 3.8],
    )
    model = NEPModel(cfg).double()
    with torch.no_grad():
        model.energy_reference.copy_(torch.tensor([-2.5, -2.5], dtype=torch.float64))

    v1_path = tmp_path / "mc_v1.txt"
    v0_path = tmp_path / "mc_v0.txt"
    model.save_nep_txt(str(v1_path), 64, 64, format_version=1)
    model.save_nep_txt(str(v0_path), 64, 64, format_version=0)
    assert is_format_version_1(v1_path)
    assert not is_format_version_1(v0_path)

    atoms = _tiny_atoms()
    c1 = NEPCalculator(str(v1_path), dtype=torch.float64, device="cpu")
    c0 = NEPCalculator(str(v0_path), dtype=torch.float64, device="cpu")
    r1 = c1.compute(atoms.get_chemical_symbols(), atoms.positions, atoms.cell.array)
    r0 = c0.compute(atoms.get_chemical_symbols(), atoms.positions, atoms.cell.array)
    np.testing.assert_allclose(r1["energy"].numpy(), r0["energy"].numpy(), atol=1e-8)
    np.testing.assert_allclose(r1["forces"].numpy(), r0["forces"].numpy(), atol=1e-8)


def test_qnep_format_v1_import_and_export(tmp_path: Path) -> None:
    torch.manual_seed(13)
    cfg = QNEPConfig(type_names=("H", "O"), cutoff_radial=5.0, cutoff_angular=3.5, neuron=6)
    model = QNEPModel(cfg).double()
    with torch.no_grad():
        model.nep.energy_reference.copy_(torch.tensor([-1.2, -4.8], dtype=torch.float64))

    v1_path = tmp_path / "qnep_v1.txt"
    export_gpumd(model, v1_path)
    assert is_format_version_1(v1_path)
    loaded = load_gpumd_reference(v1_path)
    atoms = _tiny_atoms()
    r_orig = model(QNEPStructure.from_atoms(atoms, model))
    r_load = loaded(QNEPStructure.from_atoms(atoms, loaded))
    assert r_load.total_energy.item() == pytest.approx(r_orig.total_energy.item(), abs=1e-10)
    np.testing.assert_allclose(
        r_load.forces.detach().numpy(), r_orig.forces.detach().numpy(), atol=1e-10
    )

    # Directly load upstream GPUMD format_version 1 fixture if present
    if UPSTREAM_WATER_V1.is_file() and WATER_XYZ.is_file():
        water_v1 = load_gpumd_reference(UPSTREAM_WATER_V1)
        water_legacy = load_gpumd_reference(
            Path(__file__).resolve().parent / "data" / "qnep_mode2_water_legacy.txt"
        )
        w_atoms = read(WATER_XYZ)
        rv1 = water_v1(QNEPStructure.from_atoms(w_atoms, water_v1))
        rleg = water_legacy(QNEPStructure.from_atoms(w_atoms, water_legacy))
        assert rv1.total_energy.item() == pytest.approx(rleg.total_energy.item(), abs=1e-9)
        np.testing.assert_allclose(
            rv1.forces.detach().numpy(), rleg.forces.detach().numpy(), atol=1e-9
        )


def test_nep_in_model_keyword_and_qnep_guard(tmp_path: Path) -> None:
    nep_in = tmp_path / "nep.in"
    nep_in.write_text("type 2 H O\nmodel nep\ncutoff 5 3.5\n")
    parsed = parse_nep_in(str(nep_in))
    assert parsed["model"] == "nep"
    assert parsed["charge_mode"] == 0

    nep_in.write_text("type 2 H O\nmodel qnep2\ncutoff 5 3.5\nlambda_q 0.05\n")
    parsed = parse_nep_in(str(nep_in))
    assert parsed["model"] == "qnep2"
    assert parsed["charge_mode"] == 2
    assert parsed["lambda_q"] == pytest.approx(0.05)

    nep_in.write_text("type 2 H O\nmodel nep\ncharge_mode 2\ncutoff 5 3.5\n")
    with pytest.raises(ValueError, match="conflicting"):
        parse_nep_in(str(nep_in))

    nep_in.write_text("type 2 H O\nmodel qnep2\ncutoff 5 3.5\n")
    xyz = tmp_path / "train.xyz"
    xyz.write_text(
        '2\nLattice="10 0 0 0 10 0 0 0 10" energy=0 Properties=species:S:1:pos:R:3:force:R:3\n'
        "H 0 0 0 0 0 0\nO 1 0 0 0 0 0\n"
    )
    with pytest.raises(ValueError, match="torchnep.qnep"):
        train_nep(str(nep_in), str(xyz), str(tmp_path / "out"), device="cpu", use_compile=False)


@pytest.mark.skipif(not os.environ.get("GPUMD_QNEP_BINARY"), reason="requires GPUMD")
def test_format_v1_energy_reference_matches_upstream_gpumd(tmp_path: Path) -> None:
    torch.manual_seed(19)
    cfg = _tiny_config()
    model = NEPModel(cfg).double()
    with torch.no_grad():
        model.energy_reference.copy_(torch.tensor([-3.25, -7.5], dtype=torch.float64))
    v1_path = tmp_path / "nep.txt"
    model.save_nep_txt(str(v1_path), 100, 100)

    atoms = _tiny_atoms().repeat((2, 2, 2))
    write(tmp_path / "model.xyz", atoms, format="extxyz")
    (tmp_path / "run.in").write_text(
        "potential nep.txt\n"
        "dump_xyz 1 result.xyz precision double force\n"
        "dump_thermo 1\nvelocity 1e-24\ntime_step 1e-8\nensemble nve\nrun 1\n"
    )
    subprocess.run([os.environ["GPUMD_QNEP_BINARY"]], cwd=tmp_path, check=True, timeout=60)
    gpumd_e = float(np.loadtxt(tmp_path / "thermo.out")[2])
    gpumd_f = read(tmp_path / "result.xyz").get_forces()

    calc = NEPCalculator(str(v1_path), dtype=torch.float64, device="cpu")
    res = calc.compute(atoms.get_chemical_symbols(), atoms.positions, atoms.cell.array)
    assert res["energy"].sum().item() == pytest.approx(gpumd_e, abs=1e-4)
    np.testing.assert_allclose(res["forces"].numpy(), gpumd_f, atol=1e-4, rtol=1e-4)


def test_compiled_autograd_includes_energy_reference_cpu() -> None:
    """CompiledAutogradForce must include per-type energy_reference and match eager."""
    from torchnep.neighbor import build_neighbor_list

    torch.manual_seed(23)
    cfg = _tiny_config(zbl=2.0, typewise_cutoff_zbl_factor=0.7)
    model = NEPModel(cfg).double()
    with torch.no_grad():
        model.energy_reference.copy_(torch.tensor([-3.25, -7.5], dtype=torch.float64))
        model.q_scaler.copy_(torch.linspace(0.5, 1.5, model.dim, dtype=torch.float64))
    model.train()

    atoms = _tiny_atoms()
    pi, pj, rij = build_neighbor_list(
        atoms.positions, atoms.cell.array, 5.0, device=torch.device("cpu"), dtype=torch.float64
    )
    dij = torch.norm(rij, dim=-1)
    rm, am = dij < 5.0, dij < 3.5
    at = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    sidx = torch.zeros(len(atoms), dtype=torch.long)

    caf = CompiledAutogradForce(model, backend="fx")

    model.zero_grad(set_to_none=True)
    r_eager = model.compute_properties(
        rij[rm], rij[am], pi[rm], pj[rm], pi[am], pj[am], at, len(atoms), sidx, 1,
        need_forces=True, need_virial=True, backend="bmm",
    )
    loss_e = (r_eager["Etot"] - torch.tensor([-20.0], dtype=torch.float64)).square().mean()
    loss_e = loss_e + r_eager["forces"].square().mean()
    loss_e.backward()
    g_eager = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    model.zero_grad(set_to_none=True)
    r_comp = caf.compute_properties(
        rij[rm], rij[am], pi[rm], pj[rm], pi[am], pj[am], at, len(atoms), sidx, 1,
        need_forces=True, need_virial=True, backend="bmm",
    )
    loss_c = (r_comp["Etot"] - torch.tensor([-20.0], dtype=torch.float64)).square().mean()
    loss_c = loss_c + r_comp["forces"].square().mean()
    loss_c.backward()
    g_comp = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    for key in ("Ei", "Etot", "forces", "virial"):
        torch.testing.assert_close(r_comp[key].detach(), r_eager[key].detach(), rtol=1e-10, atol=1e-10)
    assert set(g_eager) == set(g_comp)
    for name in g_eager:
        torch.testing.assert_close(g_comp[name], g_eager[name], rtol=1e-9, atol=1e-9)

    # Mutating energy_reference after compilation must update traced output live
    with torch.no_grad():
        model.energy_reference.copy_(torch.tensor([1.0, -2.0], dtype=torch.float64))
    r_eager2 = model.compute_properties(
        rij[rm], rij[am], pi[rm], pj[rm], pi[am], pj[am], at, len(atoms), sidx, 1,
        need_forces=True, need_virial=True, backend="bmm",
    )
    r_comp2 = caf.compute_properties(
        rij[rm], rij[am], pi[rm], pj[rm], pi[am], pj[am], at, len(atoms), sidx, 1,
        need_forces=True, need_virial=True, backend="bmm",
    )
    torch.testing.assert_close(r_comp2["Ei"].detach(), r_eager2["Ei"].detach(), rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(r_comp2["Etot"].detach(), r_eager2["Etot"].detach(), rtol=1e-10, atol=1e-10)


def test_pt_checkpoint_preserves_energy_reference_and_loads_legacy_state_dict(
    tmp_path: Path,
) -> None:
    """energy_reference is persistent in state_dict, while older .pt files without it load as zeros."""
    torch.manual_seed(29)
    cfg = _tiny_config()
    model = NEPModel(cfg).double()
    with torch.no_grad():
        model.energy_reference.copy_(torch.tensor([-3.25, -7.5], dtype=torch.float64))

    sd = model.state_dict()
    assert "energy_reference" in sd
    ckpt_path = tmp_path / "model.pt"
    torch.save(sd, ckpt_path)

    reloaded = NEPModel(cfg).double()
    reloaded.load_state_dict(torch.load(ckpt_path, weights_only=True), strict=True)
    torch.testing.assert_close(
        reloaded.energy_reference, torch.tensor([-3.25, -7.5], dtype=torch.float64)
    )

    # Legacy checkpoint missing energy_reference: strict=True succeeds, resets stale values to 0,
    # and does not mutate the caller's dict.
    legacy_sd = {k: v for k, v in sd.items() if k != "energy_reference"}
    reloaded.load_state_dict(legacy_sd, strict=True)
    assert "energy_reference" not in legacy_sd
    torch.testing.assert_close(reloaded.energy_reference, torch.zeros(2, dtype=torch.float64))


def test_float32_subnormal_underflow_sanitization(tmp_path: Path) -> None:
    """Sub-float32-min values are flushed to 0.0 on export, matching GPUMD to_float()."""
    # Exact boundary behavior
    assert flush_float32_underflow(0.0) == 0.0
    assert flush_float32_underflow(-0.0) == 0.0
    assert flush_float32_underflow(1e-50) == 0.0
    assert flush_float32_underflow(-1e-46) == 0.0
    assert flush_float32_underflow(7.006492321624086e-46) == 0.0
    assert flush_float32_underflow(FLOAT32_MIN_SUBNORMAL * 0.999) == 0.0
    assert flush_float32_underflow(FLOAT32_MIN_SUBNORMAL) == FLOAT32_MIN_SUBNORMAL
    assert flush_float32_underflow(-FLOAT32_MIN_SUBNORMAL) == -FLOAT32_MIN_SUBNORMAL

    torch.manual_seed(31)
    cfg = _tiny_config()
    model = NEPModel(cfg).double()
    with torch.no_grad():
        model.fitting_nets[0].w0[0, 0] = 1e-50
        model.fitting_nets[0].b0[0] = -1e-46
        model.fitting_nets[1].w1[0] = 7.006492321624086e-46
        model.b1.fill_(-5e-47)
        model.c_param_2[0, 0, 0, 0] = 1e-300
        model.c_param_3[0, 1, 0, 0] = -1e-100
        model.q_scaler[0] = 1e-46
        model.energy_reference.copy_(torch.tensor([1e-50, -4.5], dtype=torch.float64))

    v1_path = tmp_path / "sanitized_v1.txt"
    model.save_nep_txt(str(v1_path), 64, 64)
    parsed = parse_nep_txt(v1_path)
    for arr in (parsed.parameters, parsed.q_scaler, parsed.energy_reference):
        nonzero = arr[arr != 0.0]
        assert np.all(np.abs(nonzero) >= FLOAT32_MIN_SUBNORMAL)
        assert np.all(nonzero.astype(np.float32) != 0.0)
    assert parsed.energy_reference[0] == 0.0
    assert parsed.energy_reference[1] == pytest.approx(-4.5)


@pytest.mark.skipif(not os.environ.get("GPUMD_QNEP_BINARY"), reason="requires GPUMD")
def test_format_v1_subnormal_flushed_model_loads_in_upstream_gpumd(tmp_path: Path) -> None:
    """Upstream GPUMD to_float() accepts exported v1 models after subnormal flushing."""
    torch.manual_seed(37)
    cfg = _tiny_config()
    model = NEPModel(cfg).double()
    with torch.no_grad():
        model.fitting_nets[0].w0[0, 0] = 1e-50
        model.fitting_nets[1].w0[0, 0] = -7e-46
        model.c_param_2[0, 0, 0, 0] = 1e-46
        model.energy_reference.copy_(torch.tensor([-3.25, -7.5], dtype=torch.float64))
    v1_path = tmp_path / "nep.txt"
    model.save_nep_txt(str(v1_path), 100, 100)

    atoms = _tiny_atoms().repeat((2, 2, 2))
    write(tmp_path / "model.xyz", atoms, format="extxyz")
    (tmp_path / "run.in").write_text(
        "potential nep.txt\n"
        "dump_xyz 1 result.xyz precision double force\n"
        "dump_thermo 1\nvelocity 1e-24\ntime_step 1e-8\nensemble nve\nrun 1\n"
    )
    subprocess.run([os.environ["GPUMD_QNEP_BINARY"]], cwd=tmp_path, check=True, timeout=60)
    gpumd_e = float(np.loadtxt(tmp_path / "thermo.out")[2])
    calc = NEPCalculator(str(v1_path), dtype=torch.float64, device="cpu")
    res = calc.compute(atoms.get_chemical_symbols(), atoms.positions, atoms.cell.array)
    assert res["energy"].sum().item() == pytest.approx(gpumd_e, abs=1e-4)


def test_finetune_and_resume_multi_element_v1_preserves_energy_reference(
    tmp_path: Path,
) -> None:
    """Fine-tuning and checkpoint-resuming a multi-element v1 model saves v1 and keeps energy_reference."""
    torch.manual_seed(41)
    cfg = _tiny_config()
    base = NEPModel(cfg).double()
    with torch.no_grad():
        base.energy_reference.copy_(torch.tensor([-3.25, -7.5], dtype=torch.float64))
        base.q_scaler.copy_(torch.linspace(0.5, 1.5, base.dim, dtype=torch.float64))
    base_v1 = tmp_path / "base_v1.txt"
    base.save_nep_txt(str(base_v1), 64, 64)
    assert is_format_version_1(base_v1)

    nep_in = tmp_path / "nep.in"
    nep_in.write_text(
        "type 2 H O\n"
        "model nep\n"
        "cutoff 5 3.5\n"
        "n_max 2 2\n"
        "basis_size 4 4\n"
        "l_max 2 0 0\n"
        "neuron 6\n"
        "epoch 1\n"
        "batch 2\n"
        "lr 1e-3\n"
        "stage2 0\n"
    )
    atoms = _tiny_atoms()
    calc = NEPCalculator(str(base_v1), dtype=torch.float64, device="cpu")
    ref = calc.compute(atoms.get_chemical_symbols(), atoms.positions, atoms.cell.array)
    e_ref = float(ref["energy"].sum())
    f_ref = ref["forces"].numpy()

    frames = []
    for k in range(4):
        a = atoms.copy()
        a.positions = a.positions + 0.01 * k
        lines = [
            str(len(a)),
            'Lattice="%s" energy=%.10f Properties=species:S:1:pos:R:3:force:R:3'
            % (" ".join(f"{x:.10f}" for x in a.cell.array.ravel()), e_ref),
        ]
        for sym, pos, frc in zip(a.get_chemical_symbols(), a.positions, f_ref):
            lines.append(f"{sym} {pos[0]:.8f} {pos[1]:.8f} {pos[2]:.8f} {frc[0]:.8f} {frc[1]:.8f} {frc[2]:.8f}")
        frames.append("\n".join(lines))
    xyz = tmp_path / "train.xyz"
    xyz.write_text("\n".join(frames) + "\n")

    out = tmp_path / "ft_run"
    train_nep(
        str(nep_in),
        str(xyz),
        output_dir=str(out),
        device="cpu",
        precision="float64",
        use_compile=False,
        restart=False,
        run_seed=0,
        finetune_from=str(base_v1),
        checkpoint_interval=1,
        print_interval=100,
        prediction_interval=10**6,
    )
    assert is_format_version_1(out / "nep_best.txt")
    assert is_format_version_1(out / "nep_final.txt")
    np.testing.assert_allclose(parse_nep_txt(out / "nep_best.txt").energy_reference, [-3.25, -7.5])
    np.testing.assert_allclose(parse_nep_txt(out / "nep_final.txt").energy_reference, [-3.25, -7.5])

    # Resume from checkpoint.pt for 1 more epoch: energy_reference must survive .pt reload
    nep_in.write_text(nep_in.read_text().replace("epoch 1\n", "epoch 2\n"))
    train_nep(
        str(nep_in),
        str(xyz),
        output_dir=str(out),
        device="cpu",
        precision="float64",
        use_compile=False,
        restart=True,
        run_seed=0,
        checkpoint_interval=1,
        print_interval=100,
        prediction_interval=10**6,
    )
    assert is_format_version_1(out / "nep_final.txt")
    np.testing.assert_allclose(parse_nep_txt(out / "nep_final.txt").energy_reference, [-3.25, -7.5])


@pytest.mark.parametrize(
    ("model_name", "extra_in", "extra_out", "globals_cnt", "ann_count", "has_eref"),
    [
        ("nep_vdw", 0, 1, 1, 1, True),
        ("qnep3_vdw", 0, 2, 2, 1, True),
        ("nep_temperature", 1, 0, 1, 1, True),
        ("nep_polarizability", 0, 0, 1, 2, False),
        ("nep_dipole", 0, 0, 1, 1, False),
    ],
)
def test_parse_nep_txt_recognizes_extended_v1_models(
    tmp_path: Path,
    model_name: str,
    extra_in: int,
    extra_out: int,
    globals_cnt: int,
    ann_count: int,
    has_eref: bool,
) -> None:
    nt, nr, na, br, ba, l3, neurons = 2, 1, 1, 2, 2, 2, 4
    dim = (nr + 1) + (na + 1) * l3 + extra_in
    ann_params = (nt * (dim + 2 + extra_out) * neurons + globals_cnt) * ann_count
    c2_sz = (nr + 1) * (br + 1) * nt * nt
    c3_sz = (na + 1) * (ba + 1) * nt * nt
    n_params = ann_params + c2_sz + c3_sz

    text = format_v1_header_and_blocks(
        model_name=model_name,
        type_names=["H", "O"],
        cutoff_tokens=["5", "3.5", "64", "64"],
        n_max_radial=nr,
        n_max_angular=na,
        basis_size_radial=br,
        basis_size_angular=ba,
        l_max_tokens=[str(l3), "0", "0"],
        num_neurons=neurons,
        energy_reference=[-1.0, -2.0],
        zbl_line=None,
        parameters_channel_major=[f"{0.01 * (i + 1):.6e}" for i in range(n_params)],
        q_scaler=[f"{1.0 + 0.1 * i:.6e}" for i in range(dim)],
    )
    if not has_eref:
        text = "\n".join(
            ln for ln in text.splitlines() if not ln.startswith("energy_reference ")
        ) + "\n"
    path = tmp_path / f"{model_name}.txt"
    path.write_text(text)

    parsed = parse_nep_txt(path)
    assert parsed.format_version == 1
    assert parsed.model_name == model_name
    assert parsed.dim == dim
    assert len(parsed.parameters) == n_params
    assert len(parsed.q_scaler) == dim
    if has_eref:
        np.testing.assert_allclose(parsed.energy_reference, [-1.0, -2.0])
    else:
        np.testing.assert_allclose(parsed.energy_reference, [0.0, 0.0])

    # Unknown v1 model name must be rejected
    bad_path = tmp_path / "bad_model.txt"
    bad_path.write_text(text.replace(f"model {model_name}", "model nep_unknown"))
    with pytest.raises(ValueError, match="unsupported model"):
        parse_nep_txt(bad_path)
