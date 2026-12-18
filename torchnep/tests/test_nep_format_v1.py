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

from torchnep.data import parse_nep_in
from torchnep.model import NEPModel, slim_model
from torchnep.nep import NEPCalculator
from torchnep.nep_format import is_format_version_1, parse_nep_txt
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
    model.save_nep_txt(str(v1_path), 64, 64, format_version=1)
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
    export_gpumd(model, v1_path, format_version=1)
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
    model.save_nep_txt(str(v1_path), 100, 100, format_version=1)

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
