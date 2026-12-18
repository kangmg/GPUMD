from __future__ import annotations

from pathlib import Path

import pytest
import torch
from ase import Atoms
from torchnep.qnep import (
    QNEPConfig,
    QNEPModel,
    QNEPStructure,
    load_checkpoint,
    load_gpumd_reference,
    save_checkpoint,
)
from torchnep.qnep.errors import QNEPError


@pytest.mark.parametrize("l_max", [(2, 2, 1), (0, 0, 0)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_native_roundtrip_preserves_predictions_and_weights(
    tmp_path: Path, l_max: tuple[int, int, int], dtype: torch.dtype
) -> None:
    # Given distinct weights, nontrivial scaling and both element networks.
    torch.manual_seed(43)
    model = QNEPModel(
        QNEPConfig(
            type_names=("O", "H"),
            cutoff_radial=3.5,
            cutoff_angular=3.0,
            n_max_radial=1,
            n_max_angular=1,
            basis_size_radial=2,
            basis_size_angular=2,
            neuron=3,
            l_max=l_max,
        )
    ).to(dtype=dtype)
    with torch.no_grad():
        model.nep.b1.fill_(0.314159265358979)
        model.nep.q_scaler.copy_(torch.linspace(0.7, 1.7, model.nep.dim))
        for network in model.nep.fitting_nets:
            network.b0.uniform_(-0.3, 0.3)
        for weights in model.charge_weights:
            weights.mul_(20)
    atoms = Atoms(
        "OH2",
        positions=[[1, 1, 1], [1.93, 1, 1], [0.78, 1.90, 1.13]],
        cell=[7, 8, 9],
        pbc=True,
    )
    expected = model(QNEPStructure.from_atoms(atoms, model))
    output = tmp_path / "nep.txt"
    before_rng = torch.get_rng_state()

    # When exporting and loading through the native text importer.
    model.export_nep(output)
    after_export_rng = torch.get_rng_state()
    restored = load_gpumd_reference(output).to(dtype=dtype)
    actual = restored(QNEPStructure.from_atoms(atoms, restored))

    # Then the complete physical model survives without RNG consumption.
    assert output.read_text().splitlines()[:3] == [
        "nep 2 O H",
        "format_version 1",
        "model qnep2",
    ]
    assert restored.config == model.config
    torch.testing.assert_close(before_rng, after_export_rng, rtol=0, atol=0)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0)
    for actual_value, expected_value in zip(actual, expected):
        torch.testing.assert_close(actual_value, expected_value, rtol=0, atol=0)


def test_import_checkpoint_export_preserves_native_bec_metadata(tmp_path: Path) -> None:
    from torchnep.nep_format import parse_nep_txt

    # Given an independently authored native model with its BEC scale.
    source = Path(__file__).resolve().parent / "data/qnep_mode2_water_legacy.txt"
    parsed_src = parse_nep_txt(source)
    original = [float(line) for line in source.read_text().splitlines()[6:]]
    model = load_gpumd_reference(source)
    output = tmp_path / "nep.txt"
    output_v0 = tmp_path / "nep_v0.txt"

    # When the imported model is checkpointed and exported again.
    checkpoint = tmp_path / "model.pt"
    save_checkpoint(model, checkpoint)
    reloaded = load_checkpoint(checkpoint)
    reloaded.export_nep(output)
    reloaded.export_nep(output_v0, format_version=0)

    # Then every native numeric parameter, including BEC metadata, is retained in v1 and v0.
    parsed_out = parse_nep_txt(output)
    assert parsed_out.format_version == 1
    assert parsed_out.model_name == "qnep2"
    assert parsed_out.parameters.tolist() == parsed_src.parameters.tolist()
    assert parsed_out.q_scaler.tolist() == parsed_src.q_scaler.tolist()
    assert load_gpumd_reference(output).config.sqrt_epsilon_inf == model.config.sqrt_epsilon_inf
    exported_v0 = [float(line) for line in output_v0.read_text().splitlines()[6:]]
    assert exported_v0 == original


@pytest.mark.parametrize(
    "config",
    [
        QNEPConfig(("H",), reciprocal_cutoff_factor=1.1),
        QNEPConfig(("H",), cutoff_radial=3, cutoff_angular=4),
        QNEPConfig(("X",)),
        QNEPConfig(("H",), neuron=121),
        QNEPConfig(("H",), n_max_radial=13),
        QNEPConfig(("H",), n_max_angular=9),
        QNEPConfig(("H",), basis_size_radial=17),
        QNEPConfig(("H",), basis_size_angular=13),
        QNEPConfig(("H",), sqrt_epsilon_inf=float("nan")),
    ],
)
def test_unsupported_export_preserves_existing_file(
    tmp_path: Path, config: QNEPConfig
) -> None:
    # Given an existing artifact and a nonrepresentable model.
    destination = tmp_path / "nep.txt"
    destination.write_text("previous artifact\n")
    # When construction or native export rejects the model.
    with pytest.raises((QNEPError, ValueError)):
        model = QNEPModel(config)
        model.export_nep(destination)

    # Then the existing artifact is untouched and no temporary file remains.
    assert destination.read_text() == "previous artifact\n"
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), 1e40])
def test_nonfinite_native_parameter_preserves_existing_file(
    tmp_path: Path, invalid: float
) -> None:
    # Given a scaler that cannot be represented by native float parameters.
    model = QNEPModel(QNEPConfig(("H",))).double()
    model.nep.q_scaler[0] = invalid
    destination = tmp_path / "nep.txt"
    destination.write_text("previous artifact\n")

    # When export validates native numeric values.
    with pytest.raises(QNEPError):
        model.export_nep(destination)

    # Then failed validation never truncates the destination.
    assert destination.read_text() == "previous artifact\n"
    assert list(tmp_path.iterdir()) == [destination]


def test_failed_atomic_replacement_removes_temporary_file(tmp_path: Path) -> None:
    # Given a destination directory that cannot be replaced by a model file.
    destination = tmp_path / "nep.txt"
    destination.mkdir()
    model = QNEPModel(QNEPConfig(("H",)))

    # When the filesystem rejects the atomic replacement.
    with pytest.raises(IsADirectoryError):
        model.export_nep(destination)

    # Then the destination survives and staging files are cleaned up.
    assert destination.is_dir()
    assert list(tmp_path.iterdir()) == [destination]


def test_subnormal_float32_underflow_rejected_by_validator_and_flushed_by_export(
    tmp_path: Path,
) -> None:
    from torchnep.nep_format import FLOAT32_MIN_SUBNORMAL, parse_nep_txt
    from torchnep.qnep.gpumd_export import validate_gpumd_export

    model = QNEPModel(QNEPConfig(("H", "O"), neuron=3)).double()
    with torch.no_grad():
        model.nep.fitting_nets[0].w0[0, 0] = 1e-50
        model.nep.fitting_nets[1].b0[0] = -7e-46
        model.nep.b1.fill_(1e-46)
        model.nep.q_scaler[0] = 5e-46
        model.nep.energy_reference.copy_(
            torch.tensor([1e-50, -3.5], dtype=torch.float64)
        )

    with pytest.raises(QNEPError, match="underflow float32"):
        validate_gpumd_export(model)

    out = tmp_path / "qnep_sanitized.txt"
    model.export_nep(out)
    parsed = parse_nep_txt(out)
    for arr in (parsed.parameters, parsed.q_scaler, parsed.energy_reference):
        nonzero = arr[arr != 0.0]
        assert (abs(nonzero) >= FLOAT32_MIN_SUBNORMAL).all()
        assert (nonzero.astype("float32") != 0.0).all()
    assert parsed.energy_reference[0] == 0.0
    assert parsed.energy_reference[1] == pytest.approx(-3.5)


def test_qnep_checkpoint_preserves_energy_reference_and_loads_legacy_state(
    tmp_path: Path,
) -> None:
    model = QNEPModel(QNEPConfig(("H", "O"), neuron=3)).double()
    with torch.no_grad():
        model.nep.energy_reference.copy_(
            torch.tensor([-1.75, -6.25], dtype=torch.float64)
        )
    ckpt = tmp_path / "eref.qnep.pt"
    save_checkpoint(model, ckpt)
    reloaded = load_checkpoint(ckpt)
    torch.testing.assert_close(
        reloaded.nep.energy_reference,
        torch.tensor([-1.75, -6.25], dtype=torch.float64),
    )

    # Older checkpoint lacking nep.energy_reference loads cleanly with zeros
    payload = torch.load(ckpt, weights_only=True)
    del payload["state_dict"]["nep.energy_reference"]
    legacy_ckpt = tmp_path / "legacy.qnep.pt"
    torch.save(payload, legacy_ckpt)
    legacy_loaded = load_checkpoint(legacy_ckpt)
    torch.testing.assert_close(
        legacy_loaded.nep.energy_reference,
        torch.zeros(2, dtype=torch.float64),
    )
