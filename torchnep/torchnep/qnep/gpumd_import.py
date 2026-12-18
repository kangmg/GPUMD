from __future__ import annotations

from pathlib import Path

import torch

from ..nep_format import parse_nep_txt
from .errors import QNEPError
from .model import QNEPConfig, QNEPModel


def load_gpumd_reference(path: str | Path) -> QNEPModel:
    """Import uniform-cutoff, non-ZBL qNEP2 (legacy nep4_charge2 or format_version 1)."""
    try:
        parsed = parse_nep_txt(path)
    except ValueError as error:
        raise QNEPError(str(error)) from error
    if parsed.model_name != "qnep2" or parsed.has_zbl:
        raise QNEPError("reference import requires a non-ZBL nep4_charge2 / qnep2 model")
    if parsed.rc_radial_per_type is not None:
        raise QNEPError(
            "reference import supports uniform cutoffs and three l_max entries"
        )
    if parsed.has_q_112 or parsed.has_q_123 or parsed.has_q_233 or parsed.has_q_134:
        raise QNEPError(
            "reference import supports uniform cutoffs and three l_max entries"
        )
    l_max = (parsed.l_max_3b, 2 if parsed.has_q_222 else 0, parsed.has_q_1111)
    config = QNEPConfig(
        type_names=parsed.type_names,
        cutoff_radial=parsed.rc_radial,
        cutoff_angular=parsed.rc_angular,
        n_max_radial=parsed.n_max_radial,
        n_max_angular=parsed.n_max_angular,
        basis_size_radial=parsed.basis_size_radial,
        basis_size_angular=parsed.basis_size_angular,
        l_max=l_max,
        neuron=parsed.num_neurons,
    )
    model = QNEPModel(config).double()
    values = torch.tensor(parsed.parameters, dtype=torch.float64)
    q_scaler = torch.tensor(parsed.q_scaler, dtype=torch.float64)
    types, neurons, dim = len(config.type_names), config.neuron, model.nep.dim
    radial_count = types**2 * (config.n_max_radial + 1) * (config.basis_size_radial + 1)
    angular_count = (
        types**2 * (config.n_max_angular + 1) * (config.basis_size_angular + 1)
    )
    expected_params = types * (dim + 3) * neurons + 2 + radial_count + angular_count
    if (
        len(values) != expected_params
        or len(q_scaler) != dim
        or not torch.isfinite(values).all()
        or not torch.isfinite(q_scaler).all()
    ):
        raise QNEPError("qNEP parameter count or numeric values are invalid")
    offset = 0
    with torch.no_grad():
        for species, net in enumerate(model.nep.fitting_nets):
            net.w0.copy_(
                values[offset : offset + neurons * dim].reshape(neurons, dim).T
            )
            offset += neurons * dim
            net.b0.copy_(values[offset : offset + neurons])
            offset += neurons
            net.w1.copy_(values[offset : offset + neurons])
            offset += neurons
            model.charge_weights[species].copy_(values[offset : offset + neurons])
            offset += neurons
        model.config = config._replace(sqrt_epsilon_inf=values[offset].item())
        offset += 1
        model.nep.b1.copy_(values[offset])
        offset += 1
        model.nep.energy_reference.copy_(
            torch.tensor(parsed.energy_reference, dtype=torch.float64)
        )
        radial = values[offset : offset + radial_count].reshape(
            config.n_max_radial + 1, config.basis_size_radial + 1, types, types
        )
        model.nep.c_param_2.copy_(radial.permute(2, 3, 0, 1))
        offset += radial_count
        if model.nep.c_param_3 is not None:
            angular = values[offset : offset + angular_count].reshape(
                config.n_max_angular + 1, config.basis_size_angular + 1, types, types
            )
            model.nep.c_param_3.copy_(angular.permute(2, 3, 0, 1))
        offset += angular_count
        model.nep.q_scaler.copy_(q_scaler)
    return model
