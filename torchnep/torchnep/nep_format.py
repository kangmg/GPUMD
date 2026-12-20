# Copyright 2025 Yongchao Wu
# Copyright 2026 Mingi KANG
# This file is part of the TorchNEP project.
# TorchNEP is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# TorchNEP is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
# You should have received a copy of the GNU General Public License
# along with TorchNEP.  If not, see <http://www.gnu.org/licenses/>.

"""Parsers and serializers for legacy NEP4 and upstream GPUMD format_version 1 files."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Sequence

import numpy as np

FLOAT32_MIN_SUBNORMAL = float(np.finfo(np.float32).smallest_subnormal)
FLOAT32_MAX = float(np.finfo(np.float32).max)


def flush_float32_underflow(value: float) -> float:
    """Flush non-zero float64 values that underflow float32 to exact 0.0.

    Matches GPUMD's ``NEP_Model_File`` ``to_float()`` requirement
    (``value == 0.0 || static_cast<float>(value) != 0.0f``) with safety
    against decimal formatting rounding near half-ULP of the smallest
    float32 subnormal.
    """
    v = float(value)
    if v == 0.0:
        return 0.0
    if not math.isfinite(v):
        return v
    if abs(v) < FLOAT32_MIN_SUBNORMAL:
        return 0.0
    if abs(v) <= FLOAT32_MAX and float(np.float32(v)) == 0.0:
        return 0.0
    return v


def sanitize_float32_array(values: np.ndarray) -> np.ndarray:
    """Return a float64 copy of ``values`` with float32 underflows flushed to 0.0."""
    arr = np.asarray(values, dtype=np.float64).copy()
    finite = np.isfinite(arr)
    abs_arr = np.abs(arr)
    subnormal = finite & (arr != 0.0) & (abs_arr < FLOAT32_MIN_SUBNORMAL)
    in_range = finite & (arr != 0.0) & ~subnormal & (abs_arr <= FLOAT32_MAX)
    if np.any(in_range):
        with np.errstate(over="ignore", under="ignore"):
            under_f32 = arr[in_range].astype(np.float32) == np.float32(0.0)
        if np.any(under_f32):
            idx = np.flatnonzero(in_range)[under_f32]
            arr.reshape(-1)[idx] = 0.0
    if np.any(subnormal):
        arr[subnormal] = 0.0
    arr[arr == 0.0] = 0.0
    return arr


@dataclass(frozen=True)
class ParsedNEPFile:
    """Normalized in-memory representation of a legacy NEP4 or format_version 1 model."""

    format_version: int  # 0 = legacy nep3/nep4, 1 = GPUMD format_version 1
    model_name: str  # "nep", "qnep2", ...
    num_types: int
    type_names: tuple[str, ...]
    has_zbl: bool
    zbl_rc_inner: float | None
    zbl_rc_outer: float | None
    zbl_typewise_factor: float | None
    zbl_flexible: bool
    rc_radial: float
    rc_angular: float
    rc_radial_per_type: tuple[float, ...] | None
    rc_angular_per_type: tuple[float, ...] | None
    max_nn_radial: int
    max_nn_angular: int
    n_max_radial: int
    n_max_angular: int
    basis_size_radial: int
    basis_size_angular: int
    l_max_3b: int
    has_q_222: int
    has_q_1111: int
    has_q_112: int
    has_q_123: int
    has_q_233: int
    has_q_134: int
    num_neurons: int
    dim: int
    energy_reference: np.ndarray  # float64 (num_types,)
    parameters: np.ndarray  # float64, c2/c3 in LEGACY (n+1, b+1, nt, nt) order
    q_scaler: np.ndarray  # float64 (dim,)
    zbl_parameters: np.ndarray | None  # float64 (n_pairs * 10,) or None


_LEGACY_MODELS = {
    "": "nep",
    "_charge1": "qnep1",
    "_charge2": "qnep2",
    "_temperature": "nep_temperature",
    "_dipole": "nep_dipole",
    "_polarizability": "nep_polarizability",
    "_vdw": "nep_vdw",
    "_charge_vdw": "qnep3_vdw",
}

_MODEL_TO_LEGACY = {v: k for k, v in _LEGACY_MODELS.items()}

# Canonical GPUMD NEP_Model_File::calculate_layout table:
# model_name -> (extra_inputs, extra_outputs, globals_count, ann_count)
_MODEL_LAYOUTS: dict[str, tuple[int, int, int, int]] = {
    "nep": (0, 0, 1, 1),
    "nep_temperature": (1, 0, 1, 1),
    "qnep1": (0, 1, 2, 1),
    "qnep2": (0, 1, 2, 1),
    "qnep3": (0, 1, 2, 1),
    "nep_dipole": (0, 0, 1, 1),
    "nep_polarizability": (0, 0, 1, 2),
    "nep_vdw": (0, 1, 1, 1),
    "qnep3_vdw": (0, 2, 2, 1),
}


def _strip_lines(text: str) -> list[list[str]]:
    out: list[list[str]] = []
    for raw in text.splitlines():
        clean = raw.split("#", 1)[0].strip()
        if clean:
            out.append(clean.split())
    return out


def is_format_version_1(path: str | Path) -> bool:
    """Return True if ``path`` declares GPUMD ``format_version 1``."""
    with open(path, encoding="utf-8-sig") as f:
        for raw in f:
            clean = raw.split("#", 1)[0].strip()
            if clean:
                return clean.split()[0].lower() == "nep"
    return False


def _reorder_c_blocks(
    params: np.ndarray,
    num_types: int,
    n_max_radial: int,
    basis_size_radial: int,
    n_max_angular: int,
    basis_size_angular: int,
    has_c3: bool,
    *,
    to_channel_major: bool,
) -> np.ndarray:
    """Convert c2/c3 tail of ``params`` between legacy and channel-major layouts.

    Legacy order:        (n+1, b+1, nt, nt)
    Channel-major (v1):  (nt, nt, n+1, b+1)
    """
    nt = num_types
    c2_size = (n_max_radial + 1) * (basis_size_radial + 1) * nt * nt
    c3_size = (n_max_angular + 1) * (basis_size_angular + 1) * nt * nt if has_c3 else 0
    total_c = c2_size + c3_size
    if total_c == 0:
        return params.copy()
    offset = len(params) - total_c
    if offset < 0:
        raise ValueError(
            f"parameter vector too short ({len(params)}) for c2/c3 blocks ({total_c})"
        )
    out = params.copy()
    nr1, br1 = n_max_radial + 1, basis_size_radial + 1
    c2_slice = out[offset : offset + c2_size]
    if to_channel_major:
        c2_new = c2_slice.reshape(nr1, br1, nt, nt).transpose(2, 3, 0, 1).reshape(-1)
    else:
        c2_new = c2_slice.reshape(nt, nt, nr1, br1).transpose(2, 3, 0, 1).reshape(-1)
    out[offset : offset + c2_size] = c2_new
    if has_c3:
        na1, ba1 = n_max_angular + 1, basis_size_angular + 1
        c3_slice = out[offset + c2_size : offset + total_c]
        if to_channel_major:
            c3_new = c3_slice.reshape(na1, ba1, nt, nt).transpose(2, 3, 0, 1).reshape(-1)
        else:
            c3_new = c3_slice.reshape(nt, nt, na1, ba1).transpose(2, 3, 0, 1).reshape(-1)
        out[offset + c2_size : offset + total_c] = c3_new
    return out


def _parse_cutoff(
    tokens: Sequence[str], num_types: int, path: str | Path
) -> tuple[float, float, tuple[float, ...] | None, tuple[float, ...] | None, int, int]:
    if len(tokens) == 2 * num_types + 2 and num_types > 1:
        rr = tuple(float(x) for x in tokens[0 : 2 * num_types : 2])
        ra = tuple(float(x) for x in tokens[1 : 2 * num_types : 2])
        mn_r = int(float(tokens[-2]))
        mn_a = int(float(tokens[-1]))
        return max(rr), max(ra), rr, ra, mn_r, mn_a
    if len(tokens) >= 4:
        return (
            float(tokens[0]),
            float(tokens[1]),
            None,
            None,
            int(float(tokens[-2])),
            int(float(tokens[-1])),
        )
    if len(tokens) >= 2:
        return float(tokens[0]), float(tokens[1]), None, None, 0, 0
    raise ValueError(f"{path}: malformed cutoff line")


def _parse_lmax(tokens: Sequence[str]) -> tuple[int, int, int, int, int, int, int]:
    l3 = int(tokens[0])
    q222 = 1 if (len(tokens) > 1 and int(tokens[1]) > 0) else 0
    q1111 = 1 if (len(tokens) > 2 and int(tokens[2]) > 0) else 0
    q112 = 1 if (len(tokens) > 3 and int(tokens[3]) > 0) else 0
    q123 = 1 if (len(tokens) > 4 and int(tokens[4]) > 0) else 0
    q233 = 1 if (len(tokens) > 5 and int(tokens[5]) > 0) else 0
    q134 = 1 if (len(tokens) > 6 and int(tokens[6]) > 0) else 0
    return l3, q222, q1111, q112, q123, q233, q134


def _descriptor_dim(
    n_max_radial: int, n_max_angular: int, lmax_flags: tuple[int, ...]
) -> int:
    l3, q222, q1111, q112, q123, q233, q134 = lmax_flags
    return (n_max_radial + 1) + (n_max_angular + 1) * (
        l3 + q222 + q1111 + q112 + q123 + q233 + q134
    )


def _parse_zbl(
    tokens: Sequence[str] | None,
) -> tuple[bool, float | None, float | None, float | None, bool]:
    if tokens is None:
        return False, None, None, None, False
    rc_in = float(tokens[0])
    rc_out = float(tokens[1])
    tw = float(tokens[2]) if len(tokens) > 2 else None
    flexible = rc_in == 0.0 and rc_out == 0.0
    if flexible:
        tw = None
    return True, rc_in, rc_out, tw, flexible


def _parse_format_v1(records: list[list[str]], path: str | Path) -> ParsedNEPFile:
    header = records[0]
    num_types = int(header[1])
    type_names = tuple(header[2 : 2 + num_types])
    if len(type_names) != num_types:
        raise ValueError(f"{path}: expected {num_types} elements on nep header line")

    fields: dict[str, list[str]] = {}
    blocks: dict[str, np.ndarray] = {}
    idx = 1
    while idx < len(records):
        toks = records[idx]
        if toks[0] == "@":
            if len(toks) != 3:
                raise ValueError(f"{path}: malformed block header {' '.join(toks)!r}")
            block_name = toks[1].lower()
            count = int(toks[2])
            idx += 1
            vals: list[float] = []
            while idx < len(records) and len(vals) < count:
                if records[idx][0] == "@":
                    break
                vals.extend(float(x) for x in records[idx])
                idx += 1
            if len(vals) != count:
                raise ValueError(
                    f"{path}: block {block_name!r} expected {count} values, got {len(vals)}"
                )
            blocks[block_name] = np.asarray(vals, dtype=np.float64)
        else:
            fields[toks[0].lower()] = toks[1:]
            idx += 1

    if fields.get("format_version") != ["1"]:
        raise ValueError(
            f"{path}: unsupported format_version {fields.get('format_version')!r}"
        )
    model_name = fields.get("model", ["nep"])[0].lower()
    if model_name not in _MODEL_LAYOUTS:
        raise ValueError(f"{path}: unsupported model {model_name!r}")
    extra_inputs, extra_outputs, globals_cnt, ann_count = _MODEL_LAYOUTS[model_name]
    has_zbl, zbl_in, zbl_out, zbl_tw, zbl_flex = _parse_zbl(fields.get("zbl"))
    rc_r, rc_a, rc_r_pt, rc_a_pt, mn_r, mn_a = _parse_cutoff(
        fields["cutoff"], num_types, path
    )
    nr, na = int(fields["n_max"][0]), int(fields["n_max"][1])
    br, ba = int(fields["basis_size"][0]), int(fields["basis_size"][1])
    lmax_flags = _parse_lmax(fields["l_max"])
    num_neurons = int(fields["ann"][0])
    dim = _descriptor_dim(nr, na, lmax_flags) + extra_inputs
    if "energy_reference" in fields:
        energy_ref = np.asarray(
            [float(x) for x in fields["energy_reference"]], dtype=np.float64
        )
        if energy_ref.shape != (num_types,):
            raise ValueError(
                f"{path}: energy_reference expects {num_types} values, got {len(energy_ref)}"
            )
    else:
        energy_ref = np.zeros(num_types, dtype=np.float64)

    raw_params = blocks["parameters"]
    q_scaler = blocks["q_scaler"]
    zbl_params = blocks.get("zbl_parameters")

    c2_sz = (nr + 1) * (br + 1) * num_types**2
    c3_sz = (na + 1) * (ba + 1) * num_types**2
    ann_only = (
        num_types * (dim + 2 + extra_outputs) * num_neurons + globals_cnt
    ) * ann_count
    has_c3 = lmax_flags[0] > 0
    if not has_c3:
        # Upstream converter/exporter writes c3 even if angular dim is 0 in
        # some models; check size against exact model layout.
        has_c3 = len(raw_params) == ann_only + c2_sz + c3_sz
    expected_params = ann_only + c2_sz + (c3_sz if has_c3 else 0)
    if len(raw_params) != expected_params:
        raise ValueError(
            f"{path}: parameter block has {len(raw_params)} values "
            f"(expected {expected_params} for model {model_name!r})"
        )
    if len(q_scaler) != dim:
        raise ValueError(
            f"{path}: q_scaler block has {len(q_scaler)} values "
            f"(expected {dim} for model {model_name!r})"
        )

    legacy_params = _reorder_c_blocks(
        raw_params, num_types, nr, br, na, ba, has_c3, to_channel_major=False
    )
    return ParsedNEPFile(
        format_version=1,
        model_name=model_name,
        num_types=num_types,
        type_names=type_names,
        has_zbl=has_zbl,
        zbl_rc_inner=zbl_in,
        zbl_rc_outer=zbl_out,
        zbl_typewise_factor=zbl_tw,
        zbl_flexible=zbl_flex,
        rc_radial=rc_r,
        rc_angular=rc_a,
        rc_radial_per_type=rc_r_pt,
        rc_angular_per_type=rc_a_pt,
        max_nn_radial=mn_r,
        max_nn_angular=mn_a,
        n_max_radial=nr,
        n_max_angular=na,
        basis_size_radial=br,
        basis_size_angular=ba,
        l_max_3b=lmax_flags[0],
        has_q_222=lmax_flags[1],
        has_q_1111=lmax_flags[2],
        has_q_112=lmax_flags[3],
        has_q_123=lmax_flags[4],
        has_q_233=lmax_flags[5],
        has_q_134=lmax_flags[6],
        num_neurons=num_neurons,
        dim=dim,
        energy_reference=energy_ref,
        parameters=legacy_params,
        q_scaler=q_scaler,
        zbl_parameters=zbl_params,
    )


def parse_nep_txt(path: str | Path) -> ParsedNEPFile:
    """Parse either a legacy NEP4/NEP3 ``nep.txt`` or an upstream ``format_version 1`` file."""
    text = Path(path).read_text(encoding="utf-8-sig")
    records = _strip_lines(text)
    if not records:
        raise ValueError(f"{path}: empty nep.txt")
    tag = records[0][0].lower()
    if tag == "nep":
        return _parse_format_v1(records, path)

    is_nep3 = tag in ("nep3", "nep3_zbl")
    if not is_nep3 and not tag.startswith("nep4"):
        raise ValueError(f"{path}: unsupported nep.txt header {records[0][0]!r}")
    suffix = tag[4:]
    has_zbl_tag = suffix.startswith("_zbl")
    if has_zbl_tag:
        suffix = suffix[4:]
    if suffix not in _LEGACY_MODELS:
        raise ValueError(f"{path}: unsupported legacy model {records[0][0]!r}")
    model_name = _LEGACY_MODELS[suffix]

    header = records[0]
    num_types = int(header[1])
    type_names = tuple(header[2 : 2 + num_types])
    idx = 1
    zbl_tokens = None
    if has_zbl_tag:
        zbl_tokens = records[idx][1:]
        idx += 1
    has_zbl, zbl_in, zbl_out, zbl_tw, zbl_flex = _parse_zbl(zbl_tokens)
    rc_r, rc_a, rc_r_pt, rc_a_pt, mn_r, mn_a = _parse_cutoff(
        records[idx][1:], num_types, path
    )
    idx += 1
    nr, na = int(records[idx][1]), int(records[idx][2])
    idx += 1
    br, ba = int(records[idx][1]), int(records[idx][2])
    idx += 1
    lmax_flags = _parse_lmax(records[idx][1:])
    idx += 1
    num_neurons = int(records[idx][1])
    idx += 1

    extra_inputs, extra_outputs, globals_cnt, ann_count = _MODEL_LAYOUTS[model_name]
    dim = _descriptor_dim(nr, na, lmax_flags) + extra_inputs
    vals = np.asarray([float(tok) for row in records[idx:] for tok in row], dtype=np.float64)
    ann_size = (dim + 2 + extra_outputs) * num_neurons
    ann_types = 1 if is_nep3 else num_types
    c2_sz = (nr + 1) * (br + 1) * num_types**2
    c3_sz = (na + 1) * (ba + 1) * num_types**2
    zbl_cnt = 5 * num_types * (num_types + 1) if zbl_flex else 0

    ann_total = (ann_types * ann_size + globals_cnt) * ann_count
    n_params_with_c3 = ann_total + c2_sz + c3_sz
    n_params_no_c3 = ann_total + c2_sz
    if len(vals) == n_params_with_c3 + dim + zbl_cnt:
        n_params = n_params_with_c3
    elif lmax_flags[0] == 0 and len(vals) == n_params_no_c3 + dim + zbl_cnt:
        n_params = n_params_no_c3
    else:
        raise ValueError(
            f"{path}: unexpected value count {len(vals)} "
            f"(expected {n_params_with_c3 + dim + zbl_cnt})"
        )

    params = vals[:n_params]
    if is_nep3:
        params = np.concatenate([np.tile(params[:ann_size], num_types), params[ann_size:]])
    q_scaler = vals[n_params : n_params + dim]
    zbl_params = vals[n_params + dim : n_params + dim + zbl_cnt] if zbl_cnt else None
    return ParsedNEPFile(
        format_version=0,
        model_name=model_name,
        num_types=num_types,
        type_names=type_names,
        has_zbl=has_zbl,
        zbl_rc_inner=zbl_in,
        zbl_rc_outer=zbl_out,
        zbl_typewise_factor=zbl_tw,
        zbl_flexible=zbl_flex,
        rc_radial=rc_r,
        rc_angular=rc_a,
        rc_radial_per_type=rc_r_pt,
        rc_angular_per_type=rc_a_pt,
        max_nn_radial=mn_r,
        max_nn_angular=mn_a,
        n_max_radial=nr,
        n_max_angular=na,
        basis_size_radial=br,
        basis_size_angular=ba,
        l_max_3b=lmax_flags[0],
        has_q_222=lmax_flags[1],
        has_q_1111=lmax_flags[2],
        has_q_112=lmax_flags[3],
        has_q_123=lmax_flags[4],
        has_q_233=lmax_flags[5],
        has_q_134=lmax_flags[6],
        num_neurons=num_neurons,
        dim=dim,
        energy_reference=np.zeros(num_types, dtype=np.float64),
        parameters=params,
        q_scaler=q_scaler,
        zbl_parameters=zbl_params,
    )


def format_v1_header_and_blocks(
    *,
    model_name: str,
    type_names: Sequence[str],
    cutoff_tokens: Sequence[str],
    n_max_radial: int,
    n_max_angular: int,
    basis_size_radial: int,
    basis_size_angular: int,
    l_max_tokens: Sequence[str],
    num_neurons: int,
    energy_reference: Sequence[float],
    zbl_line: str | None,
    parameters_channel_major: Sequence[str],
    q_scaler: Sequence[str],
    zbl_parameters: Sequence[str] | None = None,
) -> str:
    """Serialize an upstream GPUMD ``format_version 1`` model file."""
    lines = [
        f"nep {len(type_names)} " + " ".join(type_names),
        "format_version 1",
        f"model {model_name}",
    ]
    if zbl_line is not None:
        lines.append(zbl_line)
    lines.extend(
        [
            "cutoff " + " ".join(cutoff_tokens),
            f"n_max {n_max_radial} {n_max_angular}",
            f"basis_size {basis_size_radial} {basis_size_angular}",
            "l_max " + " ".join(l_max_tokens),
            f"ann {num_neurons} 0",
            "energy_reference "
            + " ".join(f"{flush_float32_underflow(float(v)):.17g}" for v in energy_reference),
            f"@ parameters {len(parameters_channel_major)}",
            *parameters_channel_major,
            f"@ q_scaler {len(q_scaler)}",
            *q_scaler,
        ]
    )
    if zbl_parameters:
        lines.append(f"@ zbl_parameters {len(zbl_parameters)}")
        lines.extend(zbl_parameters)
    return "\n".join(lines) + "\n"
