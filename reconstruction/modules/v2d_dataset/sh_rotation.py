# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Re-export canonical Wigner-D real SH rotation from ``v2d.common.sh_rotation``."""

from __future__ import annotations

import importlib.util
from pathlib import Path

try:
    from v2d.common import sh_rotation as _impl
except ModuleNotFoundError:
    _sibling = Path(__file__).resolve().parent.parent / "v2d_common" / "sh_rotation.py"
    if not _sibling.is_file():
        raise
    _spec = importlib.util.spec_from_file_location("_v2d_common_sh_rotation", _sibling)
    assert _spec is not None and _spec.loader is not None
    _impl = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_impl)

SH_C0 = _impl.SH_C0
SH_C1 = _impl.SH_C1
SH_C2 = _impl.SH_C2
SH_C3 = _impl.SH_C3
SH_DEGREE_TO_REST_COEFFS = _impl.SH_DEGREE_TO_REST_COEFFS
REST_COEFFS_TO_SH_DEGREE = _impl.REST_COEFFS_TO_SH_DEGREE
sh_basis_band = _impl.sh_basis_band
sh_basis_real = _impl.sh_basis_real
eval_sh = _impl.eval_sh
wigner_d_l1 = _impl.wigner_d_l1
wigner_d_l2 = _impl.wigner_d_l2
wigner_d_l3 = _impl.wigner_d_l3
wigner_d_matrix = _impl.wigner_d_matrix
wigner_d_block = _impl.wigner_d_block
rotate_sh_coefficients = _impl.rotate_sh_coefficients
rotate_sh_f_rest = _impl.rotate_sh_f_rest

__all__ = [
    "REST_COEFFS_TO_SH_DEGREE",
    "SH_C0",
    "SH_C1",
    "SH_C2",
    "SH_C3",
    "SH_DEGREE_TO_REST_COEFFS",
    "eval_sh",
    "rotate_sh_coefficients",
    "rotate_sh_f_rest",
    "sh_basis_band",
    "sh_basis_real",
    "wigner_d_block",
    "wigner_d_l1",
    "wigner_d_l2",
    "wigner_d_l3",
    "wigner_d_matrix",
]
