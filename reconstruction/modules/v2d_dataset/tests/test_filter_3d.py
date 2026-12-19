# SPDX-FileCopyrightText: Copyright (c) 2026 Human2Sim contributors
# SPDX-License-Identifier: Apache-2.0
"""Gaussian Wrapping's PLY filter must survive conversion to SPZ."""

import numpy as np
import pytest

from v2d_dataset.spz_codec import ply_to_spz, read_gaussian_ply, read_spz, write_gaussian_ply


def _write_ply(path, width, binary=False):
    fields = "x y z scale_0 scale_1 scale_2 opacity"
    rows = np.array([[1, 2, 3, *np.log([0.001, 0.002, 0.004]), np.log(4)]] * 2, dtype="<f4")
    if width is not None:
        fields += " filter_3D"
        rows = np.column_stack([rows, np.array([width, 0], dtype="<f4")])
    fmt = "binary_little_endian" if binary else "ascii"
    props = "".join(f"property float {name}\n" for name in fields.split())
    with path.open("wb") as f:
        f.write(f"ply\nformat {fmt} 1.0\nelement vertex 2\n{props}end_header\n".encode())
        if binary:
            f.write(rows.tobytes())
        else:
            np.savetxt(f, rows)
    return path


@pytest.mark.parametrize("binary", [True, False])
def test_filter_3d_baked_once(tmp_path, binary):
    path = _write_ply(tmp_path / "raw.ply", 0.001, binary)
    cloud = read_gaussian_ply(path)
    plain = read_gaussian_ply(_write_ply(tmp_path / "plain.ply", None, binary))
    scales = np.array([0.001, 0.002, 0.004])
    widened = np.hypot(scales, 0.001)
    alpha = 0.8 * np.prod(scales / widened)
    np.testing.assert_allclose(np.exp(cloud.scales[0]), widened, rtol=1e-6)
    np.testing.assert_allclose(cloud.opacities[0], np.log(alpha / (1 - alpha)), atol=1e-6)
    np.testing.assert_array_equal(cloud.scales[1], plain.scales[1])
    assert cloud.opacities[1] == plain.opacities[1]
    baked = read_gaussian_ply(write_gaussian_ply(tmp_path / "baked.ply", cloud))
    np.testing.assert_array_equal(baked.scales, cloud.scales)
    np.testing.assert_array_equal(baked.opacities, cloud.opacities)
    packed = read_spz(ply_to_spz(path, tmp_path / "packed.spz"))
    np.testing.assert_allclose(packed.scales[0], np.log(widened), atol=1 / 32)
    assert 1 / (1 + np.exp(-packed.opacities[0])) == pytest.approx(alpha, abs=0.5 / 255)


@pytest.mark.parametrize("width", [-1, np.nan, np.inf])
def test_invalid_filter_3d(tmp_path, width):
    with pytest.raises(ValueError, match="filter_3D"):
        read_gaussian_ply(_write_ply(tmp_path / "raw.ply", width))
