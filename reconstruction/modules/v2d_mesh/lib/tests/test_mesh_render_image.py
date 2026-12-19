# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

pyrender = pytest.importorskip('pyrender', reason='pyrender not installed', exc_type=ImportError)

from v2d.common.datatypes import Image
from v2d.mesh.lib.mesh_render_image import mesh_render_image


def test_rgb_compositing_preserves_the_box_and_replaces_only_the_background(
    colored_box_mesh, camera, test_image
):
    plain = mesh_render_image(colored_box_mesh, camera)
    composite = mesh_render_image(colored_box_mesh, camera, background=test_image)

    for result in (plain, composite):
        assert isinstance(result, Image)
        assert result.data.shape == (camera.height, camera.width, 3)
        assert result.data.dtype == np.uint8

    center = (camera.height // 2, camera.width // 2)
    red, green, blue = plain.data[center]
    assert red > max(green, blue)
    np.testing.assert_array_equal(composite.data[center], plain.data[center])
    np.testing.assert_array_equal(plain.data[0, 0], [0, 0, 0])
    np.testing.assert_array_equal(composite.data[0, 0], test_image.data[0, 0])
