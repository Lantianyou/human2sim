# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

pyrender = pytest.importorskip('pyrender', reason='pyrender not installed', exc_type=ImportError)

from v2d.common.datatypes import DepthImage
from v2d.mesh.lib.mesh import Mesh
from v2d.mesh.lib.mesh_render_depth import mesh_render_depth


def test_depth_measures_front_face_and_leaves_background_at_zero(box_mesh, camera):
    result = mesh_render_depth(box_mesh, camera)
    assert isinstance(result, DepthImage)
    assert result.depth.shape == (camera.height, camera.width)
    assert result.depth.dtype == np.float32
    assert result.depth[0, 0] == 0.0
    # The 0.5 m cube is centered 2 m in front of the camera.
    center = result.depth[camera.height // 2, camera.width // 2]
    assert center == pytest.approx(1.75, abs=0.05)


def test_mesh_further_away_has_greater_depth(camera):
    import trimesh
    near = trimesh.creation.box(extents=[0.5, 0.5, 0.5])
    near.apply_translation([0.0, 0.0, 1.0])
    far = trimesh.creation.box(extents=[0.5, 0.5, 0.5])
    far.apply_translation([0.0, 0.0, 3.0])

    near_depth = mesh_render_depth(Mesh.from_trimesh(near), camera)
    far_depth = mesh_render_depth(Mesh.from_trimesh(far), camera)

    cy, cx = camera.height // 2, camera.width // 2
    assert near_depth.depth[cy, cx] < far_depth.depth[cy, cx]
