# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
import trimesh
from v2d.mesh.lib.mesh import Mesh
from v2d.mesh.lib.mesh_simplify import mesh_simplify


def test_simplify_by_factor_preserves_input(sphere_mesh):
    faces = sphere_mesh.faces.copy()
    result = mesh_simplify(sphere_mesh, factor=0.25)
    assert isinstance(result, Mesh)
    # Quadric decimation can stop slightly above or below the target.
    assert len(result.faces) == pytest.approx(len(faces) * 0.25, rel=0.1)
    np.testing.assert_array_equal(sphere_mesh.faces, faces)


def test_simplify_default_keeps_ten_percent(sphere_mesh):
    result = mesh_simplify(sphere_mesh)
    assert len(result.faces) == pytest.approx(len(sphere_mesh.faces) * 0.1, rel=0.1)


def test_simplify_face_count_takes_priority(sphere_mesh):
    result = mesh_simplify(sphere_mesh, face_count=40, factor=0.9)
    assert len(result.faces) == pytest.approx(40, abs=4)


def test_simplify_preserves_vertex_colors():
    tm = trimesh.creation.icosphere(subdivisions=3)
    tm.apply_translation([0.0, 0.0, 2.0])
    n = len(tm.vertices)
    colors = np.tile([255, 128, 0, 255], (n, 1)).astype(np.uint8)
    tm.visual = trimesh.visual.ColorVisuals(mesh=tm, vertex_colors=colors)
    mesh = Mesh.from_trimesh(tm)

    result = mesh_simplify(mesh, factor=0.2)
    np.testing.assert_array_equal(result.vertex_colors, np.tile(colors[0], (len(result.vertices), 1)))
