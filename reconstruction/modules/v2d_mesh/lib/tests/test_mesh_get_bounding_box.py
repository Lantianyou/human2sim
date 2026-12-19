# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import numpy as np
from v2d.common.datatypes import BoundingBox3d
from v2d.mesh.lib.mesh import Mesh
from v2d.mesh.lib.mesh_get_bounding_box import mesh_get_bounding_box


def test_box_mesh_bounds(box_mesh):
    assert mesh_get_bounding_box(box_mesh) == BoundingBox3d(
        x0=-0.25, y0=-0.25, z0=1.75, x1=0.25, y1=0.25, z1=2.25,
    )


def test_exact_values_from_known_vertices():
    mesh = Mesh(
        vertices=np.array([
            [0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],
            [0.0, 0.0, 5.0],
        ], dtype=np.float64),
        faces=np.zeros((0, 3), dtype=np.int64),
    )
    bb = mesh_get_bounding_box(mesh)
    assert bb.x0 == 0.0 and bb.x1 == 3.0
    assert bb.y0 == 0.0 and bb.y1 == 4.0
    assert bb.z0 == 0.0 and bb.z1 == 5.0


def test_single_vertex_mesh():
    mesh = Mesh(
        vertices=np.array([[7.0, -3.0, 1.5]], dtype=np.float64),
        faces=np.zeros((0, 3), dtype=np.int64),
    )
    bb = mesh_get_bounding_box(mesh)
    assert bb.x0 == bb.x1 == 7.0
    assert bb.y0 == bb.y1 == -3.0
    assert bb.z0 == bb.z1 == 1.5


def test_negative_coordinates():
    mesh = Mesh(
        vertices=np.array([[-5.0, -10.0, -2.0], [-1.0, -3.0, -0.5]], dtype=np.float64),
        faces=np.zeros((0, 3), dtype=np.int64),
    )
    bb = mesh_get_bounding_box(mesh)
    assert bb.x0 == -5.0 and bb.x1 == -1.0
    assert bb.y0 == -10.0 and bb.y1 == -3.0
    assert bb.z0 == -2.0 and bb.z1 == -0.5
