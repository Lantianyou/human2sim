# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
import trimesh
from PIL import Image as PILImage
from v2d.common.datatypes import BoundingBox3d, Image
from v2d.mesh.lib.mesh import Mesh

# ---------------------------------------------------------------------------
# Mesh round-trip: to_trimesh / from_trimesh
# ---------------------------------------------------------------------------

def test_to_trimesh_round_trip():
    tm_orig = trimesh.creation.icosphere(subdivisions=2)
    mesh = Mesh.from_trimesh(tm_orig)
    np.testing.assert_allclose(mesh.vertices, tm_orig.vertices)
    np.testing.assert_array_equal(mesh.faces, tm_orig.faces)
    tm_back = mesh.to_trimesh()
    np.testing.assert_allclose(tm_back.vertices, tm_orig.vertices, atol=1e-9)
    np.testing.assert_array_equal(tm_back.faces, tm_orig.faces)


def test_vertex_colors_round_trip():
    tm_orig = trimesh.creation.box()
    n = len(tm_orig.vertices)
    colors = np.tile([10, 20, 30, 255], (n, 1)).astype(np.uint8)
    tm_orig.visual = trimesh.visual.ColorVisuals(mesh=tm_orig, vertex_colors=colors)
    mesh = Mesh.from_trimesh(tm_orig)
    np.testing.assert_array_equal(mesh.vertex_colors, colors)
    tm_back = mesh.to_trimesh()
    np.testing.assert_array_equal(np.array(tm_back.visual.vertex_colors)[:, :4], colors)


def test_no_vertex_colors_by_default():
    tm = trimesh.creation.box()
    # Create a mesh without explicit vertex colors
    mesh = Mesh(vertices=np.array(tm.vertices), faces=np.array(tm.faces))
    assert mesh.vertex_colors is None
    np.testing.assert_array_equal(mesh.to_trimesh().faces, tm.faces)


def test_from_trimesh_captures_pbr_base_color_texture():
    tm = trimesh.creation.box()
    uv = np.zeros((len(tm.vertices), 2), dtype=np.float64)
    image = PILImage.new('RGBA', (2, 2), (255, 0, 0, 255))
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=image)
    tm.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)

    mesh = Mesh.from_trimesh(tm)

    np.testing.assert_array_equal(mesh.uv, uv)
    np.testing.assert_array_equal(mesh.texture, np.asarray(image))


# ---------------------------------------------------------------------------
# Save / load round-trip
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("extension", ["glb", "obj"])
def test_mesh_file_round_trip(tmp_path, box_mesh, extension):
    path = str(tmp_path / f"mesh.{extension}")
    box_mesh.save(path)
    loaded = Mesh.load(path)
    assert len(loaded.vertices) == len(box_mesh.vertices)
    assert len(loaded.faces) == len(box_mesh.faces)
    np.testing.assert_allclose(loaded.vertices.mean(axis=0), [0.0, 0.0, 2.0])


def test_load_merges_multi_geometry_scene(tmp_path):
    box = trimesh.creation.box()
    sphere = trimesh.creation.icosphere(subdivisions=1)
    scene = trimesh.Scene([box, sphere])
    path = str(tmp_path / "scene.glb")
    scene.export(path)
    loaded = Mesh.load(path)
    assert len(loaded.faces) == len(box.faces) + len(sphere.faces)


@pytest.mark.parametrize("force_mesh", [False, True])
def test_load_applies_scene_graph_transform(tmp_path, force_mesh):
    scene = trimesh.Scene()
    transform = np.eye(4)
    transform[:3, 3] = [1.0, 2.0, 3.0]
    scene.add_geometry(trimesh.creation.box(), geom_name='box', transform=transform)
    path = str(tmp_path / "scene.glb")
    scene.export(path)
    loaded = Mesh.load(path, force_mesh=force_mesh)
    np.testing.assert_allclose(loaded.vertices.mean(axis=0), [1.0, 2.0, 3.0])


# ---------------------------------------------------------------------------
# BoundingBox3d
# ---------------------------------------------------------------------------

def test_bounding_box3d_dict_round_trip():
    bb = BoundingBox3d(x0=-1.0, y0=-2.0, z0=-3.0, x1=1.0, y1=2.0, z1=3.0)
    assert BoundingBox3d.from_dict(bb.to_dict()) == bb


# ---------------------------------------------------------------------------
# Image
# ---------------------------------------------------------------------------

def test_rgb_image_pil_round_trip():
    data = np.arange(48 * 64 * 3, dtype=np.uint8).reshape(48, 64, 3)
    back = Image.from_pil_image(Image(data=data).to_pil_image())
    assert (back.width, back.height) == (64, 48)
    np.testing.assert_array_equal(back.data, data)
