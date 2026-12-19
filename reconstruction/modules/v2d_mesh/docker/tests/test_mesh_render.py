# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
from v2d.mesh.docker.run_mesh_render_depth import run_mesh_render_depth
from v2d.mesh.docker.run_mesh_render_image import run_mesh_render_image
from v2d.mesh.docker.run_mesh_render_mask import run_mesh_render_mask

from .conftest import is_png

RENDERERS = (run_mesh_render_depth, run_mesh_render_image, run_mesh_render_mask)


@pytest.mark.parametrize("render", RENDERERS)
def test_transform_changes_render(render, output_dir, mesh, intrinsics, transform):
    plain = output_dir / "plain.png"
    transformed = output_dir / "transformed.png"
    render(mesh, intrinsics, str(plain))
    render(mesh, intrinsics, str(transformed), transform_path=transform)

    assert is_png(plain) and is_png(transformed)
    assert plain.read_bytes() != transformed.read_bytes()


@pytest.mark.parametrize("render", RENDERERS)
def test_render_broadcast_transforms(render, output_dir, mesh, intrinsics, transforms_glob):
    render(mesh, intrinsics, str(output_dir / "*.png"), transform_path=transforms_glob)
    first, second = output_dir / "0.png", output_dir / "1.png"
    assert is_png(first) and is_png(second)
    assert first.read_bytes() != second.read_bytes()


def test_render_image_with_background(output_dir, mesh, intrinsics, transform, background_image):
    plain = output_dir / "plain.png"
    with_bg = output_dir / "with_background.png"
    run_mesh_render_image(mesh, intrinsics, str(plain), transform_path=transform)
    run_mesh_render_image(
        mesh, intrinsics, str(with_bg), transform_path=transform, background_path=background_image,
    )

    assert is_png(plain) and is_png(with_bg)
    assert plain.read_bytes() != with_bg.read_bytes()
