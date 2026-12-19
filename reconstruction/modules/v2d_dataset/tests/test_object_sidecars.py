# SPDX-FileCopyrightText: Copyright (c) 2026 Human2Sim contributors
# SPDX-License-Identifier: Apache-2.0
"""Keep native GenIA visuals aligned with the tracked object across both formats."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import trimesh

from v2d.common.result_bundle import write_result_bundle
from v2d_dataset import GaussianCloud, h2s_to_legacy_bundle, legacy_bundle_to_h2s
from v2d_dataset.spz_codec import read_gaussian_ply, read_spz, write_gaussian_ply


@pytest.mark.parametrize("binary,scale", [(True, [1, 2, 3]), (False, [2, 2, 2])])
def test_tracked_sidecars_round_trip(tmp_path, binary, scale):
    frames = tmp_path / "frames"
    frames.mkdir()
    (frames / "000000.png").touch()
    intrinsics = tmp_path / "intrinsics.json"
    intrinsics.write_text(json.dumps(dict(fx=100, fy=100, cx=50, cy=50, width=100, height=100)))
    rotation = Rotation.from_euler("z", 35, degrees=True).as_matrix()
    linear = rotation @ np.diag(scale) * 0.25
    canonical = np.eye(3)
    mesh = trimesh.Trimesh(vertices=canonical, faces=[[0, 1, 2]], process=False)
    mesh.visual.vertex_colors = [[80, 120, 200, 255]] * 3
    glb = tmp_path / "textured_mesh.glb"
    mesh.export(glb)
    mesh.vertices = canonical @ linear.T
    obj = tmp_path / "tracked.obj"
    mesh.export(obj, include_color=False)
    ori = Rotation.from_euler("y", 30, degrees=True)
    widths = np.array([0.01, 0.02, 0.03])
    cloud = GaussianCloud(
        positions=canonical[:1], scales=np.log(widths), rotations=ori.as_quat()[[3, 0, 1, 2]],
        opacities=[2.0], f_dc=np.zeros((1, 3)), f_rest=None,
    )
    ply = write_gaussian_ply(tmp_path / "raw.ply", cloud, binary=binary)
    result = tmp_path / "result"
    write_result_bundle(
        str(result), str(frames), str(intrinsics), str(obj), object_scale=1.5,
        object_glb_path=str(glb), object_gaussians_path=str(ply), object_visual_to_mesh=linear,
    )
    final = 1.5 * linear
    tracked = trimesh.load(result / "mesh.obj", process=False)
    visual = trimesh.load(result / "mesh.glb", force="mesh", process=False)
    np.testing.assert_allclose(visual.vertices, tracked.vertices, atol=1e-6)
    np.testing.assert_array_equal(visual.visual.vertex_colors[0], [80, 120, 200, 255])
    splat = read_gaussian_ply(result / "object_gaussians.ply")
    np.testing.assert_allclose(splat.positions, canonical[:1] @ final.T, atol=1e-6)
    basis = Rotation.from_quat(splat.rotations[0, [1, 2, 3, 0]]).as_matrix()
    cov = basis @ np.diag(np.exp(2 * splat.scales[0])) @ basis.T
    axes = final @ ori.as_matrix() @ np.diag(widths)
    np.testing.assert_allclose(cov, axes @ axes.T, atol=1e-9)

    pack = tmp_path / "replay.h2s"
    legacy_bundle_to_h2s(result, pack, prefer_parquet=False)
    info = json.loads((pack / "dataset.json").read_text())["objects"][0]
    assert (pack / info["visual_glb"]).read_bytes() == (result / "mesh.glb").read_bytes()
    packed = read_spz(pack / info["gaussians_spz"])
    np.testing.assert_allclose(packed.positions, splat.positions, atol=1 / 4096)
    restored = tmp_path / "restored"
    h2s_to_legacy_bundle(pack, restored)
    manifest = json.loads((restored / "manifest.json").read_text())
    assert (restored / manifest["mesh"]["gaussians_ply"]).is_file()
    # Old manifests used a top-level path. A stale nested entry must not hide it.
    manifest["object_gaussians"] = manifest["mesh"]["gaussians_ply"]
    manifest["mesh"]["gaussians_ply"] = "missing.ply"
    (restored / "manifest.json").write_text(json.dumps(manifest))
    repack = tmp_path / "repack.h2s"
    legacy_bundle_to_h2s(restored, repack, prefer_parquet=False)
    assert (repack / info["gaussians_spz"]).is_file()
