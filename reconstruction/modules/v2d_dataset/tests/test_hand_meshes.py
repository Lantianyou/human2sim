# SPDX-FileCopyrightText: Copyright (c) 2026 Human2Sim contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise offline skinning with an invented three-vertex rig, without MANO data."""

import argparse
import json
import pickle

import numpy as np
import pytest

from v2d.pipelines.export_result_threejs_scene import _try_hand_meshes
from v2d.pipelines.run_ego_reconstruction import _export_h2s_dataset
from v2d_dataset import SceneDatasetReader, legacy_bundle_to_h2s


def _write_input(root):
    root.mkdir()
    poses = np.tile(np.eye(4), (4, 1, 1))
    poses[:, :3, 3] = [1, 2, 3]
    arrays = dict(
        camera_to_world_transform=poses,
        camera_intrinsics=np.array([100, 100, 50, 50]),
        object_to_world_transform=poses,
    )
    for side in ("left", "right"):
        prefix = f"hand_{side}_"
        fingers = np.zeros((4, 15, 3))
        fingers[1, 0, 2] = np.pi / 2
        fingers[3, 3, 2] = np.pi / 2
        arrays[prefix + "finger_pose"] = fingers
        arrays[prefix + "is_valid"] = np.array([True, True, False, True])
        arrays[prefix + "betas"] = np.ones(10)
        arrays[prefix + "wrist_orient_in_camera"] = np.zeros((4, 3))
        arrays[prefix + "wrist_trans_in_camera"] = np.tile([0, 0, 0.5], (4, 1))
        arrays[prefix + "wrist_to_world_transform"] = poses
        arrays[prefix + "scale"] = np.array([1.0, 1.0, 1.0, 2.0])
    np.savez(root / "result.npz", **arrays)
    return arrays


def _write_rig(root):
    weights = np.zeros((3, 16))
    weights[0, 0] = weights[1, 1] = weights[2, 4] = 1
    shape = np.zeros((3, 3, 10))
    shape[1, 0, 0] = 0.01
    rig = dict(
        v_template=np.array([[0, 0, 0], [0.09, 0, 0], [0, 0.1, 0]]),
        weights=weights, shapedirs=shape, posedirs=np.zeros((3, 3, 135)),
        J_regressor=np.zeros((16, 3)), kintree_table=np.zeros((2, 16), dtype=int),
        f=np.array([[0, 1, 2]]),
    )
    (root / "MANO_RIGHT.pkl").write_bytes(pickle.dumps(rig))


def test_hand_mesh_export_with_cache_upgrade(tmp_path):
    result = tmp_path / "result"
    arrays = _write_input(result)
    _write_rig(tmp_path)
    args = argparse.Namespace(
        output_dir=tmp_path, video="unused.mp4", undistort=False,
        threejs_mano_assets_root=tmp_path, export_h2s_dataset=True,
    )
    pack = tmp_path / "result.h2s"
    pack.mkdir()
    (pack / "dataset.json").write_text("{}")
    assert _export_h2s_dataset(args, result) == pack
    reader = SceneDatasetReader(pack)
    reference, _ = _try_hand_meshes(arrays, list(range(4)), tmp_path)
    for side, sign in (("left", -1), ("right", 1)):
        mesh = reader.manifest.metadata["hand_meshes"][side]
        vertices = np.load(pack / mesh["vertices"])
        faces = np.load(pack / mesh["faces"])
        assert vertices.dtype == np.float32 and vertices.shape == (4, 3, 3)
        assert faces.flags.c_contiguous
        np.testing.assert_array_equal(faces, [[0, 2, 1] if side == "left" else [0, 1, 2]])
        np.testing.assert_allclose(vertices[0, 1], [1 + sign * 0.1, 2, 3.5])
        np.testing.assert_allclose(vertices[1, 1], [1, 2.1, 3.5])
        np.testing.assert_array_equal(vertices[2], 0)
        np.testing.assert_allclose(vertices[3], reference[side]["frames"][3]["vertices"], atol=1e-5)
        np.testing.assert_allclose(
            reader.load_hand_track(side)["finger_pose"], arrays[f"hand_{side}_finger_pose"]
        )
    assert not list(pack.rglob("*.pkl"))
    stamp = (pack / "dataset.json").stat().st_mtime_ns
    _export_h2s_dataset(args, result)
    assert (pack / "dataset.json").stat().st_mtime_ns == stamp


def test_missing_mano_keeps_raw_tracks(tmp_path):
    result = tmp_path / "result"
    _write_input(result)
    pack = tmp_path / "preview.h2s"
    with pytest.warns(UserWarning, match="MANO mesh export skipped"):
        legacy_bundle_to_h2s(result, pack, mano_assets_root=tmp_path, prefer_parquet=False)
    reader = SceneDatasetReader(pack)
    assert "hand_meshes" not in reader.manifest.metadata
    assert reader.load_hand_track("left")["valid"].tolist() == [True, True, False, True]
