# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for v2d_vipe4d scale alignment, weight resolution, I/O, and CLI wiring."""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[4]
MODULES_DIR = REPO_ROOT / "reconstruction" / "modules"


def _ensure_v2d_namespace() -> None:
    """Expose v2d.* packages from source tree without editable installs."""
    if "v2d" not in sys.modules:
        pkg = types.ModuleType("v2d")
        pkg.__path__ = []
        sys.modules["v2d"] = pkg

    def _mount(pkg_name: str, directory: Path) -> None:
        if pkg_name in sys.modules:
            return
        mod = types.ModuleType(pkg_name)
        mod.__path__ = [str(directory)]
        sys.modules[pkg_name] = mod

    _mount("v2d.common", MODULES_DIR / "v2d_common")
    _mount("v2d.docker", MODULES_DIR / "v2d_docker")
    _mount("v2d.vipe4d", MODULES_DIR / "v2d_vipe4d")
    _mount("v2d.vipe4d.lib", MODULES_DIR / "v2d_vipe4d" / "lib")
    _mount("v2d.vipe4d.docker", MODULES_DIR / "v2d_vipe4d" / "docker")


_ensure_v2d_namespace()

from v2d.common.datatypes import DepthImage, Transform3d
from v2d.vipe4d.lib._vipe4d import (
    apply_translation_scale,
    resolve_weights,
    solve_global_scale,
    write_slam_outputs,
)


def test_resolve_weights_standard_layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PI4_CHECKPOINT", raising=False)
    pi4_ckpt = tmp_path / "pi4" / "model.safetensors"
    pi4_ckpt.parent.mkdir(parents=True)
    pi4_ckpt.write_bytes(b"stub")
    droid_ckpt = tmp_path / "droid_slam" / "droid.pth"
    droid_ckpt.parent.mkdir(parents=True)
    droid_ckpt.write_bytes(b"stub")

    pi4_w, hub_dir = resolve_weights(str(tmp_path))
    assert pi4_w == str(pi4_ckpt.resolve())
    assert hub_dir == str(tmp_path.resolve())


def test_resolve_weights_direct_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PI4_CHECKPOINT", raising=False)
    ckpt = tmp_path / "custom.safetensors"
    ckpt.write_bytes(b"stub")

    pi4_w, hub_dir = resolve_weights(str(ckpt))
    assert pi4_w == str(ckpt.resolve())
    assert hub_dir is None


def test_solve_global_scale_ignores_dynamic_pixels() -> None:
    # Static background has true ratio ref / vipe = 2.5; dynamic hand region has ratio 0.2.
    h, w = 32, 32
    vipe_depth = np.full((h, w), 2.0, dtype=np.float32)
    ref_depth = np.full((h, w), 5.0, dtype=np.float32)
    static_mask = np.ones((h, w), dtype=bool)

    # Make 60% of the image dynamic with a wildly different depth ratio (0.2).
    static_mask[:20, :] = False
    ref_depth[:20, :] = 0.4

    scale = solve_global_scale(
        frame_indices=[0, 1],
        vipe_depths=[vipe_depth, vipe_depth],
        static_masks=[static_mask, static_mask],
        ref_depth_loader=lambda _idx: ref_depth,
    )
    assert scale == pytest.approx(2.5, rel=1e-4)


def test_solve_global_scale_falls_back_when_no_static_pixels() -> None:
    h, w = 16, 16
    vipe_depth = np.full((h, w), 2.0, dtype=np.float32)
    ref_depth = np.full((h, w), 3.0, dtype=np.float32)
    static_mask = np.zeros((h, w), dtype=bool)

    scale = solve_global_scale(
        frame_indices=[0],
        vipe_depths=[vipe_depth],
        static_masks=[static_mask],
        ref_depth_loader=lambda _idx: ref_depth,
    )
    assert scale == pytest.approx(1.5, rel=1e-4)


def test_apply_translation_scale_preserves_origin() -> None:
    c2w = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], 3, axis=0)
    c2w[0, :3, 3] = [1.0, 2.0, 3.0]
    c2w[1, :3, 3] = [1.5, 2.0, 3.0]
    c2w[2, :3, 3] = [1.0, 3.0, 3.0]

    scaled = apply_translation_scale(c2w, 2.0)
    np.testing.assert_allclose(scaled[0, :3, 3], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(scaled[1, :3, 3], [2.0, 2.0, 3.0])
    np.testing.assert_allclose(scaled[2, :3, 3], [1.0, 4.0, 3.0])


def test_write_slam_outputs(tmp_path: Path) -> None:
    poses = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], 2, axis=0)
    rot = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    poses[1, :3, :3] = rot
    poses[1, :3, 3] = [0.5, -0.25, 1.0]

    poses_dir = tmp_path / "slam_poses"
    traj_path = tmp_path / "slam_trajectory.txt"
    depth_dir = tmp_path / "slam_depth"
    vipe_depths = [np.full((16, 24), 1.5, dtype=np.float32), np.full((16, 24), 2.0, dtype=np.float32)]

    write_slam_outputs(
        frame_indices=[0, 5],
        c2w_poses=poses,
        poses_folder=str(poses_dir),
        trajectory_path=str(traj_path),
        depth_folder=str(depth_dir),
        vipe_depths=vipe_depths,
        source_hw=(32, 48),
        scale=2.0,
    )

    loaded_0 = Transform3d.load(str(poses_dir / "000000.json")).to_matrix()
    loaded_5 = Transform3d.load(str(poses_dir / "000005.json")).to_matrix()
    np.testing.assert_allclose(loaded_0, poses[0], atol=1e-5)
    np.testing.assert_allclose(loaded_5, poses[1], atol=1e-5)

    lines = traj_path.read_text().strip().splitlines()
    assert len(lines) == 2
    parts = lines[1].split()
    assert parts[0] == "5"
    np.testing.assert_allclose([float(x) for x in parts[1:4]], [0.5, -0.25, 1.0], atol=1e-6)

    d5 = DepthImage.load(str(depth_dir / "000005.png")).depth
    assert d5.shape == (32, 48)
    assert float(np.median(d5)) == pytest.approx(4.0, rel=1e-2)
