# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read the retarget writer's actual Parquet with both training backends on CPU."""

from pathlib import Path

import numpy as np
import pytest
from flash_chord.data.loader import load_reference
from groot_finetune.contracts import VEGA_SHARPA_JOINT
from robotic_grounding.motion_schema import MotionData, save_motion_parquet
from scripts.retarget.ego_recon_to_dexmate_sharpa import reconcile_loaded_world_tracks
from virtuoso.tasks import load_motion_v1_task


def test_occlusion_preserves_interpolated_anchors_and_metric_hand_geometry() -> None:
    # A loader may recenter the scene and fill gaps, but cannot rotate valid frames.
    anchors = np.array([[0.1, 0, 0.3], [0.2, 0, 0.3], [0.3, 0, 0.3]])
    tracks = np.repeat(np.eye(4)[None], 3, axis=0)
    tracks[:, :3, 3] = anchors
    tracks[1, :3, 3] = 99  # Stale invalid poses must not enter the fitted offset.
    visible = np.array([True, False, True])
    data = {
        "object_to_world": tracks,
        "object_is_valid": visible,
        "right_wrist_to_world": tracks,
        "hand_right_is_valid": visible,
    }
    loaded = anchors + [1, -2, 3]
    fingers = np.arange(63).reshape(21, 3) * 0.001
    fingers -= fingers[0].copy()
    joints = {"right": loaded[:, None, :] + fingers}
    rotations = tracks[:, :3, :3].copy()
    hands, objects, _ = reconcile_loaded_world_tracks(joints, loaded, rotations, data, 2.0)
    np.testing.assert_allclose(objects, anchors * 2)
    np.testing.assert_allclose(hands["right"], 2 * anchors[:, None, :] + fingers, atol=1e-8)

    rotations[2] = np.diag([-1, -1, 1])
    with pytest.raises(ValueError, match="rotation"):
        reconcile_loaded_world_tracks(joints, loaded, rotations, data, 2.0)


def test_written_motion_keeps_joint_identity_pose_and_release_in_both_trainers(tmp_path: Path) -> None:
    names = list(VEGA_SHARPA_JOINT.joint_names)
    mesh = tmp_path / "box.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    urdf = tmp_path / "box.urdf"
    urdf.write_text('<robot name="box"><link name="box"/></robot>')
    # Distinct columns in reverse order make an accidental positional joint mapping visible.
    q = np.arange(len(names)) * 0.01
    motion = MotionData(
        motion_kind="single_robot",
        sequence_id="pickup",
        robot_name="vega_sharpa",
        source_dataset="ego_recon",
        raw_motion_file="result.npz",
        fps=2.0,
        coord_frame="robot_base_z_up",
        robot_joint_names=names[::-1],
        robot_joint_positions=q[::-1] + np.array([[0.0], [0.1], [0.2]]),
        robot_root_position=np.zeros((3, 3)),
        robot_root_wxyz=[[1, 0, 0, 0]] * 3,
        ee_link_names=["tip"],
        ee_pose_w=[[[0, 0, 0, 1, 0, 0, 0]]] * 3,
        object_name="box",
        object_body_names=["box"],
        object_mesh_radius=[0.1],
        object_mesh_paths=[str(mesh)],
        object_urdf_paths=[str(urdf)],
        object_body_position=[[[0, 0, z]] for z in (0.1, 0.2, 0.3)],
        object_body_wxyz=[[[sign, 0, 0, 0]] for sign in (1, -1, 1)],
        hand_sides=["left", "right"],
        hand_contact_active=[[0, 0, 0], [1, 1, 0]],
    )
    partition = save_motion_parquet(motion, root_path=tmp_path, file_name="data.parquet")
    flash = load_reference(partition, control_fps=4, motion_speed=0.5)
    virtuoso = load_motion_v1_task(partition, fps=4, motion_speed=0.5)
    assert tuple(virtuoso.spec.joint_names) == tuple(names)
    order = [flash.robot_joint_names().index(name) for name in names]
    time = np.linspace(0, 1, 8)
    for joints in (flash.robot_joint_pos()[:, order], virtuoso.joint_pos):
        np.testing.assert_allclose(joints, q + 0.2 * time[:, None], atol=1e-6)
    for positions in (flash.object_body_pos_w(), virtuoso.object_pos):
        np.testing.assert_allclose(positions[:, 0, 2], 0.1 + 0.2 * time, atol=1e-6)
    for rotations in (flash.object_body_quat_w(), virtuoso.object_quat_wxyz):
        np.testing.assert_allclose(np.abs(rotations[:, 0]), [[1, 0, 0, 0]] * len(time), atol=1e-6)
    contacts = np.column_stack([flash.contact_active(side) for side in motion.hand_sides])
    for active in (contacts, virtuoso.hand_contact_active):
        np.testing.assert_array_equal(active, [[0, 1]] * 6 + [[0, 0]] * 2)
