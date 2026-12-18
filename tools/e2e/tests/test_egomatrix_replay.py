# SPDX-License-Identifier: Apache-2.0
"""CPU dynamics tests with the repository's floating Sharpa assets."""

import numpy as np
import pytest
import trimesh

from tools.e2e.egomatrix_replay import SIDES, build_model, replay


def _motion(mesh, n=10):
    model = build_model(mesh, np.array([0.0, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0]), 0.3, 1, 1 / 480)
    pos = np.zeros((n, 1, 3))
    pos[:, 0, 2] = np.linspace(0.05, 0.25, n)
    row = {
        "fps": 30,
        "object_body_position": pos,
        "object_body_wxyz": np.tile([1, 0, 0, 0], (n, 1, 1)),
    }
    for i, side in enumerate(SIDES):
        names = [
            model.joint(j).name
            for j in model.actuator_trnid[::-1, 0]
            if model.joint(j).name.startswith(side + "_")
        ]
        row[f"{side}_robot_finger_joint_names"] = names
        row[f"robot_{side}_finger_joints"] = np.zeros((n, len(names)))
        row[f"robot_{side}_wrist_position"] = np.tile([i - 0.5, 0.0, 0.2], (n, 1))
        row[f"robot_{side}_wrist_wxyz"] = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
        row[f"mano_{side}_object_contact_part_ids"] = np.ones((n, 16))
    return row


def test_no_grasp_no_lift_even_with_false_contact_reference():
    mesh = trimesh.creation.box(extents=[0.1] * 3)
    row = _motion(mesh)
    row["robot_right_finger_joints"][:, 0] = 0.1
    log = replay(row, mesh, feedback=True)
    assert log["qpos"].shape == (10, 2 * (7 + 22) + 7)
    assert log["controls"].shape == (9 * 16 + 1, 44)
    assert log["reference_pose"][-1, 2] == 0.25
    np.testing.assert_allclose(log["object_pose"][:, 2], 0.05, atol=0.001)
    assert not log["mean_normal_force_n"].any()
    assert not log["wrist_residual_m"].any()
    # The serialized joint order is deliberately reversed.
    index = list(log["actuator_names"]).index(row["right_robot_finger_joint_names"][0] + "_ctrl")
    np.testing.assert_allclose(log["controls"][:, index], 0.1)


def test_bad_object_and_physics_rejected():
    mesh = trimesh.creation.box(extents=[0.1] * 3)
    row = _motion(mesh)
    with pytest.raises(ValueError, match="positive"):
        replay(row, mesh, mass=-1)
    row["object_body_wxyz"][2, 0] = 0
    with pytest.raises(ValueError, match="unit"):
        replay(row, mesh)
    row["object_body_position"] = np.zeros((10, 2, 3))
    with pytest.raises(ValueError, match="one rigid"):
        replay(row, mesh)
