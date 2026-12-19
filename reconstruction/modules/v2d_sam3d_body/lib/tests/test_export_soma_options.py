import pytest
from v2d.sam3d_body.lib.export_soma import (
    build_leaf_weight,
    parse_pose_prior_weights,
)


def test_pose_prior_profile_accepts_custom_joint_weights() -> None:
    assert parse_pose_prior_weights("LeftFoot=8, RightFoot=9") == {
        "LeftFoot": 8.0,
        "RightFoot": 9.0,
    }
    assert parse_pose_prior_weights("uniform") is None

    with pytest.raises(ValueError, match="JointName=value"):
        parse_pose_prior_weights("unknown_profile")


def test_autograd_leaf_weights_are_region_specific() -> None:
    assert build_leaf_weight(1.0, hand_weight=5.0, foot_weight=20.0) == {
        "head": 1.0,
        "hands": 5.0,
        "feet": 20.0,
    }
    assert build_leaf_weight(1.0) == 1.0
