# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for schema-independent reference resampling."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from flash_chord.data.resampling import (
    playback_times,
    resample_times,
    slerp_wxyz,
)


def test_slerp_constant_rate_gives_linear_angle():
    angle = 0.1 * np.arange(11)
    quaternions = Rotation.from_rotvec(np.outer(angle, [0.0, 0.0, 1.0])).as_quat()[:, [3, 0, 1, 2]]
    source_times, target_times = resample_times(11, 30.0, 20.0)
    result = slerp_wxyz(quaternions, source_times, target_times)
    rotvec = Rotation.from_quat(result[:, [1, 2, 3, 0]]).as_rotvec()
    np.testing.assert_allclose(rotvec[:, 2], 3.0 * target_times, atol=1.0e-6)
    np.testing.assert_allclose(rotvec[:, :2], 0.0, atol=1.0e-6)


@pytest.mark.parametrize("motion_speed", [0.0, -0.5, np.nan, np.inf])
def test_playback_times_reject_invalid_motion_speed(motion_speed):
    with pytest.raises(ValueError, match="motion_speed must be finite and positive"):
        playback_times(638, 30.0, 20.0, motion_speed)
