# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the generalized ``ReferencePlane`` (normal + offset)."""

from __future__ import annotations

import numpy as np
import pytest
from robotic_grounding.retarget.ground_alignment import (
    ReferencePlane,
    compute_object_ground_lift,
    compute_plane_leveling_transform,
)


@pytest.mark.parametrize("normal", [(0, 0, 1), (0.2, -0.1, 0.97), (-2, 1, -9.7)])
def test_grounding_and_leveling_agree_for_a_batch_of_feet(normal):
    plane = ReferencePlane(normal=normal, offset=0.8)
    feet = np.array(
        [[[0.0, 0.0, 0.0], [1.5, -0.7, 0.3]], [[-2.0, 0.4, 1.0], [0.0, 0.0, 0.2]]]
    )
    rotation, translation = compute_plane_leveling_transform(plane)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(rotation), 1.0, atol=1e-12)
    leveled = feet @ rotation.T + translation
    np.testing.assert_allclose(leveled[..., 2], plane.signed_distance(feet), atol=1e-12)
    assert leveled[1, 1, 2] > leveled[0, 0, 2]
    feet[..., 2] += plane.vertical_offset_to_plane(feet)
    np.testing.assert_allclose(
        (feet @ rotation.T + translation)[..., 2], 0.0, atol=1e-12
    )


@pytest.mark.parametrize("normal", [(0, 0, 0), (1, 0, 0)])
def test_unusable_floor_is_rejected(normal):
    with pytest.raises(ValueError):
        ReferencePlane(normal=normal, offset=0.0)


@pytest.mark.parametrize(
    ("bottom", "expected"), [(0.2, 0), (-0.0004, 0), (-0.00423, 0.00473), (-0.03, 0.01)]
)
def test_ground_correction_only_lifts_significant_penetration_and_is_bounded(
    bottom, expected
):
    vertices = np.array([[0.0, 0.0, bottom], [0.1, 0.0, 0.3]])
    correction = compute_object_ground_lift(vertices, ReferencePlane.horizontal())
    assert correction.applied_lift == pytest.approx(expected)
    assert correction.capped == (bottom == -0.03)
