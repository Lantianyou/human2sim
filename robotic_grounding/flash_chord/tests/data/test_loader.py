# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for explicit reference-schema dispatch."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from flash_chord.assets import ASSETS_DIR
from flash_chord.data.loader import load_reference
from flash_chord.data.mano_sharpa import load_mano_sharpa

_MIXER = str(
    ASSETS_DIR
    / "human_motion_data"
    / "arctic"
    / "arctic_processed"
    / "sequence_id=dataset_s01_mixer_use_01"
    / "robot_name=sharpa_wave"
)


def _write(tmp_path: Path, columns: dict) -> Path:
    path = tmp_path / "data.parquet"
    pq.write_table(pa.table(columns), path)
    return path


def test_rejects_unknown_declared_schema(tmp_path):
    path = _write(tmp_path, {"schema_version": ["motion_v2"]})
    with pytest.raises(ValueError, match="unsupported reference schema_version"):
        load_reference(path)


def test_rejects_arbitrary_unversioned_parquet(tmp_path):
    path = _write(tmp_path, {"fps": [30.0], "value": [1]})
    with pytest.raises(ValueError, match="does not match the ManoSharpaData"):
        load_reference(path)


@pytest.mark.sequence_data
def test_real_mano_sharpa_dispatch_matches_direct_loader_at_half_speed():
    direct = load_mano_sharpa(_MIXER, control_fps=20.0, motion_speed=0.5)
    dispatched = load_reference(_MIXER, control_fps=20.0, motion_speed=0.5)
    assert type(dispatched) is type(direct)
    assert dispatched.num_frames == direct.num_frames == 849
    np.testing.assert_array_equal(dispatched.wrist_pos_w("left"), direct.wrist_pos_w("left"))
    np.testing.assert_array_equal(dispatched.object_body_quat_w(), direct.object_body_quat_w())
    np.testing.assert_array_equal(dispatched.contact_part_ids("right"), direct.contact_part_ids("right"))
