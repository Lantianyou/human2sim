# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
from pathlib import Path

import pytest
from v2d_hoi_object_reconstruction.docker import _trajectory_tools


def _write_result(call, result):
    output_dir = Path(call["outputs"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "result.json").write_text(json.dumps(result))


def test_sfm_quality_check_preserves_quality_failure(tmp_path, monkeypatch):
    def fake_run_in_container(**kwargs):
        _write_result(kwargs, {"passed": False})
        raise subprocess.CalledProcessError(2, ["docker", "run"])

    monkeypatch.setattr(_trajectory_tools, "run_in_container", fake_run_in_container)

    with pytest.raises(RuntimeError, match="scan quality check failed"):
        _trajectory_tools.run_sfm_quality_check(
            image="v2d_hoi_object_reconstruction",
            sfm_keyframes="/input/sfm.json",
            frames_meta="/input/frames.json",
            output_dir=tmp_path / "quality",
            config={},
            fail_on_error=True,
        )


def test_sfm_quality_check_identifies_container_failure(tmp_path, monkeypatch):
    output_dir = tmp_path / "quality"
    output_dir.mkdir()
    (output_dir / "result.json").write_text(json.dumps({"passed": True}))

    def fake_run_in_container(**_kwargs):
        raise subprocess.CalledProcessError(1, ["docker", "run"])

    monkeypatch.setattr(_trajectory_tools, "run_in_container", fake_run_in_container)

    with pytest.raises(RuntimeError, match="failed to execute in the HOI container"):
        _trajectory_tools.run_sfm_quality_check(
            image="v2d_hoi_object_reconstruction",
            sfm_keyframes="/input/sfm.json",
            frames_meta="/input/frames.json",
            output_dir=output_dir,
            config={},
            fail_on_error=True,
        )

    assert not (output_dir / "result.json").exists()
