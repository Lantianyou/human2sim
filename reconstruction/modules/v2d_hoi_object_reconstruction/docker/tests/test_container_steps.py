# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from v2d_hoi_object_reconstruction.docker import _container_steps


def test_prepare_job_resolves_symlinked_dataset_before_mounting(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    link = tmp_path / "dataset"
    link.symlink_to(source, target_is_directory=True)
    calls = []
    monkeypatch.setattr(
        _container_steps,
        "run_in_container",
        lambda **kwargs: calls.append(kwargs),
    )

    _container_steps.prepare_job(
        image="v2d_hoi_object_reconstruction",
        input_dir=link,
        job_dir=tmp_path / "job",
    )

    assert calls[0]["inputs"]["input_dir"] == str(source)


def test_mask_postprocess_rejects_stale_summary(tmp_path, monkeypatch):
    output_dir = tmp_path / "masks"
    output_dir.mkdir()
    summary_path = output_dir / "postprocess_summary.json"
    summary_path.write_text(json.dumps({"frames": 99}))
    monkeypatch.setattr(
        _container_steps,
        "run_in_container",
        lambda **_kwargs: None,
    )

    with pytest.raises(RuntimeError, match="without producing"):
        _container_steps.postprocess_masks(
            image="v2d_hoi_object_reconstruction",
            input_dir=tmp_path / "masks_raw_sam2",
            output_dir=output_dir,
            config={},
        )

    assert not summary_path.exists()
