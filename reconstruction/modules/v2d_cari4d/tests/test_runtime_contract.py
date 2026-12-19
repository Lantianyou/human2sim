# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Container-only contracts; invoke with python -m v2d.cari4d.docker.run_tests."""

import ast
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import torch
from lib_mhr.human_texture import MHR_PART_NAMES, load_mhr_part_texture_arrays
from prep.mhr_depth_backend import monocular_depth_identity
from tools.render_mhr_wild_inference import _comparison_frame, _side_by_side_frame
from v2d.cari4d.lib import download_weights, run_inference

from ._contract_helpers import MODULE, _function


def test_side_by_side_frame_preserves_rgb_and_uses_uniform_background():
    rgb = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
    rendered = np.zeros((2, 4, 3), dtype=np.float32)
    rendered[0, 1] = [1.0, 0.5, 0.0]
    foreground = np.zeros((2, 4), dtype=bool)
    foreground[0, 1] = True
    frame = _side_by_side_frame(rgb, rendered, foreground)
    assert frame.shape == (2, 8, 3)
    assert np.array_equal(frame[:, :4], rgb)
    assert np.array_equal(frame[0, 5], [255, 128, 0])
    assert np.all(frame[:, 4:][~foreground] == [32, 36, 40])


def test_comparison_overlays_all_three_stages_in_order():
    rgb = np.full((20, 30, 3), 100, dtype=np.uint8)
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    mask[0, 1] = True
    red, green, blue = [np.broadcast_to(color, rgb.shape) for color in np.eye(3)]
    frame = _comparison_frame(
        rgb, red, mask, green, mask, blue, mask, "000123", "Contact-guided refinement"
    )

    # Check the image panels independently of header wording and height.
    panels = frame[-len(rgb):]
    np.testing.assert_array_equal(panels[0, 1::30], [[212, 28, 28], [28, 212, 28], [28, 28, 212]])
    np.testing.assert_array_equal(panels[1:], np.tile(rgb[1:], (1, 3, 1)))


def test_face_material_follows_dominant_skinning_weight(tmp_path, monkeypatch):
    model_path = tmp_path / "model.pt"
    model_path.touch()
    model = Mock()
    model.get_joint_names.return_value = ["root", "c_head"]
    model.get_lbsw.return_value = (
        torch.tensor([[0, 1]] * 4),
        torch.tensor([[1.0, 0.0], [0.6, 0.4], [0.4, 0.6], [0.0, 1.0]]),
    )
    monkeypatch.setattr(torch.jit, "load", lambda *args, **kwargs: model)
    texture = load_mhr_part_texture_arrays(np.array([[0, 1, 2], [1, 2, 3]]), model_path)
    u = texture["uv"][texture["uv_idx"], 0]
    parts = (u * len(MHR_PART_NAMES)).astype(int)
    np.testing.assert_array_equal(np.array(MHR_PART_NAMES)[parts], [["torso"] * 3, ["head"] * 3])


def test_moge2_offline_preflight_finds_the_downloaded_revision(tmp_path, monkeypatch):
    identity = monocular_depth_identity()
    model = tmp_path / "model.pt"
    model.write_bytes(b"model")
    cache = {}

    def download(*, repo_id, revision, cache_dir):
        cache[repo_id, revision, cache_dir] = model

    def lookup(*, repo_id, revision, cache_dir, filename, local_files_only):
        assert local_files_only and filename == model.name
        return cache[repo_id, revision, cache_dir]

    monkeypatch.setattr(download_weights, "snapshot_download", download)
    monkeypatch.setattr(download_weights, "hf_hub_download", lookup)
    download_weights._download_moge2(tmp_path)
    assert identity["backend"] == "moge2"
    assert cache[identity["model_id"], identity["model_revision"], tmp_path / "hf_home/hub"] == model
    assert download_weights.require_moge2_model(tmp_path) == model


def test_offline_inference_reports_both_rendered_videos(tmp_path, monkeypatch):
    video = tmp_path / "sample.0.color.mp4"
    masks = tmp_path / "masks.h5"
    mesh = tmp_path / "object.glb"
    for path in (video, masks, mesh):
        path.touch()

    commands = {}

    def record_stage(name, command, inputs, outputs, marker_root, env, overwrite):
        commands[name] = command
        for output in outputs:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"stage output")
        return {"name": name}

    weights = ("manifest", "checkpoint", "config", "mhr_model", "sam3d_checkpoint",
               "foundationpose_score", "foundationpose_refine")
    checkpoint = tmp_path / "checkpoint.pth"
    checkpoint.write_bytes(b"checkpoint")
    monkeypatch.setattr(run_inference, "_stage_run", record_stage)
    monkeypatch.setattr(run_inference, "_required_weights", lambda _: dict.fromkeys(weights, checkpoint))
    report_path = run_inference.run_inference(
        video, masks, mesh, tmp_path, tmp_path / "out", download_models=False
    )
    depth = commands["01_depth"]
    assert "--local-files-only" in depth
    assert depth[depth.index("--batch-size") + 1] == "8"
    assert "sam2_bbox_mask" in commands["03_human_initialization"]
    assert "--register-first-then-track" in commands["05_object_pose"]
    assert "--offline-supervision-contract" in commands["06_coconet"]
    assert "--wandb-run-path" not in commands["06_coconet"]
    refinement = commands["07_refinement"]
    for option, expected in (
        ("--num-steps", 300), ("--batch-size", 0), ("--w-temporal", 100),
        ("--w-human-pose-prior", 200), ("--contact-activation-distance-m", 0.05),
    ):
        assert float(refinement[refinement.index(option) + 1]) == expected

    render = commands["08_render"]
    assert render[render.index("--before-bundle") + 1] == refinement[refinement.index("--bundle") + 1]
    assert render[render.index("--after-bundle") + 1] == refinement[refinement.index("--out") + 1]
    report = json.loads(report_path.read_text())
    for flag, key, suffix in (
        ("--output", "output_video", "reconstruction"),
        ("--comparison-output", "comparison_video", "before_after"),
    ):
        path = Path(render[render.index(flag) + 1])
        assert path.name == f"sample_step200000_{suffix}.mp4"
        assert report[key]["path"] == str(path)


def test_wild_device_transfer_preserves_non_tensor_batch_metadata():
    path = MODULE / "lib/cari4d/tools/run_mhr_wild_inference.py"
    function = _function(path, "_to_device")
    namespace = {"Any": Any, "Mapping": Mapping, "torch": torch}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), str(path), "exec"), namespace)
    tensor = torch.tensor([1.0])
    batch = namespace["_to_device"]({"input_xyz": tensor, "_mhr_spatial_normalization_applied": True}, torch.device("cpu"))
    assert torch.equal(batch["input_xyz"], tensor)
    assert batch["_mhr_spatial_normalization_applied"] is True
