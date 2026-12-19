# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the canonical GR00T run utilities and closed-loop launcher."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_EVAL = REPO_ROOT / "robotic_grounding/groot_finetune/closed_loop/run_eval.sh"


def _run(*args: str | Path) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(REPO_ROOT / "robotic_grounding")
    return subprocess.run(
        tuple(str(value) for value in args),
        cwd=REPO_ROOT,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=environment,
    )


class CompatibilityTests(unittest.TestCase):
    def test_closed_loop_dry_run_is_seeded_and_scene_explicit(self) -> None:
        common = (
            "--gr00t-dir",
            "/tmp/gr00t",
            "--model",
            "/tmp/checkpoint",
            "--container",
            "isaac",
            "--expected-mount-source",
            REPO_ROOT,
            "--client-workdir",
            "/workspace/video_to_data/robotic_grounding",
            "--task",
            "VegaSharpa-WholeBody-Gr00t-Joint-Inference-v0",
            "--contract",
            "/workspace/e2e/contracts/embodiment.json",
            "--task-profile",
            "/workspace/e2e/contracts/task_profile.json",
            "--motion-file",
            "ego_recon/processed/sequence_id=tissue_box_simple/robot_name=vega_sharpa",
            "--human-motion-data-dir",
            "/workspace/human_motion_data",
            "--expected-sequence-id",
            "tissue_box_simple",
            "--expected-robot-name",
            "vega_sharpa",
            "--output-json",
            "/workspace/eval.json",
            "--episodes",
            "20",
            "--num-envs",
            "4",
            "--episode-horizon",
            "519",
            "--model-seed",
            "17",
        )
        result = _run(
            "bash",
            RUN_EVAL,
            *common,
            "--dry-run",
        )
        self.assertIn("seeded_gr00t_server.py", result.stdout)
        self.assertIn("--seed 17", result.stdout)
        self.assertIn("HUMAN_MOTION_DATA_DIR", result.stdout)
        self.assertIn("--require_partitioned_motion", result.stdout)
        self.assertIn("--checkpoint_manifest_sha256", result.stdout)
        self.assertIn("--eval_episode_horizon\\ 519", result.stdout)
        self.assertIn("HEADLESS=1", result.stdout)
        self.assertIn("--headless", result.stdout)

        visible_result = _run(
            "bash",
            RUN_EVAL,
            *common,
            "--non-headless",
            "--dry-run",
        )
        self.assertNotIn("HEADLESS=1", visible_result.stdout)
        self.assertNotIn("--headless", visible_result.stdout)

    def test_planner_reports_joint_training_quantities(self) -> None:
        args = (
            "--target-successes",
            "10",
            "--measured-success-rate",
            "0.5",
            "--episodes",
            "10",
            "--frames-per-episode",
            "20",
            "--action-horizon",
            "4",
            "--epochs",
            "1",
            "--global-batch-size",
            "8",
        )
        result = _run(
            sys.executable,
            "-m",
            "groot_finetune.tools.plan_groot_run",
            *args,
        )
        plan = json.loads(result.stdout)
        self.assertEqual(plan["action_horizon"], 4)
        self.assertEqual(plan["usable_samples_per_episode"], 17)
        self.assertEqual(plan["optimizer_steps"], 22)

    def test_closed_loop_checkpoint_fingerprint_includes_weight_bytes(self) -> None:
        def fingerprint(model: Path) -> str:
            result = _run(
                "bash",
                RUN_EVAL,
                "--gr00t-dir",
                "/tmp/gr00t",
                "--model",
                model,
                "--container",
                "isaac",
                "--expected-mount-source",
                REPO_ROOT,
                "--client-workdir",
                "/workspace/video_to_data/robotic_grounding",
                "--task",
                "VegaSharpa-WholeBody-Gr00t-Joint-Inference-v0",
                "--contract",
                "/workspace/e2e/contracts/embodiment.json",
                "--task-profile",
                "/workspace/e2e/contracts/task_profile.json",
                "--motion-file",
                "ego_recon/processed/sequence_id=test/robot_name=vega_sharpa",
                "--human-motion-data-dir",
                "/workspace/human_motion_data",
                "--expected-sequence-id",
                "test",
                "--expected-robot-name",
                "vega_sharpa",
                "--output-json",
                "/workspace/eval.json",
                "--episodes",
                "1",
                "--num-envs",
                "1",
                "--episode-horizon",
                "8",
                "--dry-run",
            )
            digests = re.findall(
                r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])", result.stdout
            )
            self.assertEqual(len(digests), 1, result.stdout)
            return digests[0]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "checkpoint-a"
            second = root / "checkpoint-b"
            for checkpoint, weights in ((first, b"first"), (second, b"second")):
                checkpoint.mkdir()
                (checkpoint / "config.json").write_text("{}\n")
                (checkpoint / "model-00001-of-00001.safetensors").write_bytes(weights)

            self.assertNotEqual(fingerprint(first), fingerprint(second))


if __name__ == "__main__":
    unittest.main()
