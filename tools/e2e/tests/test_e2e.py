"""Exercise a local run through the same shell entry point as the user."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.e2e.config import REPO_ROOT, load_config, update_stage_config
from tools.e2e.runner import (
    Command,
    Runner,
    Stage,
    StageError,
    _stage_lease,
    discover_checkpoint,
)
from tools.e2e.stages import (
    collection_env_count,
    optimizer_step_count,
    read_pilot_measurement,
)

TASK = REPO_ROOT / "robotic_grounding/groot_finetune/task_profiles/tissue_box_lift_hold.json"


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run_root = self.root / "first run"
        self.launch(
            "init",
            "--no-activate",
            "--run-root",
            self.run_root,
            "--sequence-id",
            "tissue_box_simple",
            "--embodiment-contract",
            "vega_sharpa_joint",
            "--task-profile",
            TASK,
        )
        self.cfg = load_config(self.run_root)

    def launch(self, *args, expected=0):
        result = subprocess.run(
            ["bash", REPO_ROOT / "run_e2e.sh", *args],
            cwd=self.root,
            env={**os.environ, "PYTHON": sys.executable},
            capture_output=True,
            text=True,
            check=False,
            timeout=45,
        )
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result.stdout if not expected else result.stderr

    def run_cli(self, *args, expected=0):
        return self.launch("--config", self.cfg.path, *args, expected=expected)

    def attempts(self, stage):
        manifest = json.loads((self.run_root / "run_manifest.json").read_text())
        return manifest["stages"][stage]["attempts"]


class ImportTests(Fixture):
    def setUp(self):
        super().setUp()
        self.source = self.root / "Point2Pose result"
        (self.source / "threejs_scene").mkdir(parents=True)
        (self.source / "threejs_scene/index.html").write_text("<html></html>")
        (self.source / "mesh.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
        tracking = {
            "backend": "point2pose",
            "counts": {"visual": 2, "reacquired": 1, "hand": 1, "missing": 1},
        }
        (self.source / "manifest.json").write_text(json.dumps({"sources": {"object_tracking": tracking}}))
        self.poses = np.repeat(np.eye(4)[None], 5, axis=0)
        self.poses[:, 0, 3] = [0.1, 0.2, 0.3, 0.3, 0.5]
        np.savez(self.source / "result.npz", object_to_world_transform=self.poses)
        np.savez(self.source / "contacts.npz", right_contact=[False, True, True, False, False])
        self.dest = self.cfg.host_path("bundle")
        self.command = ("import-reconstruction", "--bundle", self.source)

    def test_import_inspect_and_resume_without_replaying_or_overwriting(self):
        original = self.cfg.path.read_bytes()
        self.run_cli(*self.command, "--dry-run")
        self.assertFalse(self.dest.exists())
        self.assertEqual(self.cfg.path.read_bytes(), original)

        self.run_cli(*self.command)
        self.run_cli("import-reconstruction")
        self.assertEqual(len(self.attempts("reconstruction.import")), 1)
        report = self.run_cli("inspect")
        self.assertIn("3 measured frames (1 reacquired), 1 hand-assisted, 0 held, 1 missing", report)
        with np.load(self.dest / "contacts.npz") as contacts:
            np.testing.assert_array_equal(contacts["right_contact"], [0, 1, 1, 0, 0])

        # Even a forced rerun must not replace an already published trajectory.
        np.savez(self.source / "result.npz", object_to_world_transform=self.poses[::-1])
        self.run_cli("import-reconstruction", expected=2)
        self.assertEqual(len(self.attempts("reconstruction.import")), 1)
        self.run_cli("import-reconstruction", "--force", expected=2)
        self.assertEqual(self.attempts("reconstruction.import")[-1]["status"], "failed")
        with np.load(self.dest / "result.npz") as data:
            np.testing.assert_allclose(data["object_to_world_transform"], self.poses)

    def test_incomplete_input_and_changed_contract_cannot_publish(self):
        mesh = self.source / "mesh.obj"
        geometry = mesh.read_bytes()
        mesh.write_bytes(b"")
        self.run_cli(*self.command, expected=2)
        self.assertFalse(self.dest.exists())
        mesh.write_bytes(geometry)
        contract = self.cfg.host_path("embodiment_contract")
        contract.write_text(json.dumps({**json.loads(contract.read_text()), "fps": 30}))
        self.run_cli(*self.command, expected=2)
        self.assertFalse(self.dest.exists())


class RecoveryTests(Fixture):
    def test_only_matching_code_and_present_artifacts_can_resume(self):
        output = self.run_root / "artifact"
        command = Command((sys.executable, "-c", "open('artifact', 'w').close()"), self.run_root)
        stage = Stage("export", (command,), outputs=(output,))
        runner = Runner(self.cfg, repository={"revision": "1", "runtime_tree_sha256": "a"})
        self.assertEqual(runner.run(stage), "completed")
        revised = Runner(self.cfg, repository={"revision": "2", "runtime_tree_sha256": "a"})
        self.assertEqual(revised.run(stage), "skipped")
        output.unlink()
        self.assertEqual(revised.run(stage), "completed")
        self.assertTrue(output.exists())
        with self.assertRaises(StageError):
            Runner(self.cfg, repository={"revision": "3", "runtime_tree_sha256": "b"}).run(stage)
        self.assertEqual(len(self.attempts(stage.name)), 2)

    def test_recovery_distinguishes_live_abandoned_and_failed_attempts(self):
        stage = "fit"
        running = {"status": "running", "attempts": [{"number": 1, "status": "running"}]}
        manifest = {"schema_version": 1, "config": str(self.cfg.path), "stages": {stage: running}}
        (self.run_root / "run_manifest.json").write_text(json.dumps(manifest))
        with _stage_lease(self.run_root, stage):
            status = json.loads(self.run_cli("status", "--json"))
            self.assertEqual(status["stages"][stage]["status"], "running")
        status = json.loads(self.run_cli("status", "--json"))
        self.assertEqual(status["stages"][stage]["status"], "interrupted")

        runner = Runner(self.cfg)
        with self.assertRaises(StageError):
            runner.run(Stage(stage, (Command((sys.executable, "-c", "raise SystemExit(7)"), self.root),)))
        runner.run(Stage(stage, (Command((sys.executable, "-c", "pass"), self.root),)))
        self.assertEqual(
            [(a["status"], a.get("exit_code")) for a in self.attempts(stage)],
            [("interrupted", None), ("failed", 7), ("completed", 0)],
        )

    def test_resume_ignores_newer_partial_checkpoints(self):
        for number in (10, 2, 11):
            path = self.run_root / f"checkpoint-{number}"
            path.mkdir()
            (path / "config.json").write_text("{}")
            if number != 11:
                (path / "model.safetensors").write_bytes(b"model")
        self.assertEqual(discover_checkpoint(self.run_root).name, "checkpoint-10")


class CollectionTests(Fixture):
    def test_short_failures_count_against_yield_but_do_not_shorten_training(self):
        path = self.root / "pilot.json"
        pilot = {
            "episode_count": 4,
            "source_successful_episode_count": 3,
            "episode_lengths": [20, 20, 2, 20],
            "successful_trajectory_diversity": {"horizon": 20},
        }
        path.write_text(json.dumps(pilot))
        rate, _, _, horizon = read_pilot_measurement(path)
        config = update_stage_config(
            self.cfg,
            "collect",
            {},
            workflow={
                "target_successes": 10,
                "measured_success_rate": rate,
                "frames_per_episode": horizon,
                "collection_safety_factor": 1.1,
                "epochs": 1.0,
                "action_horizon": 16,
                "global_batch_size": 16,
            },
        )
        self.assertEqual(collection_env_count(config), 15)
        self.assertEqual(optimizer_step_count(config), 4)  # 10 episodes x 5 usable action windows
        path.write_text(json.dumps({**pilot, "source_successful_episode_count": 0}))
        with self.assertRaises(ValueError):
            read_pilot_measurement(path)
