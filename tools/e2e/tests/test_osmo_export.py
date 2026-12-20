"""Unit and CLI tests for the Human2Sim E2E OSMO workflow exporter."""

from __future__ import annotations

import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

from tools.e2e.config import REPO_ROOT, build_config, load_config, write_config
from tools.e2e.osmo import (
    build_osmo_submit_command,
    export_osmo_workflow,
    sanitize_task_name,
    submit_osmo_workflow,
    validate_stage_dag,
)
from tools.e2e.runner import Command, Stage, StageError

TASK = (
    REPO_ROOT
    / "robotic_grounding/groot_finetune/task_profiles/tissue_box_lift_hold.json"
)


class OsmoExporterUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run_root = self.root / "e2e_run"
        data = build_config(
            run_root=self.run_root,
            sequence_id="tissue_box_simple",
            embodiment_contract="vega_sharpa_joint",
            task_profile=TASK,
        )
        self.cfg = write_config(data)

    def test_sanitize_task_name_and_collision_detection(self) -> None:
        self.assertEqual(sanitize_task_name("retarget.vega"), "retarget_vega")
        self.assertEqual(
            sanitize_task_name("evaluate.closed-loop-1"),
            "evaluate_closed-loop-1",
        )
        self.assertEqual(
            sanitize_task_name("..Train..Expert!!Vega__"),
            "train_expert_vega",
        )
        with self.assertRaises(StageError):
            sanitize_task_name("___")
        with self.assertRaises(StageError):
            sanitize_task_name("...")

        # Collision between two distinct stage names sanitizing to the same task name.
        stages = (
            Stage("retarget.vega"),
            Stage("retarget_vega"),
        )
        with self.assertRaises(StageError) as ctx:
            export_osmo_workflow(self.cfg, stages)
        self.assertIn("collision", str(ctx.exception).lower())

    def test_validate_stage_dag_ordering_external_needs_duplicates_and_cycles(
        self,
    ) -> None:
        s_c = Stage("c", needs=("b",))
        s_a = Stage("a", needs=("external.upstream",))
        s_b = Stage("b", needs=("a",))
        s_d = Stage("d")

        ordered = validate_stage_dag((s_c, s_d, s_b, s_a))
        # d (idx 1) and a (idx 3) are initially ready -> d before a; then b, then c.
        self.assertEqual([s.name for s in ordered], ["d", "a", "b", "c"])

        # Duplicate stage names raise StageError.
        with self.assertRaises(StageError):
            validate_stage_dag((Stage("dup"), Stage("dup")))

        # 2-node cycle raises StageError.
        with self.assertRaises(StageError) as ctx:
            validate_stage_dag((Stage("x", needs=("y",)), Stage("y", needs=("x",))))
        self.assertIn("cycle", str(ctx.exception).lower())

        # Self-cycle raises StageError.
        with self.assertRaises(StageError):
            validate_stage_dag((Stage("self", needs=("self",)),))

    def test_export_filters_live_stages_and_requires_nonempty_result(self) -> None:
        live_stage = Stage(
            "doctor",
            commands=(Command(("nvidia-smi",), self.root, label="gpu check"),),
            cache_policy="live",
        )
        artifact_stage = Stage(
            "retarget.vega",
            commands=(Command(("echo", "hello"), self.root, label="echo"),),
            needs=("doctor",),
        )

        with self.assertRaises(StageError):
            export_osmo_workflow(self.cfg, (live_stage,))

        # Default filters out live stage; downstream stage loses non-exported need cleanly.
        rendered_default = export_osmo_workflow(
            self.cfg, (live_stage, artifact_stage)
        )
        parsed_default = yaml.safe_load(rendered_default)
        tasks_default = parsed_default["workflow"]["tasks"]
        self.assertEqual([t["name"] for t in tasks_default], ["retarget_vega"])
        self.assertNotIn("inputs", tasks_default[0])

        # include_live=True keeps the live stage and wires inputs.
        rendered_live = export_osmo_workflow(
            self.cfg,
            (live_stage, artifact_stage),
            include_live=True,
        )
        parsed_live = yaml.safe_load(rendered_live)
        tasks_live = parsed_live["workflow"]["tasks"]
        self.assertEqual(
            [t["name"] for t in tasks_live], ["doctor", "retarget_vega"]
        )
        self.assertEqual(tasks_live[1]["inputs"], [{"task": "doctor"}])

    def test_export_resources_dedup_gpu_id_stripped_and_needs_mapped(self) -> None:
        prepare = Stage(
            "retarget.prepare",
            commands=(Command(("echo", "prep"), self.root, label="prep"),),
            resources={},
            description="prepare dataset",
            runtime_profile="v2d_host",
        )
        train_a = Stage(
            "train.a",
            commands=(Command(("python", "train.py"), self.root, label="train a"),),
            needs=("retarget.prepare", "external.stage"),
            resources={
                "cpu": 16,
                "gpu": 1,
                "gpu_id": 0,
                "memory": "64Gi",
                "storage": "120Gi",
            },
            image="flash_chord:v1",
        )
        train_b = Stage(
            "train.b",
            commands=(Command(("python", "eval.py"), self.root, label="eval b"),),
            needs=("retarget.prepare", "train.a"),
            resources={
                "cpu": 16,
                "gpu": 1,
                "gpu_id": 3,
                "memory": "64Gi",
                "storage": "120Gi",
            },
            image="nvcr.io/other-org/custom:v2",
        )

        rendered = export_osmo_workflow(
            self.cfg,
            (train_b, prepare, train_a),
            workflow_name="custom_wf",
            image_registry="nvcr.io/my-org/my-team/",
        )
        parsed = yaml.safe_load(rendered)

        self.assertEqual(parsed["workflow"]["name"], "{{workflow_name}}")
        self.assertEqual(parsed["default-values"]["workflow_name"], "custom_wf")
        self.assertEqual(parsed["default-values"]["image_tag"], "latest")
        self.assertEqual(parsed["default-values"]["swift_output_base"], "???")

        resources = parsed["workflow"]["resources"]
        # Only 2 unique resource profiles: cpu_default and gpu_1_64gi (gpu_id ignored).
        self.assertEqual(len(resources), 2)
        self.assertIn("cpu_default", resources)
        self.assertEqual(
            resources["cpu_default"],
            {"cpu": 8, "gpu": 0, "memory": "16Gi", "storage": "50Gi"},
        )
        gpu_profile_name = next(k for k in resources if k != "cpu_default")
        self.assertEqual(
            resources[gpu_profile_name],
            {"cpu": 16, "gpu": 1, "memory": "64Gi", "storage": "120Gi"},
        )
        for spec in resources.values():
            self.assertNotIn("gpu_id", spec)

        tasks = parsed["workflow"]["tasks"]
        self.assertEqual(
            [t["name"] for t in tasks],
            ["retarget_prepare", "train_a", "train_b"],
        )
        # Image resolution + registry prefixing.
        self.assertEqual(
            tasks[0]["image"],
            "nvcr.io/my-org/my-team/robotic-grounding:latest",
        )
        self.assertEqual(
            tasks[1]["image"],
            "nvcr.io/my-org/my-team/flash_chord:v1",
        )
        # Foreign registry image already contains '/' -> not double-prefixed.
        self.assertEqual(tasks[2]["image"], "nvcr.io/other-org/custom:v2")

        # Shared deduplicated GPU resource profile.
        self.assertEqual(tasks[0]["resource"], "cpu_default")
        self.assertEqual(tasks[1]["resource"], gpu_profile_name)
        self.assertEqual(tasks[2]["resource"], gpu_profile_name)

        # Inputs map only internal exported needs.
        self.assertNotIn("inputs", tasks[0])
        self.assertEqual(tasks[1]["inputs"], [{"task": "retarget_prepare"}])
        self.assertEqual(
            tasks[2]["inputs"],
            [{"task": "retarget_prepare"}, {"task": "train_a"}],
        )
        self.assertEqual(
            tasks[1]["outputs"],
            [{"url": "{{swift_output_base}}/train_a/"}],
        )

    def test_entry_script_renders_env_unset_cd_multiline_and_empty_stage(
        self,
    ) -> None:
        cwd_with_space = self.root / "dir with space"
        cwd_with_space.mkdir()
        multiline_code = "import sys\nprint('ok', sys.version_info[0])"
        stage_cmds = Stage(
            "step.one",
            commands=(
                Command(
                    ("python", "-c", multiline_code),
                    cwd=cwd_with_space,
                    label="run multiline python",
                    env={"FOO": "bar baz", "ALPHA": "1"},
                    unset_env=("LD_PRELOAD", "CUDA_VISIBLE_DEVICES"),
                ),
            ),
            description="run step one",
            runtime_profile="virtuoso",
        )
        stage_empty = Stage("step.empty", commands=(), description="artifact check")

        rendered = export_osmo_workflow(
            self.cfg,
            (stage_cmds, stage_empty),
            output_base_url="swift://bucket/out",
        )
        parsed = yaml.safe_load(rendered)

        # swift_output_base is NOT referenced when custom concrete URL is passed.
        self.assertNotIn("swift_output_base", parsed["default-values"])

        task_one, task_empty = parsed["workflow"]["tasks"]
        self.assertEqual(task_one["command"], ["/bin/bash"])
        self.assertEqual(task_one["args"], ["/tmp/entry.sh"])
        self.assertEqual(
            task_one["outputs"], [{"url": "swift://bucket/out/step_one/"}]
        )

        script_one = task_one["files"][0]["contents"]
        self.assertTrue(script_one.startswith("set -euo pipefail\n"))
        self.assertIn("# Stage: step.one", script_one)
        self.assertIn("# Description: run step one", script_one)
        self.assertIn("# Runtime profile: virtuoso", script_one)
        self.assertIn("  unset CUDA_VISIBLE_DEVICES", script_one)
        self.assertIn("  unset LD_PRELOAD", script_one)
        self.assertIn("  export ALPHA=1", script_one)
        self.assertIn("  export FOO='bar baz'", script_one)
        self.assertIn(f"  cd '{cwd_with_space}'", script_one)
        self.assertIn(
            f"  {shlex.join(('python', '-c', multiline_code))}", script_one
        )
        self.assertIn("(\n", script_one)
        self.assertIn("\n)", script_one)
        bash_check = subprocess.run(
            ["bash", "-n"],
            input=script_one,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(bash_check.returncode, 0, bash_check.stderr)

        script_empty = task_empty["files"][0]["contents"]
        self.assertIn('echo "No commands for stage step.empty"', script_empty)

    def test_build_and_submit_osmo_command(self) -> None:
        wf = self.run_root / "osmo" / "test.yaml"
        cmd = build_osmo_submit_command(
            wf,
            pool="gpu-pool",
            set_values={
                "swift_output_base": "swift://bucket/out",
                "image_tag": "v2",
            },
        )
        self.assertEqual(
            cmd,
            (
                "osmo",
                "workflow",
                "submit",
                str(wf),
                "--pool",
                "gpu-pool",
                "--set",
                "image_tag=v2",
                "--set",
                "swift_output_base=swift://bucket/out",
            ),
        )

        buf = io.StringIO()
        with redirect_stdout(buf):
            returned = submit_osmo_workflow(
                wf,
                pool="gpu-pool",
                set_values={"swift_output_base": "swift://bucket/out"},
                dry_run=True,
            )
        self.assertEqual(
            returned,
            (
                "osmo",
                "workflow",
                "submit",
                str(wf),
                "--pool",
                "gpu-pool",
                "--set",
                "swift_output_base=swift://bucket/out",
            ),
        )
        self.assertIn("[DRY-RUN] osmo workflow submit", buf.getvalue())

        with mock.patch("subprocess.run", side_effect=FileNotFoundError):
            with self.assertRaises(StageError) as ctx:
                submit_osmo_workflow(wf, dry_run=False)
            self.assertIn("osmo CLI not found", str(ctx.exception))

        with mock.patch(
            "subprocess.run",
            side_effect=subprocess.CalledProcessError(returncode=3, cmd=list(cmd)),
        ):
            with self.assertRaises(StageError) as ctx:
                submit_osmo_workflow(wf, dry_run=False)
            self.assertIn("exit code 3", str(ctx.exception))


class OsmoExportCLITests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run_root = self.root / "cli_run"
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

        # Prepare a valid precomputed reconstruction bundle and import it.
        self.source = self.root / "bundle_src"
        (self.source / "threejs_scene").mkdir(parents=True)
        (self.source / "threejs_scene/index.html").write_text("<html></html>")
        (self.source / "mesh.obj").write_text(
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
        )
        (self.source / "manifest.json").write_text(
            json.dumps({"sources": {"object_tracking": {"backend": "point2pose"}}})
        )
        poses = np.repeat(np.eye(4)[None], 3, axis=0)
        np.savez(self.source / "result.npz", object_to_world_transform=poses)

    def launch(self, *args: object, expected: int = 0) -> str:
        result = subprocess.run(
            ["bash", str(REPO_ROOT / "run_e2e.sh"), *(str(a) for a in args)],
            cwd=self.root,
            env={**os.environ, "PYTHON": sys.executable},
            capture_output=True,
            text=True,
            check=False,
            timeout=45,
        )
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result.stdout if not expected else result.stderr

    def run_cli(self, *args: object, expected: int = 0) -> str:
        return self.launch("--config", self.cfg.path, *args, expected=expected)

    def test_cli_osmo_export_dry_run_write_and_submit(self) -> None:
        # Before configuring any stages, auto-selection fails cleanly.
        err = self.run_cli("osmo-export", expected=2)
        self.assertIn("no exportable stages", err.lower())

        # Import reconstruction so reconstruction_bundle is configured and bundle exists.
        self.run_cli("import-reconstruction", "--bundle", self.source)

        default_yaml = self.run_root / "osmo" / "human2sim_tissue_box_simple.yaml"

        # 1) --dry-run prints preview and must NOT create the output YAML file.
        dry_out = self.run_cli(
            "osmo-export",
            "--stages",
            "import-reconstruction,inspect",
            "--dry-run",
        )
        self.assertFalse(default_yaml.exists())
        self.assertIn("[DRY-RUN] Would write OSMO workflow:", dry_out)
        self.assertIn("reconstruction_import", dry_out)
        self.assertIn("inspect_reconstruction", dry_out)

        # 2) Normal run writes valid YAML parseable by yaml.safe_load.
        write_out = self.run_cli(
            "osmo-export",
            "--stages",
            "import-reconstruction,inspect",
            "--image-registry",
            "nvcr.io/test-org/team",
        )
        self.assertIn(str(default_yaml), write_out)
        self.assertTrue(default_yaml.is_file())
        parsed = yaml.safe_load(default_yaml.read_text(encoding="utf-8"))
        task_names = [t["name"] for t in parsed["workflow"]["tasks"]]
        self.assertEqual(
            task_names, ["reconstruction_import", "inspect_reconstruction"]
        )
        self.assertEqual(
            parsed["workflow"]["tasks"][0]["image"],
            "nvcr.io/test-org/team/robotic-grounding:latest",
        )
        self.assertEqual(
            parsed["default-values"]["workflow_name"],
            "human2sim_tissue_box_simple",
        )
        self.assertEqual(parsed["default-values"]["swift_output_base"], "???")

        # 3) --dry-run --submit renders the osmo workflow submit command without executing.
        custom_out = self.root / "custom_wf.yaml"
        submit_out = self.run_cli(
            "osmo-export",
            "--stages",
            "import-reconstruction,inspect",
            "--output",
            custom_out,
            "--dry-run",
            "--submit",
            "--pool",
            "gpu-pool",
            "--set",
            "swift_output_base=swift://bucket/out",
        )
        self.assertFalse(custom_out.exists())
        self.assertIn(
            f"[DRY-RUN] osmo workflow submit {custom_out} --pool gpu-pool --set swift_output_base=swift://bucket/out",
            submit_out,
        )

        # 4) Auto-selection without --stages picks up import-reconstruction + inspect.
        auto_out = self.root / "auto_wf.yaml"
        self.run_cli("osmo-export", "--output", auto_out)
        parsed_auto = yaml.safe_load(auto_out.read_text(encoding="utf-8"))
        self.assertEqual(
            [t["name"] for t in parsed_auto["workflow"]["tasks"]],
            ["reconstruction_import", "inspect_reconstruction"],
        )

        # 5) Invalid --set and invalid --stages fail cleanly with exit code 2.
        self.run_cli(
            "osmo-export",
            "--stages",
            "inspect",
            "--set",
            "MISSING_EQUALS",
            expected=2,
        )
        self.run_cli("osmo-export", "--stages", "nonexistent-stage", expected=2)


if __name__ == "__main__":
    unittest.main()
