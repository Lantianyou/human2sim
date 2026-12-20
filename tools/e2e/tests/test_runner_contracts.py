"""Unit tests for Runner core contracts: env unsetting, cache policies, validators, manifest locking, and DAG scheduling."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tools.e2e.config import E2EConfig
from tools.e2e.runner import (
    Command,
    Runner,
    Stage,
    StageError,
    reconcile_interrupted_stages,
)

REPO_STUB = {"revision": "test-rev", "runtime_tree_sha256": "abc123"}


def _python_cmd(cwd: Path, code: str, **kwargs) -> Command:
    return Command((sys.executable, "-c", code), cwd=cwd, **kwargs)


class RunnerContractsTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run_root = self.root / "run"
        self.run_root.mkdir()
        self.cfg = E2EConfig(
            path=self.run_root / "e2e_config.json",
            data={"run_root": str(self.run_root)},
        )

    def _runner(self, **kwargs) -> Runner:
        return Runner(self.cfg, repository=REPO_STUB, **kwargs)

    def _manifest(self) -> dict:
        return json.loads((self.run_root / "run_manifest.json").read_text(encoding="utf-8"))

    def test_command_unset_env_rendered_serializable_and_subprocess(self) -> None:
        plain = Command(("echo", "hi"), self.root, env={"FOO": "1"})
        self.assertNotIn("unset_env", plain.serializable())
        self.assertEqual(plain.rendered(), "env FOO=1 echo hi")

        output = self.run_root / "env_dump.json"
        cmd = _python_cmd(
            self.root,
            (
                "import json, os, pathlib\n"
                f"pathlib.Path({str(output)!r}).write_text(json.dumps({{"
                "'STRIPPED': os.environ.get('RUNNER_TEST_STRIPPED'), "
                "'REPLACED': os.environ.get('RUNNER_TEST_REPLACED'), "
                "'ADDED': os.environ.get('RUNNER_TEST_ADDED')"
                "}))\n"
            ),
            env={"RUNNER_TEST_REPLACED": "new", "RUNNER_TEST_ADDED": "yes"},
            unset_env=("RUNNER_TEST_STRIPPED", "RUNNER_TEST_REPLACED"),
        )
        serialized = cmd.serializable()
        self.assertEqual(
            serialized["unset_env"],
            ["RUNNER_TEST_REPLACED", "RUNNER_TEST_STRIPPED"],
        )
        rendered = cmd.rendered()
        self.assertIn("env -u RUNNER_TEST_REPLACED -u RUNNER_TEST_STRIPPED", rendered)
        self.assertIn("RUNNER_TEST_ADDED=yes", rendered)
        self.assertIn("RUNNER_TEST_REPLACED=new", rendered)

        previous_stripped = os.environ.get("RUNNER_TEST_STRIPPED")
        previous_replaced = os.environ.get("RUNNER_TEST_REPLACED")
        os.environ["RUNNER_TEST_STRIPPED"] = "inherited-bad"
        os.environ["RUNNER_TEST_REPLACED"] = "inherited-old"
        try:
            stage = Stage("env-check", (cmd,), outputs=(output,))
            self.assertEqual(self._runner().run(stage), "completed")
        finally:
            if previous_stripped is None:
                os.environ.pop("RUNNER_TEST_STRIPPED", None)
            else:
                os.environ["RUNNER_TEST_STRIPPED"] = previous_stripped
            if previous_replaced is None:
                os.environ.pop("RUNNER_TEST_REPLACED", None)
            else:
                os.environ["RUNNER_TEST_REPLACED"] = previous_replaced

        dumped = json.loads(output.read_text(encoding="utf-8"))
        self.assertIsNone(dumped["STRIPPED"])
        self.assertEqual(dumped["REPLACED"], "new")
        self.assertEqual(dumped["ADDED"], "yes")

    def test_force_sets_v2d_force_steps_without_mutating_command_or_signature(self) -> None:
        output = self.run_root / "force_env.txt"
        cmd_env = {"CUSTOM": "val"}
        cmd = _python_cmd(
            self.root,
            (
                "import os, pathlib; "
                f"pathlib.Path({str(output)!r}).write_text(os.environ.get('V2D_FORCE_STEPS', ''))"
            ),
            env=cmd_env,
        )
        stage = Stage("force-stage", (cmd,), outputs=(output,))

        previous_force_env = os.environ.pop("V2D_FORCE_STEPS", None)
        try:
            normal_runner = self._runner(force=False)
            force_runner = self._runner(force=True)
            self.assertEqual(
                normal_runner._signature(stage, {}),
                force_runner._signature(stage, {}),
            )

            self.assertEqual(normal_runner.run(stage), "completed")
            self.assertEqual(output.read_text(encoding="utf-8"), "")

            self.assertEqual(force_runner.run(stage), "completed")
            self.assertEqual(output.read_text(encoding="utf-8"), "1")
            self.assertNotIn("V2D_FORCE_STEPS", cmd_env)
            self.assertNotIn("V2D_FORCE_STEPS", cmd.env)

            # Explicit V2D_FORCE_STEPS in command.env must not be overridden.
            explicit_out = self.run_root / "explicit_force_env.txt"
            explicit_cmd = _python_cmd(
                self.root,
                (
                    "import os, pathlib; "
                    f"pathlib.Path({str(explicit_out)!r}).write_text(os.environ.get('V2D_FORCE_STEPS', ''))"
                ),
                env={"V2D_FORCE_STEPS": "0"},
            )
            explicit_stage = Stage("explicit-force", (explicit_cmd,), outputs=(explicit_out,))
            self.assertEqual(force_runner.run(explicit_stage), "completed")
            self.assertEqual(explicit_out.read_text(encoding="utf-8"), "0")
        finally:
            if previous_force_env is not None:
                os.environ["V2D_FORCE_STEPS"] = previous_force_env

    def test_stage_validation_manifest_metadata_and_preview(self) -> None:
        with self.assertRaises(ValueError):
            Stage("bad-policy", cache_policy="ephemeral")

        stage = Stage(
            "doctor.check",
            (_python_cmd(self.root, "pass"),),
            description="check runtime health",
            cache_policy="live",
            needs=("setup.env",),
            resources={"gpu": 1, "cpu": 4, "memory": "16Gi"},
            runtime_profile="virtuoso",
            image="example/image:latest",
        )

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self._runner(dry_run=True).preview((stage,))
        preview_text = buf.getvalue()
        self.assertIn("cache_policy: live", preview_text)
        self.assertIn("needs: setup.env", preview_text)
        self.assertIn("resources: cpu=4, gpu=1, memory=16Gi", preview_text)

        self.assertEqual(self._runner().run(stage), "completed")
        record = self._manifest()["stages"]["doctor.check"]
        self.assertEqual(record["cache_policy"], "live")
        self.assertEqual(record["runtime_profile"], "virtuoso")
        self.assertEqual(record["resources"], {"gpu": 1, "cpu": 4, "memory": "16Gi"})
        self.assertEqual(record["needs"], ["setup.env"])

    def test_live_stage_always_reruns_and_tolerates_input_and_command_changes(self) -> None:
        input_file = self.root / "input.txt"
        input_file.write_text("v1", encoding="utf-8")
        counter = self.run_root / "live_count.txt"
        inc_code = (
            "import pathlib; "
            f"p = pathlib.Path({str(counter)!r}); "
            "n = int(p.read_text()) if p.exists() else 0; "
            "p.write_text(str(n + 1))"
        )
        stage_v1 = Stage(
            "live.stage",
            (_python_cmd(self.root, inc_code),),
            inputs=(input_file,),
            outputs=(counter,),
            cache_policy="live",
        )
        runner = self._runner(resume=True, force=False)
        self.assertEqual(runner.run(stage_v1), "completed")
        self.assertEqual(counter.read_text(encoding="utf-8"), "1")

        # Matching inputs/command: live stage must still rerun, never skip.
        self.assertEqual(runner.run(stage_v1), "completed")
        self.assertEqual(counter.read_text(encoding="utf-8"), "2")

        # Changed inputs and command: live stage must NOT raise signature mismatch.
        input_file.write_text("v2", encoding="utf-8")
        stage_v2 = Stage(
            "live.stage",
            (_python_cmd(self.root, inc_code + " # changed"),),
            inputs=(input_file,),
            outputs=(counter,),
            cache_policy="live",
        )
        self.assertEqual(runner.run(stage_v2), "completed")
        self.assertEqual(counter.read_text(encoding="utf-8"), "3")
        self.assertEqual(len(self._manifest()["stages"]["live.stage"]["attempts"]), 3)

    def test_artifact_stage_empty_outputs_without_validator_never_skips(self) -> None:
        counter = self.run_root / "empty_out_count.txt"
        cmd = _python_cmd(
            self.root,
            (
                "import pathlib; "
                f"p = pathlib.Path({str(counter)!r}); "
                "n = int(p.read_text()) if p.exists() else 0; "
                "p.write_text(str(n + 1))"
            ),
        )
        stage = Stage("no-outputs", (cmd,), outputs=(), cache_policy="artifact")
        runner = self._runner(resume=True)
        self.assertEqual(runner.run(stage), "completed")
        self.assertEqual(runner.run(stage), "completed")
        self.assertEqual(counter.read_text(encoding="utf-8"), "2")

        # Signature mismatch on artifact stage still raises StageError.
        changed_stage = Stage(
            "no-outputs",
            (_python_cmd(self.root, "pass"),),
            outputs=(),
            cache_policy="artifact",
        )
        with self.assertRaises(StageError):
            runner.run(changed_stage)

    def test_validator_controls_resume_skip_and_post_run_verification(self) -> None:
        output = self.run_root / "payload.json"
        write_valid = _python_cmd(
            self.root,
            f"import pathlib; pathlib.Path({str(output)!r}).write_text('{{\"ok\": true}}')",
        )

        def check_ok() -> None:
            data = json.loads(output.read_text(encoding="utf-8"))
            if not data.get("ok"):
                raise ValueError("payload not ok")

        stage = Stage(
            "validated",
            (write_valid,),
            outputs=(output,),
            validator=check_ok,
        )
        runner = self._runner(resume=True)
        self.assertEqual(runner.run(stage), "completed")
        # Validator passes -> skip on resume.
        self.assertEqual(runner.run(stage), "skipped")
        self.assertEqual(len(self._manifest()["stages"]["validated"]["attempts"]), 1)

        # Corrupt output so validator fails -> must rerun and repair.
        output.write_text('{"ok": false}', encoding="utf-8")
        self.assertEqual(runner.run(stage), "completed")
        self.assertEqual(len(self._manifest()["stages"]["validated"]["attempts"]), 2)
        self.assertTrue(json.loads(output.read_text(encoding="utf-8"))["ok"])

        # Artifact stage with empty outputs but passing validator CAN skip on resume.
        sentinel = self.run_root / "sentinel.txt"
        val_only_stage = Stage(
            "validator-only",
            (
                _python_cmd(
                    self.root,
                    f"import pathlib; pathlib.Path({str(sentinel)!r}).write_text('ready')",
                ),
            ),
            outputs=(),
            validator=lambda: None if sentinel.exists() else (_ for _ in ()).throw(RuntimeError("missing")),
        )
        self.assertEqual(runner.run(val_only_stage), "completed")
        self.assertEqual(runner.run(val_only_stage), "skipped")

        # Post-execution validator failure raises StageError and marks attempt failed.
        def always_fail() -> None:
            raise ValueError("semantic check failed")

        bad_artifact = Stage(
            "bad-validated-artifact",
            (_python_cmd(self.root, "pass"),),
            validator=always_fail,
        )
        with self.assertRaisesRegex(StageError, "semantic check failed"):
            runner.run(bad_artifact)
        record = self._manifest()["stages"]["bad-validated-artifact"]
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["attempts"][-1]["status"], "failed")

        # Also applies to live stages after execution.
        bad_live = Stage(
            "bad-validated-live",
            (_python_cmd(self.root, "pass"),),
            cache_policy="live",
            validator=always_fail,
        )
        with self.assertRaisesRegex(StageError, "semantic check failed"):
            runner.run(bad_live)
        live_record = self._manifest()["stages"]["bad-validated-live"]
        self.assertEqual(live_record["status"], "failed")
        self.assertEqual(live_record["attempts"][-1]["status"], "failed")

    def test_concurrent_manifest_updates_preserve_all_stage_records(self) -> None:
        stage_names = [f"parallel.{idx:02d}" for idx in range(12)]
        stages = [
            Stage(
                name,
                (
                    _python_cmd(
                        self.root,
                        f"import pathlib; pathlib.Path({str(self.run_root / f'{name}.out')!r}).write_text('ok')",
                    ),
                ),
                outputs=(self.run_root / f"{name}.out",),
            )
            for name in stage_names
        ]
        runner = self._runner()
        reconcile_errors: list[BaseException] = []

        def run_one(stage: Stage) -> str:
            return runner.run(stage)

        def reconcile_loop(stop: threading.Event) -> None:
            try:
                while not stop.is_set():
                    reconcile_interrupted_stages(self.cfg)
            except BaseException as exc:  # pragma: no cover
                reconcile_errors.append(exc)

        stop_event = threading.Event()
        reconciler = threading.Thread(target=reconcile_loop, args=(stop_event,))
        reconciler.start()
        try:
            with ThreadPoolExecutor(max_workers=6) as pool:
                results = list(pool.map(run_one, stages))
        finally:
            stop_event.set()
            reconciler.join()

        self.assertEqual(reconcile_errors, [])
        self.assertEqual(results, ["completed"] * len(stages))
        manifest = self._manifest()
        for name in stage_names:
            self.assertIn(name, manifest["stages"])
            self.assertEqual(manifest["stages"][name]["status"], "completed")

    def test_run_dag_dependencies_dry_run_duplicates_cycles_and_external_needs(self) -> None:
        order_log = self.run_root / "order.log"

        def append_cmd(tag: str) -> Command:
            return _python_cmd(
                self.root,
                (
                    "import pathlib; "
                    f"p = pathlib.Path({str(order_log)!r}); "
                    f"p.open('a', encoding='utf-8').write({tag + chr(10)!r})"
                ),
            )

        # Downstream listed BEFORE upstream; upstream lists an external need not in batch.
        downstream = Stage("step.b", (append_cmd("b"),), needs=("step.a",))
        upstream = Stage("step.a", (append_cmd("a"),), needs=("external.preexisting",))

        dry_runner = self._runner(dry_run=True)
        dry_outcomes = dry_runner.run_dag((downstream, upstream), max_workers=2)
        self.assertEqual(dry_outcomes, {"step.b": "dry-run", "step.a": "dry-run"})
        self.assertFalse(order_log.exists())

        # Duplicate stage names fail.
        with self.assertRaisesRegex(StageError, "duplicate stage name"):
            self._runner().run_dag((upstream, upstream))

        # Cycle detection (2-cycle and self-cycle).
        cyc_a = Stage("cyc.a", (_python_cmd(self.root, "pass"),), needs=("cyc.b",))
        cyc_b = Stage("cyc.b", (_python_cmd(self.root, "pass"),), needs=("cyc.a",))
        with self.assertRaisesRegex(StageError, "cycle detected"):
            self._runner().run_dag((cyc_a, cyc_b))

        self_cyc = Stage("cyc.self", (_python_cmd(self.root, "pass"),), needs=("cyc.self",))
        with self.assertRaisesRegex(StageError, "cycle detected"):
            self._runner().run_dag((self_cyc,))

        # Execution respects needs despite reversed input order.
        outcomes = self._runner().run_dag((downstream, upstream), max_workers=2)
        self.assertEqual(outcomes, {"step.b": "completed", "step.a": "completed"})
        self.assertEqual(order_log.read_text(encoding="utf-8").splitlines(), ["a", "b"])

    def test_run_dag_parallel_cpu_and_distinct_gpu_and_serialized_conflicting_gpu(self) -> None:
        # 1. File-based barrier proves two independent CPU stages run concurrently.
        def barrier_cmd(my_flag: Path, peer_flag: Path) -> Command:
            return _python_cmd(
                self.root,
                (
                    "import pathlib, sys, time\n"
                    f"pathlib.Path({str(my_flag)!r}).write_text('started')\n"
                    f"peer = pathlib.Path({str(peer_flag)!r})\n"
                    "deadline = time.monotonic() + 5.0\n"
                    "while not peer.exists() and time.monotonic() < deadline:\n"
                    "    time.sleep(0.01)\n"
                    "sys.exit(0 if peer.exists() else 1)\n"
                ),
            )

        cpu_a = Stage(
            "cpu.a",
            (barrier_cmd(self.run_root / "cpu_a.flag", self.run_root / "cpu_b.flag"),),
            resources={"cpu": 2},
        )
        cpu_b = Stage(
            "cpu.b",
            (barrier_cmd(self.run_root / "cpu_b.flag", self.run_root / "cpu_a.flag"),),
            resources={"cpu": 2},
        )
        self.assertEqual(
            self._runner().run_dag((cpu_a, cpu_b), max_workers=2),
            {"cpu.a": "completed", "cpu.b": "completed"},
        )

        # 2. Distinct gpu_ids can also run concurrently.
        gpu0 = Stage(
            "gpu.distinct.0",
            (barrier_cmd(self.run_root / "g0.flag", self.run_root / "g1.flag"),),
            resources={"gpu": 1, "gpu_id": 0},
        )
        gpu1 = Stage(
            "gpu.distinct.1",
            (barrier_cmd(self.run_root / "g1.flag", self.run_root / "g0.flag"),),
            resources={"gpu": 1, "gpu_id": 1},
        )
        self.assertEqual(
            self._runner().run_dag((gpu0, gpu1), max_workers=2),
            {"gpu.distinct.0": "completed", "gpu.distinct.1": "completed"},
        )

        # 3. Conflicting GPU stages (unspecified gpu_id and matching gpu_id) MUST serialize.
        active_marker = self.run_root / "gpu_active.marker"

        def exclusive_gpu_cmd(name: str) -> Command:
            return _python_cmd(
                self.root,
                (
                    "import os, pathlib, sys, time\n"
                    f"marker = pathlib.Path({str(active_marker)!r})\n"
                    "try:\n"
                    "    fd = os.open(str(marker), os.O_CREAT | os.O_EXCL | os.O_WRONLY)\n"
                    "    os.close(fd)\n"
                    "except FileExistsError:\n"
                    f"    sys.stderr.write('overlap detected in {name}\\n')\n"
                    "    sys.exit(2)\n"
                    "try:\n"
                    "    time.sleep(0.08)\n"
                    "finally:\n"
                    "    marker.unlink(missing_ok=True)\n"
                ),
            )

        gpu_u1 = Stage("gpu.unspecified.1", (exclusive_gpu_cmd("u1"),), resources={"gpu": 1})
        gpu_u2 = Stage("gpu.unspecified.2", (exclusive_gpu_cmd("u2"),), resources={"gpu": 1})
        gpu_id0_a = Stage("gpu.id0.a", (exclusive_gpu_cmd("id0_a"),), resources={"gpu": 1, "gpu_id": 0})
        gpu_id0_b = Stage("gpu.id0.b", (exclusive_gpu_cmd("id0_b"),), resources={"gpu": 1, "gpu_id": "0"})
        outcomes = self._runner().run_dag(
            (gpu_u1, gpu_u2, gpu_id0_a, gpu_id0_b),
            max_workers=4,
        )
        self.assertEqual(
            outcomes,
            {
                "gpu.unspecified.1": "completed",
                "gpu.unspecified.2": "completed",
                "gpu.id0.a": "completed",
                "gpu.id0.b": "completed",
            },
        )

        # 4. A CPU-only stage CAN run in parallel with a GPU stage.
        gpu_par = Stage(
            "gpu.with.cpu",
            (barrier_cmd(self.run_root / "gp_gpu.flag", self.run_root / "gp_cpu.flag"),),
            resources={"gpu": 1},
        )
        cpu_par = Stage(
            "cpu.with.gpu",
            (barrier_cmd(self.run_root / "gp_cpu.flag", self.run_root / "gp_gpu.flag"),),
            resources={"cpu": 1},
        )
        self.assertEqual(
            self._runner().run_dag((gpu_par, cpu_par), max_workers=2),
            {"gpu.with.cpu": "completed", "cpu.with.gpu": "completed"},
        )


if __name__ == "__main__":
    unittest.main()
