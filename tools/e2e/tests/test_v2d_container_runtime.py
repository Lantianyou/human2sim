"""Unit tests for v2d_docker runtime hardening, UV setup script, and pipeline step forcing."""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[3]
CONTAINER_PY = REPO_ROOT / "reconstruction/modules/v2d_docker/container.py"
SETUP_UV_SH = REPO_ROOT / "reconstruction/scripts/setup_cluster_uv.sh"
RUN_EGO_WILOR_PY = REPO_ROOT / "reconstruction/modules/v2d_pipelines/run_ego_wilor.py"


def _load_container_module():
    spec = importlib.util.spec_from_file_location("v2d_docker_container_under_test", CONTAINER_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_run_ego_wilor_step():
    """Extract `_step` from run_ego_wilor.py via AST without triggering heavy module imports."""
    source = RUN_EGO_WILOR_PY.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(RUN_EGO_WILOR_PY))
    step_node = next(
        (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_step"),
        None,
    )
    if step_node is None:
        raise AssertionError(f"Could not find _step definition in {RUN_EGO_WILOR_PY}")
    module_ast = ast.Module(body=[step_node], type_ignores=[])
    ast.fix_missing_locations(module_ast)
    namespace: dict[str, object] = {"os": os}
    exec(compile(module_ast, str(RUN_EGO_WILOR_PY), "exec"), namespace)
    return namespace["_step"]


def _make_fake_uv_env(root: Path, name: str) -> Path:
    env_dir = root / name
    py = env_dir / "bin" / "python"
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    py.chmod(0o755)
    return env_dir


class UvEnvRootsAndResolutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.container = _load_container_module()

    def test_uv_env_roots_explicit_returns_only_configured_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            explicit = Path(tmp) / "custom_envs"
            with mock.patch.dict(os.environ, {"V2D_UV_ENV_ROOT": str(explicit)}, clear=False):
                roots = self.container._uv_env_roots()
            self.assertEqual(roots, [explicit])

    def test_uv_env_roots_without_env_var_uses_repo_and_shared_fallbacks(self):
        expected_repo_envs = CONTAINER_PY.resolve().parents[2] / ".uv_envs"
        expected_shared = Path("/data/shared/human2sim/envs")

        for value in (None, "", "   "):
            env = {k: v for k, v in os.environ.items() if k != "V2D_UV_ENV_ROOT"}
            if value is not None:
                env["V2D_UV_ENV_ROOT"] = value
            with mock.patch.dict(os.environ, env, clear=True):
                roots = self.container._uv_env_roots()
            self.assertEqual(roots, [expected_repo_envs, expected_shared])

    def test_explicit_uv_env_root_does_not_fallback_and_raises_in_run_in_uv_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty_root = Path(tmp) / "empty_envs"
            empty_root.mkdir()
            env = {
                k: v
                for k, v in os.environ.items()
                if k not in {"V2D_UV_ENV_ROOT", "V2D_UV_ENV_MAP"}
            }
            env["V2D_UV_ENV_ROOT"] = str(empty_root)

            with mock.patch.dict(os.environ, env, clear=True):
                # Even if a module exists in repo .uv_envs or /data/shared/human2sim/envs,
                # explicit V2D_UV_ENV_ROOT must strictly isolate lookup.
                self.assertIsNone(self.container._resolve_uv_python("v2d_host"))
                with self.assertRaises(FileNotFoundError) as ctx:
                    self.container._run_in_uv_env(
                        image="v2d_host",
                        module="v2d.dummy",
                        inputs={},
                        outputs={},
                    )
            msg = str(ctx.exception)
            self.assertIn(str(empty_root), msg)
            self.assertNotIn("/data/shared/human2sim/envs", msg)
            self.assertNotIn(".uv_envs", msg)

    def test_resolve_uv_python_finds_module_and_alias_under_explicit_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "envs"
            sam3_env = _make_fake_uv_env(root, "v2d_sam3")
            recon_core_env = _make_fake_uv_env(root, "recon_core")
            env = {
                k: v
                for k, v in os.environ.items()
                if k not in {"V2D_UV_ENV_ROOT", "V2D_UV_ENV_MAP"}
            }
            env["V2D_UV_ENV_ROOT"] = str(root)
            with mock.patch.dict(os.environ, env, clear=True):
                self.assertEqual(
                    self.container._resolve_uv_python("v2d_sam3:latest"),
                    (sam3_env / "bin" / "python", sam3_env),
                )
                self.assertEqual(
                    self.container._resolve_uv_python("v2d_egomatrix"),
                    (recon_core_env / "bin" / "python", recon_core_env),
                )


class ResolveRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.container = _load_container_module()

    def test_explicit_runtime_modes_and_invalid(self):
        with mock.patch.dict(os.environ, {"V2D_RUNTIME": "docker"}, clear=True):
            self.assertEqual(self.container.resolve_runtime("v2d_sam3"), "docker")
        with mock.patch.dict(os.environ, {"V2D_RUNTIME": "uv"}, clear=True):
            self.assertEqual(self.container.resolve_runtime("v2d_sam3"), "uv")
        with mock.patch.dict(os.environ, {"V2D_RUNTIME": "podman"}, clear=True):
            with self.assertRaises(ValueError):
                self.container.resolve_runtime("v2d_sam3")

    def test_auto_runtime_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "envs"
            _make_fake_uv_env(root, "v2d_sam3")

            # Explicit V2D_UV_ENV_ROOT with present env selects uv even if docker.sock exists.
            with (
                mock.patch.dict(
                    os.environ,
                    {"V2D_RUNTIME": "auto", "V2D_UV_ENV_ROOT": str(root)},
                    clear=True,
                ),
                mock.patch.object(os.path, "exists", return_value=True),
            ):
                self.assertEqual(self.container.resolve_runtime("v2d_sam3"), "uv")

            # Explicit V2D_UV_ENV_ROOT with missing env falls back to docker in auto mode.
            with (
                mock.patch.dict(
                    os.environ,
                    {"V2D_RUNTIME": "auto", "V2D_UV_ENV_ROOT": str(root)},
                    clear=True,
                ),
                mock.patch.object(os.path, "exists", return_value=True),
            ):
                self.assertEqual(self.container.resolve_runtime("v2d_missing"), "docker")

            # Without V2D_UV_ENV_ROOT, absent docker.sock + available uv env selects uv.
            with (
                mock.patch.dict(os.environ, {"V2D_RUNTIME": "auto"}, clear=True),
                mock.patch.object(
                    self.container,
                    "_resolve_uv_python",
                    return_value=(root / "v2d_sam3/bin/python", root / "v2d_sam3"),
                ),
                mock.patch.object(os.path, "exists", return_value=False),
            ):
                self.assertEqual(self.container.resolve_runtime("v2d_sam3"), "uv")

            # Without V2D_UV_ENV_ROOT and with docker.sock present, selects docker.
            with (
                mock.patch.dict(os.environ, {"V2D_RUNTIME": "auto"}, clear=True),
                mock.patch.object(
                    self.container,
                    "_resolve_uv_python",
                    return_value=(root / "v2d_sam3/bin/python", root / "v2d_sam3"),
                ),
                mock.patch.object(os.path, "exists", return_value=True),
            ):
                self.assertEqual(self.container.resolve_runtime("v2d_sam3"), "docker")


class BuildUvEnvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.container = _load_container_module()

    def test_strips_host_python_pollution_and_applies_v2d_env_and_extra_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_dir = _make_fake_uv_env(Path(tmp), "v2d_mod")
            (env_dir / "v2d_env.json").write_text(
                json.dumps(
                    {
                        "PYTHONPATH": "/venv/pkg",
                        "CUSTOM_FROM_JSON": "json_val",
                        "OVERRIDDEN_KEY": "from_json",
                        "PATH": "/custom/bin",
                    }
                ),
                encoding="utf-8",
            )
            host_env = {
                "PATH": "/usr/bin:/bin",
                "PYTHONPATH": "/host/polluted/pythonpath",
                "PYTHONHOME": "/host/polluted/pythonhome",
                "LD_PRELOAD": "/host/polluted/libfoo.so",
                "CONDA_PREFIX": "/host/polluted/conda",
                "KEEP_HOST_VAR": "preserved",
            }
            with mock.patch.dict(os.environ, host_env, clear=True):
                proc_env = self.container._build_uv_env(
                    env_dir,
                    extra_env={
                        "PYTHONPATH": "/extra/pkg",
                        "OVERRIDDEN_KEY": "from_extra",
                        "EXTRA_ONLY": "1",
                    },
                )

            self.assertNotIn("PYTHONHOME", proc_env)
            self.assertNotIn("LD_PRELOAD", proc_env)
            self.assertNotIn("CONDA_PREFIX", proc_env)
            self.assertEqual(proc_env["VIRTUAL_ENV"], str(env_dir))
            self.assertEqual(proc_env["PYTHONPATH"], "/extra/pkg:/venv/pkg")
            self.assertNotIn("/host/polluted", proc_env["PYTHONPATH"])
            self.assertEqual(proc_env["CUSTOM_FROM_JSON"], "json_val")
            self.assertEqual(proc_env["OVERRIDDEN_KEY"], "from_extra")
            self.assertEqual(proc_env["EXTRA_ONLY"], "1")
            self.assertEqual(proc_env["KEEP_HOST_VAR"], "preserved")
            self.assertEqual(proc_env["PATH"], f"/custom/bin:{env_dir / 'bin'}:/usr/bin:/bin")

    def test_strips_host_pythonpath_even_without_v2d_env_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_dir = _make_fake_uv_env(Path(tmp), "v2d_plain")
            host_env = {
                "PATH": "/usr/bin",
                "PYTHONPATH": "/host/bad",
                "PYTHONHOME": "/host/home",
                "LD_PRELOAD": "/host/bad.so",
                "CONDA_PREFIX": "/host/conda",
            }
            with mock.patch.dict(os.environ, host_env, clear=True):
                proc_env = self.container._build_uv_env(env_dir, extra_env=None)

            for stripped in ("PYTHONPATH", "PYTHONHOME", "LD_PRELOAD", "CONDA_PREFIX"):
                self.assertNotIn(stripped, proc_env)
            self.assertEqual(proc_env["VIRTUAL_ENV"], str(env_dir))
            self.assertTrue(proc_env["PATH"].startswith(f"{env_dir / 'bin'}:"))


class DockerGpuTargetingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.container = _load_container_module()

    def _run_docker_and_capture_cmd(
        self,
        *,
        host_env: dict[str, str],
        call_env: dict[str, str] | None = None,
        gpus: bool = True,
    ) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            in_file = os.path.join(tmp, "in.txt")
            out_file = os.path.join(tmp, "out.txt")
            with (
                mock.patch.dict(os.environ, host_env, clear=True),
                mock.patch.object(self.container.subprocess, "run") as mock_run,
            ):
                self.container._run_in_docker(
                    image="v2d_sam3:latest",
                    module="v2d.sam3.lib.video_to_masks",
                    inputs={"input": in_file},
                    outputs={"output": out_file},
                    gpus=gpus,
                    env=call_env,
                )
            mock_run.assert_called_once()
            return mock_run.call_args.args[0]

    def _extract_gpus_arg(self, cmd: list[str]) -> str:
        idx = cmd.index("--gpus")
        return cmd[idx + 1]

    def test_docker_gpu_from_v2d_docker_gpu_env_and_os_environ(self):
        cmd_os = self._run_docker_and_capture_cmd(host_env={"V2D_DOCKER_GPU": "1"})
        self.assertEqual(self._extract_gpus_arg(cmd_os), "device=1")
        # Must not inject an extra -e V2D_DOCKER_GPU when it was only in os.environ.
        self.assertNotIn("V2D_DOCKER_GPU=1", cmd_os)

        cmd_arg = self._run_docker_and_capture_cmd(
            host_env={"V2D_DOCKER_GPU": "3"},
            call_env={"V2D_DOCKER_GPU": "1", "FOO": "bar"},
        )
        self.assertEqual(self._extract_gpus_arg(cmd_arg), "device=1")
        self.assertIn("FOO=bar", cmd_arg)

    def test_docker_gpu_from_cuda_visible_devices(self):
        cmd_os = self._run_docker_and_capture_cmd(host_env={"CUDA_VISIBLE_DEVICES": "1"})
        self.assertEqual(self._extract_gpus_arg(cmd_os), "device=1")

        cmd_arg = self._run_docker_and_capture_cmd(
            host_env={"CUDA_VISIBLE_DEVICES": "3"},
            call_env={"CUDA_VISIBLE_DEVICES": "1"},
        )
        self.assertEqual(self._extract_gpus_arg(cmd_arg), "device=1")

    def test_docker_gpu_multi_gpu_and_no_double_device_prefix(self):
        cmd_multi = self._run_docker_and_capture_cmd(host_env={"CUDA_VISIBLE_DEVICES": "0,2"})
        self.assertEqual(self._extract_gpus_arg(cmd_multi), "device=0,2")

        cmd_prefixed = self._run_docker_and_capture_cmd(host_env={"V2D_DOCKER_GPU": "device=0,2"})
        self.assertEqual(self._extract_gpus_arg(cmd_prefixed), "device=0,2")

    def test_docker_gpu_defaults_to_all_when_unset_or_all(self):
        cmd_unset = self._run_docker_and_capture_cmd(host_env={})
        self.assertEqual(self._extract_gpus_arg(cmd_unset), "all")

        cmd_all = self._run_docker_and_capture_cmd(
            host_env={"V2D_DOCKER_GPU": "ALL", "CUDA_VISIBLE_DEVICES": "1"}
        )
        self.assertEqual(self._extract_gpus_arg(cmd_all), "all")

        cmd_cuda_all = self._run_docker_and_capture_cmd(host_env={"CUDA_VISIBLE_DEVICES": "all"})
        self.assertEqual(self._extract_gpus_arg(cmd_cuda_all), "all")

    def test_docker_no_gpus_omits_gpu_flags(self):
        cmd = self._run_docker_and_capture_cmd(host_env={"V2D_DOCKER_GPU": "1"}, gpus=False)
        self.assertNotIn("--gpus", cmd)
        self.assertNotIn("--runtime=nvidia", cmd)


class SetupClusterUvScriptTests(unittest.TestCase):
    def test_shell_syntax_valid(self):
        result = subprocess.run(
            ["bash", "-n", str(SETUP_UV_SH)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_envs_honors_v2d_uv_env_root(self):
        text = SETUP_UV_SH.read_text(encoding="utf-8")
        self.assertIn('ENVS="${V2D_UV_ENV_ROOT:-$ROOT/envs}"', text)
        self.assertIn("V2D_UV_ENV_ROOT", "\n".join(text.splitlines()[:20]))

    def test_recon_core_project_and_setup_wiring(self):
        project_dir = REPO_ROOT / "reconstruction" / "envs" / "recon_core"
        self.assertTrue((project_dir / "pyproject.toml").is_file())
        self.assertTrue((project_dir / "uv.lock").is_file())
        text = SETUP_UV_SH.read_text(encoding="utf-8")
        self.assertIn("build_recon_core()", text)
        self.assertIn("ALL_MODULES=(\n  recon_core\n", text)


class ReconCoreAliasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.container = _load_container_module()

    def test_recon_core_modules_resolve_to_shared_env_with_legacy_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "envs"
            recon_core_dir = _make_fake_uv_env(root, "recon_core")
            with mock.patch.dict(os.environ, {"V2D_UV_ENV_ROOT": str(root)}, clear=True):
                for module in self.container.RECON_CORE_MODULES:
                    resolved = self.container._resolve_uv_python(f"{module}:latest")
                    self.assertIsNotNone(resolved, module)
                    assert resolved is not None
                    self.assertEqual(resolved[1], recon_core_dir, module)
                # Isolated CUDA/Python-3.11 environments must not resolve to recon_core.
                self.assertIsNone(self.container._resolve_uv_python("v2d_vidihand:latest"))
                self.assertIsNone(self.container._resolve_uv_python("v2d_genia:latest"))

                # Dedicated legacy per-module venv still wins when present.
                dedicated_sam3 = _make_fake_uv_env(root, "v2d_sam3")
                resolved_sam3 = self.container._resolve_uv_python("v2d_sam3:latest")
                assert resolved_sam3 is not None
                self.assertEqual(resolved_sam3[1], dedicated_sam3)


class RunEgoWilorStepForceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.step = staticmethod(_load_run_ego_wilor_step())

    def test_step_normal_behavior_without_force(self):
        for val in (None, "", "0", "false", "no"):
            env = {k: v for k, v in os.environ.items() if k != "V2D_FORCE_STEPS"}
            if val is not None:
                env["V2D_FORCE_STEPS"] = val
            with mock.patch.dict(os.environ, env, clear=True):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    skipped = self.step("extract frames", True)
                self.assertTrue(skipped)
                self.assertEqual(buf.getvalue().strip(), "[skip] extract frames")

                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    skipped = self.step("extract frames", False)
                self.assertFalse(skipped)
                self.assertEqual(buf.getvalue().strip(), "[run ] extract frames")

    def test_step_forced_by_v2d_force_steps(self):
        for val in ("1", "true", "TRUE", "yes", " Yes "):
            with mock.patch.dict(os.environ, {"V2D_FORCE_STEPS": val}, clear=True):
                for done in (True, False):
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        skipped = self.step("depth pro", done)
                    self.assertFalse(skipped)
                    self.assertEqual(buf.getvalue(), "  [run ] depth pro (forced)\n")


if __name__ == "__main__":
    unittest.main()
