"""Contract tests for E2E stage isolation, environment propagation, and metadata."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from tools.e2e.config import (
    REPO_ROOT,
    _default_container_name,
    build_config,
    update_stage_config,
    validate_config_data,
    write_config,
)
from tools.e2e.stages import (
    _HOST_POLLUTION_UNSET,
    _container_command,
    collect_stages,
    doctor_stages,
    evaluate_stages,
    finetune_stages,
    import_reconstruction_stages,
    inspect_stages,
    isaac_scene_usd_stage,
    pilot_collection_stage,
    reconstruct_stages,
    retarget_stages,
    setup_stages,
    simfoundry_stages,
    simulate_stages,
    train_expert_stages,
)

TASK_PROFILE = (
    REPO_ROOT
    / "robotic_grounding/groot_finetune/task_profiles/tissue_box_lift_hold.json"
)


class StageContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

        self.mano_dir = self.root / "mano"
        (self.mano_dir / "models").mkdir(parents=True)
        (self.mano_dir / "models/MANO_LEFT.pkl").write_bytes(b"left")
        (self.mano_dir / "models/MANO_RIGHT.pkl").write_bytes(b"right")

        self.video = self.root / "demo.mp4"
        self.video.write_bytes(b"fake-video")

        self.groot_dir = self.root / "isaac_groot"
        self.groot_dir.mkdir()

        self.rl_checkpoint = self.root / "model_100.pt"
        self.rl_checkpoint.write_bytes(b"checkpoint")

        self.bundle_source = self.root / "bundle_src"
        (self.bundle_source / "threejs_scene").mkdir(parents=True)
        (self.bundle_source / "result.npz").write_bytes(b"npz")
        (self.bundle_source / "mesh.obj").write_text("v 0 0 0\n")
        (self.bundle_source / "manifest.json").write_text("{}")
        (self.bundle_source / "threejs_scene/index.html").write_text("<html/>")

    def _make_config(
        self,
        name: str = "run_a",
        *,
        backend: str = "docker",
        rl_backend: str | None = None,
        gpu: int = 0,
        image_version: str = "latest",
        uv_env_root: Path | None = None,
    ):
        run_root = self.root / name
        data = build_config(
            run_root=run_root,
            sequence_id="tissue_box_simple",
            embodiment_contract="vega_sharpa_joint",
            task_profile=TASK_PROFILE,
        )
        cfg = write_config(data)
        runtime_updates: dict[str, object] = {
            "backend": backend,
            "gpu": gpu,
            "image_version": image_version,
        }
        if rl_backend is not None:
            runtime_updates["rl_backend"] = rl_backend
        if uv_env_root is not None:
            runtime_updates["uv_env_root"] = uv_env_root
        return update_stage_config(
            cfg,
            "setup",
            {},
            inputs={
                "mano_dir": self.mano_dir,
                "video": self.video,
                "isaac_groot_dir": self.groot_dir,
                "rl_checkpoint": self.rl_checkpoint,
                "reconstruction_bundle": self.bundle_source,
            },
            runtime=runtime_updates,
            workflow={
                "base_model": "nvidia/GR00T-N1.7-3B",
                "pilot_attempts": 4,
                "target_successes": 4,
                "measured_success_rate": 0.5,
                "frames_per_episode": 32,
                "collection_safety_factor": 1.2,
                "collection_max_steps": 600,
                "reset_arm_noise_rad": 0.0,
                "reset_finger_noise_rad": 0.0,
                "reset_object_xy_noise_m": 0.0,
                "reset_object_yaw_noise_rad": 0.0,
                "render_envs": 2,
                "epochs": 1.0,
                "global_batch_size": 16,
            },
        )

    def test_distinct_run_roots_get_distinct_container_names_and_cli_flag(self) -> None:
        cfg_a = self._make_config("run_a", gpu=1, image_version="v2")
        cfg_b = self._make_config("run_b", gpu=1, image_version="v2")

        name_a = str(cfg_a.runtime["container_name"])
        name_b = str(cfg_b.runtime["container_name"])

        self.assertNotEqual(name_a, name_b)
        self.assertTrue(name_a.startswith("robotic-grounding-v2-gpu1-"))
        self.assertTrue(name_b.startswith("robotic-grounding-v2-gpu1-"))
        self.assertEqual(len(name_a.rsplit("-", 1)[1]), 8)
        self.assertEqual(len(name_b.rsplit("-", 1)[1]), 8)

        # Without run_root, legacy format is preserved.
        self.assertEqual(
            _default_container_name("latest", 0),
            "robotic-grounding-latest-gpu0",
        )

        # Older configs without the hash suffix still validate cleanly.
        legacy_data = copy.deepcopy(dict(cfg_a.data))
        legacy_data["runtime"] = dict(legacy_data["runtime"])
        legacy_data["runtime"]["container_name"] = "robotic-grounding-v2-gpu1"
        validate_config_data(legacy_data)

        # _container_command passes --container-name to workflow/run.sh e2e-run.
        cmd_a = _container_command(cfg_a, ("true",), label="probe")
        idx = cmd_a.argv.index("--container-name")
        self.assertEqual(cmd_a.argv[idx + 1], name_a)

    def test_live_cache_policy_stages(self) -> None:
        docker_cfg = self._make_config("live_docker", backend="docker", rl_backend="flash_chord")
        uv_cfg = self._make_config(
            "live_uv",
            backend="uv",
            rl_backend="virtuoso",
            uv_env_root=self.root / "cluster" / "uv_envs",
        )

        # doctor (docker & uv)
        for cfg in (docker_cfg, uv_cfg):
            docs = doctor_stages(cfg)
            self.assertEqual([s.name for s in docs], ["doctor"])
            self.assertEqual(docs[0].cache_policy, "live")

        # setup.* (docker & uv)
        for cfg in (docker_cfg, uv_cfg):
            stages = setup_stages(cfg)
            self.assertTrue(stages)
            for stage in stages:
                self.assertTrue(stage.name.startswith("setup."))
                self.assertEqual(stage.cache_policy, "live", stage.name)

        # evaluate.container is live; evaluate.closed-loop-* is artifact
        checkpoint_dir = self.root / "ckpt-10"
        checkpoint_dir.mkdir()
        eval_stages = evaluate_stages(
            docker_cfg, checkpoint=checkpoint_dir, episodes=5, num_envs=1
        )
        self.assertEqual(eval_stages[0].name, "evaluate.container")
        self.assertEqual(eval_stages[0].cache_policy, "live")
        self.assertEqual(eval_stages[1].name, "evaluate.closed-loop-5")
        self.assertEqual(eval_stages[1].cache_policy, "artifact")
        self.assertEqual(eval_stages[1].needs, ("evaluate.container",))

        # scene.export_isaac_usd is live
        bundle = docker_cfg.host_path("bundle")
        bundle.mkdir(parents=True, exist_ok=True)
        (bundle / "scene_collision_mesh.obj").write_text("v 0 0 0\n")
        (bundle / "manifest.json").write_text(
            json.dumps({"static_scene": {"collision_mesh": "scene_collision_mesh.obj"}})
        )
        usd_stage = isaac_scene_usd_stage(docker_cfg)
        self.assertIsNotNone(usd_stage)
        assert usd_stage is not None
        self.assertEqual(usd_stage.name, "scene.export_isaac_usd")
        self.assertEqual(usd_stage.cache_policy, "live")
        self.assertEqual(usd_stage.needs, ("retarget.vega",))

    def test_reconstruct_and_v2d_environment_isolation(self) -> None:
        docker_cfg = self._make_config("recon_docker", backend="docker", gpu=2)
        recon_docker = reconstruct_stages(docker_cfg)[0]
        cmd_docker = recon_docker.commands[0]
        self.assertEqual(cmd_docker.env["V2D_RUNTIME"], "docker")
        self.assertEqual(cmd_docker.env["V2D_DOCKER_GPU"], "2")
        self.assertEqual(cmd_docker.env["CUDA_VISIBLE_DEVICES"], "2")
        self.assertIn("V2D_UV_ENV_ROOT", cmd_docker.unset_env)
        for key in _HOST_POLLUTION_UNSET:
            self.assertIn(key, cmd_docker.unset_env)

        uv_root = self.root / "custom_cluster" / "uv_envs"
        uv_cfg = self._make_config(
            "recon_uv",
            backend="uv",
            rl_backend="virtuoso",
            gpu=3,
            uv_env_root=uv_root,
        )
        recon_uv = reconstruct_stages(uv_cfg)[0]
        cmd_uv = recon_uv.commands[0]
        self.assertEqual(cmd_uv.env["V2D_RUNTIME"], "uv")
        self.assertEqual(cmd_uv.env["V2D_UV_ENV_ROOT"], str(uv_root.resolve()))
        self.assertEqual(cmd_uv.env["CUDA_VISIBLE_DEVICES"], "3")
        self.assertNotIn("V2D_DOCKER_GPU", cmd_uv.env)
        for key in _HOST_POLLUTION_UNSET:
            self.assertIn(key, cmd_uv.unset_env)

        # isaac_scene_usd_stage uses _v2d_runtime_env(..., include_gpu=False)
        for cfg in (docker_cfg, uv_cfg):
            bundle = cfg.host_path("bundle")
            bundle.mkdir(parents=True, exist_ok=True)
            (bundle / "scene_collision_mesh.obj").write_text("v 0 0 0\n")
            (bundle / "manifest.json").write_text(
                json.dumps({"static_scene": {"collision_mesh": "scene_collision_mesh.obj"}})
            )
        usd_docker = isaac_scene_usd_stage(docker_cfg)
        assert usd_docker is not None
        self.assertEqual(usd_docker.commands[0].env, {"V2D_RUNTIME": "docker"})
        self.assertIn("V2D_UV_ENV_ROOT", usd_docker.commands[0].unset_env)

        usd_uv = isaac_scene_usd_stage(uv_cfg)
        assert usd_uv is not None
        self.assertEqual(
            usd_uv.commands[0].env,
            {"V2D_RUNTIME": "uv", "V2D_UV_ENV_ROOT": str(uv_root.resolve())},
        )
        self.assertEqual(usd_uv.commands[0].unset_env, _HOST_POLLUTION_UNSET)

    def test_setup_uv_mode_passes_explicit_uv_env_root(self) -> None:
        uv_root = self.root / "cluster_root" / "my_uv_envs"
        uv_cfg = self._make_config(
            "setup_uv",
            backend="uv",
            rl_backend="flash_chord",
            uv_env_root=uv_root,
        )
        stages = setup_stages(uv_cfg)
        uv_stage = stages[0]
        self.assertEqual(uv_stage.name, "setup.uv-environments")
        setup_cmd = uv_stage.commands[0]
        self.assertEqual(setup_cmd.env["V2D_RUNTIME"], "uv")
        self.assertEqual(setup_cmd.env["V2D_UV_ENV_ROOT"], str(uv_root.resolve()))
        self.assertEqual(
            setup_cmd.env["V2D_CLUSTER_ROOT"], str(uv_root.resolve().parent)
        )
        self.assertEqual(setup_cmd.unset_env, _HOST_POLLUTION_UNSET)

        # skip_reconstruction provisions unified recon_core + v2d_retarget_emr
        skip_stages = setup_stages(uv_cfg, skip_reconstruction=True)
        self.assertEqual(
            skip_stages[0].commands[0].argv,
            ("bash", "scripts/setup_cluster_uv.sh", "recon_core", "v2d_retarget_emr"),
        )
        # Reconstruct defaults to recon_core python when no dedicated v2d_host exists
        recon_cmd = reconstruct_stages(uv_cfg)[0].commands[0]
        self.assertEqual(
            Path(recon_cmd.argv[0]),
            uv_root.resolve() / "recon_core" / "bin" / "python",
        )
        # Dedicated legacy v2d_host still wins when provisioned
        legacy_py = uv_root.resolve() / "v2d_host" / "bin" / "python"
        legacy_py.parent.mkdir(parents=True, exist_ok=True)
        legacy_py.write_text("#!/bin/sh\n")
        recon_cmd_legacy = reconstruct_stages(uv_cfg)[0].commands[0]
        self.assertEqual(Path(recon_cmd_legacy.argv[0]), legacy_py)

    def test_core_stage_metadata_contracts(self) -> None:
        cfg = self._make_config(
            "meta_run",
            backend="docker",
            rl_backend="isaac_lab",
            gpu=1,
            image_version="v3",
        )
        bundle = cfg.host_path("bundle")
        bundle.mkdir(parents=True, exist_ok=True)
        (bundle / "scene_collision_mesh.obj").write_text("v 0 0 0\n")
        (bundle / "manifest.json").write_text(
            json.dumps({"static_scene": {"collision_mesh": "scene_collision_mesh.obj"}})
        )

        # setup.*
        for stage in setup_stages(cfg):
            self.assertEqual(stage.runtime_profile, "docker")
            self.assertEqual(
                stage.resources, {"cpu": 8, "gpu": 0, "memory": "16Gi"}
            )

        # doctor
        doc = doctor_stages(cfg)[0]
        self.assertEqual(doc.runtime_profile, "docker")
        self.assertEqual(doc.resources, {"cpu": 2, "gpu": 0, "memory": "4Gi"})

        # reconstruct
        recon = reconstruct_stages(cfg)[0]
        self.assertEqual(recon.runtime_profile, "v2d_reconstruct")
        self.assertEqual(recon.image, "v2d_pipelines:v3")
        self.assertEqual(
            recon.resources,
            {
                "cpu": 16,
                "gpu": 1,
                "gpu_id": 1,
                "memory": "64Gi",
                "storage": "100Gi",
            },
        )

        # reconstruction.import & inspect.reconstruction
        imp = import_reconstruction_stages(cfg)[0]
        self.assertEqual(imp.runtime_profile, "host")
        self.assertEqual(imp.resources, {"cpu": 4, "gpu": 0, "memory": "8Gi"})

        insp = inspect_stages(cfg)[0]
        self.assertEqual(insp.needs, ("reconstruct", "reconstruction.import"))
        self.assertEqual(insp.runtime_profile, "host")
        self.assertEqual(insp.resources, {"cpu": 2, "gpu": 0, "memory": "4Gi"})

        # simfoundry.*
        sf_repo = self.root / "sf_repo"
        sf_repo.mkdir()
        sf = simfoundry_stages(cfg, repo=sf_repo)
        self.assertEqual([s.name for s in sf], ["simfoundry.generate", "simfoundry.inventory"])
        self.assertEqual(sf[1].needs, ("simfoundry.generate",))
        for stage in sf:
            self.assertEqual(stage.runtime_profile, "docker")
            self.assertEqual(stage.resources, {"cpu": 8, "gpu": 0, "memory": "16Gi"})
            self.assertIn("V2D_RUNTIME", stage.commands[-1].unset_env)
            self.assertIn("V2D_UV_ENV_ROOT", stage.commands[-1].unset_env)

        # retarget.* + scene.export_isaac_usd
        retargets = retarget_stages(cfg, "both")
        by_name = {stage.name: stage for stage in retargets}
        self.assertEqual(by_name["retarget.prepare"].needs, ("inspect.reconstruction",))
        self.assertEqual(by_name["retarget.floating"].needs, ("retarget.prepare",))
        self.assertEqual(by_name["retarget.vega"].needs, ("retarget.floating",))
        for name in ("retarget.prepare", "retarget.floating", "retarget.vega"):
            stage = by_name[name]
            self.assertEqual(stage.runtime_profile, "docker")
            self.assertEqual(stage.image, "robotic-grounding:v3")
            self.assertEqual(stage.resources, {"cpu": 8, "gpu": 0, "memory": "32Gi"})
        usd = by_name["scene.export_isaac_usd"]
        self.assertEqual(usd.needs, ("retarget.vega",))
        self.assertEqual(usd.runtime_profile, "docker")
        self.assertEqual(usd.resources, {"cpu": 4, "gpu": 0, "memory": "16Gi"})

        # simulate.*
        sim = simulate_stages(cfg, "vega")[0]
        self.assertEqual(sim.runtime_profile, "isaac_lab")
        self.assertEqual(sim.image, "robotic-grounding:v3")
        self.assertEqual(
            sim.resources, {"cpu": 8, "gpu": 1, "gpu_id": 1, "memory": "32Gi"}
        )

        # train-expert.* (isaac_lab vs flash_chord image)
        train_il = train_expert_stages(cfg, "vega", max_iterations=1, num_envs=1)[0]
        self.assertEqual(train_il.runtime_profile, "isaac_lab")
        self.assertEqual(train_il.image, "robotic-grounding:v3")
        self.assertEqual(
            train_il.resources,
            {
                "cpu": 16,
                "gpu": 1,
                "gpu_id": 1,
                "memory": "64Gi",
                "storage": "100Gi",
            },
        )
        train_fc = train_expert_stages(
            cfg, "vega", rl_backend="flash_chord", max_iterations=1, num_envs=1
        )[0]
        self.assertEqual(train_fc.runtime_profile, "flash_chord")
        self.assertEqual(train_fc.image, "flash_chord:v3")

        # pilot & collect.*
        pilot = pilot_collection_stage(cfg)
        self.assertEqual(pilot.runtime_profile, "isaac_lab")
        self.assertEqual(pilot.image, "robotic-grounding:v3")
        self.assertEqual(
            pilot.resources, {"cpu": 16, "gpu": 1, "gpu_id": 1, "memory": "64Gi"}
        )
        collects = collect_stages(cfg)
        self.assertEqual(
            [s.needs for s in collects],
            [
                (),
                ("collect.plan",),
                ("collect.rollouts",),
                ("collect.select",),
                ("collect.replay",),
            ],
        )
        for stage in collects:
            self.assertEqual(stage.runtime_profile, "isaac_lab")
            self.assertEqual(stage.image, "robotic-grounding:v3")
            self.assertEqual(
                stage.resources, {"cpu": 16, "gpu": 1, "gpu_id": 1, "memory": "64Gi"}
            )

        # finetune.*
        finetunes = finetune_stages(cfg)
        for stage in finetunes:
            self.assertEqual(stage.runtime_profile, "groot")
            self.assertEqual(stage.image, "isaac-groot:v3")
            self.assertEqual(
                stage.resources,
                {
                    "cpu": 16,
                    "gpu": 1,
                    "gpu_id": 1,
                    "memory": "64Gi",
                    "storage": "150Gi",
                },
            )

        # evaluate.*
        ckpt_dir = self.root / "eval_ckpt"
        ckpt_dir.mkdir()
        evals = evaluate_stages(cfg, checkpoint=ckpt_dir, episodes=2, num_envs=1)
        for stage in evals:
            self.assertEqual(stage.runtime_profile, "groot_eval")
            self.assertEqual(stage.image, "robotic-grounding:v3")
            self.assertEqual(
                stage.resources, {"cpu": 16, "gpu": 1, "gpu_id": 1, "memory": "64Gi"}
            )


if __name__ == "__main__":
    unittest.main()
