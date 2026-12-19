import ast
import json

import yaml
from v2d.cari4d.lib.run_training import (
    DEFAULT_CONFIG,
    SOURCE_ROOT,
    build_training_command,
)


def test_training_entrypoints_can_resolve_local_imports():
    # Check direct project imports without loading the GPU training stack.
    pending = [
        SOURCE_ROOT / "learning/training/trainer.py",
        SOURCE_ROOT / "learning/datasets/mhr_video_data.py",
        SOURCE_ROOT / "learning/datasets/video_data.py",
        SOURCE_ROOT / "scripts/build_mhr_dataset_index.py",
    ]
    visited = set()
    while pending:
        path = pending.pop()
        if path in visited:
            continue
        visited.add(path)
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                if name.split(".")[0] not in {"learning", "lib_mhr", "prep", "tools", "render_h5_codec"}:
                    continue
                module = SOURCE_ROOT.joinpath(*name.split("."))
                source = module / "__init__.py" if module.is_dir() else module.with_suffix(".py")
                assert source.is_file(), f"{path.name} imports missing module {name}"
                pending.append(source)


def test_default_training_config_matches_released_data():
    config = yaml.safe_load(DEFAULT_CONFIG.read_text())
    assert config["mhr_xyz_anchor_type"] == "root_joint_1"
    assert config["mhr_spatial_normalization_type"] == "human_height_2m"
    assert config["mhr_required_contact_revision"] == "mhr-hand-surface-contact-v1"
    assert config["mhr_min_canonical_object_nonempty_frame_fraction"] == 0.10
    split = json.loads((SOURCE_ROOT / config["split_file"]).read_text())
    assert len(split["train"]) == len(set(split["train"])) == config["expected_train_sequence_count"] == 2126
    excluded = {"2026-05-06_10-26-25_hatchet_rotate_08", "2026-04-04_13-15-04_potato_light_rotate_03", "2026-04-24_14-54-16_basketball_ball_pass_ankles_09"}
    assert excluded.isdisjoint(split["train"])
    assert len(json.loads((SOURCE_ROOT / config["val_split_file"]).read_text())["test"]) == 79


def test_training_launcher_builds_an_accelerate_command(tmp_path):
    config = tmp_path / "config.yml"
    config.write_text("body_model: mhr\n")
    command = build_training_command(config, 8, "2026-08-18-20-00-00", "2026-08-18-20-00-00", ("no_wandb=true",))
    assert command[1:5] == ["-m", "accelerate.commands.launch", "--num_processes", "8"]
    assert command[-4:] == [f"config={config.resolve()}", "exp_name=2026-08-18-20-00-00", "run_id=2026-08-18-20-00-00", "no_wandb=true"]
