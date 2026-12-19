# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the public recipes at the boundary between scene construction and training."""

import pytest
from omegaconf import MissingMandatoryValue

from flash_chord.configuration import compose_config, instantiate_typed
from flash_chord.training.flash_sac.config import TrainingConfig as FlashSACTrainingConfig
from flash_chord.training.ppo.config import TrainingConfig as PPOTrainingConfig


@pytest.mark.parametrize(
    ("experiment", "training_type"),
    [
        ("sharpa_ppo", PPOTrainingConfig),
        ("g1_recon_body_ppo", PPOTrainingConfig),
        ("sharpa_flash_sac", FlashSACTrainingConfig),
        ("dexmate_sharpa_flash_sac", FlashSACTrainingConfig),
        ("g1_recon_body_flash_sac", FlashSACTrainingConfig),
    ],
)
def test_recipe_aligns_training_and_scene_batch_sizes(experiment, training_type):
    path = "/data/sequence_id=clip/robot_name=robot/data.parquet"
    root = "train" if training_type is PPOTrainingConfig else "train_flash_sac"
    config = compose_config(root, [f"experiment={experiment}", f"task.parquet='{path}'"])
    training = instantiate_typed(config.training, training_type)
    assert config.task.parquet == path
    assert training.world_count == config.scene.world_count
    if training_type is FlashSACTrainingConfig:
        assert training.collection_count * config.scene.world_count == training.total_environment_steps
        if training.curriculum is not None:
            assert training.curriculum.stage_at(training.total_environment_steps - 1) is not None
    else:
        assert (config.scene.world_count * training.rollout_steps) % training.ppo.mini_batches == 0


def test_task_parquet_is_required_in_the_release_config():
    config = compose_config("train_flash_sac", ["experiment=sharpa_flash_sac"])
    with pytest.raises(MissingMandatoryValue):
        _ = config.task.parquet
