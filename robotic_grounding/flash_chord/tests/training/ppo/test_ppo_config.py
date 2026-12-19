# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for reference-matched RL training configuration."""

from dataclasses import replace

import pytest

from flash_chord.training.ppo.config import TrainingConfig


def test_training_config_validates_batch_and_resume():
    with pytest.raises(ValueError, match="rollout batch"):
        TrainingConfig(world_count=3, rollout_steps=3)

    with pytest.raises(ValueError, match="resume requires"):
        TrainingConfig(resume=True)

    resumed = TrainingConfig(resume=True, checkpoint="checkpoint.safetensors")
    assert resumed.checkpoint == "checkpoint.safetensors"
    assert replace(resumed, resume=False).resume is False
