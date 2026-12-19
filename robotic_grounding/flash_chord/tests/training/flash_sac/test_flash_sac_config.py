# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the optimizer clock and cross-component constraints for FlashSAC."""

import math
from dataclasses import replace

import pytest

from flash_chord.training.flash_sac.config import (
    ExplorationConfig,
    NetworkConfig,
    OptimizationConfig,
    ReplayConfig,
    TrainingConfig,
)


def test_entropy_target_is_derived_from_action_dimension_and_sigma():
    config = ExplorationConfig(target_sigma=0.15)
    action_dim = 56

    expected = 0.5 * action_dim * math.log(2.0 * math.pi * math.e * 0.15**2)
    assert config.target_entropy(action_dim) == pytest.approx(expected)
    assert config.target_entropy(action_dim, 2.0) == pytest.approx(expected + action_dim * math.log(2.0))

    with pytest.raises(ValueError, match="action_dim must be positive"):
        config.target_entropy(0)
    with pytest.raises(ValueError, match="action_scale"):
        config.target_entropy(action_dim, 0.0)


@pytest.mark.parametrize("multiplier", [0.1, 2.0])
def test_residual_mean_learning_rate_multiplier_requires_residual_actor_head(multiplier):
    optimization = OptimizationConfig(residual_mean_learning_rate_multiplier=multiplier)

    with pytest.raises(ValueError, match="requires network.actor_head_mode='residual'"):
        TrainingConfig(optimization=optimization)

    config = TrainingConfig(
        network=NetworkConfig(actor_head_mode="residual"),
        optimization=optimization,
    )
    assert config.optimization.residual_mean_learning_rate_multiplier == multiplier


def test_vectorized_run_counts_only_whole_updates_and_can_override_schedule():
    run = TrainingConfig(
        world_count=4,
        total_environment_steps=44,
        updates_per_collection=1.5,
        replay=ReplayConfig(capacity=32, minimum_size=16, batch_size=8),
        optimization=OptimizationConfig(warmup_fraction=0.1, decay_fraction=0.9),
    )
    assert run.collection_count == 11
    assert run.total_optimizer_updates == 16
    assert run.schedule_steps == (1, 14)
    fixed = replace(run, optimization=replace(run.optimization, learning_rate_schedule_updates=100))
    assert fixed.total_optimizer_updates == run.total_optimizer_updates
    assert fixed.schedule_steps == (10, 90)
    with pytest.raises(ValueError, match="replay minimum"):
        replace(run, total_environment_steps=12)
    with pytest.raises(ValueError, match="divisible"):
        replace(run, total_environment_steps=43)
    with pytest.raises(ValueError, match="replay capacity"):
        replace(run, world_count=44)
