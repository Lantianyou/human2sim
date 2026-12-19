# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for inference-only source-policy adapters."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from groot_finetune.source_policy import OnnxSourcePolicy


def test_dynamic_expert_returns_each_policy_action_in_input_order():
    # The released expert only covers fixed-batch inference.
    session = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="obs", shape=("batch", 4))],
        get_outputs=lambda: [
            SimpleNamespace(name="value"),
            SimpleNamespace(name="actions"),
        ],
        run=lambda names, feed: [
            feed["obs"][:, :2] * 2 if names == ["actions"] else np.zeros((2, 1))
        ],
    )
    policy = OnnxSourcePolicy(session, device="cpu")
    batch = torch.arange(8, dtype=torch.float64).reshape(2, 4)
    torch.testing.assert_close(policy(batch), torch.tensor([[0.0, 2.0], [8.0, 10.0]]))
    with pytest.raises(KeyError):
        policy({"critic": batch})
    with pytest.raises(ValueError):
        policy(batch[:, :3])
