# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check that the FlashSAC package works without the optional training stack."""

import subprocess
import sys


def test_package_import_does_not_eagerly_load_learner_frameworks():
    source = """
import sys
import flash_chord.training.flash_sac
assert "jax" not in sys.modules
assert "flax" not in sys.modules
assert "optax" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", source], check=True)
