# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Package-boundary and upstream source-attribution tests for native FlashSAC."""

import subprocess
import sys
from importlib import resources


def test_package_notice_matches_upstream_source():
    from flash_chord.training import flash_sac

    notice = resources.files(flash_sac).joinpath("NOTICE").read_text()
    assert flash_sac.UPSTREAM_REPOSITORY in notice
    assert f"commit {flash_sac.UPSTREAM_COMMIT}" in notice
    assert "MIT License" in notice
    assert "Copyright (c) 2026 Holiday Robotics" in notice


def test_package_import_does_not_eagerly_load_learner_frameworks():
    source = """
import sys
import flash_chord.training.flash_sac
assert "jax" not in sys.modules
assert "flax" not in sys.modules
assert "optax" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", source], check=True)
