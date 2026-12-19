# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check target selection in multi-object scenes."""

import pytest

from groot_finetune.task_profile import TargetObject


def test_target_selector_is_strict() -> None:
    assert TargetObject("primary").resolve(("box", "tray")) == 0
    assert TargetObject("name", "tray").resolve(("box", "tray")) == 1
    with pytest.raises(ValueError, match="not present"):
        TargetObject("name", "missing").resolve(("box",))
