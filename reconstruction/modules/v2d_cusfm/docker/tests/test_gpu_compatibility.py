# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from v2d_cusfm.docker import gpu_compatibility as compatibility


def test_preflight_uses_only_requested_devices(tmp_path, monkeypatch, capsys):
    smi = tmp_path / "nvidia-smi"
    smi.write_text("#!/bin/sh\necho '0, 12.0, Blackwell'\necho '1, 8.6, A6000'\n")
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))

    assert compatibility.main(["--gpu-id", "1"]) == 0
    assert "A6000" in capsys.readouterr().out
    assert compatibility.main([]) != 0
    assert "Blackwell" in capsys.readouterr().err
    assert compatibility.main(["--gpu-id", "2"]) != 0


def test_preflight_cannot_confirm_compatibility_without_a_working_driver(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    assert compatibility.main([]) != 0
    smi = tmp_path / "nvidia-smi"
    smi.write_text("#!/bin/sh\necho '0, N/A, device'\n")
    smi.chmod(0o755)
    assert compatibility.main([]) != 0
