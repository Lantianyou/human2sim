# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-safe source contracts; run the full suite with v2d.cari4d.docker.run_tests."""

from ._contract_helpers import MODULE, _function, _parameter_defaults


def test_host_wrapper_exposes_every_pipeline_parameter():
    library = _function(MODULE / "lib/run_inference.py", "run_inference")
    docker = _function(MODULE / "docker/run_inference.py", "run_inference")
    library_names = [value.arg for value in library.args.args + library.args.kwonlyargs]
    docker_names = [value.arg for value in docker.args.args + docker.args.kwonlyargs]
    assert docker_names == library_names + ["dev"]
    library_defaults = _parameter_defaults(library)
    docker_defaults = _parameter_defaults(docker)
    assert {key: value for key, value in docker_defaults.items() if key != "dev"} == library_defaults


def test_mask_packer_host_wrapper_exposes_every_parameter():
    library = _function(MODULE / "lib/pack_masks.py", "masks_pack_cari4d_h5")
    docker = _function(MODULE / "docker/run_pack_masks.py", "run_pack_masks")
    library_names = [value.arg for value in library.args.args + library.args.kwonlyargs]
    docker_names = [value.arg for value in docker.args.args + docker.args.kwonlyargs]
    assert docker_names == library_names + ["dev"]
    assert {key: value for key, value in _parameter_defaults(docker).items() if key != "dev"} == _parameter_defaults(library)
