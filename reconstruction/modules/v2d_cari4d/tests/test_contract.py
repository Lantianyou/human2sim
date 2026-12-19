# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-safe source contracts; run the full suite with v2d.cari4d.docker.run_tests."""

import ast
import subprocess
import sys
from pathlib import Path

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


def test_foundationpose_debug_directory_defaults_to_output_tree(tmp_path):
    path = MODULE / "lib/cari4d/prep/run_foundationpose_mhr_export.py"
    resolver = _function(path, "_resolve_foundationpose_debug_dir")
    namespace = {"Path": Path}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[resolver], type_ignores=[])), str(path), "exec"), namespace)
    out_file = tmp_path / "foundationpose" / "sequence.pkl"
    assert namespace["_resolve_foundationpose_debug_dir"](out_file, None) == out_file.parent / "debug"
    assert namespace["_resolve_foundationpose_debug_dir"](out_file, tmp_path / "explicit") == tmp_path / "explicit"


def test_mask_packer_host_wrapper_exposes_every_parameter():
    library = _function(MODULE / "lib/pack_masks.py", "masks_pack_cari4d_h5")
    docker = _function(MODULE / "docker/run_pack_masks.py", "run_pack_masks")
    library_names = [value.arg for value in library.args.args + library.args.kwonlyargs]
    docker_names = [value.arg for value in docker.args.args + docker.args.kwonlyargs]
    assert docker_names == library_names + ["dev"]
    assert {key: value for key, value in _parameter_defaults(docker).items() if key != "dev"} == _parameter_defaults(library)


def test_exact_checkpoint_identity_is_pinned():
    source = (MODULE / "lib/download_weights.py").read_text()
    assert 'CARI4D_RUN_ID = "2026-08-25-09-35-57"' in source
    assert 'CARI4D_REVISION = "1f7287ac6fd5f72c30ce2222fb345a3e7d779fc9"' in source
    assert 'CARI4D_CHECKPOINT_SHA256 = "78ff5cb874dd012a272382e3f2d8bc11226d5b7d0ecc739a60fbb4a97a5a5ba3"' in source
    assert 'MOGE2_REVISION = "b135031bae30b5ac2ae141a0e68717795ce38340"' in source
    assert 'SAM3D_REVISION = "11aaa346c7204874a1cbafe3d39a979080b2c55a"' in source


def test_container_dependency_revisions_are_pinned():
    dockerfile = (MODULE / "docker/Dockerfile").read_text()
    constraints = (MODULE / "lib/pip-constraints.txt").read_text().splitlines()
    moge_project = (MODULE.parent / "v2d_moge/lib/pyproject.toml").read_text()
    assert "ENV PIP_CONSTRAINT=/workspace/v2d_cari4d/lib/pip-constraints.txt" in dockerfile
    assert constraints == ["numpy==1.26.3", "torch==2.5.1", "torchvision==0.20.1"]
    assert '"moge @ git+https://github.com/microsoft/MoGe.git@925b8ed835a7a9cdb7578ba15c658a0afc969030"' in moge_project


def test_host_contract_imports_without_container_dependencies():
    script = """
import importlib.abc
import runpy
import sys

class HostOnlyImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"h5py", "numpy", "torch", "cv2"}:
            raise ModuleNotFoundError(f"Container dependency imported by host contract: {fullname}")

sys.meta_path.insert(0, HostOnlyImports())
sys.path.insert(0, sys.argv[1])
runpy.run_module("tests.test_contract", run_name="host_contract_import_check")
"""
    result = subprocess.run([sys.executable, "-I", "-c", script, str(MODULE)], capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def test_pipeline_decoders_use_configured_mhr_asset_root():
    expected = 'MHRLayer.from_mhr_assets(mhr_assets_root=os.environ.get("MHR_ASSETS_ROOT")'
    assert expected in (MODULE / "lib/cari4d/prep/align_depth_to_mhr_wild.py").read_text()
    assert expected in (MODULE / "lib/cari4d/tools/run_mhr_wild_inference.py").read_text()
