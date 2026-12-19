# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for asset path resolution."""

from flash_chord.assets.registry import resolve_asset_path, resolve_object_asset_specs


def test_resolve_prefers_materialized_reference_asset_tree(tmp_path):
    assets = tmp_path / "repo/robotic_grounding/assets"
    relative = "human_motion_data/ego_recon/processed/object.urdf"
    actual = assets / relative
    actual.parent.mkdir(parents=True)
    actual.write_text("<robot/>")
    reference = (
        assets / "human_motion_data/ego_recon/processed" / "sequence_id=clip/robot_name=vega_sharpa/data.parquet"
    )

    resolved = resolve_asset_path(
        f"/producer/video_to_data/robotic_grounding/assets/{relative}",
        reference_path=reference,
    )

    assert resolved == str(actual)


def test_resolve_v2d_articulated_object_layout_beside_reference(tmp_path):
    dataset = tmp_path / "assets/human_motion_data/synthbox"
    urdf = dataset / "object_assets/urdfs/synthbox/box.urdf"
    urdf.parent.mkdir(parents=True)
    urdf.write_text("<robot/>")
    reference = dataset / "synthbox_processed/sequence_id=clip/robot_name=sharpa_wave/data.parquet"

    assets = resolve_object_asset_specs(
        source_dataset="synthbox",
        object_name="box",
        body_names=["bottom", "top"],
        mesh_paths=[
            "object_assets/meshes/synthbox/box/bottom.obj",
            "object_assets/meshes/synthbox/box/top.obj",
        ],
        urdf_paths=[],
        num_articulations=1,
        reference_path=reference,
    )

    assert len(assets) == 1
    assert assets[0].urdf_path == str(urdf)
    assert [body.reference_name for body in assets[0].bodies] == ["bottom", "top"]
    assert assets[0].root_reference_name == "bottom"
    assert assets[0].articulations[0].simulation_joint_name == "rotation"
