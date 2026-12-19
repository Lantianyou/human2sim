import sys
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

LIB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LIB_DIR))

import mv_eval_silhouette_mask as sm


class FakeFrameSource:
    n_frames = 2
    image_size = (8, 8)
    mask = np.ones((8, 8), dtype=np.uint8) * 255

    def __init__(self, path):
        self.path = path
        self.closed = False

    @classmethod
    def from_path(cls, path):
        return cls(path)

    def __getitem__(self, idx):
        return self.mask.copy()

    def close(self):
        self.closed = True


class FakeRenderer:
    instances: ClassVar[list] = []

    def __init__(self, image_size):
        self.image_size = image_size
        self.add_calls = []
        self.pose_updates = []
        self.render_depth_meshes = []
        FakeRenderer.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def add_persistent_mesh(self, mesh, pose=None):
        self.add_calls.append((mesh, pose.copy()))
        return 11

    def set_persistent_mesh_pose(self, handle, pose):
        self.pose_updates.append((handle, pose.copy()))

    def render_depth(self, meshes, K, T):
        self.render_depth_meshes.append(list(meshes))
        return np.ones(self.image_size[::-1], dtype=np.float32)


def _patch_runtime(monkeypatch):
    FakeRenderer.instances = []
    monkeypatch.setattr(sm, "FrameSource", FakeFrameSource)
    monkeypatch.setattr(sm, "Renderer", FakeRenderer)


def _verts():
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def _faces():
    return np.array(
        [
            [0, 1, 2],
            [0, 1, 3],
            [0, 2, 3],
            [1, 2, 3],
        ],
        dtype=np.int64,
    )


def test_bbox_component_filter_removes_tiny_component_relative_to_largest():
    mask = np.zeros((140, 140), dtype=np.uint8)
    mask[10:110, 10:110] = 255
    mask[130, 130:137] = 255

    filtered, stats = sm.filter_mask_components_for_bbox(
        mask,
        3,
        min_component_fraction_of_largest=0.001,
    )

    assert sm.mask_to_bbox(filtered) == (10, 10, 110, 110)
    assert stats["largest_sam2_bbox_component_pixels"] == 10_000
    assert stats["effective_min_sam2_bbox_component_pixels"] == 10
    assert stats["removed_sam2_bbox_component_count"] == 1
    assert stats["removed_sam2_bbox_component_pixels"] == 7


def test_bbox_component_filter_uses_eight_connectivity():
    mask = np.zeros((6, 6), dtype=np.uint8)
    mask[1, 1] = mask[2, 2] = mask[3, 3] = 255

    filtered, stats = sm.filter_mask_components_for_bbox(mask, 3)

    assert np.array_equal(filtered, mask > 0)
    assert stats["sam2_bbox_component_count"] == 1
    assert stats["filtered_sam2_bbox_component_count"] == 1


def test_bbox_filter_does_not_change_residual_metrics_or_source_mask():
    sam2 = np.zeros((12, 12), dtype=np.uint8)
    sam2[3:7, 3:7] = 255
    sam2[0, 11] = 255
    original = sam2.copy()
    rendered = np.zeros((12, 12), dtype=bool)
    rendered[3:7, 3:7] = True

    unfiltered = sm.compute_silhouette_mask_frame_metrics(
        sam2, rendered, min_bbox_component_pixels=1
    )
    filtered = sm.compute_silhouette_mask_frame_metrics(
        sam2, rendered, min_bbox_component_pixels=3
    )

    assert np.array_equal(sam2, original)
    for key in (
        "unexplained_sam2_pixels",
        "unexplained_sam2_eroded_pixels",
        "unexplained_sam2_ratio",
        "over_render_pixels",
        "over_render_eroded_pixels",
        "over_render_ratio",
    ):
        assert filtered[key] == unfiltered[key]


def test_all_bbox_components_filtered_is_bad_but_eligible():
    sam2 = np.zeros((15, 15), dtype=np.uint8)
    for y, x in ((1, 1), (1, 6), (1, 11), (6, 1), (6, 6)):
        sam2[y, x : x + 2] = 255
    rendered = np.ones((15, 15), dtype=bool)

    result = sm.compute_silhouette_mask_frame_metrics(
        sam2,
        rendered,
        min_mask_pixels=10,
        min_bbox_component_pixels=3,
    )

    assert result["skipped"] is False
    assert result["filtered_sam2_bbox"] is None
    assert result["filtered_sam2_bbox_in_padded_render_bbox_ratio"] == 0.0
    assert result["removed_sam2_bbox_component_pixels"] == 10


def test_missing_render_bbox_is_a_containment_failure():
    sam2 = np.zeros((12, 12), dtype=np.uint8)
    sam2[3:7, 3:7] = 255

    result = sm.compute_silhouette_mask_frame_metrics(
        sam2,
        np.zeros((12, 12), dtype=bool),
        min_bbox_component_pixels=3,
        render_bbox_padding_pixels=8,
    )

    assert result["padded_render_bbox"] is None
    assert result["filtered_sam2_bbox_in_padded_render_bbox_ratio"] == 0.0


def test_frame_metric_erodes_one_pixel_sam2_residual_strip():
    sam2 = np.zeros((10, 10), dtype=np.uint8)
    sam2[2:8, 2:8] = 255
    rendered = np.zeros((10, 10), dtype=bool)
    rendered[2:8, 3:8] = True

    result = sm.compute_silhouette_mask_frame_metrics(sam2, rendered)

    assert result["unexplained_sam2_pixels"] == 6
    assert result["unexplained_sam2_eroded_pixels"] == 0
    assert result["unexplained_sam2_ratio"] == 0.0


def test_frame_metric_skips_tiny_sam2_mask():
    sam2 = np.zeros((5, 5), dtype=np.uint8)
    sam2[1, 1] = 255
    rendered = np.ones((5, 5), dtype=bool)

    result = sm.compute_silhouette_mask_frame_metrics(
        sam2,
        rendered,
        min_mask_pixels=10,
    )

    assert result["skipped"] is True
    assert result["reason"] == "sam2_mask_pixels<10"
    assert result["sam2_bbox_in_render_bbox_ratio"] is None
    assert result["filtered_sam2_bbox_in_padded_render_bbox_ratio"] is None


def test_frame_metric_reports_over_render_separately():
    sam2 = np.zeros((12, 12), dtype=np.uint8)
    sam2[4:8, 4:8] = 255
    rendered = np.ones((12, 12), dtype=bool)

    result = sm.compute_silhouette_mask_frame_metrics(sam2, rendered)

    assert result["unexplained_sam2_ratio"] == 0.0
    assert result["over_render_eroded_pixels"] > 0
    assert result["over_render_ratio"] > 0


def test_one_camera_can_fail_the_sequence_even_when_the_global_bad_fraction_passes():
    # A two-pixel speck must not veto an aligned frame. A displaced object must.
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[2:12, 2:12] = 255
    rendered = mask.astype(bool)
    mask[30, :2] = 255
    displaced = np.roll(rendered, 16, axis=1)

    def camera(name, bad_frames):
        frames = [
            sm.compute_silhouette_mask_frame_metrics(
                mask, displaced if frame in bad_frames else rendered,
                frame_idx=frame, min_bbox_component_pixels=3,
            )
            for frame in range(20)
        ]
        return sm.SilhouetteMaskCameraResult(cam_name=name, metrics={}, frame_metrics=frames, timings={})

    def evaluate(bad_frames):
        return sm._build_object_alignment_quality_gate(
            [camera("front", bad_frames), camera("side", set())],
            min_bbox_containment=0.8, min_segment_pixels=10, min_bbox_component_pixels=3,
            render_bbox_padding_pixels=0, max_bad_frame_fraction=0.05,
        )

    assert evaluate({0})["status"] == "PASS"
    failed = evaluate({0, 10})
    assert failed["status"] == "FAIL"
    assert failed["failing_cameras"] == ["front"]
    assert failed["bad_camera_frames"] == 2
    assert failed["eligible_camera_frames"] == 40
    assert failed["per_camera"]["front"]["longest_bad_run"] == 1


def _alignment_metric(frame_idx, containment=None, unexplained_ratio=0.0):
    if containment is None:
        return {
            "frame_idx": frame_idx,
            "skipped": True,
            "reason": "sam2_mask_pixels<10",
            "sam2_mask_pixels": 9,
        }
    return {
        "frame_idx": frame_idx,
        "skipped": False,
        "sam2_mask_pixels": 10,
        "unexplained_sam2_ratio": unexplained_ratio,
        "sam2_bbox_in_render_bbox_ratio": containment,
        "filtered_sam2_bbox_in_padded_render_bbox_ratio": containment,
    }


def _alignment_result(cam_name, containments):
    frame_metrics = [
        _alignment_metric(frame_idx, containment)
        for frame_idx, containment in enumerate(containments)
    ]
    return sm.SilhouetteMaskCameraResult(
        cam_name=cam_name,
        metrics={},
        frame_metrics=frame_metrics,
        timings={},
    )


def test_object_alignment_minimum_pixel_boundary():
    sam2 = np.zeros((10, 10), dtype=np.uint8)
    sam2.reshape(-1)[:10] = 255
    rendered = sam2 > 127

    eligible = sm.compute_silhouette_mask_frame_metrics(
        sam2,
        rendered,
        min_mask_pixels=10,
    )
    sam2.reshape(-1)[9] = 0
    skipped = sm.compute_silhouette_mask_frame_metrics(
        sam2,
        rendered,
        min_mask_pixels=10,
    )

    assert eligible["skipped"] is False
    assert skipped["skipped"] is True


def test_object_alignment_good_and_ineligible_frames_break_bad_runs():
    summary = sm._summarize_object_alignment_camera(
        [
            *[_alignment_metric(frame_idx, 0.7) for frame_idx in range(4)],
            _alignment_metric(4, 0.8),
            *[_alignment_metric(frame_idx, 0.7) for frame_idx in range(5, 9)],
            _alignment_metric(9, None),
            *[_alignment_metric(frame_idx, 0.7) for frame_idx in range(10, 14)],
        ],
        min_bbox_containment=0.80,
    )

    assert summary["bad_frames"] == 12
    assert summary["longest_bad_run"] == 4
    assert [span["length"] for span in summary["bad_spans"]] == [4, 4, 4]


def test_object_alignment_gate_is_inconclusive_without_eligible_frames():
    gate = sm._build_object_alignment_quality_gate(
        [_alignment_result("front", [None, None])],
        min_bbox_containment=0.80,
        min_segment_pixels=10,
        min_bbox_component_pixels=3,
        render_bbox_padding_pixels=8,
        max_bad_frame_fraction=0.05,
    )

    assert gate["status"] == "INCONCLUSIVE"
    assert gate["eligible_camera_frames"] == 0
    assert gate["failing_cameras"] == []


def test_object_metrics_output_keeps_gate_and_per_frame_diagnostics(tmp_path):
    frame_metrics = [_alignment_metric(0, None)]
    result = sm.SilhouetteMaskCameraResult(
        cam_name="front",
        metrics=sm._summarize_frame_metrics(frame_metrics),
        frame_metrics=frame_metrics,
        timings={},
    )
    gate = sm._build_object_alignment_quality_gate(
        [result],
        min_bbox_containment=0.80,
        min_segment_pixels=10,
        min_bbox_component_pixels=3,
        render_bbox_padding_pixels=8,
        max_bad_frame_fraction=0.05,
    )

    metrics = sm._write_metrics(
        cam_names=["front"],
        results=[result],
        output_path=tmp_path / "silhouette_mask_metrics.json",
        debug=0,
        vis_dir=None,
        tile_shape=(1, 1),
        tile_image_size=None,
        object_quality_gate=gate,
    )

    assert metrics["quality_gate"]["status"] == "INCONCLUSIVE"
    assert metrics["frame_metrics"] == {"front": frame_metrics}


def test_rigid_object_path_uses_persistent_mesh_and_empty_dynamic_render(monkeypatch):
    _patch_runtime(monkeypatch)
    poses = np.stack([np.eye(4), np.eye(4)])
    job = sm.RigidSilhouetteMaskCameraJob(
        cam_name="front",
        cam_intrinsics=np.eye(3),
        cam_extrinsics=np.eye(4),
        mask_dir=Path("mask"),
        canonical_verts=_verts(),
        faces=_faces(),
        poses=poses,
        eval_image_size=None,
        erosion_kernel=3,
        erosion_iterations=1,
        min_mask_pixels=10,
        min_bbox_component_pixels=3,
        min_bbox_component_fraction_of_largest=0.001,
        render_bbox_padding_pixels=8,
        debug=0,
        vis_dir=None,
    )

    result = sm._eval_rigid_silhouette_mask_camera(job)

    renderer = FakeRenderer.instances[0]
    assert len(renderer.add_calls) == 1
    assert [handle for handle, _ in renderer.pose_updates] == [11, 11]
    assert renderer.render_depth_meshes == [[], []]
    assert result.metrics["frames_evaluated"] == 2
    assert result.metrics["median_unexplained_sam2_ratio"] == 0.0


def test_human_path_builds_per_frame_dynamic_mesh(monkeypatch):
    _patch_runtime(monkeypatch)
    mesh_verts = np.stack([_verts(), _verts()])
    job = sm.SilhouetteMaskCameraJob(
        cam_name="front",
        cam_intrinsics=np.eye(3),
        cam_extrinsics=np.eye(4),
        mask_dir=Path("mask"),
        faces=_faces(),
        mesh_verts=mesh_verts,
        eval_image_size=None,
        erosion_kernel=3,
        erosion_iterations=1,
        min_mask_pixels=10,
        debug=0,
        vis_dir=None,
    )

    result = sm._eval_silhouette_mask_camera(job)

    renderer = FakeRenderer.instances[0]
    assert renderer.add_calls == []
    assert [len(meshes) for meshes in renderer.render_depth_meshes] == [1, 1]
    assert result.metrics["frames_evaluated"] == 2


def test_frame_count_mismatch_raises_clear_error(monkeypatch):
    _patch_runtime(monkeypatch)
    monkeypatch.setattr(FakeFrameSource, "n_frames", 1)
    job = sm.SilhouetteMaskCameraJob(
        cam_name="front",
        cam_intrinsics=np.eye(3),
        cam_extrinsics=np.eye(4),
        mask_dir=Path("mask"),
        faces=_faces(),
        mesh_verts=np.stack([_verts(), _verts()]),
        eval_image_size=None,
        erosion_kernel=3,
        erosion_iterations=1,
        min_mask_pixels=10,
        debug=0,
        vis_dir=None,
    )

    with pytest.raises(ValueError, match="frame count mismatch"):
        sm._eval_silhouette_mask_camera(job)
