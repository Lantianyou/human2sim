import sys
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

LIB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LIB_DIR))

try:
    import mv_render_hoi_overlay
except ImportError as exc:
    pytest.skip(f"mv_render_hoi_overlay dependencies unavailable: {exc}", allow_module_level=True)


class FakeSource:
    n_frames = 2
    image_size = (64, 64)

    def __init__(self):
        self.closed = False

    def iter_frames(self):
        yield np.zeros((64, 64, 3), dtype=np.uint8)
        yield np.ones((64, 64, 3), dtype=np.uint8) * 20

    def close(self):
        self.closed = True


class FakeFrameSource:
    source = FakeSource()

    @classmethod
    def from_path(cls, path):
        return cls.source


class FakeWriter:
    def __init__(self):
        self.frames = []
        self.closed = False

    def write_frame(self, frame):
        self.frames.append(frame)

    def close(self):
        self.closed = True


class FakeRenderer:
    instances: ClassVar[list] = []

    def __init__(self, image_size):
        self.image_size = image_size
        self.added_meshes = []
        self.pose_updates = []
        self.render_meshes = []
        FakeRenderer.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def add_persistent_mesh(self, mesh, pose=None):
        self.added_meshes.append((mesh, None if pose is None else pose.copy()))
        return 1

    def set_persistent_mesh_pose(self, handle, pose):
        self.pose_updates.append((handle, pose.copy()))

    def render_overlay(self, meshes, K, T, image):
        self.render_meshes.append(meshes)
        return np.zeros_like(image, dtype=np.float32)


class ObjectMeshThatMustNotBeCopied:
    def copy(self):
        raise AssertionError("object mesh should be persistent, not copied per frame")


def test_render_hoi_overlay_uses_persistent_object_mesh(monkeypatch, tmp_path):
    writer = FakeWriter()
    FakeFrameSource.source = FakeSource()
    FakeRenderer.instances = []
    monkeypatch.setattr(mv_render_hoi_overlay, "FrameSource", FakeFrameSource)
    monkeypatch.setattr(mv_render_hoi_overlay, "Renderer", FakeRenderer)
    monkeypatch.setattr(mv_render_hoi_overlay, "get_video_writer", lambda *args, **kwargs: writer)

    object_poses = np.stack([np.eye(4), np.eye(4)])
    object_poses[1, 0, 3] = 3.0

    mv_render_hoi_overlay.render_hoi_overlay(
        rgb_path=tmp_path / "rgb.h5",
        output_path=tmp_path / "front_hoi_overlay.mp4",
        object_mesh=ObjectMeshThatMustNotBeCopied(),
        object_poses=object_poses,
        human_vertices=np.zeros((2, 4, 3), dtype=np.float32),
        human_faces=np.array([[0, 1, 2]], dtype=np.int64),
        cam_intrinsics=np.eye(3),
        cam_extrinsics=np.eye(4),
    )

    renderer = FakeRenderer.instances[0]
    assert len(renderer.added_meshes) == 1
    assert np.array_equal(renderer.added_meshes[0][1], object_poses[0])
    assert [handle for handle, _ in renderer.pose_updates] == [1, 1]
    assert np.array_equal(renderer.pose_updates[0][1], object_poses[0])
    assert np.array_equal(renderer.pose_updates[1][1], object_poses[1])
    assert [len(meshes) for meshes in renderer.render_meshes] == [1, 1]
    assert len(writer.frames) == 2
    assert all(frame.dtype == np.uint8 for frame in writer.frames)
    assert writer.closed
    assert FakeFrameSource.source.closed


def test_render_hoi_overlay_converts_to_uint8_before_annotation(monkeypatch, tmp_path):
    writer = FakeWriter()
    FakeFrameSource.source = FakeSource()
    FakeRenderer.instances = []
    monkeypatch.setattr(mv_render_hoi_overlay, "FrameSource", FakeFrameSource)
    monkeypatch.setattr(mv_render_hoi_overlay, "Renderer", FakeRenderer)
    monkeypatch.setattr(mv_render_hoi_overlay, "get_video_writer", lambda *args, **kwargs: writer)

    put_text = mv_render_hoi_overlay.cv2.putText

    def assert_uint8_image(image, *args, **kwargs):
        assert image.dtype == np.uint8
        return put_text(image, *args, **kwargs)

    monkeypatch.setattr(mv_render_hoi_overlay.cv2, "putText", assert_uint8_image)

    mv_render_hoi_overlay.render_hoi_overlay(
        rgb_path=tmp_path / "rgb.h5",
        output_path=tmp_path / "front_hoi_overlay.mp4",
        object_mesh=ObjectMeshThatMustNotBeCopied(),
        object_poses=np.stack([np.eye(4), np.eye(4)]),
        cam_intrinsics=np.eye(3),
        cam_extrinsics=np.eye(4),
    )

    assert all(frame.dtype == np.uint8 for frame in writer.frames)


def test_render_hoi_overlay_object_only_uses_empty_transient_meshes(monkeypatch, tmp_path):
    writer = FakeWriter()
    FakeFrameSource.source = FakeSource()
    FakeRenderer.instances = []
    monkeypatch.setattr(mv_render_hoi_overlay, "FrameSource", FakeFrameSource)
    monkeypatch.setattr(mv_render_hoi_overlay, "Renderer", FakeRenderer)
    monkeypatch.setattr(mv_render_hoi_overlay, "get_video_writer", lambda *args, **kwargs: writer)

    object_poses = np.stack([np.eye(4), np.eye(4)])
    object_poses[1, 0, 3] = 3.0

    mv_render_hoi_overlay.render_hoi_overlay(
        rgb_path=tmp_path / "rgb.h5",
        output_path=tmp_path / "front_hoi_overlay.mp4",
        object_mesh=ObjectMeshThatMustNotBeCopied(),
        object_poses=object_poses,
        cam_intrinsics=np.eye(3),
        cam_extrinsics=np.eye(4),
    )

    renderer = FakeRenderer.instances[0]
    assert len(renderer.added_meshes) == 1
    assert [handle for handle, _ in renderer.pose_updates] == [1, 1]
    assert [len(meshes) for meshes in renderer.render_meshes] == [0, 0]
    assert len(writer.frames) == 2
    assert writer.closed


def test_render_hoi_overlay_human_only_skips_persistent_object(monkeypatch, tmp_path):
    writer = FakeWriter()
    FakeFrameSource.source = FakeSource()
    FakeRenderer.instances = []
    monkeypatch.setattr(mv_render_hoi_overlay, "FrameSource", FakeFrameSource)
    monkeypatch.setattr(mv_render_hoi_overlay, "Renderer", FakeRenderer)
    monkeypatch.setattr(mv_render_hoi_overlay, "get_video_writer", lambda *args, **kwargs: writer)

    mv_render_hoi_overlay.render_hoi_overlay(
        rgb_path=tmp_path / "rgb.h5",
        output_path=tmp_path / "front_hoi_overlay.mp4",
        human_vertices=np.zeros((2, 4, 3), dtype=np.float32),
        human_faces=np.array([[0, 1, 2]], dtype=np.int64),
        cam_intrinsics=np.eye(3),
        cam_extrinsics=np.eye(4),
    )

    renderer = FakeRenderer.instances[0]
    assert renderer.added_meshes == []
    assert renderer.pose_updates == []
    assert [len(meshes) for meshes in renderer.render_meshes] == [1, 1]
    assert len(writer.frames) == 2
    assert writer.closed


def test_render_hoi_overlay_requires_at_least_one_mesh_source(tmp_path):
    with pytest.raises(ValueError, match="at least one mesh source"):
        mv_render_hoi_overlay.render_hoi_overlay(
            rgb_path=tmp_path / "rgb.h5",
            output_path=tmp_path / "front_hoi_overlay.mp4",
            cam_intrinsics=np.eye(3),
            cam_extrinsics=np.eye(4),
        )


def test_render_hoi_overlay_requires_complete_object_pair(tmp_path):
    with pytest.raises(ValueError, match="object_mesh and object_poses"):
        mv_render_hoi_overlay.render_hoi_overlay(
            rgb_path=tmp_path / "rgb.h5",
            output_path=tmp_path / "front_hoi_overlay.mp4",
            object_mesh=ObjectMeshThatMustNotBeCopied(),
            cam_intrinsics=np.eye(3),
            cam_extrinsics=np.eye(4),
        )

    with pytest.raises(ValueError, match="object_mesh and object_poses"):
        mv_render_hoi_overlay.render_hoi_overlay(
            rgb_path=tmp_path / "rgb.h5",
            output_path=tmp_path / "front_hoi_overlay.mp4",
            object_poses=np.stack([np.eye(4), np.eye(4)]),
            cam_intrinsics=np.eye(3),
            cam_extrinsics=np.eye(4),
        )


def test_parallel_camera_jobs_preserve_order(monkeypatch, tmp_path):
    submitted = []
    max_workers_seen = []

    def fake_worker(job):
        submitted.append(job.cam_name)
        return mv_render_hoi_overlay.CameraRenderResult(
            cam_name=job.cam_name,
            output_path=job.output_path,
            timings={},
        )

    class FakeExecutor:
        def __init__(self, max_workers):
            max_workers_seen.append(max_workers)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def map(self, fn, jobs, chunksize=1):
            assert chunksize == 1
            return [fn(job) for job in jobs]

    monkeypatch.setattr(mv_render_hoi_overlay, "_render_camera_overlay_worker", fake_worker)
    monkeypatch.setattr(mv_render_hoi_overlay, "ProcessPoolExecutor", FakeExecutor)

    jobs = [
        mv_render_hoi_overlay.CameraRenderJob(
            cam_name=f"cam_{idx}",
            rgb_path=tmp_path / f"cam_{idx}.h5",
            output_path=tmp_path / f"cam_{idx}_hoi_overlay.mp4",
            object_mesh_path=tmp_path / "object.glb",
            object_pose_path=tmp_path / "poses.npy",
            mhr_mesh_mv_path=tmp_path / "mhr_mesh_mv.pt",
            cam_intrinsics=np.eye(3),
            cam_extrinsics=np.eye(4),
        )
        for idx in range(4)
    ]

    results = mv_render_hoi_overlay._run_camera_render_jobs(jobs, render_workers=4)

    assert max_workers_seen == [4]
    assert submitted == ["cam_0", "cam_1", "cam_2", "cam_3"]
    assert [result.cam_name for result in results] == submitted
