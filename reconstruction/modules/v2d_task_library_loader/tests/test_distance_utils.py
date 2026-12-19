"""Run with python -m v2d.task_library_loader.tests.test_distance_utils."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from v2d.task_library_loader.lib.distance_utils import (
    compute_tips_distance,
    load_object_mesh,
)


def test_load_object_mesh() -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "triangle.obj"
        path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
        vertices, faces = load_object_mesh(str(path))

    assert vertices.dtype == torch.float32
    assert faces.dtype == torch.int64
    assert faces.shape == (1, 3)
    torch.testing.assert_close(
        vertices[faces[0]], torch.tensor([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    )


def test_distances_follow_transformed_surface_in_finger_order() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    joints = torch.zeros(21, 3, device=device)
    joints[[4, 8, 12, 16, 20], 1] = torch.tensor(
        [0.25, 0.5, 0.75, 1.0, 1.25], device=device
    )

    # Rotating 90 degrees about Z then translating puts the triangle at y=2.
    # Every possible sample lies within 1 cm of (0, 2, 0).
    vertices = torch.tensor([[1, -0.01, 0], [1, 0.01, 0], [1, 0, 0.01]])
    faces = torch.tensor([[0, 1, 2]])
    rotation = torch.tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=torch.float32)
    translation = torch.tensor([0.0, 1.0, 0.0])

    distances = compute_tips_distance(joints, vertices, faces, rotation, translation)
    expected = torch.tensor([1.75, 1.5, 1.25, 1.0, 0.75], device=device)
    torch.testing.assert_close(distances, expected, atol=1e-4, rtol=0)


if __name__ == "__main__":
    test_load_object_mesh()
    test_distances_follow_transformed_surface_in_finger_order()
