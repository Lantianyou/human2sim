from v2d_hoi_object_reconstruction.docker._pipeline_utils import _interleave_gpu_slots


def test_interleave_gpu_slots_handles_uneven_capacity():
    assert _interleave_gpu_slots([(0, 3), (1, 1)]) == [0, 1, 0, 0]
