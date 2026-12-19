import pytest
from v2d.mv.calibration.lib import calibrate_extrinsics as calibration


def test_marker_setup_overrides_only_integrated_calibration_fields():
    cfg = calibration.load_calibration_config(
        calibration_setup="stereo4_6x10_100mm_marker",
    )

    assert cfg.calibration_setup == "stereo4_6x10_100mm_marker"
    assert cfg.rig_name == "stereo-4"
    assert list(cfg.calibration_order) == [0, 4, 2, 6]
    assert list(cfg.board_size) == [6, 10]
    assert cfg.square_size == 0.1
    assert cfg.use_marker_chessboard is True
    assert dict(cfg.correction_focal) == {}
    assert cfg.input_suffix == ""


@pytest.mark.parametrize(
    "setup_name",
    ["stereo4_6x10_100mm_marker", "stereo4_6x10_22p58mm_marker"],
)
def test_stereo4_setups_leave_focal_correction_to_preprocessing(setup_name):
    cfg = calibration.load_calibration_config(calibration_setup=setup_name)

    assert dict(cfg.correction_focal) == {}


def test_override_selects_setup_and_independently_sets_input_suffix(tmp_path):
    override_path = tmp_path / "calibration_config.yaml"
    override_path.write_text(
        "calibration_setup: stereo4_6x10_100mm_marker\n"
        'input_suffix: ".h5"\n',
        encoding="utf-8",
    )

    cfg = calibration.load_calibration_config(config_path=override_path)

    assert cfg.calibration_setup == "stereo4_6x10_100mm_marker"
    assert cfg.use_marker_chessboard is True
    assert cfg.input_suffix == ".h5"


def test_explicit_setup_takes_precedence_over_override_selector(tmp_path):
    override_path = tmp_path / "calibration_config.yaml"
    override_path.write_text(
        "calibration_setup: missing_setup\n"
        'input_suffix: ".h5"\n',
        encoding="utf-8",
    )

    cfg = calibration.load_calibration_config(
        config_path=override_path,
        calibration_setup="stereo4_6x10_100mm_marker",
    )

    assert cfg.calibration_setup == "stereo4_6x10_100mm_marker"
    assert cfg.use_marker_chessboard is True
    assert cfg.input_suffix == ".h5"


@pytest.mark.parametrize(
    "setup_name",
    ["../outside", "name.yaml", "missing_setup", 123],
)
def test_invalid_or_unknown_setup_is_rejected(setup_name):
    with pytest.raises(ValueError, match="calibration setup"):
        calibration.load_calibration_config(calibration_setup=setup_name)
