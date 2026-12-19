import sys
from pathlib import Path

WORKFLOW_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKFLOW_DIR))

from orchestration import host


def test_default_environment_preserves_explicit_database_and_venv(monkeypatch, tmp_path):
    state = tmp_path / "state"
    production = tmp_path / "authoritative.db"
    test = tmp_path / "test.db"
    venv = tmp_path / "existing-venv"
    monkeypatch.setenv("MV_HOI_STATE_DIR", str(state))
    monkeypatch.setenv("MV_HOI_DB_PATH", str(production))
    monkeypatch.setenv("MV_HOI_TEST_DB_PATH", str(test))
    monkeypatch.setenv("MV_HOI_VENV", str(venv))

    text = host._default_env_text()

    assert f"export MV_HOI_DB_PATH={production}" in text
    assert f"export MV_HOI_TEST_DB_PATH={test}" in text
    assert f"export MV_HOI_VENV={venv}" in text
    assert str(state / "db" / "processing_v2.db") not in text
    assert "MV_HOI_VERIFY_PAYLOAD_HASHES=1" in text
    assert "MV_HOI_QC_QUERY_ENABLED=0" in text
    assert "KRATOS_DRS_ENV=$HOME/secrets/setup_kratos_drs_env.sh" in text
    assert "MV_HOI_QC_QUERY_POLL_INTERVAL_SECONDS=10" in text
    assert "MV_HOI_QC_QUERY_MAX_POLLS=60" in text


def test_cleanup_cron_is_separately_locked_and_uses_configured_bounds():
    text = (WORKFLOW_DIR / "orchestration" / "cleanup_cron.sh").read_text()

    assert "mv_hoi_cleanup.lock" in text
    assert "mv_hoi_campaign.lock" not in text
    assert "--configured-asynchronous --summary --apply" in text
    assert "MV_HOI_BACKLOG_CAMPAIGN" in text
