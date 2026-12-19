import json
import sqlite3
import sys
import types
from pathlib import Path

import pytest

WORKFLOW_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKFLOW_DIR))

from orchestration import db, query
from orchestration import export as mv_export


def _db_path(tmp_path: Path) -> str:
    path = str(tmp_path / "processing.db")
    db.init_db(path)
    db.insert_version("1.0.0", db_path=path)
    return path


def _workflow(
    sequence: str,
    workflow_name: str,
    status: str = "WAITING_QC",
    export_id: str | None = None,
) -> dict:
    return {
        "sequence_name": sequence,
        "dataset": "dataset_a",
        "pipeline_type": query.RECON_PIPELINE,
        "pipeline_version": "1.0.0",
        "workflow_name": workflow_name,
        "osmo_workflow_id": f"{workflow_name}-1",
        "osmo_export_workflow_id": export_id,
        "status": status,
        "details": "",
    }


def _insert_completed_reconstruction(
    db_path: str,
    *,
    sequence_name: str,
    workflow_name: str,
    qc_status: str = "PENDING",
    details: str = "workflow_completed",
) -> dict:
    """Create the normalized equivalent of a legacy completed recon row."""
    run = db.insert_workflow(
        sequence_name=sequence_name,
        dataset="dataset_a",
        pipeline_type=query.RECON_PIPELINE,
        pipeline_version="1.0.0",
        workflow_name=workflow_name,
        status="PASS",
        details=details,
        trigger="migration",
        db_path=db_path,
    )
    db.record_qc_review(
        run["stage_run_id"], qc_status, details=details, source="test",
        db_path=db_path,
    )
    return run


def _export_dataset_cfg(**export_overrides) -> dict:
    export_cfg = {
        "workflow_yaml": "osmo/mv_hoi_export.yaml",
        "batch_size": 30,
        "kratos_table": "catalog.schema.annotations",
    }
    export_cfg.update(export_overrides)
    return {
        "swift_base": "swift://host/AUTH/container/root",
        "pipelines": {
            query.RECON_PIPELINE: {
                "input_path": "data",
                "output_path": "data_output",
                "workflows": {
                    "reconstruction": {
                        "workflow_yaml": "osmo/mv_hoi_reconstruction.yaml",
                        "hitl_s3_base": "s3://bucket/path",
                    },
                },
            },
            "mv_hoi_export": {
                "input_path": "data_output",
                "work_output_path": "_export_work",
                "output_path": "data_export_2",
                "workflows": {"export": export_cfg},
            },
        },
        "osmo_pool": "pool",
    }


def _frozen_backlog_campaign(db_path: str) -> dict:
    campaign = db.create_campaign(
        name="backlog", campaign_type="BACKLOG_REPROCESSING",
        dataset="dataset_a", pipeline_version="1.0.0",
        output_uri="swift://host/AUTH/container/root/data_export_2",
        created_by="test", db_path=db_path,
    )
    return db.freeze_campaign(
        campaign["id"],
        inventory_uri="swift://host/AUTH/container/inventory.json",
        inventory_sha256="a" * 64,
        configuration_uri="swift://host/AUTH/container/config.json",
        configuration_sha256="b" * 64,
        db_path=db_path,
    )


def _attach_reconstruction_to_campaign(
    db_path: str, reconstruction: dict, campaign: dict,
) -> dict:
    request = db.create_stage_request(
        sequence_name=reconstruction["sequence_name"], dataset="dataset_a",
        stage="reconstruction", pipeline_version="1.0.0",
        campaign=campaign["id"], cohort="BULK", db_path=db_path,
    )
    db.update_stage_request(request["id"], status="SUCCEEDED", db_path=db_path)
    connection = db.get_connection(db_path)
    try:
        connection.execute(
            "UPDATE reconstruction_runs SET request_id=? WHERE id=?",
            (request["id"], reconstruction["stage_run_id"]),
        )
        connection.commit()
    finally:
        connection.close()
    return request


def _stub_export_io(monkeypatch, frame_count: int = 100) -> None:
    monkeypatch.setattr(
        mv_export,
        "get_s3_client",
        lambda _swift_base: (object(), "bucket", "base"),
    )
    monkeypatch.setattr(
        mv_export,
        "resolve_frame_count",
        lambda *_args, **_kwargs: frame_count,
    )


def test_init_db_refuses_ambiguous_legacy_and_new_tables(tmp_path):
    db_path = str(tmp_path / "processing.db")
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE workflows (id INTEGER PRIMARY KEY);
        CREATE TABLE pipelines (id INTEGER PRIMARY KEY);
        """
    )
    conn.commit()
    conn.close()

    with pytest.raises(RuntimeError, match="Legacy pipeline tables detected"):
        db.init_db(db_path)


def _set_kratos_drs_env(monkeypatch):
    monkeypatch.setenv("KRATOS_PROFILE", "production")
    monkeypatch.setenv("KRATOS_NAMESPACE", "llmdf-team")
    monkeypatch.setenv("KRATOS_DRS_WAREHOUSE_ID", "drs-warehouse")
    monkeypatch.setenv("PRODUCTION_KRATOS_CLI_SSA_CLIENT_ID", "client-id")
    monkeypatch.setenv("PRODUCTION_KRATOS_CLI_SSA_CLIENT_SECRET", "client-secret")


def _install_kratos_drs_module(monkeypatch, *, execute, get):
    package = types.ModuleType("kratos")
    package.__path__ = []
    drs_jobs = types.ModuleType("kratos.drs_jobs")
    drs_jobs.execute_drs_adhoc_job = execute
    drs_jobs.get_drs_job = get
    package.drs_jobs = drs_jobs
    monkeypatch.setitem(sys.modules, "kratos", package)
    monkeypatch.setitem(sys.modules, "kratos.drs_jobs", drs_jobs)


def test_query_completed_kratos_annotations_uses_status_metrics_source_of_truth(
    monkeypatch,
):
    _set_kratos_drs_env(monkeypatch)
    submissions = []
    responses = iter([
        {
            "statusCode": 200,
            "result": {
                "jobId": "status-job",
                "data": [
                    {"item_name": "wf_qc.json", "status_to": "QC_Complete"},
                    {"item_name": "wf_done.json", "status_to": "Completed"},
                ],
            },
        },
        {
            "statusCode": 200,
            "result": {
                "jobId": "annotation-job",
                "data": [
                    {
                        "item_name": "wf_qc.json",
                        "table_json": '{"rows": [{"id": "qc"}]}',
                    },
                    {
                        "item_name": "wf_done.json",
                        "table_json": '{"rows": [{"id": "done"}]}',
                    },
                ],
            },
        },
    ])

    def _execute(**kwargs):
        submissions.append(kwargs)
        return next(responses)

    page_calls = []

    def _get(**kwargs):
        page_calls.append(kwargs)
        return {"statusCode": 200, "result": {"jobId": kwargs["job_id"], "data": []}}

    _install_kratos_drs_module(monkeypatch, execute=_execute, get=_get)

    result = mv_export.query_completed_kratos_annotations(
        "catalog.schema.annotations",
        ["wf_qc.json", "wf_done.json"],
    )

    assert "wf_qc.json" not in result
    assert result["wf_done.json"] == [{"id": "done"}]
    assert result.statuses["wf_qc.json"] == "QC_Complete"
    assert result.statuses["wf_done.json"] == "Completed"
    status_query = submissions[0]["query"]
    annotations_query = submissions[1]["query"]
    assert "llmdf_admin.item_status_transition_metrics" in status_query
    assert "SELECT MAX(date_partition)" in status_query
    assert "project_id = 285164" in status_query
    assert "PARTITION BY item_name" in status_query
    assert "ORDER BY event_datetime DESC" in status_query
    assert "WHERE status_rank = 1" in status_query
    assert "catalog.schema.annotations" in annotations_query
    assert "SELECT item_name, `table` AS table_json" in annotations_query
    assert all(call["warehouse_id"] == "drs-warehouse" for call in submissions)
    assert all(call["namespace"] == "llmdf-team" for call in submissions)
    assert all(call["profile"] == "production" for call in submissions)
    assert all(call["auth_type"] == "service" for call in submissions)
    assert page_calls == []


def test_execute_kratos_drs_query_polls_and_fetches_remaining_pages(monkeypatch):
    _set_kratos_drs_env(monkeypatch)
    monkeypatch.setenv("MV_HOI_QC_QUERY_POLL_INTERVAL_SECONDS", "0.01")
    monkeypatch.setattr(mv_export.time, "sleep", lambda _seconds: None)
    calls = []
    responses = iter([
        {"statusCode": 202, "result": {"jobId": "job-1", "status": "processing"}},
        {
            "statusCode": 200,
            "result": {
                "jobId": "job-1",
                "data": [{"row": 1}],
                "metadata": {"totalPages": 2, "resultTruncated": False},
            },
        },
        {"statusCode": 200, "result": {"jobId": "job-1", "data": [{"row": 2}]}},
    ])

    def _get(**kwargs):
        calls.append(kwargs)
        return next(responses)

    _install_kratos_drs_module(
        monkeypatch,
        execute=lambda **_kwargs: next(responses),
        get=_get,
    )

    assert mv_export._execute_kratos_drs_json_query("SELECT 1") == [
        {"row": 1}, {"row": 2},
    ]
    assert [call["page"] for call in calls] == [1, 2]
    assert all(call["page_size"] == 100 for call in calls)


def test_execute_kratos_drs_query_accepts_out_of_bounds_as_legacy_page_end(
    monkeypatch,
):
    _set_kratos_drs_env(monkeypatch)
    rows = [{"row": index} for index in range(100)]

    def _get(**_kwargs):
        raise RuntimeError("The requested page is out of bounds")

    _install_kratos_drs_module(
        monkeypatch,
        execute=lambda **_kwargs: {
            "statusCode": 200,
            "result": {"jobId": "job-1", "data": rows},
        },
        get=_get,
    )

    assert mv_export._execute_kratos_drs_json_query("SELECT 1") == rows


def test_execute_kratos_drs_query_rejects_truncated_result(monkeypatch):
    _set_kratos_drs_env(monkeypatch)
    _install_kratos_drs_module(
        monkeypatch,
        execute=lambda **_kwargs: {
            "statusCode": 200,
            "result": {
                "jobId": "job-1",
                "data": [],
                "metadata": {"totalPages": 1, "resultTruncated": True},
            },
        },
        get=lambda **_kwargs: pytest.fail("get_drs_job must not be called"),
    )

    with pytest.raises(RuntimeError, match="result was truncated"):
        mv_export._execute_kratos_drs_json_query("SELECT 1")


def test_execute_kratos_drs_query_rejects_202_without_job_id(monkeypatch):
    _set_kratos_drs_env(monkeypatch)
    _install_kratos_drs_module(
        monkeypatch,
        execute=lambda **_kwargs: {"statusCode": 202, "result": {}},
        get=lambda **_kwargs: pytest.fail("get_drs_job must not be called"),
    )

    with pytest.raises(RuntimeError, match="missing jobId"):
        mv_export._execute_kratos_drs_json_query("SELECT 1")


def test_execute_kratos_drs_query_defers_poll_exhaustion(monkeypatch):
    _set_kratos_drs_env(monkeypatch)
    monkeypatch.setenv("MV_HOI_QC_QUERY_MAX_POLLS", "2")
    monkeypatch.setattr(mv_export.time, "sleep", lambda _seconds: None)
    processing = {
        "statusCode": 202,
        "result": {"jobId": "job-1", "status": "processing"},
    }
    _install_kratos_drs_module(
        monkeypatch,
        execute=lambda **_kwargs: processing,
        get=lambda **_kwargs: processing,
    )

    with pytest.raises(mv_export.QCQueryUnavailableError, match="2 poll"):
        mv_export._execute_kratos_drs_json_query("SELECT 1")


def test_query_completed_kratos_annotations_defers_when_credentials_missing(
    monkeypatch,
):
    def unexpected_call(**_kwargs):
        pytest.fail("missing credentials must prevent Kratos requests")

    _install_kratos_drs_module(monkeypatch, execute=unexpected_call, get=unexpected_call)
    for name in (
        "KRATOS_NAMESPACE",
        "KRATOS_DRS_WAREHOUSE_ID",
        "PRODUCTION_KRATOS_CLI_SSA_CLIENT_ID",
        "PRODUCTION_KRATOS_CLI_SSA_CLIENT_SECRET",
    ):
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(mv_export.QCQueryUnavailableError, match="KRATOS_NAMESPACE"):
        mv_export.query_completed_kratos_annotations(
            "catalog.schema.annotations", ["wf.json"],
        )


def test_query_completed_kratos_annotations_does_not_hide_query_defect(monkeypatch):
    _set_kratos_drs_env(monkeypatch)

    def _execute(**_kwargs):
        raise RuntimeError("TABLE_OR_VIEW_NOT_FOUND: annotations")

    _install_kratos_drs_module(
        monkeypatch, execute=_execute,
        get=lambda **_kwargs: pytest.fail("get_drs_job must not be called"),
    )

    with pytest.raises(RuntimeError, match="TABLE_OR_VIEW_NOT_FOUND"):
        mv_export.query_completed_kratos_annotations(
            "catalog.schema.annotations", ["wf.json"],
        )


def test_query_completed_kratos_annotations_does_not_hide_permission_defect(
    monkeypatch,
):
    _set_kratos_drs_env(monkeypatch)

    def _execute(**_kwargs):
        raise RuntimeError(
            "HTTP 403 Forbidden: INSUFFICIENT_PERMISSIONS for catalog"
        )

    _install_kratos_drs_module(
        monkeypatch, execute=_execute,
        get=lambda **_kwargs: pytest.fail("get_drs_job must not be called"),
    )

    with pytest.raises(RuntimeError, match="INSUFFICIENT_PERMISSIONS"):
        mv_export.query_completed_kratos_annotations(
            "catalog.schema.annotations", ["wf.json"],
        )


def test_query_completed_kratos_annotations_refuses_null_annotation(monkeypatch):
    responses = iter([
        [{"item_name": "wf.json", "status_to": "Completed"}],
        [{"item_name": "wf.json", "table_json": "null"}],
    ])
    monkeypatch.setattr(
        mv_export, "_execute_kratos_drs_json_query", lambda _query: next(responses),
    )

    result = mv_export.query_completed_kratos_annotations(
        "catalog.schema.annotations", ["wf.json"],
    )

    assert result == {}
    assert result.statuses["wf.json"] == (
        "Completed; no annotation row in catalog.schema.annotations"
    )


def test_query_completed_kratos_annotations_rejects_malformed_annotation(monkeypatch):
    responses = iter([
        [{"item_name": "wf.json", "status_to": "Completed"}],
        [{"item_name": "wf.json", "table_json": "[]"}],
    ])
    monkeypatch.setattr(
        mv_export, "_execute_kratos_drs_json_query", lambda _query: next(responses),
    )

    with pytest.raises(RuntimeError, match="expected an object"):
        mv_export.query_completed_kratos_annotations(
            "catalog.schema.annotations", ["wf.json"],
        )


def test_normalize_failure_annotations_filters_and_converts_to_half_open():
    annotations = [
        {
            "id": "fail-1",
            "start_frame": 1,
            "end_frame": 10,
            "failure_category": "bad_pose",
            "reason": "drift",
            "extra": "ignored",
        },
        {
            "id": "pass-row",
            "start_frame": 5,
            "end_frame": 8,
            "failure_category": "",
            "reason": "not counted",
        },
        {
            "id": "empty-list",
            "start_frame": 7,
            "end_frame": 9,
            "failure_category": [],
            "reason": "not counted",
        },
        {
            "id": "empty-list-string",
            "start_frame": 8,
            "end_frame": 10,
            "failure_category": "[]",
            "reason": "not counted",
        },
    ]

    segments, error = mv_export.normalize_failure_annotations(annotations, frame_count=20)

    assert error is None
    assert segments == [
        {
            "id": "fail-1",
            "start_frame": 0,
            "end_frame": 10,
            "failure_category": "bad_pose",
            "reason": "drift",
        }
    ]


def test_normalize_failure_annotations_accepts_last_frame_closed_range():
    segments, error = mv_export.normalize_failure_annotations(
        [
            {
                "id": "last-frame",
                "start_frame": 999,
                "end_frame": 999,
                "failure_category": "bad_pose",
            }
        ],
        frame_count=999,
    )

    assert error is None
    assert segments == [
        {
            "id": "last-frame",
            "start_frame": 998,
            "end_frame": 999,
            "failure_category": "bad_pose",
            "reason": None,
        }
    ]


def test_normalize_failure_annotations_rejects_invalid_range():
    segments, error = mv_export.normalize_failure_annotations(
        [
            {
                "id": "bad",
                "start_frame": 0,
                "end_frame": 4,
                "failure_category": "bad_pose",
            }
        ],
        frame_count=20,
    )

    assert segments == []
    assert error.startswith("invalid_failure_annotation")


def test_normalize_failure_annotations_rejects_end_past_frame_count():
    segments, error = mv_export.normalize_failure_annotations(
        [
            {
                "id": "bad",
                "start_frame": 999,
                "end_frame": 1000,
                "failure_category": "bad_pose",
            }
        ],
        frame_count=999,
    )

    assert segments == []
    assert error == (
        "invalid_failure_annotation: start_frame=998, end_frame=1000, "
        "frame_count=999"
    )


def test_frame_count_discovery_order_and_edex_fallback():
    assert mv_export.frame_count_from_sources(
        "frame_count: 456\n",
        '[{"frame_start": 0, "frame_end": 789}]',
    ) == 456
    assert mv_export.frame_count_from_sources(
        None,
        '[{"version": "0.9", "frame_start": 7, "frame_end": 39}]',
    ) == 32


def test_waiting_qc_candidates_use_latest_row_per_sequence(tmp_path):
    db_path = _db_path(tmp_path)
    _insert_completed_reconstruction(
        db_path, sequence_name="seq_a", workflow_name="wf_old",
    )
    _insert_completed_reconstruction(
        db_path, sequence_name="seq_a", workflow_name="wf_new", qc_status="PASS",
    )
    _insert_completed_reconstruction(
        db_path, sequence_name="2026-03-02_later", workflow_name="wf_later",
    )
    _insert_completed_reconstruction(
        db_path, sequence_name="2026-02-01_older", workflow_name="wf_older",
    )

    candidates = mv_export.waiting_qc_candidates(
        "dataset_a",
        db_path=db_path,
    )

    assert [row["workflow_name"] for row in candidates] == ["wf_older", "wf_later"]


def test_campaign_export_candidates_are_membership_filtered_and_ignore_old_blacklist(
    tmp_path,
):
    db_path = _db_path(tmp_path)
    campaign = _frozen_backlog_campaign(db_path)
    included = _insert_completed_reconstruction(
        db_path, sequence_name="included", workflow_name="wf_included",
    )
    _attach_reconstruction_to_campaign(db_path, included, campaign)
    _insert_completed_reconstruction(
        db_path, sequence_name="unrelated", workflow_name="wf_unrelated",
    )
    db.upsert_blacklisted_sequence(
        "dataset_a", "included", reason="legacy failure", db_path=db_path,
    )

    candidates = mv_export.waiting_qc_candidates(
        "dataset_a", db_path=db_path, campaign="backlog",
    )

    assert [row["sequence_name"] for row in candidates] == ["included"]


def test_filter_workflows_by_time_uses_sequence_prefix_and_exclusive_end():
    workflows = [
        _workflow("2026-04-21_23-59-59_before", "wf_before"),
        _workflow("2026-04-22_00-00-00_start", "wf_start"),
        _workflow("2026-04-23_12-34-56_middle", "wf_middle"),
        _workflow("2026-04-24_23-59-59_end_day", "wf_end_day"),
        _workflow("2026-04-25_00-00-00_after", "wf_after"),
        _workflow("not_a_timestamp", "wf_invalid"),
    ]

    kept = mv_export._filter_workflows_by_time(
        workflows,
        start_time="2026-04-22",
        end_time="2026-04-25",
    )

    assert [row["workflow_name"] for row in kept] == [
        "wf_start",
        "wf_middle",
        "wf_end_day",
    ]


def test_prepare_exports_defers_qc_thresholds_until_after_trim(tmp_path):
    db_path = _db_path(tmp_path)
    for workflow_name, sequence in (("wf_bad", "seq_bad"), ("wf_ok", "seq_ok")):
        _insert_completed_reconstruction(
            db_path, sequence_name=sequence, workflow_name=workflow_name,
        )

    candidates = mv_export.waiting_qc_candidates("dataset_a", db_path=db_path)
    annotations = {
        "wf_bad.json": [
            {
                "id": str(i),
                "start_frame": i + 1,
                "end_frame": i + 1,
                "failure_category": "bad_pose",
            }
            for i in range(6)
        ],
        "wf_ok.json": [
            {
                "id": "ok",
                "start_frame": 1,
                "end_frame": 2,
                "failure_category": "bad_pose",
            }
        ],
    }

    prepared = mv_export.prepare_exports(
        candidates,
        annotations,
        _export_dataset_cfg(),
        lambda _sequence: 100,
        db_path=db_path,
    )

    assert [item.workflow["workflow_name"] for item in prepared] == [
        "wf_bad", "wf_ok",
    ]
    assert db.get_workflow("wf_bad", db_path=db_path)["status"] == "PASS"
    assert db.get_blacklisted_sequence(
        "dataset_a", "seq_bad", db_path=db_path,
    ) is None
    assert db.get_blacklisted_sequence(
        "dataset_a", "seq_ok", db_path=db_path,
    ) is None


def test_campaign_export_uses_current_campaign_version_without_rewriting_reconstruction(
    tmp_path,
):
    db_path = _db_path(tmp_path)
    reconstruction = _insert_completed_reconstruction(
        db_path, sequence_name="seq_a", workflow_name="wf_a",
    )
    campaign = _frozen_backlog_campaign(db_path)
    _attach_reconstruction_to_campaign(db_path, reconstruction, campaign)
    db.insert_version("1.0.1", db_path=db_path)
    connection = db.get_connection(db_path)
    try:
        connection.execute(
            "UPDATE processing_campaigns SET pipeline_version=? WHERE id=?",
            ("1.0.1", campaign["id"]),
        )
        connection.commit()
    finally:
        connection.close()

    candidates = mv_export.waiting_qc_candidates("dataset_a", db_path=db_path)
    prepared = mv_export.prepare_exports(
        candidates,
        {"wf_a.json": []},
        _export_dataset_cfg(),
        lambda _sequence: 100,
        db_path=db_path,
        dry_run=True,
    )

    assert prepared[0].workflow["pipeline_version"] == "1.0.1"
    assert db.get_workflow("wf_a", db_path=db_path)["pipeline_version"] == "1.0.0"


def test_manual_campaign_reexport_uses_current_campaign_version(tmp_path):
    db_path = _db_path(tmp_path)
    reconstruction = _insert_completed_reconstruction(
        db_path, sequence_name="seq_a", workflow_name="wf_a", qc_status="PASS",
    )
    campaign = _frozen_backlog_campaign(db_path)
    _attach_reconstruction_to_campaign(db_path, reconstruction, campaign)
    db.insert_version("1.0.1", db_path=db_path)
    connection = db.get_connection(db_path)
    try:
        connection.execute(
            "UPDATE processing_campaigns SET pipeline_version=? WHERE id=?",
            ("1.0.1", campaign["id"]),
        )
        connection.commit()
    finally:
        connection.close()

    prepared = mv_export.prepare_manual_override_exports(
        ["seq_a"], "dataset_a", _export_dataset_cfg(),
        bypass_qc=False, reason=None, force=False, requested_by="test",
        db_path=db_path, table=db.PIPELINES_TABLE,
    )

    assert prepared[0].workflow["pipeline_version"] == "1.0.1"
    assert db.get_workflow("wf_a", db_path=db_path)["pipeline_version"] == "1.0.0"


def test_prepare_exports_preserves_existing_blacklist_reason(tmp_path):
    db_path = _db_path(tmp_path)
    _insert_completed_reconstruction(
        db_path, sequence_name="seq_bad", workflow_name="wf_bad",
    )
    db.upsert_blacklisted_sequence(
        "dataset_a", "seq_bad", reason="operator hold", db_path=db_path,
    )

    candidates = mv_export.waiting_qc_candidates("dataset_a", db_path=db_path)
    annotations = {
        "wf_bad.json": [
            {
                "id": str(i),
                "start_frame": i + 1,
                "end_frame": i + 1,
                "failure_category": "bad_pose",
            }
            for i in range(6)
        ]
    }

    prepared = mv_export.prepare_exports(
        candidates,
        annotations,
        _export_dataset_cfg(),
        lambda _sequence: 100,
        db_path=db_path,
    )

    assert prepared == []
    assert db.get_workflow("wf_bad", db_path=db_path)["status"] == "WAITING_QC"
    assert db.get_blacklisted_sequence(
        "dataset_a", "seq_bad", db_path=db_path,
    )["reason"] == "operator hold"


def test_prepare_exports_does_not_blacklist_non_qc_blockers(tmp_path):
    db_path = _db_path(tmp_path)
    for workflow_name, sequence in (
        ("wf_missing_frame_count", "seq_missing_frame_count"),
        ("wf_invalid_annotation", "seq_invalid_annotation"),
    ):
        _insert_completed_reconstruction(
            db_path, sequence_name=sequence, workflow_name=workflow_name,
        )

    candidates = mv_export.waiting_qc_candidates("dataset_a", db_path=db_path)
    annotations = {
        "wf_missing_frame_count.json": [
            {
                "id": "missing",
                "start_frame": 1,
                "end_frame": 1,
                "failure_category": "bad_pose",
            }
        ],
        "wf_invalid_annotation.json": [
            {
                "id": "invalid",
                "start_frame": 0,
                "end_frame": 1,
                "failure_category": "bad_pose",
            }
        ],
    }

    prepared = mv_export.prepare_exports(
        candidates,
        annotations,
        _export_dataset_cfg(),
        lambda sequence: None if sequence == "seq_missing_frame_count" else 100,
        db_path=db_path,
    )

    assert prepared == []
    assert db.get_workflow(
        "wf_missing_frame_count", db_path=db_path,
    )["status"] == "WAITING_QC"
    assert db.get_workflow(
        "wf_invalid_annotation", db_path=db_path,
    )["status"] == "FAIL"
    assert db.get_blacklisted_sequence(
        "dataset_a", "seq_missing_frame_count", db_path=db_path,
    ) is None
    assert db.get_blacklisted_sequence(
        "dataset_a", "seq_invalid_annotation", db_path=db_path,
    ) is None


def test_prepare_exports_uses_configured_failure_annotation_limit(tmp_path):
    db_path = _db_path(tmp_path)
    _insert_completed_reconstruction(
        db_path, sequence_name="seq_ok", workflow_name="wf_ok",
    )

    candidates = mv_export.waiting_qc_candidates("dataset_a", db_path=db_path)
    annotations = {
        "wf_ok.json": [
            {
                "id": str(i),
                "start_frame": i + 1,
                "end_frame": i + 1,
                "failure_category": "bad_pose",
            }
            for i in range(6)
        ]
    }

    prepared = mv_export.prepare_exports(
        candidates,
        annotations,
        _export_dataset_cfg(max_failure_annotations=6),
        lambda _sequence: 100,
        db_path=db_path,
    )

    assert [item.workflow["workflow_name"] for item in prepared] == ["wf_ok"]


def test_campaign_export_stages_to_unique_candidate_prefix(monkeypatch, tmp_path):
    db_path = _db_path(tmp_path)
    campaign = _frozen_backlog_campaign(db_path)
    reconstruction = _insert_completed_reconstruction(
        db_path, sequence_name="seq_export", workflow_name="wf_export",
        qc_status="PASS",
    )
    _attach_reconstruction_to_campaign(db_path, reconstruction, campaign)
    reconstruction = db.get_current_stage_run(
        "seq_export", "dataset_a", db.RECONSTRUCTION_STAGE, db_path=db_path,
    )
    item = mv_export.PreparedExport(
        workflow=reconstruction, failure_segments=[],
        source_url="swift://host/AUTH/container/root/data_output/seq_export",
        export_url="swift://host/AUTH/container/root/data_export_2/seq_export",
        task_suffix=mv_export.task_suffix("seq_export"),
        qc_review_id=db.get_latest_qc_review(
            reconstruction["stage_run_id"], db_path=db_path,
        )["id"],
    )
    captured = {}
    monkeypatch.setattr(
        mv_export, "generate_export_id",
        lambda: "v2d_mv_hoi_export_20260720_120000",
    )

    def _write(_name, _template, items):
        captured["items"] = items
        return tmp_path / "workflow.yaml"

    monkeypatch.setattr(mv_export, "write_generated_workflow", _write)
    monkeypatch.setattr(
        mv_export, "osmo_submit", lambda *_args, **_kwargs: "export-1",
    )

    mv_export.submit_batch(
        [item], _export_dataset_cfg(), "osmo/mv_hoi_export.yaml",
        db_path=db_path,
    )

    request = db.list_stage_requests(
        campaign="backlog", stage="export", db_path=db_path,
    )[0]
    staged = captured["items"][0]
    assert staged.export_url.endswith(
        f"/_export_work/backlog/seq_export/request_{request['id']}"
    )
    assert staged.publish_url.endswith("/data_export_2/seq_export")
    parameters = __import__("json").loads(request["parameters_json"])
    assert parameters["candidate_uri"] == staged.export_url
    assert parameters["output_uri"] == staged.publish_url

    export_task, _ = query.export_task_names("seq_export")
    monkeypatch.setattr(
        query, "osmo_query",
        lambda _id, **_kwargs: {
            "status": "COMPLETED", "tasks": {export_task: "COMPLETED"},
        },
    )
    verified = []
    monkeypatch.setattr(
        query, "verify_remote_export_commit",
        lambda url: verified.append(url) or {"complete": True},
    )
    db.upsert_blacklisted_sequence(
        "dataset_a", "seq_export", reason="legacy failure", db_path=db_path,
    )

    query.refresh_waiting_exports("dataset_a", db_path=db_path)

    refreshed_request = db.get_stage_request(request["id"], db_path=db_path)
    refreshed_run = db.get_stage_run_by_request(
        request["id"], stage=db.EXPORT_STAGE, db_path=db_path,
    )
    assert verified == [staged.export_url]
    assert refreshed_request["status"] == "RUNNING"
    assert refreshed_run["run_status"] == "RUNNING"
    assert refreshed_run["details"] == "candidate_export_verified"
    assert db.get_blacklisted_sequence(
        "dataset_a", "seq_export", db_path=db_path,
    ) is not None


def test_run_export_defers_unavailable_qc_without_submitting(monkeypatch, capsys):
    candidates = [_workflow("seq_waiting", "wf_waiting")]
    submitted = []
    monkeypatch.setattr(mv_export, "refresh_workflow_states", lambda *a, **k: None)
    monkeypatch.setattr(mv_export, "waiting_export_rows", lambda *a, **k: [])
    monkeypatch.setattr(
        mv_export, "waiting_qc_candidates", lambda *a, **k: candidates,
    )
    monkeypatch.setattr(
        mv_export,
        "query_completed_kratos_annotations",
        lambda *a, **k: (_ for _ in ()).throw(
            mv_export.QCQueryUnavailableError("invalid access token")
        ),
    )
    monkeypatch.setattr(
        mv_export, "submit_prepared_batches",
        lambda *a, **k: submitted.append((a, k)),
    )

    mv_export.run_export("dataset_a", _export_dataset_cfg())

    assert submitted == []
    assert (
        "deferring 1 reconstruction(s) in WAITING_QC and submitting no export workflow"
        in capsys.readouterr().out
    )


def test_run_export_skips_qc_client_when_temporarily_disabled(monkeypatch, capsys):
    candidates = [_workflow("seq_waiting", "wf_waiting")]
    queried = []
    monkeypatch.setenv("MV_HOI_QC_QUERY_ENABLED", "0")
    monkeypatch.setattr(mv_export, "refresh_workflow_states", lambda *a, **k: None)
    monkeypatch.setattr(mv_export, "waiting_export_rows", lambda *a, **k: [])
    monkeypatch.setattr(
        mv_export, "waiting_qc_candidates", lambda *a, **k: candidates,
    )
    monkeypatch.setattr(
        mv_export, "query_completed_kratos_annotations",
        lambda *a, **k: queried.append((a, k)),
    )

    mv_export.run_export("dataset_a", _export_dataset_cfg())

    assert queried == []
    assert "QC query disabled" in capsys.readouterr().out


def test_run_export_sequence_mode_submits_threshold_check_after_trim(
    monkeypatch, tmp_path,
):
    db_path = _db_path(tmp_path)
    for workflow_name, sequence in (
        ("wf_bad", "seq_bad"),
        ("wf_other", "seq_other"),
    ):
        _insert_completed_reconstruction(
            db_path, sequence_name=sequence, workflow_name=workflow_name,
        )

    monkeypatch.setattr(mv_export, "refresh_workflow_states", lambda *args, **kwargs: None)
    monkeypatch.setattr(mv_export, "waiting_export_rows", lambda *args, **kwargs: [])
    _stub_export_io(monkeypatch)
    monkeypatch.setattr(
        mv_export,
        "query_completed_kratos_annotations",
        lambda _table, _item_names: {
            "wf_bad.json": [
                {
                    "id": str(i),
                    "start_frame": i + 1,
                    "end_frame": i + 1,
                    "failure_category": "bad_pose",
                }
                for i in range(6)
            ]
        },
    )
    submitted_sequences = []
    monkeypatch.setattr(
        mv_export,
        "submit_batch",
        lambda items, *args, **kwargs: (
            submitted_sequences.extend(
                item.workflow["sequence_name"] for item in items
            )
            or "export_id"
        ),
    )

    mv_export.run_export(
        "dataset_a",
        _export_dataset_cfg(),
        db_path=db_path,
        sequence="seq_bad",
    )

    assert submitted_sequences == ["seq_bad"]
    assert db.get_workflow("wf_bad", db_path=db_path)["status"] == "PASS"
    assert db.get_workflow("wf_other", db_path=db_path)["status"] == "WAITING_QC"


def test_run_export_rechecked_qc_fail_is_deferred_to_trimmed_export(
    monkeypatch, tmp_path,
):
    db_path = _db_path(tmp_path)
    _insert_completed_reconstruction(
        db_path, sequence_name="seq_retry", workflow_name="wf_retry",
        qc_status="FAIL",
        details="qc_fail: previous threshold",
    )
    db.insert_workflow(
        sequence_name="seq_unrelated",
        dataset="dataset_a",
        pipeline_type=query.RECON_PIPELINE,
        pipeline_version="1.0.0",
        workflow_name="wf_unrelated",
        status="FAIL",
        details="task_failed: reconstruction",
        trigger="migration",
        db_path=db_path,
    )

    monkeypatch.setattr(mv_export, "refresh_workflow_states", lambda *args, **kwargs: None)
    monkeypatch.setattr(mv_export, "waiting_export_rows", lambda *args, **kwargs: [])
    _stub_export_io(monkeypatch)
    monkeypatch.setattr(
        mv_export,
        "query_completed_kratos_annotations",
        lambda _table, _item_names: {
            "wf_retry.json": [
                {
                    "id": str(i),
                    "start_frame": i + 1,
                    "end_frame": i + 1,
                    "failure_category": "bad_pose",
                }
                for i in range(6)
            ]
        },
    )
    submitted_sequences = []
    monkeypatch.setattr(
        mv_export,
        "submit_batch",
        lambda items, *args, **kwargs: (
            submitted_sequences.extend(
                item.workflow["sequence_name"] for item in items
            )
            or "export_id"
        ),
    )

    mv_export.run_export(
        "dataset_a",
        _export_dataset_cfg(),
        db_path=db_path,
        sequence="seq_retry",
        ignore_qc_fail=True,
        force=True,
    )

    assert submitted_sequences == ["seq_retry"]
    retry = db.get_workflow("wf_retry", db_path=db_path)
    assert retry["status"] == "PASS"
    assert retry["details"] == "qc_fail: previous threshold"
    assert (
        db.get_workflow("wf_unrelated", db_path=db_path)["details"]
        == "task_failed: reconstruction"
    )


@pytest.mark.parametrize(
    "details",
    [
        "invalid_failure_annotation: start_frame=-1, end_frame=4, frame_count=20",
        "task_failed: export_seq",
    ],
)
def test_run_export_sequence_mode_does_not_recheck_unrelated_failures(
    monkeypatch,
    tmp_path,
    details,
):
    db_path = _db_path(tmp_path)
    db.insert_workflow(
        sequence_name="seq_failed",
        dataset="dataset_a",
        pipeline_type=query.RECON_PIPELINE,
        pipeline_version="1.0.0",
        workflow_name="wf_failed",
        status="FAIL",
        details=details,
        trigger="migration",
        db_path=db_path,
    )

    monkeypatch.setattr(mv_export, "refresh_workflow_states", lambda *args, **kwargs: None)
    monkeypatch.setattr(mv_export, "waiting_export_rows", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        mv_export,
        "query_completed_kratos_annotations",
        lambda *args, **kwargs: pytest.fail("Kratos should not be queried"),
    )

    mv_export.run_export(
        "dataset_a",
        _export_dataset_cfg(),
        db_path=db_path,
        sequence="seq_failed",
        ignore_qc_fail=True,
    )

    assert db.get_workflow("wf_failed", db_path=db_path)["details"] == details


def test_run_export_sequence_mode_reexports_using_stored_passing_qc(monkeypatch, tmp_path):
    db_path = _db_path(tmp_path)
    _insert_completed_reconstruction(
        db_path, sequence_name="seq_done", workflow_name="wf_done",
        qc_status="PASS",
    )

    monkeypatch.setattr(mv_export, "refresh_workflow_states", lambda *args, **kwargs: None)
    monkeypatch.setattr(mv_export, "waiting_export_rows", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        mv_export,
        "query_completed_kratos_annotations",
        lambda *args, **kwargs: pytest.fail("Kratos should not be queried"),
    )
    submitted = []
    monkeypatch.setattr(
        mv_export, "submit_batch",
        lambda items, *_args, **_kwargs: submitted.extend(items) or "export-id",
    )

    mv_export.run_export(
        "dataset_a",
        _export_dataset_cfg(),
        db_path=db_path,
        sequence="seq_done",
    )
    assert [item.workflow["sequence_name"] for item in submitted] == ["seq_done"]

    assert db.get_workflow("wf_done", db_path=db_path)["status"] == "PASS"


def test_prepare_pending_export_retry_reuses_bound_reconstruction_and_qc(monkeypatch):
    request = {
        "id": 22, "status": "PENDING", "stage": "export",
        "sequence_name": "seq", "campaign_id": 9,
        "campaign_name": "campaign", "campaign_type": "BACKLOG_REPROCESSING",
        "cohort": "BULK", "queue_priority": 100, "pipeline_version": "1.6.45",
        "requested_by": "pytest", "reason": "infrastructure_retry_of_request_11",
        "parameters_json": json.dumps({
            "prior_request_id": 11,
            "source_uri": "swift://host/account/bucket/source",
            "preprocess_source_uri": "swift://host/account/bucket/preprocess",
            "output_uri": "swift://host/account/bucket/data_export_3/seq",
        }),
        "source_manifest_json": json.dumps({"reconstruction_run_id": 7}),
    }
    reconstruction = {
        "stage_run_id": 7, "run_status": "SUCCEEDED", "dataset": "dataset_a",
        "sequence_name": "seq", "request_id": 6,
        "labeled_bboxes_sha256": "a" * 64,
    }
    monkeypatch.setattr(mv_export, "list_stage_requests", lambda **_kwargs: [request])
    monkeypatch.setattr(
        mv_export, "get_campaign", lambda *_args, **_kwargs: {
            "configuration_sha256": "b" * 64,
        },
    )
    monkeypatch.setattr(mv_export, "get_stage_run", lambda *_args, **_kwargs: reconstruction)
    monkeypatch.setattr(
        mv_export, "get_stage_run_by_request", lambda *_args, **_kwargs: {
            "reconstruction_run_id": 7, "qc_review_id": 5,
            "authorization_type": "QC", "override_reason": None,
        },
    )
    monkeypatch.setattr(
        mv_export, "get_qc_review", lambda *_args, **_kwargs: {
            "id": 5, "status": "PASS", "reconstruction_run_id": 7,
            "failure_segments_json": json.dumps([{"start_frame": 1, "end_frame": 6}]),
        },
    )

    prepared = mv_export.prepare_pending_export_retries(
        "campaign", _export_dataset_cfg(), db_path="unused",
    )

    assert len(prepared) == 1
    assert prepared[0].existing_request_id == 22
    assert prepared[0].qc_review_id == 5
    assert prepared[0].workflow["stage_run_id"] == 7
    assert prepared[0].failure_segments == [{"start_frame": 1, "end_frame": 6}]


def test_refresh_waiting_exports_maps_task_statuses(monkeypatch, tmp_path):
    db_path = _db_path(tmp_path)
    export_id = "v2d_mv_hoi_export_20260513_010203-1"
    execution_id = db.create_workflow_execution(
        workflow_name="v2d_mv_hoi_export_20260513_010203",
        osmo_workflow_id=export_id, pipeline_type=db.EXPORT_STAGE,
        status="WAITING_WF", db_path=db_path,
    )
    for workflow_name, sequence in (("wf_done", "seq_done"), ("wf_failed", "seq_failed")):
        reconstruction = _insert_completed_reconstruction(
            db_path, sequence_name=sequence, workflow_name=workflow_name,
            qc_status="PASS",
        )
        export_task, copy_task = query.export_task_names(sequence)
        review = db.get_latest_qc_review(
            reconstruction["stage_run_id"], db_path=db_path,
        )
        db.create_stage_run(
            sequence_name=sequence, dataset="dataset_a", stage=db.EXPORT_STAGE,
            pipeline_version="1.0.0", status="WAITING_WF",
            execution_id=execution_id,
            reconstruction_run_id=reconstruction["stage_run_id"],
            qc_review_id=review["id"], authorization_type="QC",
            workflow_task_name=export_task, auxiliary_task_name=copy_task,
            db_path=db_path,
        )

    done_export, done_copy = query.export_task_names("seq_done")
    failed_export, failed_copy = query.export_task_names("seq_failed")
    monkeypatch.setattr(
        query,
        "osmo_query",
        lambda _export_id, **_kwargs: {
            "status": "FAILED",
            "tasks": {
                done_export: "COMPLETED",
                done_copy: "COMPLETED",
                failed_export: "FAILED",
                failed_copy: "FAILED_UPSTREAM",
            },
        },
    )

    query.refresh_waiting_exports("dataset_a", db_path=db_path)

    assert db.get_current_stage_run(
        "seq_done", "dataset_a", db.EXPORT_STAGE, db_path=db_path,
    )["status"] == "PASS"
    failed = db.get_current_stage_run(
        "seq_failed", "dataset_a", db.EXPORT_STAGE, db_path=db_path,
    )
    assert failed["status"] == "FAIL"
    assert "task_failed" in failed["details"]


def test_post_trim_rejection_uses_reconstruction_request_provenance(monkeypatch):
    report = {
        "provenance": {
            "sequence_name": "seq_rejected",
            "pipeline_version": "1.6.46",
            "request_id": 101,
            "reconstruction_run_id": 202,
            "export_run_id": 303,
        },
    }
    monkeypatch.setattr(
        query, "read_remote_export_rejection", lambda _candidate: report,
    )
    monkeypatch.setattr(
        query, "get_stage_run",
        lambda *_args, **_kwargs: {"request_id": 101},
    )
    row = {
        "sequence_name": "seq_rejected",
        "pipeline_version": "1.6.46",
        "request_id": 404,
        "reconstruction_run_id": 202,
        "stage_run_id": 303,
        "request_parameters_json": json.dumps({
            "candidate_uri": "swift://host/bucket/work/request_404",
        }),
    }

    observed, parameters = query._post_trim_rejection(row, db_path="unused")

    assert observed is report
    assert parameters["candidate_uri"].endswith("/request_404")


def test_query_export_workflows_parallelizes_osmo_queries(monkeypatch):
    queried = []

    def _fake_osmo_query(export_id, **_kwargs):
        queried.append(export_id)
        return {"status": "COMPLETED", "tasks": {export_id: "COMPLETED"}}

    monkeypatch.setattr(query, "osmo_query", _fake_osmo_query)

    results = query._query_export_workflows(
        ["export_a", "export_b", "export_c"],
        max_workers=2,
    )

    assert sorted(queried) == ["export_a", "export_b", "export_c"]
    assert sorted(export_id for export_id, _info in results) == [
        "export_a",
        "export_b",
        "export_c",
    ]


def test_render_batch_workflow_mounts_split_preprocess_lineage():
    workflow = _workflow("sequence", "wf_seq")
    workflow["stage_run_id"] = 17
    item = mv_export.PreparedExport(
        workflow=workflow,
        failure_segments=[],
        source_url="swift://host/AUTH/container/data_output_2/sequence/request_2",
        preprocess_source_url=(
            "swift://host/AUTH/container/data_output_2/sequence/request_1"
        ),
        export_url="swift://host/AUTH/container/_export_work/sequence/request_3",
        task_suffix=mv_export.task_suffix("sequence"),
    )

    rendered = mv_export.render_batch_workflow(
        "workflow:\n  tasks:\n__TASKS__\n", [item],
    )

    assert item.preprocess_source_url in rendered
    assert "--preprocess-source-dir {{input:1}}" in rendered


def test_refresh_single_task_export_requires_remote_commit(monkeypatch, tmp_path):
    db_path = _db_path(tmp_path)
    reconstruction = _insert_completed_reconstruction(
        db_path, sequence_name="seq", workflow_name="wf", qc_status="PASS",
    )
    execution_id = db.create_workflow_execution(
        workflow_name="export", osmo_workflow_id="export-1",
        pipeline_type=db.EXPORT_STAGE, status="RUNNING", db_path=db_path,
    )
    export_task, _ = query.export_task_names("seq")
    review = db.get_latest_qc_review(
        reconstruction["stage_run_id"], db_path=db_path,
    )
    run = db.create_stage_run(
        sequence_name="seq", dataset="dataset_a", stage=db.EXPORT_STAGE,
        pipeline_version="1.0.0", status="RUNNING", execution_id=execution_id,
        reconstruction_run_id=reconstruction["stage_run_id"],
        qc_review_id=review["id"], authorization_type="QC",
        workflow_task_name=export_task,
        auxiliary_task_name=None, output_uri="swift://host/AUTH/bucket/export/seq",
        db_path=db_path,
    )
    monkeypatch.setattr(
        query, "osmo_query",
        lambda _id, **_kwargs: {
            "status": "COMPLETED", "tasks": {export_task: "COMPLETED"},
        },
    )
    monkeypatch.setattr(
        query, "verify_remote_export_commit", lambda _url: {"complete": True},
    )

    query.refresh_waiting_exports("dataset_a", db_path=db_path)

    assert db.get_stage_run(
        run["stage_run_id"], stage=db.EXPORT_STAGE, db_path=db_path,
    )["run_status"] == "SUCCEEDED"


def test_export_from_qc_to_publication_is_single_flight(monkeypatch, tmp_path):
    """Keep the real DB, batch rendering and reconciliation. Stub external services only."""
    path = _db_path(tmp_path)
    config = _export_dataset_cfg(batch_size=1)
    for seq in ("a_pending", "b_ready", "c_next"):
        _insert_completed_reconstruction(path, sequence_name=seq, workflow_name=f"wf_{seq}")
    _stub_export_io(monkeypatch)
    monkeypatch.setattr(mv_export, "GENERATED_DIR", tmp_path / "generated")
    monkeypatch.setattr(
        mv_export, "query_completed_kratos_annotations",
        lambda table, names: {name: [] for name in names if name != "wf_a_pending.json"},
    )
    submissions = []

    def submit(workflow, pool, variables, *, dry_run):
        submissions.append(workflow)
        return f"remote-{len(submissions)}"

    monkeypatch.setattr(mv_export, "osmo_submit", submit)
    for _ in range(2):
        mv_export.run_export("dataset_a", config, db_path=path, refresh=False)
    workflow, = submissions
    assert workflow.is_file()
    assert db.get_workflow("wf_a_pending", db_path=path)["status"] == "WAITING_QC"
    assert db.get_current_stage_run("c_next", "dataset_a", db.EXPORT_STAGE, db_path=path) is None
    run = db.get_current_stage_run("b_ready", "dataset_a", db.EXPORT_STAGE, db_path=path)
    assert run["osmo_export_workflow_id"] == "remote-1"
    request = db.get_stage_request(run["request_id"], db_path=path)
    params = json.loads(request["parameters_json"])
    candidate, destination = params["candidate_uri"], params["output_uri"]
    assert candidate.endswith(f"/_export_work/mainline/b_ready/request_{request['id']}")
    assert destination.endswith("/data_export_2/b_ready")
    assert candidate in workflow.read_text()

    task, _ = query.export_task_names("b_ready")
    monkeypatch.setattr(query, "osmo_query", lambda *a, **kw: {
        "status": "COMPLETED", "tasks": {task: "COMPLETED"},
    })
    monkeypatch.setattr(query, "verify_remote_export_commit", lambda url: {"url": url})
    monkeypatch.setattr(query, "require_submit_authority", lambda action: None)
    published = []
    monkeypatch.setattr(query, "publish_remote_export_commit", lambda src, dst: published.append((src, dst)))
    for _ in range(2):
        query.refresh_waiting_exports("dataset_a", db_path=path)
    assert published == [(candidate, destination)]
    assert db.get_stage_run(run["stage_run_id"], stage=db.EXPORT_STAGE, db_path=path)["run_status"] == "SUCCEEDED"
