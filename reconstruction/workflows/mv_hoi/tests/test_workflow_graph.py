"""Check what flows into review and publication after resolving workflow input slots."""

import re
from graphlib import TopologicalSorter
from pathlib import Path

import pytest
import yaml

OSMO = Path(__file__).resolve().parents[1] / "osmo"


@pytest.mark.parametrize("workflow", ["mv_hoi_reconstruction", "mv_hoi_revalidation"])
def test_review_requires_anonymized_video_and_passing_quality_gates(workflow):
    # Keep placeholder identities, so swapping inputs cannot silently route raw RGB to reviewers.
    template = (OSMO / f"{workflow}.yaml").read_text()
    tasks = yaml.safe_load(re.sub(r"{{([^}]+)}}", r"slot_\1", template))["workflow"]["tasks"]
    by_name = {task["name"]: task for task in tasks}
    assert len(by_name) == len(tasks)
    upstream = {
        name: {ref["task"] for ref in task.get("inputs", []) if "task" in ref}
        for name, task in by_name.items()
    }
    assert set(TopologicalSorter(upstream).static_order()) == set(by_name)
    sink = "upload_hitl" if workflow == "mv_hoi_reconstruction" else "export_revalidated"
    assert {"render_hoi_overlay", "check_accuracy"} <= upstream[sink]
    assert {"eval_silhouette_mask_object", "eval_silhouette_mask_human"} <= upstream["check_accuracy"]

    overlay = by_name["render_hoi_overlay"]
    script = next(f["contents"] for f in overlay["files"] if f["path"] == overlay["args"][0])
    slot, = re.findall(r"--rgb_dir\s+[\"']?slot_input:(\d+)/videos", script)
    assert overlay["inputs"][int(slot)] in ({"task": "face_detector"}, {"url": "slot_face_detector_url"})
