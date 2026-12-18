"""Offline tests for request state and checkpoint identity."""

import hashlib
import json
import sqlite3
from unittest.mock import Mock

import pytest

from benchmark.controls import evaluate_controls as controls
from benchmark.operations import checkpoints, recovery


def test_checkpoint_identity():
    task = {"id": "example-text_only", "condition": "text_only"}
    payload = ["revision_500_controls_v1", "qwen3", "text_only_direct", task["id"], None]
    expected = hashlib.sha256(json.dumps(payload).encode()).hexdigest()
    current = controls.task_key("qwen3", "text_only_direct", task)
    assert current != expected
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE results(id TEXT PRIMARY KEY)")
    db.execute("CREATE TABLE failures(id TEXT PRIMARY KEY)")
    db.execute("INSERT INTO results VALUES (?)", (expected,))
    plan = [("panel", "qwen3", "text_only_direct", current, task)]
    args = (controls.PROTOCOL, controls.task_key, controls.MODELS)
    bound, _ = checkpoints.bind(db, plan, {}, *args)
    assert bound[0][3] == expected
    assert checkpoints.bind(db, plan, {}, *args)[0] == bound
    with pytest.raises(ValueError, match="deployment changed"):
        checkpoints.bind(db, plan, {}, controls.PROTOCOL, controls.task_key, {})
    db.execute("INSERT INTO failures VALUES (?)", (current,))
    with pytest.raises(ValueError, match="mixed"):
        checkpoints.bind(db, plan, {}, *args)
    db.close()


def test_denied_request_is_not_automatically_retried():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE failures(id, phase, model, method, dataset, status, category)")
    job = Mock()
    error = RuntimeError("request blocked")
    error.status_code = 403
    recovery.record_failure(db, error, "item", "answer", "gpt52", "sighted_direct",
                            "test", "openai", [job], 1, False)
    job.cancel.assert_called_once()
    options = dict(plan=[], db=db, model="gpt52", backend="openai", include_images=True,
                   allow_api_images=False, skip_image_datasets=[], unattempted_only=False,
                   reused={}, saved={}, methods=controls.METHODS, single_request=False)
    _, excluded = recovery.select_pending(**options, retry_authorized=False)
    assert excluded == {"item"}
    with pytest.raises(SystemExit):
        recovery.select_pending(**options, retry_authorized=True)
    db.close()


def test_provider_error_shapes():
    from types import SimpleNamespace

    for error in [SimpleNamespace(code=403), SimpleNamespace(response=SimpleNamespace(status_code=403)),
                  SimpleNamespace(response={"ResponseMetadata": {"HTTPStatusCode": 403}})]:
        assert recovery.response_status(error) == 403
    assert recovery.response_status(ValueError()) is None
    assert recovery.failure_category(RuntimeError("Too many requests")) == "throttling"


def test_options_gap_validates_inputs():
    from benchmark.operations.align_control_results import options_gap
    from benchmark.controls.matched_controls import cluster

    task = {"item": {"dataset": "example", "patient_key": "synthetic", "answer": "A"},
            "config": {}, "condition": "wrong_image", "donor": "unused"}
    anchors = {"x": task}
    row = {"request_id": "x-options_only", "condition": "options_only", "status": "scored",
           "dataset": "example", "reference_letter": "A", "cluster_key": cluster(task)}
    assert len(options_gap(anchors, [])) == 1
    assert options_gap(anchors, [row]) == []
    assert options_gap(anchors, [dict(row, status="invalid_answer")]) == []
    pending = options_gap(anchors, [dict(row, status="execution_error")])
    assert len(pending) == 1 and "donor" not in pending[0]
    with pytest.raises(ValueError, match="Duplicate"):
        options_gap(anchors, [row, row])
    with pytest.raises(ValueError, match="match"):
        options_gap(anchors, [dict(row, reference_letter="B")])


def test_coverage_without_inference(tmp_path, monkeypatch):
    import csv
    import sys

    item = {"dataset": "example", "patient_key": "synthetic", "answer": "A"}
    tasks = [{"item": item, "condition": c, "id": "x-" + c, "config": {}}
             for c in sorted({condition for condition, _ in controls.METHODS.values()})]
    content = json.dumps(tasks).encode()
    hashes = {}
    for panel in controls.PANELS:
        (tmp_path / (panel + ".json")).write_bytes(content)
        hashes[panel + "_sha256"] = controls.hash_bytes(content)
    (tmp_path / "provenance.json").write_text(json.dumps(hashes))
    prior = tmp_path / "prior.csv"
    monkeypatch.setattr(controls, "PANEL_DIR", tmp_path)
    monkeypatch.setattr(controls, "PRIOR", prior)
    monkeypatch.setattr(controls, "OUT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["controls", "--coverage"])
    monkeypatch.setattr(controls.expanded.benchmark, "get_client", lambda *a: pytest.fail("Live call"))

    def counts():
        controls.main()
        with (tmp_path / "coverage.csv").open() as handle:
            rows = [r for r in csv.DictReader(handle) if r["dataset"] == "all"]
        return sum(int(r["pending"]) for r in rows)

    n = len(controls.MODELS) * len(controls.METHODS)
    assert counts() == 2 * n
    cluster = controls.expanded.cluster(tasks[0])
    header = "model,method,anchor_id,dataset,cluster_key,correct,decision\n"
    rows = [f"{m},{method},x,example,{cluster},1,answered\n"
            for m in controls.MODELS for method in controls.METHODS]
    prior.write_text(header + rows[0])
    assert counts() == 2 * (n - 1)
    prior.write_text(header + "".join(rows))
    assert counts() == 0
    prior.write_text(header + rows[0] * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        counts()
