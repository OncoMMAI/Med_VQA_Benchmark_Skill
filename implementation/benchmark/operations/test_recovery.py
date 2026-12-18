"""Offline tests for request state and checkpoint identity."""

import hashlib
import json
import sqlite3
from unittest.mock import Mock

import pytest

from benchmark.controls import evaluate_controls as controls
from benchmark.operations import recovery


def test_checkpoint_identity():
    task = {"id": "example-text_only", "condition": "text_only"}
    payload = ["revision_500_controls_v1", "qwen3", "text_only_direct", task["id"], None]
    expected = hashlib.sha256(json.dumps(payload).encode()).hexdigest()
    assert controls.task_key("qwen3", "text_only_direct", task) == expected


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
