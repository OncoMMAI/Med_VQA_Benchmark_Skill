"""Synthetic regression checks for image controls."""

from contextlib import nullcontext
import csv
import random
from types import SimpleNamespace

import pytest
import numpy as np
from PIL import Image

from benchmark.controls import image_controls as c


def test_tile_integrity_and_seed():
    tiles = np.repeat(
        np.repeat(np.arange(36, dtype=np.uint8).reshape(6, 6), 3, axis=1), 2, axis=0
    )
    results = []
    for _ in range(2):
        c.state.rng = random.Random(f"{c.seed}:synthetic")
        image = Image.fromarray(tiles)
        image.phase_label = "test"
        result = c.shuffled([image], None)[0]
        assert result.phase_label == "test"
        arr = np.asarray(result)
        assert not np.array_equal(tiles, arr)
        assert np.array_equal(np.sort(tiles.ravel()), np.sort(arr.ravel()))
        assert np.array_equal(
            arr, np.repeat(np.repeat(arr[::2, ::3], 3, axis=1), 2, axis=0)
        )
        results.append(arr)
    assert np.array_equal(*results)


def test_dynamic_dispatch_and_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("VQA_SECOND_WORKER", "1")
    monkeypatch.setattr(c, "out", tmp_path)
    monkeypatch.setattr(
        c, "tasks", lambda model: [("C3", str(i), {}) for i in range(15)]
    )
    (tmp_path / "target").write_text("2")
    name = c.r.MODELS["qwen3"][0]
    client = SimpleNamespace(
        models=SimpleNamespace(
            list=lambda: SimpleNamespace(data=[SimpleNamespace(id=name)])
        )
    )
    client.with_options = lambda **kw: client
    monkeypatch.setattr(c.o.benchmark, "get_client", lambda cfg: nullcontext(client))
    monkeypatch.setattr(c.o.benchmark, "load_images", lambda *a: [])
    monkeypatch.setattr(c.o.benchmark, "_resize_if_needed", c.resize)
    monkeypatch.setattr(c.r, "IMAGE_PREPARATION", None)
    calls = []
    monkeypatch.setattr(c.r, "call", lambda *args: calls.append(1))
    monkeypatch.setattr(
        c.r, "score", lambda *args: dict(correct=1, decision="answered")
    )
    c.run("qwen3", 2)
    c.run("qwen3", 2)
    with (tmp_path / "qwen3.csv").open() as f:
        data = list(csv.DictReader(f))
    assert len(data) == len(calls) == len(set(a["id"] for a in data)) == 15


def test_seed_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "out", tmp_path)
    assert c.seed == 42
    path = tmp_path / "qwen3.csv"
    path.touch()
    with pytest.raises(ValueError, match="Unversioned"):
        c.check_seed()
    path.unlink()
    c.check_seed()
    assert (tmp_path / "image_controls.seed").read_text().strip() == "42"
    monkeypatch.setattr(c, "seed", 0)
    with pytest.raises(ValueError, match="seed differs"):
        c.check_seed()
