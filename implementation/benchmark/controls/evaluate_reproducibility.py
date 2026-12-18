"""Repeat the direct image condition using the original tile order."""
from benchmark import DEFAULT_SEED
from pathlib import Path

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
import random
import threading
import time

from benchmark.controls import evaluate_controls as r
from benchmark.evaluation import paired_evaluation as e

root = Path(os.getenv("VQA_ARTIFACTS_DIR", e.ROOT / "artifacts"))
out = root / "analysis"


def main():
    """Run a single repeat of the same direct protocol, logging only ID and score."""
    tasks = json.loads((root / "control_panels/screened_500.json").read_text())
    jobs = {r.anchor(t): t for t in tasks if t["condition"] == "sighted"}
    expected = {
        v["anchor_id"]
        for v in csv.DictReader(
            open(root / "control_completion/predictions.csv")
        )
        if (v["model"], v["panel"], v["method"])
        == ("gpt52", "screened_500", "sighted_direct")
    }
    assert len(jobs) == 500 and jobs.keys() == expected
    out.mkdir(parents=True, exist_ok=True)
    path = out / "gpt52_retest.csv"
    done = [x["id"] for x in csv.DictReader(open(path))] if path.exists() else []
    assert set(done) <= expected and len(done) == len(set(done))
    todo = [i for i in jobs if i not in done]
    if not todo:
        print("All complete")
        return
    random.Random(DEFAULT_SEED).shuffle(todo)
    r.IMAGE_PREPARATION = threading.Semaphore(2)
    name, backend, _ = r.MODELS["gpt52"]
    assert name and backend == "openai"
    os.environ["AZURE_API_KEY"] = os.environ["AZURE_API_KEY"]
    with e.benchmark.get_client(
        dict(backend=backend, model_name=name)
    ) as service, path.open("a") as stream:
        client = service.with_options(timeout=480, max_retries=2)
        writer = csv.writer(stream)
        if not stream.tell():
            writer.writerow(["id", "status", "correct"])
            stream.flush()

        def call(i):
            task = jobs[i]
            try:
                raw = r.call(client, "gpt52", task, "sighted_direct", "answer")
                v = r.score("gpt52", task, "sighted_direct", raw)
                return i, v["decision"], v["correct"]
            except Exception as exc:
                print(
                    "failed",
                    type(exc).__name__,
                    getattr(exc, "status_code", 0),
                    flush=True,
                )
                return None

        def record(row):
            if row:
                writer.writerow(row)
                stream.flush()
                done.append(row[0])
                if len(done) % 25 == 0 or len(done) == 1:
                    print(time.strftime("%T"), len(done), "of 500", flush=True)

        first = call(todo.pop())
        if not first:
            raise RuntimeError("Repeat probe failed")
        record(first)
        with ThreadPoolExecutor(12) as pool:
            for job in as_completed(pool.submit(call, i) for i in todo):
                record(job.result())
    assert set(done) == expected and len(done) == 500


if __name__ == "__main__":
    main()
