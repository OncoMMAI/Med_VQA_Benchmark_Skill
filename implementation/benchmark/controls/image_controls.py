"""Frozen matched replacements and tile permutations, one item per request."""

from benchmark import DEFAULT_SEED
import fcntl
import csv, json, os, random, sys, time, threading
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from benchmark.evaluation import provider_evaluation as o
from benchmark.controls import evaluate_controls as r
from benchmark.controls.prepare_panels import linked_sequence

e = o.exp
root = Path(os.getenv("VQA_ARTIFACTS_DIR", e.ROOT / "artifacts"))
out = root / "analysis"
seed = DEFAULT_SEED
state = threading.local()
resize = o.benchmark._resize_if_needed


def shuffled(images, cap):
    rng = getattr(state, "rng", None)
    if rng:
        for im in images:
            w, h = im.size
            assert w % 6 == h % 6 == 0, (w, h)
            w, h = w // 6, h // 6
            coords = [(x * w, y * h) for y in range(6) for x in range(6)]
            tiles = [im.crop((x, y, x + w, y + h)) for x, y in coords]
            rng.shuffle(tiles)
            for xy, tile in zip(coords, tiles):
                im.paste(tile, xy)
    return resize(images, cap)


def check_seed():
    """Do not mix permutations from different seeds in a shared output folder."""
    out.mkdir(parents=True, exist_ok=True)
    marker = out / "image_controls.seed"
    with (out / ".image_controls.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if marker.exists():
            if marker.read_text().strip() != str(seed):
                raise ValueError("Image-control seed differs. Use a separate artifact directory.")
        elif any((out / f"{model}.csv").exists() for model in r.MODELS):
            raise ValueError("Unversioned image controls found. Use a separate artifact directory.")
        else:
            marker.write_text(f"{seed}\n")


def prepare():
    out.mkdir(parents=True, exist_ok=True)
    check_seed()
    rng = random.Random(seed)
    keep = {
        a["item_key"]
        for a in csv.DictReader(open(root / "type1_full_local/image_backed_cohort.csv"))
        if a["screening_decision"] == "keep"
    }
    pairs = []
    for d in e.review.COHORTS:
        groups = defaultdict(list)
        for key, (p, q, c) in e.read_bank(d, "general").items():
            i = e.fingerprint(key)
            if i in keep:
                assert p
                seq = linked_sequence(c["img_path"]) if d == "brain_mri_new" else ""
                groups[q["question"], tuple(q["RequiredImageTypes"]), seq].append(
                    (i, p, q, c)
                )
        eligible = []
        for group in groups.values():
            for i, p, q, c in group:
                choices = {v.strip().casefold(): k for k, v in q["choices"].items()}
                if len(choices) != len(q["choices"]):
                    continue
                donors = []
                for j, u, t, b in group:
                    if p != u and c["img_path"] != b["img_path"]:
                        a = t["choices"][t["correct_answer"]].strip().casefold()
                        if a in choices:
                            donors.append((j, choices[a], u))
                if donors:
                    j, a, u = rng.choice(donors)
                    eligible.append(
                        dict(
                            dataset=d,
                            id=i,
                            other=j,
                            cluster=e.fingerprint([d, p]),
                            replacement_cluster=e.fingerprint([d, u]),
                            original=q["correct_answer"],
                            replacement=a,
                        )
                    )
        sample = rng.sample(eligible, 100)
        print(d, len(eligible), sum(x["original"] != x["replacement"] for x in sample))
        pairs.extend(sample)
    f = out / "pairs.json"
    if f.exists():
        if json.loads(f.read_text()) != pairs:
            raise ValueError("Frozen pairs differ. Use a separate artifact directory.")
    else:
        f.write_text(json.dumps(pairs, indent=2))


def tasks(m):
    model = m.replace("medgemma", "gemma")
    rows = (
        o.local.prepare(model)
        if model in o.local.MODELS
        else o.plan(model, "general", root / "type1_full_local")
    )
    bank = {a[1]: a for a in rows if a[2] == "standard" and a[3] == "keep"}
    jobs = []
    for row in json.load(open(out / "pairs.json")):
        a = bank[row["id"]]
        b = bank[row["other"]]
        assert a[0] == b[0] and a[5]["question"] == b[5]["question"]
        jobs.append(("C2", a[1], (a[:6] + b[6:7] + (None,), row)))
    saved = {}
    for panel in ["screened_500", "original_500"]:
        for task in json.load(open(root / "control_panels" / f"{panel}.json")):
            if task["condition"] == "sighted":
                k = r.anchor(task)
                if k in saved:
                    assert all(
                        task["item"][a] == saved[k]["item"][a]
                        for a in ["question", "choices", "answer", "path", "required"]
                    )
                    assert task["config"] == saved[k]["config"]
                saved[k] = task
    jobs.extend(("C3", k, v) for k, v in saved.items())
    random.Random(seed).shuffle(jobs)
    return jobs


def run(m, workers):
    jobs = tasks(m)
    print(Counter(a for a, _, _ in jobs), flush=True)
    if not workers:
        return
    check_seed()
    o.benchmark._resize_if_needed = shuffled
    r.IMAGE_PREPARATION = threading.Semaphore(2)
    loader = o.benchmark.load_images
    gate = threading.Semaphore(1)

    def bounded(path, mode, required, cfg):
        with gate:
            return loader(
                path, mode, required, cfg | {"nifti_select_before_scaling": True}
            )

    o.benchmark.load_images = bounded
    name, backend, port = r.MODELS[m]
    path = out / f"{m}.csv"
    if os.getenv("VQA_SECOND_WORKER"):
        port = 18005
        jobs.reverse()
    done = {a["id"] for a in csv.DictReader(open(path))} if path.exists() else set()

    def one(job):
        arm, i, payload = job
        state.rng = None
        try:
            if arm == "C2":
                a, b = payload
                selected = []

                def capture(*args):
                    parsed = o.call(*args)
                    selected.append(parsed["final_answer"])
                    return parsed

                _, _, status, correct = o.local.run_group(client, [a], capture)[0]
                if correct is None:
                    return None, status
                return [
                    arm,
                    i,
                    status,
                    correct,
                    int(bool(selected) and selected[0] == b["replacement"]),
                ], None
            state.rng = random.Random(f"{seed}:{i}")
            raw = r.call(client, m, payload, "sighted_direct", "answer")
            result = r.score(m, payload, "sighted_direct", raw)
            return [arm, i, result["decision"], result["correct"], ""], None
        except Exception as exc:
            return None, (
                type(exc).__name__,
                getattr(exc, "status_code", 0),
                str(exc)[:22] if isinstance(exc, AssertionError) else "",
            )

    with o.benchmark.get_client(
        dict(backend=backend, model_name=name, llm_port=port)
    ) as c, path.open("a") as f:
        client = c.with_options(timeout=1800 if port == 18005 else 600, max_retries=2)
        if port:
            assert name in [x.id for x in client.models.list().data]
        writer = csv.writer(f)
        if not f.tell():
            writer.writerow(["arm", "id", "status", "correct", "replacement_correct"])
            f.flush()
        if m == "qwen3":
            if os.getenv("VQA_SHUFFLE_QUEUE"):
                random.Random(seed).shuffle(jobs)
            elif port == 18005:
                workers = 128
            else:
                workers = min(workers, 24)
            print("Concurrent requests", workers, "port", port, flush=True)

            def shared(job):
                # All writers claim the same frozen item ID under a byte-range lock.
                import hashlib

                ident = int(hashlib.sha256(job[1].encode()).hexdigest()[:12], 16)
                locks = out / "claims"
                locks.mkdir(exist_ok=True)
                with open(locks / str(ident), "a+") as claims:
                    fcntl.flock(claims, fcntl.LOCK_EX)
                    with path.open() as prior:
                        if any(a["id"] == job[1] for a in csv.DictReader(prior)):
                            return
                    for retry in range(3):
                        row, err = one(job)
                        if row:
                            with mutex:
                                fcntl.flock(f, fcntl.LOCK_EX)
                                writer.writerow(row)
                                f.flush()
                                fcntl.flock(f, fcntl.LOCK_UN)
                                done.add(row[1])
                                if len(done) % 10 == 0:
                                    print(
                                        time.strftime("%T"),
                                        port,
                                        "total",
                                        sum(1 for line in path.open()) - 1,
                                        flush=True,
                                    )
                            return
                        print("retry", err, flush=True)

            mutex = threading.Lock()
            with ThreadPoolExecutor(workers) as pool:
                if port != 18005:
                    list(pool.map(shared, [j for j in jobs if j[1] not in done]))
                else:
                    from concurrent.futures import wait, FIRST_COMPLETED

                    pending = set()
                    remaining = iter([j for j in jobs if j[1] not in done])
                    target = out / "target"
                    while True:
                        limit = (
                            min(80, int(target.read_text().strip()))
                            if target.exists()
                            else 32
                        )
                        while len(pending) < limit:
                            j = next(remaining, None)
                            if j is None:
                                break
                            pending.add(pool.submit(shared, j))
                        if not pending:
                            break
                        finished, pending = wait(
                            pending, timeout=2, return_when=FIRST_COMPLETED
                        )
                        for completed_job in finished:
                            completed_job.result()
            rows = list(csv.DictReader(open(path)))
            assert len(rows) == len({x["id"] for x in rows}) == len(jobs)
            print("Complete", len(rows), flush=True)
            return
        for attempt in range(3):
            errors = Counter()
            with ThreadPoolExecutor(workers) as pool:
                futures = [pool.submit(one, j) for j in jobs if j[1] not in done]
                for future in as_completed(futures):
                    row, err = future.result()
                    if row:
                        writer.writerow(row)
                        f.flush()
                        done.add(row[1])
                        if len(done) % 25 == 0:
                            print(time.strftime("%T"), len(done), errors, flush=True)
                    else:
                        errors[str(err)] += 1
                        if sum(errors.values()) < 6:
                            print(errors, flush=True)
            if len(done) == len(jobs):
                print("Complete", len(done), flush=True)
                return
            print("Retry", len(done), errors, flush=True)
    sys.exit(1)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        run(sys.argv[1], int(sys.argv[2]))
