"""Inventory input configurations and cohort denominators without clinical text."""
import os

import json, csv
from pathlib import Path
from collections import Counter
from benchmark.evaluation import paired_evaluation as e

out = Path(os.getenv("VQA_ARTIFACTS_DIR", e.ROOT / "artifacts")) / "analysis"


def main():
    out.mkdir(parents=True, exist_ok=True)
    data = []
    for d, (_, folder) in e.review.COHORTS.items():
        for t, k in enumerate(["general", "specific"], 1):
            f = next((Path(os.getenv("VQA_DATASETS_DIR", e.ROOT / "datasets")) / d / "mcq").glob("unified_" + k + "*.json"))
            cases = json.load(open(f))["data"]
            print(
                d,
                k,
                len(cases),
                len({i["img_path"] for i in cases}),
                sum(len(i["questions"]) for i in cases),
            )
            if t == 1:
                print(
                    "nopts",
                    Counter(
                        len(q["choices"])
                        for i in cases
                        for q in i["questions"]
                        if q.get("is_valid", True)
                    ),
                    "seq",
                    Counter(
                        tuple(q.get("RequiredImageTypes", []))
                        for i in cases
                        for q in i["questions"]
                    ).most_common(2),
                )
            for m in ["gemma4", "gemma27", "qwen3", "claude", "gpt52"]:
                for arm in ["standard", "blind"]:
                    f = e.result_file(d, k, m, arm)
                    cfg = e.benchmark.load_config(
                        e.ROOT
                        / "benchmark/config"
                        / folder
                        / f"config_{folder}_{m}_{k}.yaml"
                    )
                    if f.exists():
                        obj = json.load(open(f))
                        raw = obj.get("config", {})
                        if d == "lung_ct" and m == "claude" and t == 1:
                            print(list(obj), list(raw))
                        cfg.update(e.run_config(raw))
                    data.append(
                        dict(
                            cohort=d,
                            type=t,
                            model=m,
                            arm=arm,
                            source=(
                                f.name if f.exists() else "completion"
                            ),
                            **{
                                key: cfg.get(key)
                                for key in [
                                    "nifti_skip_slices",
                                    "nifti_crop",
                                    "image_grid_split",
                                    "ct_n_slices",
                                    "max_image_size",
                                    "max_tokens",
                                    "enable_thinking",
                                    "max_retries",
                                ]
                            },
                        )
                    )
    with open(out / "protocols.csv", "w") as handle:
        w = csv.DictWriter(handle, fieldnames=data[0])
        w.writeheader()
        w.writerows(data)
    print(Counter((a["arm"], a["model"]) for a in data if a["source"] != "completion"))
    print(Counter((a["model"], a["max_tokens"], a["max_image_size"]) for a in data))


if __name__ == "__main__":
    main()
