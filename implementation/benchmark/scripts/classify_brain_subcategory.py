#!/usr/bin/env python3
"""Re-assign the original pdgm fine-grained Level-2 taxonomy (`subcategory`)
to the NEW brain datasets (pdgm_new, brain_new) using an LLM.

Background
----------
The original pdgm dataset (../datasets/pdgm/mcq/unified_specific_pdgm.json) carried a
9-class fine-grained taxonomy in `Major_type`/`subcategory`:

    Lesion_Characteristics, Tumor_Extension, Mass_Effect, Ventricular_System,
    Hemorrhage_Necrosis, Edema, Herniation, Deep_Structure_Involvement, Other

The new datasets (pdgm_new, brain_new) only carry the Level-1 cognitive label
(perception / characterization / diagnosis), copied into all three of
`Major_type`/`subcategory`/`category`. This script restores the fine-grained
taxonomy by classifying each question with an LLM and writing the result into
`subcategory` (Level-1 `category` is left untouched).

Backend: Azure OpenAI gpt-5.2 (same setup as minimal_gpt52.py).

Usage
-----
  python scripts/classify_brain_subcategory.py                 # both datasets
  python scripts/classify_brain_subcategory.py --dataset pdgm_new_specific
  python scripts/classify_brain_subcategory.py --workers 8 --key-name AZURE_API_KEY
  python scripts/classify_brain_subcategory.py --dry-run        # classify, don't write files
  python scripts/classify_brain_subcategory.py --force          # re-classify even if already a 9-class label
"""

import argparse
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

from openai import AzureOpenAI

BASE_DIR = Path(__file__).resolve().parent.parent

DATASETS = {
    "pdgm_new_specific": "../datasets/pdgm_new/mcq/unified_specific_pdgm_new.json",
    "brain_new_specific": "../datasets/brain_mri_new/mcq/unified_specific_brain_new.json",
}

# ── Azure OpenAI (gpt-5.2) config, mirroring minimal_gpt52.py ────────────────
MODEL_NAME = "gpt-5.2-2025-12-11"
API_VERSION = "2024-12-01-preview"
AZURE_ENDPOINT = (
    f"https://institution.example/general/openai/deployments/"
    f"{MODEL_NAME}/chat/completions?api-version=2024-02-01"
)

# ── The original 9-class fine-grained taxonomy (from old pdgm) ───────────────
# Order matters only for the deterministic fallback (first = default).
TAXONOMY = [
    ("Lesion_Characteristics",
     "Intrinsic properties of the tumor/mass itself: its location, signal "
     "(T1/T2/FLAIR/DWI), contrast enhancement pattern, vascularity, margins, "
     "size, composition, cystic/solid nature, restricted diffusion."),
    ("Tumor_Extension",
     "Spread of the tumor BEYOND its primary site: extension/infiltration into "
     "adjacent gyri or lobes, crossing the midline/corpus callosum, additional "
     "or distant disease foci, leptomeningeal/CSF spread."),
    ("Mass_Effect",
     "Displacement or compression of structures CAUSED by the mass: midline "
     "shift, sulcal/cisternal effacement, compression or distortion of adjacent "
     "brain, ventricular compression from mass effect."),
    ("Ventricular_System",
     "The ventricles and CSF spaces: ventricular size, hydrocephalus, "
     "entrapment, basal cistern appearance, intraventricular extension."),
    ("Hemorrhage_Necrosis",
     "Presence/absence of intratumoral or intracranial hemorrhage, blood "
     "products, and necrosis within the lesion."),
    ("Edema",
     "Peritumoral / vasogenic / infiltrative edema, FLAIR-hyperintense "
     "edema and its extent."),
    ("Herniation",
     "Brain herniation: subfalcine, uncal, transtentorial, tonsillar herniation "
     "and its presence/absence."),
    ("Deep_Structure_Involvement",
     "Involvement of specific deep/eloquent or adjacent anatomic structures by "
     "the lesion (thalamus, basal ganglia, brainstem, internal capsule, deep "
     "gray nuclei, named adjacent structures)."),
    ("Other",
     "Anything that does not fit the above: absence of other pathologies, "
     "acute complications, incidental findings, study quality, miscellaneous."),
]

CLASS_NAMES = [name for name, _ in TAXONOMY]
CLASS_SET = set(CLASS_NAMES)


def build_system_prompt() -> str:
    lines = [
        "You are a neuro-radiology question classifier. Assign each brain-MRI "
        "multiple-choice question to EXACTLY ONE fine-grained topic from the "
        "taxonomy below. Choose the single best fit based on what the question "
        "is primarily asking about.",
        "",
        "Taxonomy:",
    ]
    for name, desc in TAXONOMY:
        lines.append(f"  - {name}: {desc}")
    lines += [
        "",
        "Rules:",
        "  - If the question asks about the tumor's own appearance/location/"
        "enhancement/signal, prefer Lesion_Characteristics.",
        "  - If it asks where the tumor SPREADS to, prefer Tumor_Extension.",
        "  - Use Deep_Structure_Involvement when it names a specific deep "
        "structure being involved.",
        "  - Use Other only as a last resort.",
        "",
        "Respond with ONLY the exact taxonomy label (e.g. Lesion_Characteristics). "
        "No explanation, no punctuation.",
    ]
    return "\n".join(lines)


USER_TEMPLATE = """Question: {question}
Answer choices: {choices}

Label:"""


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="all",
                   choices=["all"] + list(DATASETS.keys()))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--key-name", default="AZURE_API_KEY",
                   help="env var holding the Azure API key "
                        "(AZURE_API_KEY / _WEI / _YUX)")
    p.add_argument("--max-tokens", type=int, default=2048,
                   help="max_completion_tokens (gpt-5.2 is a reasoning model; "
                        "leave headroom for reasoning)")
    p.add_argument("--force", action="store_true",
                   help="re-classify even questions that already hold a valid "
                        "9-class label")
    p.add_argument("--dry-run", action="store_true",
                   help="classify and print stats but do not write JSON files")
    p.add_argument("--limit", type=int, default=0,
                   help="classify at most N unique questions (debug)")
    return p.parse_args()


def match_label(raw: str) -> str | None:
    """Extract a taxonomy label from raw model text. Case/space tolerant."""
    low = raw.lower()
    # exact-ish substring match, longest names first to avoid partial collisions
    for name in sorted(CLASS_NAMES, key=len, reverse=True):
        if name.lower() in low:
            return name
    # tolerate spaces instead of underscores
    norm = low.replace(" ", "_")
    for name in sorted(CLASS_NAMES, key=len, reverse=True):
        if name.lower() in norm:
            return name
    return None


def classify_one(client: AzureOpenAI, system_prompt: str,
                 item: Dict[str, Any], max_tokens: int) -> str:
    user_msg = USER_TEMPLATE.format(
        question=item["question"], choices=item["choices_str"])

    for attempt in range(4):
        try:
            resp = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_msg},
                ],
                max_completion_tokens=max_tokens,
            )
            content = resp.choices[0].message.content or ""
            label = match_label(content.strip())
            if label:
                return label
            # No parseable label — retry once or two, then fall back
            if attempt < 3:
                time.sleep(1.5)
                continue
            print(f"  UNPARSED ({content[:40]!r}): {item['question'][:50]}...")
            return "Other"
        except Exception as e:
            if attempt < 3:
                time.sleep(2 * (attempt + 1))
            else:
                print(f"  ERROR: {item['question'][:50]}... -> {e}")
                return "Other"


def needs_classify(q: Dict[str, Any], force: bool) -> bool:
    if force:
        return True
    return q.get("subcategory") not in CLASS_SET


def process_dataset(ds_name: str, rel_path: str, client: AzureOpenAI,
                    system_prompt: str, args) -> None:
    path = BASE_DIR / rel_path
    if not path.exists():
        print(f"  SKIP: {path} not found")
        return

    with open(path) as f:
        data = json.load(f)

    # Collect unique questions needing a label
    seen = set()
    to_classify: List[Dict[str, Any]] = []
    total_q = 0
    for case in data["data"]:
        for q in case["questions"]:
            total_q += 1
            if not needs_classify(q, args.force):
                continue
            key = q["question"]
            if key in seen:
                continue
            seen.add(key)
            choices_str = " | ".join(
                f"{k}: {v}" for k, v in q.get("choices", {}).items() if str(v).strip()
            )
            to_classify.append({"question": q["question"], "choices_str": choices_str})

    if args.limit and len(to_classify) > args.limit:
        to_classify = to_classify[:args.limit]

    print(f"  Total questions: {total_q} | unique to classify: {len(to_classify)}")
    if not to_classify:
        print("  Nothing to do.")
        return

    results_map: Dict[str, str] = {}
    completed = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {
            ex.submit(classify_one, client, system_prompt, item, args.max_tokens): item
            for item in to_classify
        }
        for fut in as_completed(futures):
            item = futures[fut]
            results_map[item["question"]] = fut.result()
            completed += 1
            if completed % 50 == 0 or completed == len(to_classify):
                el = time.time() - t0
                print(f"  [{completed}/{len(to_classify)}] {el:.0f}s "
                      f"{completed/el:.2f} q/s")

    # Apply: write into subcategory only (leave category / Major_type alone)
    applied = 0
    for case in data["data"]:
        for q in case["questions"]:
            lab = results_map.get(q["question"])
            if lab and needs_classify(q, args.force):
                q["subcategory"] = lab
                applied += 1

    dist = Counter(q.get("subcategory") for case in data["data"]
                   for q in case["questions"])
    print(f"  Applied subcategory to {applied} questions")
    print(f"  subcategory distribution: {dict(dist.most_common())}")

    if args.dry_run:
        print("  [dry-run] not writing file")
        return
    with open(path, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"  Wrote {path}")


def main():
    args = parse_args()
    api_key = os.environ.get(args.key_name)
    if not api_key:
        raise SystemExit(
            f"Env var {args.key_name} not set. `source ~/bol_env.sh` first, or "
            f"pass --key-name.")
    client = AzureOpenAI(
        api_key=api_key, api_version=API_VERSION, azure_endpoint=AZURE_ENDPOINT)
    system_prompt = build_system_prompt()

    targets = (DATASETS if args.dataset == "all"
               else {args.dataset: DATASETS[args.dataset]})
    for ds_name, rel_path in targets.items():
        print(f"\n{'=' * 70}\n  {ds_name}  ({rel_path})\n{'=' * 70}")
        process_dataset(ds_name, rel_path, client, system_prompt, args)
    print("\nDone.")


if __name__ == "__main__":
    main()
