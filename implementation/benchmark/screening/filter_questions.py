"""Apply the local quality filter to current benchmark banks and re-score cached results."""

import os
import argparse
import csv
import hashlib
import json
import sqlite3
import sys
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from benchmark.evaluation import paired_evaluation as historical
from benchmark.review.filter_pilot import inventory, section

ROOT = historical.ROOT
OUT = Path(os.getenv("VQA_ARTIFACTS_DIR", ROOT / "artifacts")) / "filter_full"
FOLDERS = dict(liver_ct="liver_ct", liver_mri="liver_mri", lung_ct="lung",
               pdgm_new="pdgm_new", brain_mri_new="brain_new", pancreas_ct="pancreas")
PROMPTS = dict(liver_ct="Liver CT", liver_mri="Liver MRI", lung_ct="Lung CT",
               pdgm_new="Brain MRI", brain_mri_new="Brain MRI", pancreas_ct="Pancreas CT")
KINDS = ("general", "specific")
DECISIONS = {"keep", "review", "exclude"}
REASONS = {"supported", "missing_sequence", "missing_phase", "insufficient_coverage",
           "insufficient_detail", "missing_comparison_or_context", "target_mismatch",
           "invalid_reference_or_options", "uncertain_evidence"}
MODEL = os.getenv("VQA_SCREEN_MODEL", "screen")

PREFIX_CHECKLIST = """For each candidate, first identify the exact clinical feature,
anatomical target, and qualifiers that distinguish the answer choices. Check which
image inputs the benchmark participant receives. If a requested sequence, contrast
phase, previous examination, or needed anatomical coverage is explicitly absent,
assess whether that absence prevents distinguishing the choices. If the inventory
only says a volume exists, leave visibility of the finding unresolved. Distinguish
the label of a delivered sequence from a question's requested sequence. Treat
unknown metadata as uncertainty. A label such as T1, T2, or CT can leave some
sequence, contrast, and coverage details unspecified. Apply the cohort rules to
what the specific question asks. Check the target referred to by the question
and reference, and do not infer screening decisions from topic or answer letter.
An item can be challenging while still being answerable. If multiple issues
remain, choose the strongest concrete reason. Return the decision and reason_code
first, in that order, before the evidence fields in the response format above.
The individual question and its input inventory follow in the user message."""


def system_prompt(dataset):
    return (section("Shared system instructions") + "\n"
            + section(PROMPTS[dataset] + " prompt rules") + "\n" + PREFIX_CHECKLIST)



def read_bank(folders=FOLDERS, prompt_for=system_prompt):
    items = {}
    groups = {}
    cached_inventory = {}
    for dataset, folder in folders.items():
        for kind in KINDS:
            config = ROOT / "benchmark/config" / folder / f"config_{folder}_claude_{kind}.yaml"
            cfg = historical.benchmark.load_config(str(config))
            source = (ROOT / "benchmark" / cfg["input_file"]).resolve()
            count = 0
            for case in json.loads(source.read_text())["data"]:
                raw_path = case["img_path"]
                path = historical.benchmark.normalize_path(raw_path)
                if dataset == "brain_mri_new" and not path.exists():
                    path = Path(os.getenv("BRAIN_MRI_NIFTI_ROOT", "brain_series")).joinpath(*path.parts[-3:])
                for idx, q in enumerate(case["questions"]):
                    if not q.get("is_valid", True) or q.get("correct_answer") not in (q.get("choices") or {}):
                        continue
                    required = q.get("RequiredImageTypes", [])
                    ikey = dataset, str(path), case["mode"], tuple(required), str(config)
                    if ikey not in cached_inventory:
                        if path.exists():
                            try:
                                cached_inventory[ikey] = inventory(dict(path=str(path), config=str(config),
                                    dataset=dataset, mode=case["mode"], required=required))
                            except (OSError, ValueError, RuntimeError) as error:
                                cached_inventory[ikey] = {"unavailable":type(error).__name__}
                        else:
                            cached_inventory[ikey] = {"unavailable":"Current image path unresolved"}
                    data = dict(question=q["question"], choices=q["choices"], reference_key=q["correct_answer"],
                                question_type=kind, delivered_input_inventory=cached_inventory[ikey])
                    text = json.dumps(data, ensure_ascii=False)
                    system = prompt_for(dataset)
                    request_key = hashlib.sha256((MODEL + "\n" + system + "\n" + text).encode()).hexdigest()
                    groups[request_key] = (system, text, "unavailable" in cached_inventory[ikey])
                    item_key = historical.fingerprint(historical.review.question_key(
                        dataset, raw_path, q, q["correct_answer"]))
                    row_key = (dataset, kind, item_key, tuple(required), case["mode"])
                    if row_key in items:
                        items[row_key]["source_occurrences"] += 1
                    else:
                        items[row_key] = dict(dataset=dataset, type=kind, item_key=item_key,
                                              question_id=q.get("question_id"), request_key=request_key,
                                              source_occurrences=1)
                    count += 1
            print(dataset, kind, count, flush=True)
    print(f"{len(items)} unique input variants, {len(groups)} distinct filter requests", flush=True)
    return items, groups


def infer(key, system, text):
    payload = dict(model=MODEL, temperature=0, max_tokens=512,
                   chat_template_kwargs={"enable_thinking":False}, response_format={"type":"json_object"},
                   messages=[dict(role="system",content=system),dict(role="user",content=text)])
    for attempt in range(3):
        try:
            data = payload | ({"stop": ['"required_evidence"']} if attempt < 2 else {})
            req = urllib.request.Request(os.getenv("VQA_SCREEN_URL", "http://127.0.0.1:8015/v1/chat/completions"),
                                         data=json.dumps(data).encode(),
                                         headers={"Content-Type":"application/json"})
            with urllib.request.urlopen(req,timeout=180) as response:
                content = json.load(response)["choices"][0]["message"]["content"].strip()
            if content.endswith(","):
                content = content[:-1] + "}"
            row = json.loads(content)
            if row.get("decision") in DECISIONS and row.get("reason_code") in REASONS:
                return key,row["decision"],row["reason_code"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return key,"review","inference_error"


def run(groups, db, workers, infer_one=infer, score_unavailable=False):
    existing = {row[0] for row in db.execute("SELECT request_key FROM decisions WHERE reason <> 'inference_error'")}
    existing.intersection_update(groups)
    pending = []
    unavailable = []
    for key,(system,text,missing) in groups.items():
        if key not in existing:
            if missing and not score_unavailable:
                unavailable.append((key,"review","uncertain_evidence"))
            else:
                pending.append((key,system,text))
    db.executemany("INSERT OR REPLACE INTO decisions VALUES (?,?,?)",unavailable)
    db.commit()
    print(f"Resuming {len(existing)} cached, {len(unavailable)} unavailable, "
          f"{len(pending)} remaining API inputs",flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(infer_one,*task) for task in pending]
        for done,future in enumerate(as_completed(futures),1):
            db.execute("INSERT OR REPLACE INTO decisions VALUES (?,?,?)",future.result())
            if done % 50 == 0:
                db.commit()
            if done % 500 == 0:
                print(f"Completed {done} API inputs",flush=True)
        db.commit()


def write_csv(name, rows):
    with (OUT/name).open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score(items, decisions, folders=FOLDERS):
    historical_dir=historical.RESULTS
    per_run=[]
    comparisons=[]
    for dataset,folder in folders.items():
        for kind in KINDS:
            for arm in ("standard","blind"):
                runs={}
                suffix="_blind" if arm=="blind" else ""
                suffix=f"_{kind}_{folder}{suffix}.json"
                for file in sorted((historical_dir/arm/folder/kind).glob(f"*{suffix}")):
                    raw=json.loads(file.read_text())
                    records={}
                    stats=Counter()
                    for case in raw["cases"]:
                        for q in case["questions"]:
                            if not q.get("choices") or q.get("correct_answer") not in q["choices"]:
                                continue
                            item_key=historical.fingerprint(historical.review.question_key(
                                dataset,case["img_path"],q,q["correct_answer"]))
                            key=(dataset,kind,item_key,tuple(q.get("RequiredImageTypes",[])),case["mode"])
                            if key not in items:
                                stats["unmatched"]+=1
                                continue
                            state=historical.status(q)
                            if state not in {"scored","invalid_answer"}:
                                stats[state]+=1
                                continue
                            value=int(state=="scored" and q.get("llm_answer")==q["correct_answer"])
                            if key in records and records[key]!=value:
                                raise ValueError(f"Conflicting cached predictions in {file.name}")
                            records[key]=value
                    if not records:
                        continue
                    model=file.name.removesuffix(suffix)
                    runs[model]=records
                    per_run.append(metrics(dataset,kind,arm,model,records,items,decisions)|dict(unmatched=stats["unmatched"]))
                if runs:
                    common=set.intersection(*(set(r) for r in runs.values()))
                    for model,r in runs.items():
                        comparisons.append(metrics(dataset,kind,arm,model,{k:r[k] for k in common},items,decisions))
    aligned=defaultdict(dict)
    for k,row in items.items():
        aligned[k[0],k[1],k[2]][row["request_key"]]=decisions[row["request_key"]][0]
    historical_rows=[]
    with (historical.OUTPUT/"historical_aligned.csv").open(newline="") as handle:
        for r in csv.DictReader(handle):
            key=(r["dataset"],r["type"],r["item_key"])
            values=set(aligned[key].values())
            if len(values)!=1:
                raise ValueError(f"Missing or ambiguous decision in strict aligned pool: {key}")
            historical_rows.append((r,next(iter(values))))
    totals=defaultdict(Counter)
    for r,decision in historical_rows:
        k=tuple(r[x] for x in ("dataset","type","analysis","arm","model"))
        c=totals[k]
        c["n"]+=1
        c["correct"]+=int(r["correct"])
        if decision!="exclude":
            c["n_after"]+=1
            c["correct_after"]+=int(r["correct"])
    strict=[dict(zip(("dataset","type","analysis","arm","model"),k)) |
            ratios(c["n"],c["correct"],c["n_after"],c["correct_after"])
            for k,c in sorted(totals.items())]
    write_csv("accuracy_per_run.csv",per_run)
    write_csv("accuracy_common_per_arm.csv",comparisons)
    if strict:
        write_csv("accuracy_historical_aligned.csv",strict)


def ratios(n,correct,after,correct_after):
    before_acc=correct/n if n else None
    after_acc=correct_after/after if after else None
    return dict(n_before=n,correct_before=correct,accuracy_before=before_acc,n_after=after,
                correct_after=correct_after,accuracy_after=after_acc,
                delta_pp=100*(after_acc-before_acc) if n and after else None)


def metrics(dataset,kind,arm,model,records,items,decisions):
    keep=[v for k,v in records.items() if decisions[items[k]["request_key"]][0]!="exclude"]
    return dict(dataset=dataset,type=kind,arm=arm,model=model) | ratios(len(records),sum(records.values()),len(keep),sum(keep))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=144)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(OUT/"checkpoint.sqlite3")
    db.execute("CREATE TABLE IF NOT EXISTS decisions (request_key TEXT PRIMARY KEY, decision TEXT, reason TEXT)")
    items,groups=read_bank()
    run(groups,db,args.workers)
    decisions={k:(d,r) for k,d,r in db.execute("SELECT * FROM decisions")}
    rows=[]
    counts=defaultdict(Counter)
    reasons=defaultdict(Counter)
    for row in items.values():
        key=row["request_key"]
        d,r=decisions[key]
        unavailable=groups[key][2]
        rows.append(row|dict(decision=d,reason_code=r,inventory_unavailable=unavailable))
        c=counts[row["dataset"],row["type"]]
        c[d]+=row["source_occurrences"]
        c["unique_variants"]+=1
        c["inventory_unavailable"]+=unavailable*row["source_occurrences"]
        reasons[row["dataset"],row["type"]][d,r]+=row["source_occurrences"]
    write_csv("item_decisions.csv",rows)
    write_csv("filter_counts.csv",[dict(dataset=k[0],type=k[1],total=sum(c[d] for d in DECISIONS),
              **{d:c[d] for d in sorted(DECISIONS)},unique_variants=c["unique_variants"],
              inventory_unavailable=c["inventory_unavailable"]) for k,c in counts.items()])
    write_csv("reason_counts.csv",[dict(dataset=k[0],type=k[1],decision=d,reason_code=r,n=n)
              for k,c in reasons.items() for (d,r),n in sorted(c.items())])
    score(items,decisions)
    print("Finished filtering and rescoring",flush=True)


if __name__=="__main__":
    main()
