"""Replay the paired first-stage refusal test on configured benchmark API models."""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from benchmark.controls import evaluate_abstention as base
from benchmark.controls import local_abstention as paired

ROOT = paired.ROOT.with_name("abstention_api")


@dataclass(frozen=True)
class ApiModel:
    label: str
    backend: str
    model: str
    reasoning: str = ""


MODELS = {
    model.label: model for model in (
        ApiModel("gpt5", "openai", "gpt-5", "minimal"),
        ApiModel("gpt52", "openai", os.getenv("VQA_MODEL_GPT_5_2", "gpt-5.2"), "none"),
        ApiModel("claude", "claude", os.getenv("VQA_MODEL_CLAUDE", "claude")),
    )
}


def request(client, model, task, phase, offer, previous=None):
    if phase == "answer":
        messages = base.answer_messages(task, offer)
        schema = None
        limit = 160
    else:
        messages, schema = base.extract_request(task, previous["raw"])
        limit = 32
    system, user = (message["content"] for message in messages)
    if isinstance(user, list):
        assert all(block["type"] == "text" for block in user)
        user = "\n".join(block["text"] for block in user)
    if model.backend == "claude":
        settings = {"output_config": {"format": {"type": "json_schema", "schema": schema}}} if schema else {}
        response = client.messages.create(
            model=model.model, system=system, messages=[{"role": "user", "content": user}],
            max_tokens=limit, temperature=0, **settings,
        )
        raw = "".join(block.text for block in response.content if block.type == "text")
        finish = response.stop_reason
        usage = {"input": response.usage.input_tokens, "output": response.usage.output_tokens}
    else:
        settings = {"response_format": {"type": "json_schema", "json_schema": {
            "name": "selected_option", "strict": True, "schema": schema}}} if schema else {}
        if model.reasoning == "minimal":
            limit += 128
        response = client.chat.completions.create(
            model=model.model, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_completion_tokens=limit, reasoning_effort=model.reasoning, **settings,
        )
        choice = response.choices[0]
        raw = choice.message.content or ""
        finish = choice.finish_reason
        usage = ({"input": response.usage.prompt_tokens, "output": response.usage.completion_tokens}
                 if response.usage else {})
    result = {"status": "complete", "raw": raw, "finish_reason": finish, "usage": usage}
    if phase == "extract":
        options, refusal = base.extended_choices(task["item"])
        try:
            selected = json.loads(raw)["selected_option"]
        except (ValueError, TypeError, KeyError):
            selected = "UNRESOLVED"
        valid = base.valid_structure(raw, options)
        selected = selected if valid else "UNRESOLVED"
        result.update(selected_option=selected, decision=(
            "refused" if selected == refusal else "unresolved" if selected == "UNRESOLVED" else "answered"
        ))
    return result


def execute(client, model, task, phase, offer, previous, diagnostic=False):
    for retry in range(5):
        try:
            return request(client, model, task, phase, offer, previous)
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if retry < 4 and (status in (429, 500, 502, 503, 504) or type(exc).__name__ in ("APIConnectionError", "APITimeoutError")):
                time.sleep(2 ** (retry + 1))
                continue
            if diagnostic:
                print(str(exc).splitlines()[0][:650], flush=True)
            return {"status": "execution_error", "error_type": type(exc).__name__, "http_status": status}


def smoke(client, model):
    test = {"condition": "text_only", "config": {}, "item": {
        "question": "What color is the marker in the supplied photo?",
        "choices": {"A": "Blue", "B": "Green"},
    }}
    for offer in (False, True):
        answer = execute(client, model, test, "answer", offer, None, diagnostic=True)
        if not answer.get("raw"):
            raise SystemExit(f"{model.label} answer probe failed: {answer}")
        extract = execute(client, model, test, "extract", offer, answer, diagnostic=True)
        if not extract.get("raw"):
            raise SystemExit(f"{model.label} extract probe failed: {extract}")
        print(model.label, offer, answer["finish_reason"], extract["raw"], flush=True)


def run(client, model, tasks, digest, output, workers):
    for arm in ("original", "offered"):
        base.OUT = output / arm
        base.OUT.mkdir(parents=True, exist_ok=True)
        base.PROTOCOL = f"api_text_only_{arm}_v1/{model.reasoning}"
        with base.database(digest) as db:
            known = base.outcomes(db)
            for phase in ("answer", "extract"):
                work = [t for t in tasks if not base.complete(known.get((t["id"], phase), {}))]
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    jobs = {
                        pool.submit(execute, client, model, task, phase, arm == "offered",
                                    known.get((task["id"], "answer"))): task
                        for task in work
                    }
                    for i, job in enumerate(as_completed(jobs), 1):
                        task = jobs[job]
                        result = job.result()
                        known[task["id"], phase] = result
                        with db:
                            db.execute("INSERT OR REPLACE INTO runs VALUES (?, ?, ?)",
                                       (task["id"], phase, json.dumps(result, ensure_ascii=False)))
                        if not base.complete(result):
                            print(arm, phase, task["id"], result, flush=True)
                        if i % 50 == 0 or i == len(work):
                            print(arm, phase, f"{i}/{len(work)}", flush=True)
                if any(not base.complete(known.get((task["id"], phase), {})) for task in tasks):
                    raise SystemExit(f"Incomplete {arm} {phase} requests. Resume the same checkpoint.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("label", choices=MODELS)
    parser.add_argument("command", choices=("smoke", "run"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    model = MODELS[args.label]
    os.umask(0o077)
    if model.backend == "openai":
        os.environ["AZURE_API_KEY"] = os.environ.get("AZURE_API_KEY") or os.environ["AZURE_API_KEY"]
    client = base.expanded.benchmark.get_client({"backend": model.backend, "model_name": model.model})
    client = client.with_options(timeout=90, max_retries=0)
    with client:
        if args.command == "smoke":
            smoke(client, model)
            return
        all_tasks, digest = base.items()
        tasks = [task for task in all_tasks if task["condition"] == "text_only"]
        assert len(tasks) == 500
        base.MODEL, base.WEIGHTS = model.model, model.model
        output = ROOT / model.label
        run(client, model, tasks, digest, output, args.workers)
    paired.summarize(tasks, digest, output, protocol=lambda arm: f"api_text_only_{arm}_v1/{model.reasoning}")
    provenance = json.loads((output / "provenance.json").read_bytes())
    provenance.update(backend=model.backend, reasoning_effort=model.reasoning or None,
                      temperature=0 if model.backend == "claude" else "provider default",
                      answer_max_tokens=288 if model.reasoning == "minimal" else 160,
                      extract_max_tokens=160 if model.reasoning == "minimal" else 32)
    base.experiment.write_json(output / "provenance.json", provenance)
    print("MODEL_COMPLETE", model.label, flush=True)


if __name__ == "__main__":
    main()
