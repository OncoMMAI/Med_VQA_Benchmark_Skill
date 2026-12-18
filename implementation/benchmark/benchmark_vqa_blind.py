"""Blind text-only baseline for the VQA benchmark.

Same pipeline as benchmark_vqa.py, but never sends images to the model.
Reuses every helper (client setup, prompt builders, parsing, sampling,
threading, save logic, summary) by monkey-patching two module-level
hooks before delegating to benchmark_vqa.main():

  1. process_question  → process_question_blind  (skip image loading;
                          call_model with images=[]).
  2. _question_images_present → _is_valid_question  (so cfg's
                          valid_only:true means "keep questions whose
                          is_valid==True", not "image files present").

Usage:
    python3 benchmark_vqa_blind.py path/to/config.yaml
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict

if __package__:
    from . import benchmark_vqa as bv
else:
    import benchmark_vqa as bv


def _is_valid_question(case_data: Dict[str, Any], q: Dict[str, Any],
                        cfg: Dict[str, Any]) -> bool:
    return bool(q.get("is_valid", True))


def process_question_blind(client: Any, cfg: Dict[str, Any],
                            case: Dict[str, Any],
                            question: Dict[str, Any]) -> Dict[str, Any]:
    qid = question["question_id"]
    cid = case["case_id"]
    max_retries = cfg.get("max_retries", 3)
    debug = cfg.get("debug", False)
    last_error = None

    for attempt in range(max_retries):
        try:
            llm_output = bv.call_model(client, cfg, question, [])
            predicted = llm_output["final_answer"]
            return {
                "status": "success",
                "question_id": qid,
                "case_id": cid,
                "llm_answer": predicted,
                "llm_answer_text": (question.get("choices") or {}).get(predicted, ""),
                "llm_raw": llm_output,
                "is_correct": predicted == question.get("correct_answer"),
            }
        except Exception as exc:
            last_error = exc
            if debug:
                raise RuntimeError(
                    f"[debug] LLM error on {qid} (attempt {attempt+1}): {exc}"
                ) from exc
            if attempt < max_retries - 1:
                time.sleep(2 * (attempt + 1))

    return {
        "status": "error",
        "question_id": qid,
        "case_id": cid,
        "error": f"LLM error after {max_retries} retries: {last_error}",
    }


_load_config = bv.load_config


def blind_config(path):
    """Keep blind predictions separate when sharing the standard YAML."""
    cfg = _load_config(path)
    output = Path(cfg["output_file"])
    if "standard" in output.parts:
        parts = list(output.parts)
        parts[len(parts) - 1 - parts[::-1].index("standard")] = "blind"
        output = Path(*parts)
    if not output.stem.endswith("_blind"):
        output = output.with_name(output.stem + "_blind" + output.suffix)
    cfg["output_file"] = str(output)
    return cfg


if __name__ == "__main__":
    bv.load_config = blind_config
    bv.process_question = process_question_blind
    bv._question_images_present = _is_valid_question
    bv.main()
