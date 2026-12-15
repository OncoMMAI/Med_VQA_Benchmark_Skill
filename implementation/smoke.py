"""Offline test of real question builders, grid code, scoring and weighting."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

base = Path(__file__).resolve().parent
brain = base / "vqa_generation/pipelines/brain_mri"
sys.path[:0] = [str(base / "benchmark/scripts"), str(base / "benchmark"), str(brain)]
from vqa_generation.skill.type1_mcq import generate_type1_mcqs
from benchmark_vqa import _slices_to_grids, build_user_prompt, parse_llm_output
from round2_extensions import balanced, names
from round2_repeated import partners
from revision_filter_risk_pilot import risk_prompt
import s8_type2_mcq


def demo():
    """Generate synthetic questions and test both input conditions offline."""
    answers = ["Yes", "No"]
    stem = "Is the synthetic marker present?"
    records = [dict(report_type="demo", structured={"marker": v}) for v in answers]
    items = generate_type1_mcqs(
        records, {"marker": answers}, {"demo": {"marker": answers}}, {"marker": stem}
    )
    assert [q["answer"] for q in items] == ["A", "B"]
    fake = dict(
        question=stem,
        options=["A. Yes", "B. No"],
        answer="A",
        cognitive_level="perception",
    )
    with patch.object(s8_type2_mcq, "call_llm", return_value=json.dumps([fake, {}])):
        _, generated = s8_type2_mcq.process_report(
            dict(
                report_id="demo",
                parsed_findings="Synthetic marker present.",
                parsed_impression="Marker visible.",
            )
        )
    assert len(generated) == 1 and generated[0]["answer"] == "A"
    assert all(
        risk_prompt(d) == (base / "prompts/screening" / (d + ".txt")).read_text()
        for d in ["liver_ct", "liver_mri", "brain_mri_new", "pdgm_new", "lung_ct"]
    )
    grids = _slices_to_grids(np.ones((37, 8, 12), dtype=np.uint8))
    assert len(grids) == 2 and grids[0].size == (48, 72)
    prompts = [
        build_user_prompt(
            dict(question=q["question"], choices={v[0]: v[3:] for v in q["options"]}), 1
        )
        for q in items
    ]
    assert prompts[0] == prompts[1]
    # Three A references and one B. The blind stub always selects A.
    rows = []
    for i, item in enumerate([items[0]] * 3 + [items[1]]):
        row = dict(template="marker", patient=i, pos=item["answer"])
        for arm, images in [("blind", []), ("standard", grids)]:
            code = "B" if images and i in [2, 3] else "A"
            raw = json.dumps(dict(rationale="stub", final_answer=code))
            for m in names:
                row[arm + m] = int(
                    parse_llm_output(raw)["final_answer"] == item["answer"]
                )
        rows.append(row)
    z = pd.DataFrame(rows)
    assert partners(z, 1).tolist() == [1, 1, 1, 3]
    est, draws = balanced(z, 100)
    assert np.allclose(est[0], 5 / 6) and np.allclose(est[1], 0.5)
    assert np.isfinite(draws).all()
    print(
        "PASS: synthetic Type 1 and 2, prompts, grids, answer parsing, matched pairs and balanced accuracy"
    )


if __name__ == "__main__":
    demo()
