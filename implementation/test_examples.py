"""Synthetic, offline tests for the reader and liver examples."""
import json
import sys
from pathlib import Path
import pytest
from benchmark.analysis.reader_agreement import agreement

ROOT = Path(__file__).parent

def test_agreement():
    assert agreement([[0, 0], [5, 5]]) == dict(raw=1, ac2=1, weighted_kappa=1)
    assert agreement([[0, 5], [5, 0]])['raw'] == 0
    with pytest.raises(ValueError):
        agreement([[6, 0]])

def test_mri(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "datasets/liver_mri/preparation"))
    from example_prompt import build_request
    from convert_liver_mri import convert_universal_to_general
    prompt = json.loads(build_request("Synthetic finding", ["AP"])[1]["content"])
    assert len(prompt["fields"]) == 20
    result = convert_universal_to_general(
        {"U1_any_lesion": {"answer": "Yes", "phase": ["AP"]}}, "synthetic")
    assert result[0]["choices"][result[0]["correct_answer"]] == "Yes"

def test_ct(monkeypatch):
    path = ROOT / "datasets/liver_ct/preparation"
    monkeypatch.syspath_prepend(str(path))
    from conversation_prompts_liver_ct import build_user_prompt
    j = json.loads(build_user_prompt("synthetic", "", "", []))
    assert len(j["universal_question_specs"]) == 13
    assert "evidence" in json.loads((path / "archived_output_schema.json").read_text())["specific_questions"][0]
