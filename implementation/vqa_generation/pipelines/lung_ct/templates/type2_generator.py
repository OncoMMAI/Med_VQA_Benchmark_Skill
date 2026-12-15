import json
import os
import pathlib
from pydantic import BaseModel, field_validator
from typing import Literal, List

# Pydantic model for validation
class MCQ(BaseModel):
    question: str
    options: List[str]
    answer: Literal["A", "B", "C", "D"]
    cognitive_level: Literal["perception", "characterization", "diagnosis"]

    @field_validator("options")
    @classmethod
    def check_option_count(cls, v):
        if len(v) not in (2, 4):
            raise ValueError(f"expected 2 or 4 options, got {len(v)}")
        return v

def robust_json_extract(raw: str) -> List[dict]:
    start = raw.find("[")
    end = raw.rfind("]")
    if start == -1 or end == -1:
        raise ValueError("no JSON array found in response")
    return json.loads(raw[start:end + 1])

def process_report(report, prompt_template, llm_func):
    prompt = prompt_template.format(report_text=report["note_processed"])
    try:
        raw_response = llm_func(prompt)
        raw_items = robust_json_extract(raw_response)
        valid_items = []
        for item in raw_items:
            try:
                valid_items.append(MCQ.model_validate(item).model_dump())
            except Exception:
                continue
        return valid_items
    except Exception as e:
        print(f"Error processing report {report.get('acc')}: {e}")
        return []

if __name__ == "__main__":
    # This script is a template. In a real scenario, llm_func would call an API.
    # For this environment, we'll implement the logic to be called by the main agent.
    print("Type 2 Generator script initialized.")
