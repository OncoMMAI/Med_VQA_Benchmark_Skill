import json
import requests
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pydantic import BaseModel, field_validator
from typing import Literal, List
from tqdm import tqdm

# --- Configuration ---
API_URL = os.getenv("VQA_OPENAI_URL", "http://localhost:8003/v1/chat/completions")
MODEL_NAME = os.getenv("VQA_OPENAI_MODEL", "local")
INPUT_FILE = os.path.join(os.getenv("VQA_SOURCE_DIR", "./vqa_generation/data_sources"), "lung_ct/reports.json")
OUTPUT_FILE = os.path.join(os.getenv("VQA_ARTIFACTS_DIR", "./artifacts"), "vqa_generation/lung_ct/current/type2_all.json")
CHECKPOINT_FILE = os.path.join(os.getenv("VQA_ARTIFACTS_DIR", "./artifacts"), "vqa_generation/lung_ct/current/type2_checkpoint.jsonl")
MAX_WORKERS = 8

# --- Validation Model ---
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

def get_prompt(report_text):
    return f"""You are an expert medical VQA question designer specializing in lung CT imaging. Given the radiology report below, generate between 5 and 10 multiple-choice questions that focus EXCLUSIVELY on pulmonary/lung-related findings.

SCOPE — Only generate questions about:
- Lung parenchyma: nodules, masses, ground-glass opacities, consolidation, emphysema, fibrosis, atelectasis
- Airways: bronchiectasis, peribronchial thickening, airway abnormalities
- Pleura: pleural effusion, pleural thickening, pneumothorax
- Mediastinal lymphadenopathy (relevant to lung staging)
- Lung-RADS classification and lung cancer screening findings

DO NOT generate questions about: heart size, cardiomegaly, coronary artery calcification, pericardial effusion, aortic/arterial wall calcification, hiatal hernia, liver, spleen, kidney, spine, ribs, or any non-pulmonary findings.

Rules:
1. VISUAL ANSWERABILITY: Every question must be answerable from the lung CT image alone. Do not ask about patient history, lab values, or symptoms.
2. COGNITIVE DIVERSITY: Cover different levels —
   - Perception: what pulmonary structures or findings are visible
   - Characterization: properties of the lung finding (size, shape, location, margins, density)
   - Diagnosis: most likely pulmonary interpretation
3. ANSWER QUALITY: Each question has exactly 4 options (A/B/C/D), except yes/no questions which have 2 (A/B). The correct answer must be unambiguous. Distractors should be clinically plausible but clearly wrong given the report.
4. If the report contains NO lung-related findings, return an empty array: []

Return a JSON array. Each element:
{{
  "question": "...",
  "options": ["A. ...", "B. ...", "C. ...", "D. ..."],
  "answer": "A",
  "cognitive_level": "perception" | "characterization" | "diagnosis"
}}

Return ONLY the JSON array. No explanation.

Report:
{report_text}
"""

def process_report(report):
    acc = report.get("acc", "unknown")
    prompt = get_prompt(report["note_processed"])
    
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.7,
    }

    try:
        response = requests.post(API_URL, json=payload, timeout=180)
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]

        raw_items = robust_json_extract(content)
        valid_items = []
        for item in raw_items:
            try:
                validated = MCQ.model_validate(item)
                item_dict = validated.model_dump()
                item_dict["image_id"] = acc
                valid_items.append(item_dict)
            except Exception:
                continue
        return acc, valid_items
    except Exception as e:
        print(f"[ERROR] report {acc}: {e}")
        return acc, None

def main():
    with open(INPUT_FILE, 'r') as f:
        reports = json.load(f)
    
    done_accs = set()
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, 'r') as f:
            for line in f:
                item = json.loads(line)
                done_accs.add(item["image_id"])
    
    pending_reports = [r for r in reports if r.get("acc") not in done_accs]
    print(f"Total reports: {len(reports)} | Already done: {len(done_accs)} | Pending: {len(pending_reports)}")
    
    all_questions = []
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_report = {executor.submit(process_report, r): r for r in pending_reports}
        
        with open(CHECKPOINT_FILE, 'a') as cp_file:
            for future in tqdm(as_completed(future_to_report), total=len(pending_reports), desc="Generating Type 2 MCQs"):
                acc, questions = future.result()
                if questions:
                    for q in questions:
                        cp_file.write(json.dumps(q) + "\n")
                        all_questions.append(q)
                else:
                    print(f"Failed or empty response for {acc}")

    # Final Export
    # Load everything from checkpoint to ensure completeness
    final_qs = []
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, 'r') as f:
            for line in f:
                final_qs.append(json.loads(line))
    
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(final_qs, f, indent=2)
    
    print(f"Successfully generated {len(final_qs)} Type 2 questions. Saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
