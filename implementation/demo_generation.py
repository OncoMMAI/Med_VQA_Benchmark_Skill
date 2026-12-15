"""Run the ten brain pipeline stages with deterministic, synthetic model replies."""

import importlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch


def demo():
    """Run in a temporary directory without reading local assets or contacting any API."""
    random.seed(42)
    source = Path(__file__).resolve().parent / "vqa_generation/pipelines/brain_mri"
    with TemporaryDirectory(prefix="mcq-demo-") as tmp:
        p = Path(tmp)
        code = p / "brain"
        code.mkdir()
        (code / "assets").mkdir()
        (code / "assets/llm_config.json").write_text('{"max_workers":1}')
        for f in [*source.glob("s*.py"), source / "llm_utils.py"]:
            shutil.copyfile(f, code / f.name)
        for sub in ("prompts", "templates"):
            (code / sub).mkdir()
            for f in (source / sub).glob("*.txt"):
                shutil.copyfile(f, code / sub / f.name)
        reports = p / "synthetic.csv"
        reports.write_text(
            "mrn,accession,notes\ndemoID,demoExam,Synthetic marker on the left.\n"
        )
        sys.path.insert(0, str(code))
        os.environ["VQA_OUTPUT_DIR"] = tmp
        os.environ["VQA_LLM_MAX_WORKERS"] = "1"
        import llm_utils

        replies = {
            1: dict(cancer_tag="yes", report_type="demo", cancer_type="synthetic"),
            2: dict(
                findings="Synthetic marker on the left.", impression="Marker visible."
            ),
            3: dict(marker=["Yes", "No"]),
            4: dict(marker="Is there a synthetic marker?"),
            5: dict(marker="Yes"),
            6: [dict(observed="Yes", normalized="Yes")],
            8: [
                dict(
                    question="On which side is the synthetic marker?",
                    options=["A. Left", "B. Right"],
                    answer="A",
                    cognitive_level="perception",
                )
            ],
            10: {"pass": True},
        }
        for stage in range(1, 11):
            mod = next(code.glob(f"s{stage}_*.py")).stem
            with patch.object(
                llm_utils, "call_llm", return_value=json.dumps(replies.get(stage))
            ) as stub:
                module = importlib.import_module(mod)
                if stage == 1:
                    module.main(str(reports))
                else:
                    module.main()
                if stage in replies:
                    assert stub.call_count == (2 if stage == 10 else 1), mod
            if stage == 3:
                assert json.loads((code / "assets/schema.json").read_text()) == {
                    "demo": replies[3]
                }
            if stage == 4:
                assert (
                    "Is there a synthetic marker?"
                    in (code / "assets/templates.py").read_text()
                )
        output = json.loads((p / "vqa_dataset_qc.json").read_text())
        assert len(output) == 2
        for q in output:
            correct = q["options"][ord(q["answer"]) - 65][3:]
            assert correct == {"type1": "Yes", "type2": "Left"}[q["question_type"]]
        print(
            "PASS: ten stages, two synthetic questions and correctly remapped answer labels"
        )


if __name__ == "__main__":
    demo()
