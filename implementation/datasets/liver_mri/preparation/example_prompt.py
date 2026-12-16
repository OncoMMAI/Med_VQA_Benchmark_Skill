"""Reconstructed example for new reports. The historical MRI prompt is unavailable."""
import json
from convert_liver_mri import MRI_UNIVERSAL_QUESTION_SPECS

def build_request(report: str, phases: list[str]) -> list[dict]:
    """Build messages in memory. Does not store or transmit anything."""
    instructions = (
        "Create liver MRI questions only for findings supported by this report. "
        "For universal_answers use the supplied field ids and listed answer text. "
        "Omit unsupported fields. For specific_questions use only imaging findings "
        "visible on the listed phases, with 2 to 5 distinct options and one answer. "
        "Exclude patient identifiers and references to the report. Return JSON only."
    )
    payload = {
        "fields": MRI_UNIVERSAL_QUESTION_SPECS, "phases": phases, "report": report,
        "format": {
            "universal_answers": {"field_id": {"answer": "option text", "phase": ["phase code"]}},
            "specific_questions": [{"template_id": "topic", "question": "question text",
                "options": {"A": "choice", "B": "choice"}, "correct_option": "A",
                "phase": ["phase code"]}]
        }
    }
    return [{"role": "system", "content": instructions},
            {"role": "user", "content": json.dumps(payload)}]
