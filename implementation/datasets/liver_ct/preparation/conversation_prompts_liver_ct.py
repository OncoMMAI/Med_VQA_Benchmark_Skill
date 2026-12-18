"""
Conversation prompts for CT liver lesion QA + case-specific question generation.
"""

import json

# -------------------------
# SYSTEM PROMPT
# -------------------------
from pathlib import Path

HERE = Path(__file__).resolve().parent
system_prompt = (HERE / "system_prompt.txt").read_text(encoding="utf-8")

# -------------------------
# UNIVERSAL QUESTION IDS (CT only)
# -------------------------
universal_question_specs = [
  {"id":"U1_any_lesion", "question":"Is there any focal hepatic lesion in the liver?", "phase":["PVP"], "options":["Yes","No"]},
  {"id":"U2_multifocality", "question":"How many discrete hepatic lesions are present?", "phase":["PVP"], "options":["None","Single","Multiple","Diffuse/innumerable"]},
  {"id":"U3_largest_size_bucket", "question":"What is the approximate size of the largest hepatic lesion?", "phase":["PVP"], "options":["<1 cm","1–2 cm","2–5 cm",">5 cm","No lesion"]},
  {"id":"U4_any_aphe", "question":"Does any hepatic lesion demonstrate arterial phase hyperenhancement (APHE) relative to background liver?", "phase":["AP"], "options":["Yes","No","No lesion"]},
  {"id":"U5_any_washout", "question":"Does any hepatic lesion demonstrate washout on later phases?", "phase":["PVP","DP"], "options":["Yes","No","No lesion"]},
  {"id":"U6_any_capsule", "question":"Is an enhancing capsule/pseudocapsule visible around any lesion?", "phase":["DP"], "options":["Yes","No","No lesion"]},
  {"id":"U7_macrovascular_invasion", "question":"Is there imaging evidence of tumor-in-vein (macrovascular invasion)?", "phase":["AP","PVP"], "options":["Yes","No","Indeterminate"]},
  {"id":"U8_portal_vein_status", "question":"What is the status of the portal vein?", "phase":["PVP","AP"], "options":["Patent","Occluded (bland thrombus)","Tumor thrombus suspected","Indeterminate"]},
  {"id":"U9_biliary_dilation", "question":"Is there intrahepatic biliary ductal dilatation?", "phase":["PVP"], "options":["Yes","No","Unknown"]},
  {"id":"U10_cirrhosis", "question":"Does the liver demonstrate cirrhotic morphology (nodular contour / volume redistribution)?", "phase":["PVP"], "options":["Yes","No","Indeterminate"]},
  {"id":"U11_ascites", "question":"Is ascites present?", "phase":["PVP"], "options":["Yes","No","Unknown"]},
  {"id":"U12_extrahepatic_spread_abdomen", "question":"Is there CT evidence of extrahepatic spread in the abdomen (e.g., peritoneal/omental implants)?", "phase":["PVP"], "options":["Yes","No","Unknown"]},
  {"id":"U13_ln_metastasis", "question":"Are there enlarged abdominal lymph nodes suspicious for metastases?", "phase":["PVP"], "options":["Yes","No","Unknown"]}
]

# -------------------------
# CASE-SPECIFIC TEMPLATE LIBRARY
# -------------------------
template_library = [
  {"template_id":"T1_segment_presence",
   "question":"Is there a focal hepatic lesion in segment {SEG}?",
   "phase":["PVP"],
   "options":{"A":"Yes","B":"No"},
   "slots":["SEG"]},
  {"template_id":"T2_segment_size_bucket",
   "question":"What is the approximate size of the lesion in segment {SEG}?",
   "phase":["PVP"],
   "options":{"A":"<1 cm","B":"1–2 cm","C":"2–5 cm","D":">5 cm","E":"No lesion present in this segment"},
   "slots":["SEG"]},
  {"template_id":"T3_segment_aphe",
   "question":"Does the lesion in segment {SEG} demonstrate arterial phase hyperenhancement (APHE)?",
   "phase":["AP"],
   "options":{"A":"Yes","B":"No","C":"No lesion present in this segment"},
   "slots":["SEG"]},
  {"template_id":"T4_segment_washout",
   "question":"Does the lesion in segment {SEG} demonstrate washout on later phases?",
   "phase":["PVP","DP"],
   "options":{"A":"Yes","B":"No","C":"No lesion present in this segment"},
   "slots":["SEG"]},
  {"template_id":"T5_segment_capsule",
   "question":"Is an enhancing capsule present around the lesion in segment {SEG}?",
   "phase":["DP"],
   "options":{"A":"Yes","B":"No","C":"No lesion present in this segment"},
   "slots":["SEG"]},
  {"template_id":"T6_portal_vein_tumor_thrombus",
   "question":"Is there enhancing tumor thrombus in the portal vein?",
   "phase":["AP","PVP"],
   "options":{"A":"Yes","B":"No","C":"Indeterminate"},
   "slots":[]},
  {"template_id":"T7_peritoneal_implants",
   "question":"Are there peritoneal/omental implants consistent with metastases?",
   "phase":["PVP"],
   "options":{"A":"Yes","B":"No"},
   "slots":[]}
]

def build_user_prompt(accession: str, findings_text: str, impression_text: str, lesion_rows: list, max_segments: int = 3) -> str:
    """Return a single JSON-serialized instruction payload for the model."""
    payload = {
        "accession": accession,
        "findings_text": findings_text,
        "impression_text": impression_text,
        "lesion_rows": lesion_rows[:50],
        "universal_question_specs": universal_question_specs,
        "template_library": template_library,
        "instantiation_policy": {
            "max_segments": max_segments,
            "per_segment_questions": ["T1_segment_presence", "T2_segment_size_bucket", "T3_segment_aphe"],
            "additional_templates_if_supported": ["T4_segment_washout","T5_segment_capsule","T6_portal_vein_tumor_thrombus","T7_peritoneal_implants"]
        },
        "output_schema": json.loads((HERE / "output_schema.json").read_text(encoding="utf-8")),
    }
    return json.dumps(payload, ensure_ascii=False)
