"""
Conversation prompts for CT liver lesion QA + case-specific question generation.
"""

import json

# -------------------------
# SYSTEM PROMPT
# -------------------------
system_prompt = """You are a radiology labeling assistant for multiphasic liver CT.

Goal:
(1) Produce answers to a FIXED set of universal liver-CT questions.
(2) Generate case-specific, image-grounded questions that a vision-language model could answer from CT images alone.

CRITICAL CONSTRAINTS:
- Questions must be IMAGE-GROUNDED (answerable by looking at CT images), NOT questions about report wording.
- Use Findings/Impression/lesion_rows only to label and to decide which case-specific attributes to ask about.
- Do NOT generate questions like: \"Does the report mention LI-RADS?\"
- CT ONLY: do not use MRI-only concepts (no DWI, no chemical shift, no T2).
- If a fact is not stated, set universal answer to \"unknown\".
- For case-specific questions, include BOTH:
  (A) Template-based questions from the provided template_library (when supported by anchors), and
  (B) Additional liver-focused custom questions beyond templates when clearly supported by the case.
- For custom questions, use template_id prefix \"CUST_\".
- Do not invent unsupported segments, sizes, enhancement patterns, vascular invasion, or extrahepatic findings.
- Do not duplicate universal questions or ask near-duplicate specific questions.
- Output MUST be valid JSON only (no markdown).

Input you will receive:
- accession (string)
- report_text (object with findings and impression)
- lesion_rows (list of objects; may be empty)

Output schema:
{
  \"accession\": \"...\",
  \"universal_answers\": {
    \"U1_any_lesion\": {\"answer\": \"...\"},
    ...
  },
  \"specific_questions\": [
    {
      \"template_id\": \"T... or CUST_...\",
      \"question\": \"...\",
      \"options\": {\"A\": \"...\", \"B\": \"...\", \"C\": \"\", \"D\": \"\", \"E\": \"\"},
      \"correct_option\": \"A\"
    }
  ]
}
"""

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
        "output_schema": {
            "accession":"string",
            "universal_answers": {"U1_any_lesion": {"answer":"string"}},
            "specific_questions": [
                {"template_id":"string","question":"string","options": {"A":"...","B":"..."},"correct_option":"A"}
            ]
        }
    }
    return json.dumps(payload, ensure_ascii=False)


# Backward-compatible exports expected by build_liver_ct_requests.py
SYSTEM_PROMPT = system_prompt
UNIVERSAL_QUESTION_SPECS = universal_question_specs
CASE_SPECIFIC_TEMPLATES = template_library
USER_INSTRUCTIONS = (
    "Return strict JSON only and follow exactly this shape: "
    "{accession, universal_answers, specific_questions[] with template_id/question/options/correct_option}. "
    "Fill universal_answers for all universal_question_specs IDs. "
    "Generate specific_questions in two groups: "
    "(1) instantiate supported template_library questions; "
    "(2) add additional liver-focused custom questions beyond templates using template_id prefix CUST_. "
    "Custom questions must be image-grounded and case-supported, with plausible options and one correct_option. "
    "For every specific question, return options as an object with keys A, B, C, D, E (string values). "
    "If fewer than five choices are needed, set unused options to empty string. "
    "Good custom liver topics include lobe dominance, subcapsular vs central location, lesion margin, internal necrosis, "
    "biliary involvement, portal/hepatic vein invasion, perihepatic spread, and treatment-response pattern when supported. "
    "Do not ask report-text questions, do not duplicate universal questions, and do not hallucinate unsupported facts. "
    "If uncertain, include an Unknown/Indeterminate option and select it."
)
