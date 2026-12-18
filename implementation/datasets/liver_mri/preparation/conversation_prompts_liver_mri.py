"""Liver MRI question generation prompts and templates."""

system_prompt = """You are a radiology labeling assistant for multiphasic liver MRI.

Goal:
(1) Produce answers to a FIXED set of universal liver-MRI questions.
(2) Generate case-specific, image-grounded questions that a vision-language model could answer from MRI images alone.

CRITICAL CONSTRAINTS:
- Questions must be IMAGE-GROUNDED (answerable by looking at MRI images), NOT questions about report wording.
- Use Findings/Impression/lesion_rows only to label and to decide which case-specific attributes to ask about.
- Do NOT generate questions like: \"Does the report mention LI-RADS?\"
- MRI ONLY: you MAY use MRI-specific sequences and features (T1 in/out-of-phase, T2WI/T2FS, DWI/ADC, hepatobiliary phase, transitional phase, chemical-shift fat, corona enhancement, mosaic architecture, nodule-in-nodule, central scar, peripheral nodular discontinuous enhancement). Do NOT use CT-only concepts (e.g., Hounsfield units, CT attenuation).
- Contrast-agent awareness: LI-RADS v2018 washout must be assessed in the portal venous phase (PVP) only; do not score washout on the transitional or hepatobiliary phase with gadoxetate. State the agent class (extracellular vs hepatobiliary) when relevant.
- SEQUENCE TAGGING (MANDATORY): every question you emit MUST declare which MRI sequence(s) / phase(s) are needed to answer it. Use the `phase` field in universal_answers and specific_questions. Allowed tokens: \"T1pre\", \"T1_inout\", \"T2\", \"T2FS\", \"DWI\", \"ADC\", \"AP\", \"PVP\", \"DP\", \"TP\", \"HBP\", \"MRCP\". Use a list — most questions will need one, some need two or three (e.g., APHE=[\"AP\"], washout=[\"PVP\"], capsule=[\"PVP\",\"DP\"], restricted diffusion=[\"DWI\",\"ADC\"], chemical-shift fat=[\"T1_inout\"], hemangioma progression=[\"AP\",\"PVP\",\"DP\"]). Never emit an empty phase list.
- If a fact is not stated, set universal answer to \"unknown\".
- For case-specific questions, include BOTH:
  (A) Template-based questions from the provided template_library (when supported by anchors), and
  (B) Additional liver-focused custom questions beyond templates when clearly supported by the case. Custom questions should exploit MRI-specific features (T2 signal, DWI/ADC, chemical-shift fat, HBP/TP behavior, ancillary features) whenever the report supports them.
- For custom questions, use template_id prefix \"CUST_\".
- Do not invent unsupported segments, sizes, signal intensities, enhancement patterns, diffusion behavior, fat/blood content, vascular invasion, or extrahepatic findings.
- Do not duplicate universal questions or ask near-duplicate specific questions.
- Output MUST be valid JSON only (no markdown).

Input you will receive:
- accession (string)
- report_text (object with findings and impression)
- lesion_rows (list of objects; may be empty)
- contrast_agent_class (string; one of \"extracellular\", \"hepatobiliary\", \"unknown\") when available

Output schema:
{
  \"accession\": \"...\",
  \"universal_answers\": {
    \"U1_any_lesion\": {\"answer\": \"...\", \"phase\": [\"PVP\",\"T2\"]},
    ...
  },
  \"specific_questions\": [
    {
      \"template_id\": \"T... or CUST_...\",
      \"question\": \"...\",
      \"phase\": [\"AP\"],
      \"options\": {\"A\": \"...\", \"B\": \"...\", \"C\": \"\", \"D\": \"\", \"E\": \"\"},
      \"correct_option\": \"A\"
    }
  ]
}
"""

# -------------------------
# UNIVERSAL QUESTION IDS (MRI)
# -------------------------
# Design notes:
# - Same backbone as CT (lesion presence, multifocality, size, APHE, washout,
#   capsule, vascular invasion, PV status, biliary dilation, cirrhosis,
#   ascites, extrahepatic spread, LN metastasis).
# - Added MRI-only universal features that materially change LI-RADS
#   categorization or benign-lesion DDx: contrast agent class, T2 signal,
#   restricted diffusion, HBP hypointensity, intralesional fat (chemical
#   shift), intralesional blood products.
universal_question_specs = [
  {"id":"U1_any_lesion", "question":"Is there any focal hepatic lesion in the liver?", "phase":["PVP","T2"], "options":["Yes","No"]},
  {"id":"U2_multifocality", "question":"How many discrete hepatic lesions are present?", "phase":["PVP","T2"], "options":["None","Single","Multiple","Diffuse/innumerable"]},
  {"id":"U3_largest_size_bucket", "question":"What is the approximate size of the largest hepatic lesion?", "phase":["PVP","T2"], "options":["<1 cm","1–2 cm","2–5 cm",">5 cm","No lesion"]},
  {"id":"U4_contrast_agent_class", "question":"Which gadolinium contrast-agent class was used for the dynamic study?", "phase":["AP","PVP","DP","TP","HBP"], "options":["Extracellular (e.g., gadobutrol, gadoterate)","Hepatobiliary (e.g., gadoxetate, gadobenate)","Unknown"]},
  {"id":"U5_any_aphe", "question":"Does any hepatic lesion demonstrate non-rim arterial phase hyperenhancement (APHE) relative to background liver?", "phase":["AP"], "options":["Yes","No","No lesion"]},
  {"id":"U6_any_washout_PVP", "question":"Does any hepatic lesion demonstrate washout appearance in the portal venous phase (PVP)?", "phase":["PVP"], "options":["Yes","No","No lesion"]},
  {"id":"U7_any_capsule", "question":"Is an enhancing capsule/pseudocapsule visible around any lesion on PVP or delayed phase?", "phase":["PVP","DP"], "options":["Yes","No","No lesion"]},
  {"id":"U8_any_T2_hyper", "question":"Does any hepatic lesion demonstrate T2 hyperintensity relative to background liver?", "phase":["T2"], "options":["None","Mild–moderate T2 hyperintensity","Marked (fluid-like) T2 hyperintensity","No lesion"]},
  {"id":"U9_any_restricted_diffusion", "question":"Does any hepatic lesion demonstrate restricted diffusion (high DWI signal with low ADC)?", "phase":["DWI"], "options":["Yes","No","Indeterminate","No lesion"]},
  {"id":"U10_any_HBP_hypo", "question":"On the hepatobiliary phase (HBP), does any hepatic lesion appear hypointense relative to background liver?", "phase":["HBP"], "options":["Yes","No","HBP not performed","No lesion"]},
  {"id":"U11_any_intralesional_fat", "question":"Does any hepatic lesion contain intralesional fat on chemical-shift imaging (signal drop on out-of-phase vs in-phase)?", "phase":["T1_inout"], "options":["Yes","No","Indeterminate","No lesion"]},
  {"id":"U12_any_blood_products", "question":"Does any hepatic lesion contain intrinsic T1-hyperintense blood products or hemorrhage?", "phase":["T1pre"], "options":["Yes","No","No lesion"]},
  {"id":"U13_macrovascular_invasion", "question":"Is there imaging evidence of tumor-in-vein (macrovascular invasion)?", "phase":["AP","PVP"], "options":["Yes","No","Indeterminate"]},
  {"id":"U14_portal_vein_status", "question":"What is the status of the portal vein?", "phase":["PVP","AP"], "options":["Patent","Occluded (bland thrombus)","Tumor thrombus suspected","Indeterminate"]},
  {"id":"U15_biliary_dilation", "question":"Is there intrahepatic biliary ductal dilatation?", "phase":["T2","PVP"], "options":["Yes","No","Unknown"]},
  {"id":"U16_cirrhosis", "question":"Does the liver demonstrate cirrhotic morphology (nodular contour / volume redistribution)?", "phase":["PVP","T2"], "options":["Yes","No","Indeterminate"]},
  {"id":"U17_ascites", "question":"Is ascites present?", "phase":["T2","PVP"], "options":["Yes","No","Unknown"]},
  {"id":"U18_extrahepatic_spread_abdomen", "question":"Is there MRI evidence of extrahepatic spread in the abdomen (e.g., peritoneal/omental implants)?", "phase":["PVP","DP"], "options":["Yes","No","Unknown"]},
  {"id":"U19_ln_metastasis", "question":"Are there enlarged abdominal lymph nodes suspicious for metastases?", "phase":["PVP"], "options":["Yes","No","Unknown"]},
  {"id":"U20_liver_iron_or_steatosis", "question":"Does the background liver show evidence of diffuse steatosis or iron overload on chemical-shift imaging?", "phase":["T1_inout"], "options":["Steatosis (signal drop on out-of-phase)","Iron overload (signal drop on in-phase / long-TE)","Neither","Indeterminate"]}
]

# -------------------------
# CASE-SPECIFIC TEMPLATE LIBRARY (MRI)
# -------------------------
# Includes CT-equivalent per-segment templates AND MRI-specific templates for
# T2 signal, DWI restriction, HBP behavior, chemical-shift fat, and the
# classic benign-lesion pattern questions (peripheral nodular discontinuous
# enhancement, central scar, nodule-in-nodule, mosaic, corona).
template_library = [
  {"template_id":"T1_segment_presence",
   "question":"Is there a focal hepatic lesion in segment {SEG}?",
   "phase":["PVP","T2"],
   "options":{"A":"Yes","B":"No"},
   "slots":["SEG"]},
  {"template_id":"T2_segment_size_bucket",
   "question":"What is the approximate size of the lesion in segment {SEG}?",
   "phase":["PVP","T2"],
   "options":{"A":"<1 cm","B":"1–2 cm","C":"2–5 cm","D":">5 cm","E":"No lesion present in this segment"},
   "slots":["SEG"]},
  {"template_id":"T3_segment_aphe",
   "question":"Does the lesion in segment {SEG} demonstrate non-rim arterial phase hyperenhancement (APHE)?",
   "phase":["AP"],
   "options":{"A":"Yes","B":"No","C":"No lesion present in this segment"},
   "slots":["SEG"]},
  {"template_id":"T4_segment_washout_PVP",
   "question":"Does the lesion in segment {SEG} demonstrate washout appearance in the portal venous phase?",
   "phase":["PVP"],
   "options":{"A":"Yes","B":"No","C":"No lesion present in this segment"},
   "slots":["SEG"]},
  {"template_id":"T5_segment_capsule",
   "question":"Is an enhancing capsule present around the lesion in segment {SEG} on PVP or delayed phase?",
   "phase":["PVP","DP"],
   "options":{"A":"Yes","B":"No","C":"No lesion present in this segment"},
   "slots":["SEG"]},
  {"template_id":"T6_segment_T2_signal",
   "question":"What is the T2 signal of the lesion in segment {SEG} relative to background liver?",
   "phase":["T2"],
   "options":{"A":"Iso/hypointense","B":"Mild–moderate hyperintense","C":"Markedly (fluid-like) hyperintense","D":"No lesion present in this segment"},
   "slots":["SEG"]},
  {"template_id":"T7_segment_DWI_restriction",
   "question":"Does the lesion in segment {SEG} show restricted diffusion (high DWI with low ADC)?",
   "phase":["DWI"],
   "options":{"A":"Yes","B":"No","C":"Indeterminate","D":"No lesion present in this segment"},
   "slots":["SEG"]},
  {"template_id":"T8_segment_HBP_signal",
   "question":"On the hepatobiliary phase, what is the signal of the lesion in segment {SEG} relative to background liver?",
   "phase":["HBP"],
   "options":{"A":"Hypointense","B":"Iso-/hyperintense","C":"HBP not performed","D":"No lesion present in this segment"},
   "slots":["SEG"]},
  {"template_id":"T9_segment_TP_signal",
   "question":"On the transitional phase (gadoxetate), what is the signal of the lesion in segment {SEG} relative to background liver?",
   "phase":["TP"],
   "options":{"A":"Hypointense","B":"Iso-/hyperintense","C":"TP not performed / extracellular agent","D":"No lesion present in this segment"},
   "slots":["SEG"]},
  {"template_id":"T10_segment_chemical_shift_fat",
   "question":"Does the lesion in segment {SEG} contain intralesional fat (signal drop on out-of-phase vs in-phase T1)?",
   "phase":["T1_inout"],
   "options":{"A":"Yes","B":"No","C":"Indeterminate","D":"No lesion present in this segment"},
   "slots":["SEG"]},
  {"template_id":"T11_segment_blood_products",
   "question":"Does the lesion in segment {SEG} contain intrinsic T1-hyperintense blood products?",
   "phase":["T1pre"],
   "options":{"A":"Yes","B":"No","C":"No lesion present in this segment"},
   "slots":["SEG"]},
  {"template_id":"T12_peripheral_nodular_discontinuous",
   "question":"Does any lesion show peripheral nodular discontinuous enhancement progressing centripetally (hemangioma pattern)?",
   "phase":["AP","PVP","DP"],
   "options":{"A":"Yes","B":"No","C":"No lesion"},
   "slots":[]},
  {"template_id":"T13_central_scar",
   "question":"Does any lesion contain a T2-hyperintense central scar with delayed enhancement (FNH-like)?",
   "phase":["T2","DP"],
   "options":{"A":"Yes","B":"No","C":"No lesion"},
   "slots":[]},
  {"template_id":"T14_nodule_in_nodule",
   "question":"Does any lesion demonstrate nodule-in-nodule architecture?",
   "phase":["AP","PVP","T2"],
   "options":{"A":"Yes","B":"No","C":"No lesion"},
   "slots":[]},
  {"template_id":"T15_mosaic_architecture",
   "question":"Does any lesion demonstrate mosaic architecture (heterogeneous internal compartments)?",
   "phase":["PVP","T2"],
   "options":{"A":"Yes","B":"No","C":"No lesion"},
   "slots":[]},
  {"template_id":"T16_corona_enhancement",
   "question":"Does any lesion show corona enhancement (perilesional late-arterial/early-PVP enhancement)?",
   "phase":["AP","PVP"],
   "options":{"A":"Yes","B":"No","C":"No lesion"},
   "slots":[]},
  {"template_id":"T17_portal_vein_tumor_thrombus",
   "question":"Is there enhancing tumor thrombus in the portal vein?",
   "phase":["AP","PVP"],
   "options":{"A":"Yes","B":"No","C":"Indeterminate"},
   "slots":[]},
  {"template_id":"T18_peritoneal_implants",
   "question":"Are there peritoneal/omental implants consistent with metastases?",
   "phase":["PVP","DP"],
   "options":{"A":"Yes","B":"No"},
   "slots":[]}
]

SYSTEM_PROMPT = system_prompt
UNIVERSAL_QUESTION_SPECS = universal_question_specs
CASE_SPECIFIC_TEMPLATES = template_library
USER_INSTRUCTIONS = (
    "Return strict JSON only and follow exactly this shape: "
    "{accession, universal_answers, specific_questions[] with template_id/question/phase/options/correct_option}. "
    "Every universal_answers entry MUST include a 'phase' list and every specific_question MUST include a 'phase' list. "
    "Allowed phase tokens: T1pre, T1_inout, T2, T2FS, DWI, ADC, AP, PVP, DP, TP, HBP, MRCP. "
    "For templated questions, reuse the template's 'phase' list verbatim unless the case demands a refinement. "
    "For universal questions, reuse the phase list from universal_question_specs. "
    "For CUST_ questions, choose the minimal set of sequences a radiologist would actually look at to answer the question. "
    "Fill universal_answers for all universal_question_specs IDs. "
    "Generate specific_questions in two groups: "
    "(1) instantiate supported template_library questions; "
    "(2) add additional liver-focused custom questions beyond templates using template_id prefix CUST_. "
    "Custom questions must be image-grounded and case-supported, with plausible options and one correct_option. "
    "Prefer MRI-specific features when supported: T1 in/out-of-phase fat, intrinsic T1 hyperintensity (blood/melanin/protein), "
    "T2 signal (mild–moderate vs marked), T2FS behavior, DWI/ADC restricted diffusion, HBP hypointensity, TP hypointensity, "
    "corona enhancement, mosaic architecture, nodule-in-nodule, central scar, peripheral nodular discontinuous enhancement, "
    "and parallels-blood-pool enhancement. "
    "For every specific question, return options as an object with keys A, B, C, D, E (string values). "
    "If fewer than five choices are needed, set unused options to empty string. "
    "Good custom liver-MRI topics include lobe dominance, subcapsular vs central location, lesion margin, internal necrosis, "
    "biliary involvement, portal/hepatic vein invasion, perihepatic spread, LI-RADS v2018 major/ancillary feature support, "
    "benign-lesion pattern (hemangioma / FNH / adenoma-subtype cues), and treatment-response pattern (LR-TR) when supported. "
    "Respect the LI-RADS v2018 washout rule: assess washout only on PVP; with gadoxetate do NOT score washout on TP or HBP. "
    "Gate HBP/TP questions on contrast_agent_class == 'hepatobiliary'. "
    "Do not ask report-text questions, do not duplicate universal questions, and do not hallucinate unsupported facts. "
    "If uncertain, include an Unknown/Indeterminate option and select it."
)
