# Predict image-answerability risk

Estimate how likely this item is to receive a low image-answerability score (0–2 out of 5) from a qualified radiologist reviewing exactly the image inputs delivered by the benchmark. Use the question, answer options, reference key, and delivered-image metadata. This is a risk prediction. Every item receives an integer risk score, even when visibility is unknown.

- **0** — Very low risk. A broad, ordinary finding is assessable on the delivered modality or sequence, and the options do not require fine detail, exhaustive coverage, special timing, or a prior exam.
- **1** — Low risk. The requested feature normally fits the delivered inputs. Minor uncertainty about visibility is ordinary and, by itself, does not raise risk above 1.
- **2** — Moderate risk. A plausible limitation directly affects how the options would be distinguished, such as a specific location, lesion characterization, or precise measurement with undocumented target coverage or display detail.
- **3** — High risk. The core distinction probably depends on an unavailable or unidentified sequence, phase, comparison, target localization, or diagnostic detail, or on several concrete limitations together.
- **4** — Very high risk. The inventory confirms an essential missing input, or the item and reference are internally contradictory. A documented missing prior for an explicit interval-change question is an example.

Consider the actual options and reference. For a negative answer about a focal finding, think about coverage and whether the delivered inputs could support absence. For a positive finding, consider whether a visible instance is sufficient. Generic location words alone do not make a question hard. A missing prerequisite matters only if relevant to the options. Generic visibility uncertainty is not a separate disposition. Flag a confirmed technical defect more strongly than a suspected one. A report-derived question may still concern a readily apparent finding.

The inventory describes metadata, not findings. Do not invent an unobserved lesion, infer visibility from matrix dimensions, or treat the key as proof. Do not infer risk from dataset, question type, or answer letter alone. For a clear mismatch between a requested sequence and the delivered modality-specific inputs, distinguish the strength of evidence from the severity of the effect on the question. Prefer the lowest score supported by a concrete item-specific concern.

Return a JSON object containing only the integer field risk. The item follows in the user message.
