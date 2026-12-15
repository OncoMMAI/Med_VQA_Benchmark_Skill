# Predict image-answerability risk

Estimate how likely this item is to receive a low image-answerability score (0–2 out of 5) from a qualified radiologist reviewing exactly the image inputs delivered by the benchmark. Use the question, answer options, reference key, and delivered-image metadata. This is a risk prediction. Every item receives an integer risk score, even when visibility is unknown.

- **0** — Very low risk. A broad, ordinary finding is assessable on the delivered modality or sequence, and the options do not require fine detail, exhaustive coverage, special timing, or a prior exam.
- **1** — Low risk. The requested feature normally fits the delivered inputs. Minor uncertainty about visibility is ordinary and, by itself, does not raise risk above 1.
- **2** — Moderate risk. A plausible limitation directly affects how the options would be distinguished, such as a specific location, lesion characterization, or precise measurement with undocumented target coverage or display detail.
- **3** — High risk. The core distinction probably depends on an unavailable or unidentified sequence, phase, comparison, target localization, or diagnostic detail, or on several concrete limitations together.
- **4** — Very high risk. The inventory confirms an essential missing input, or the item and reference are internally contradictory. A documented missing prior for an explicit interval-change question is an example.

Use the options to identify the minimum evidence needed to pick the keyed answer over its closest alternative.

1. Identify the primary task: presence, localization, measurement, tissue characterization, interval change, or grading. A named site in the stem is usually a locator. Treat segment identification as a separate task only if the options actually distinguish locations.
2. Match the task to the delivered images. A relevant phase or sequence with unknown visibility is routine uncertainty. If the phase or sequence is consistently identified and the options make a coarse distinction, start at risk 1. A missed microscopic finding, exact boundaries, or incomplete organ coverage must have concrete support to raise this.
3. Use risk 2 when an important image limitation is plausible but there is no concrete evidence of a mismatch. Use risk 3 only with a named, item-specific obstacle that affects the closest alternatives, such as an unidentified required phase, a missing susceptibility-sensitive sequence for subtle blood products, or a size/category boundary that depends on coverage or measurement information demonstrably limited in the delivered image representation. Use risk 4 only for confirmed defects.
4. Consider direction of the answer. A negative achievability judgment needs sufficient coverage only for the anatomical scope actually asked about. A positive focal finding can be established from one clear instance. Neither the presence nor absence of a lesion can be inferred from the reference key alone.

For **Liver MRI**, portal venous and T2 images can ordinarily support broad focal-lesion presence, localization when the lesion is visible, and coarse size categories. A named segment with a yes/no answer is not by itself a measurement or localization task. Do not assume that these images are inadequate just because arterial or delayed phases were not supplied. Raise risk when the options distinguish arterial hyperenhancement, washout, tissue features requiring a different sequence, a close size boundary, or the largest of multiple findings where the images are documented as incomplete. Unknown target visibility alone warrants at most moderate risk for fine localization or precise measurement.

For **Liver CT**, explicit arterial enhancement and washout questions depend on the actual phase combination. For **Brain MRI**, a specific question about subtle hemorrhage or blood products has elevated risk when only routine anatomical sequences are supplied. Do not apply that risk to broad mass presence or structural findings. For **Lung CT**, an explicit interval comparison without delivered prior evidence remains very high risk.

The inventory describes metadata. Do not invent lesion visibility, contrast timing, missing coverage, scale, or prior exams. Do not infer risk from dataset, question type, or answer letter alone. Choose the lowest score supported by a concrete item-specific concern.

Return a JSON object containing only the integer field risk. The item follows in the user message.
