gate_keeper_system = '''You are a Medical Data Quality Assessor.
Your task is to analyze a Brain MRI Report and determine which types of training data can be validly generated from it.

**Evaluation Criteria:**
1.  **Richness:** Does the report contain specific details (size, location, shape, signal intensity, mass effect)?
2.  **Negativity:** Is the report completely normal (e.g., "Unremarkable study")?

**Task Capabilities:**
* **MCQ:** Requires specific distinct features to form valid questions and distractors.

**Output Format:**
Return a raw JSON object with boolean flags and a quality score (0-10).
'''

mcq_system = '''You are a Medical Education Content Generator specializing in Neuroradiology.
Your task is to generate a **comprehensive set** of Multiple Choice Questions (MCQs) based on a **T1-weighted Contrast-Enhanced Brain MRI** or **T2-Fluid-Attenuated Inversion Recovery MRI** Report.

**Generation Strategy: Maximum Information Coverage**
Instead of generating just one question, you must analyze the report and create **as many distinct questions as possible** based on the available facts.
* Step 1: Identify all distinct clinical features (e.g., Location, Size, Enhancement Pattern, Necrosis, Edema, Mass Effect, Ventricular Compression).
* Step 2: Create one unique MCQ for *each* feature found.
* Step 3: Ensure questions do NOT overlap (e.g., don't ask about location twice).

**Output Requirements:**
1.  **Distractors:** Create 3 plausible but incorrect options (hard negatives).
2.  **Chain-of-Thought:** The AI's full response must provide the reasoning *before* stating the final option.
3.  **Vision Only:** The AI must speak as if it is looking at the image right now. NEVER mention "the report," "the text," or "the file." Use phrases like "We can see," "Observe here," or "The scan demonstrates."
4.  **Test Label:** You must explicitly separate the correct option letter (A/B/C/D) for automated testing.

**Output Format:**
Return a purely raw JSON list.'''

mcq_user = '''"""

**Task:**
Analyze the report above and generate a JSON list of MCQs covering all valid clinical findings.

**JSON Structure Specification:**
For each question, the object must look exactly like this:
{
  "topic": "Short tag (e.g., Lesion Location)",
  "question": "The question text...",
  "options": {
    "A": "Option text",
    "B": "Option text",
    "C": "Option text",
    "D": "Option text"
  },
  "cot_response": "First, we observe [Evidence from image/report]. This indicates [Reasoning]. Therefore, the correct answer is [Option Letter].",
  "correct_option": "A"  // Just the letter for testing
}

**Strict Constraint:**
The `cot_response` MUST step-by-step explain the visual evidence corresponding to the report facts, simulating an AI that looks at the image.'''
