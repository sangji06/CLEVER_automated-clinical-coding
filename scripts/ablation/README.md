# Ablation / Control Scripts

These scripts provide interfaces for the manuscript control conditions without including
private clinical notes, generated results, ground-truth labels, or FAISS index
files.

The public scripts keep the original control logic but replace local hard-coded
paths with command-line arguments.

## Historical Control 1: Generic Extraction Prompt

This is retained for historical inspection and is not the Control 1 condition
reported in the current manuscript. Do not use its output for current Control 3.

Runs the no-guideline single-step Phase 1 extraction from the original
`baseline1_no_guideline.py`, then uses the curated KCD FAISS index for Phase 2
and the shared rule corrector for Phase 3.

```bash
python scripts/ablation/run_control1_no_guideline.py \
  --input-dir data/private_ed_notes \
  --model-id qwen.qwen3-32b-v1:0 \
  --faiss-index /path/to/curated_kcd_faiss_index \
  --rules-csv rules/code_correction_rules.csv \
  --phase1-output outputs/control1/phase1_no_guideline.json \
  --phase2-output outputs/control1/phase2_result.json \
  --phase3-output outputs/control1/phase3_result.json \
  --rule-log outputs/control1/phase3_applied_rules.csv \
  --batch-size 50 \
  --batch-dir outputs/control1/baseline_results
```

## Control 1: Guideline-Related Content Ablation

The full four-step CLEVER condition is compared with a minimally edited
Control 1 condition that removes guideline-related content:

- Step 1: remove PI–PMH segmentation, PI-focused extraction, and current-visit
  selection; retain field-location instructions and ROS polarity interpretation.
- Step 2: replace supportive extraction with a deterministic copy of Step 1,
  without an LLM call.
- Step 3: remove the instruction excluding past history and chronic diseases
  unrelated to the current visit; retain the other instructions.
- Step 4 (Module 1.2): retain abbreviation-expansion and translation instructions.

PI–PMH segmentation is a document-interpretation operation, not an explicit
requirement in the official guideline. It was included in this ablation because
PI and PMH are mixed within the present-illness field of these records, and
separating them supports the guideline-related current-encounter selection.
Field navigation, curated KCD retrieval, and Phase 3 correction are retained.
Few-shot demonstrations are revised to reflect the ablated operations and the
resulting outputs, including the Module 1.2 demonstrations. Retaining Module
1.2 therefore refers to its instructions, not identical demonstrations.

The existing script/module names containing `formal_guideline` are retained
for compatibility; they do not imply that all removed operations are explicit
official-guideline instructions.

Patient-derived few-shot examples are not distributed in this repository.
Only synthetic examples for smoke testing and output-format validation are
included. The command below is therefore an audit interface for authorized
users who hold the governed local prompt package; it does not expose the
patient-derived examples.

```bash
python scripts/ablation/run_control1_formal_guideline_ablation.py \
  --input-dir data/private_independent_test_notes \
  --output-dir outputs/control1_formal_guideline_legacy_exact \
  --full-prompts-file /private/path/entity_extraction_qwen_final.py \
  --control1-few-shots-file /private/path/control1_minimal_few_shots.py \
  --model-id qwen.qwen3-32b-v1:0 \
  --region us-west-2 \
  --condition both \
  --run-downstream \
  --faiss-index /path/to/curated_kcd_faiss_index \
  --rules-csv rules/code_correction_rules.csv \
  --no-resume
```

The `full` branch reads the governed prompts and few-shots from the authorized
local package. The legacy prompt wrapper, JSON parsing/serialization,
filesystem request order, two workers, 10-record batches, and 5-second batch
delay are restored by this runner. A SHA-256 run manifest is saved beside the
outputs. The `control1` branch applies the operations described above to the
same source cases. Step 2 is copied deterministically, without an LLM call.
The public synthetic examples document the expected data format but are not
represented as the examples used to obtain
the manuscript results.

## Control 2: Original KCD Descriptions

Starts from the standard CLEVER guided Phase 1 output and runs Phase 2 with the
original KCD FAISS index instead of the curated KCD FAISS index. Phase 3 uses
the shared rule corrector.

```bash
python scripts/ablation/run_control2_original_kcd_descriptions.py \
  --phase1-output outputs/control1_formal_guideline_legacy_exact/full/phase1_predictions.json \
  --faiss-index /path/to/original_kcd_faiss_index \
  --rules-csv rules/code_correction_rules.csv \
  --phase2-output outputs/control2/phase2_result.json \
  --phase3-output outputs/control2/phase3_result.json \
  --rule-log outputs/control2/phase3_applied_rules.csv
```

## Control 3: Control 1 + Original KCD Descriptions

Starts from the four-step Phase 1 output of the current Control 1 and runs
Phase 2 with the original KCD FAISS index. Phase 3 uses the shared rule
corrector.

```bash
python scripts/ablation/run_control3_no_guideline_original_kcd.py \
  --phase1-output outputs/control1_formal_guideline_legacy_exact/control1/phase1_predictions.json \
  --phase1-schema guided \
  --faiss-index /path/to/original_kcd_faiss_index \
  --rules-csv rules/code_correction_rules.csv \
  --phase2-output outputs/control3/phase2_result.json \
  --phase3-output outputs/control3/phase3_result.json \
  --rule-log outputs/control3/phase3_applied_rules.csv
```

## Evaluation

Use the same cumulative evaluation scripts as the main CLEVER pipeline, with
ground truth restricted to the independent 300-note test cohort:

```bash
python scripts/evaluate_pipeline_phase2.py \
  --ground-truth data/private_ground_truth.json \
  --phase2-output outputs/control1_formal_guideline_legacy_exact/control1/phase2_predictions.json \
  --output-excel outputs/control1/phase2_evaluation.xlsx

python scripts/evaluate_pipeline_phase3.py \
  --ground-truth data/private_ground_truth.json \
  --phase3-output outputs/control1_formal_guideline_legacy_exact/control1/phase3_predictions.json \
  --output-excel outputs/control1/phase3_evaluation.xlsx
```

Repeat the same evaluation commands for `control2` and `control3` by changing
the output paths.

## Primary Statistical Analysis

Use `scripts/analysis/evaluate_manuscript_statistics.py` with the saved outputs
for full CLEVER, Controls 1–3, and the direct-generation baseline. The four
exact-code comparisons form one Holm family. The analysis uses 10,000
note-length-stratified paired document bootstrap samples and 100,000 paired
randomizations of document-level TP/FP/FN counts, testing the micro-F1 difference.
Input schemas, seeds, and commands are documented in
[`../../docs/statistical_analysis.md`](../../docs/statistical_analysis.md).

## Paired t-Test Sensitivity Analysis

After generating the Phase 3 evaluation workbooks for CLEVER and the three
controls, this legacy utility calculates a separate paired t-test sensitivity
analysis on per-document exact-code F1:

```bash
python scripts/ablation/evaluate_control_statistics.py \
  --clever-eval outputs/clever/phase3_evaluation.xlsx \
  --control1-eval outputs/control1/phase3_evaluation.xlsx \
  --control2-eval outputs/control2/phase3_evaluation.xlsx \
  --control3-eval outputs/control3/phase3_evaluation.xlsx \
  --output-excel outputs/ablation_statistics.xlsx
```

This utility reproduces the paired t-test sensitivity analysis. The revised
manuscript treats document-level randomization tests with Holm adjustment as
the primary inferential analysis and reports the full bootstrap and
randomization procedure in the supplementary methods.

