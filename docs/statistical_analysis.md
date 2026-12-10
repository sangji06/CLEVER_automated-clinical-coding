# Manuscript Statistical Analysis

`scripts/analysis/evaluate_manuscript_statistics.py` applies the study's
statistical kernels to saved predictions or document-level counts. It does not
call an LLM, read raw clinical notes, or alter inference outputs. The kernels in
`src/clever/evaluation/manuscript_statistics.py` are extracted from the study
analysis; local paths and implicit identifier-based cohort selection have been
replaced by explicit inputs. Patient-level inputs and study results are not
included in the repository.

Replaying statistics verifies calculations on the supplied saved outputs. It
does not verify which prompts or retriever produced those outputs. Verify
inference provenance against the corresponding run manifests separately,
especially when replacing a historical control implementation.

## Procedure

- Micro precision, recall, and F1 pool document-level TP/FP/FN counts.
- Percentile 95% confidence intervals use 10,000 document bootstrap samples,
  preserving the four note-length strata. Paired differences reuse the same
  sampled documents in both conditions.
- Two-sided paired randomization tests use 100,000 random exchanges of each
  document's complete TP/FP/FN vector between conditions. The statistic is the
  difference in pooled micro-F1, not the mean of per-document F1 differences.
  Monte Carlo P values use `(extreme + 1) / (replicates + 1)`.
- Holm correction is applied within each explicitly specified comparison
  family. CLEVER versus Controls 1–3 and the direct-generation baseline form
  one four-comparison family for exact-code F1.
- Exact-code matching uses unique normalized code sets. Category matching
  preserves the number of entries within each three-character category and
  matches entries one-to-one (minimum of predicted/reference multiplicities).
  For example, two reference C34 entries and one predicted C34 entry yield
  TP=1 and FN=1. Codes are grouped by their prefix before the decimal point.
- For the direct baseline, each `validation_warnings` entry in its saved audit
  adds one FP, including for category matching, as in the study analysis.

The older `scripts/ablation/evaluate_control_statistics.py` remains a separate
paired t-test sensitivity analysis on per-document F1. It is not the primary
inferential analysis and does not reproduce the randomization P values.

## Run a Synthetic Example

From the repository root, with NumPy installed:

```bash
python scripts/analysis/evaluate_manuscript_statistics.py \
  --config examples/statistics/config.json \
  --output outputs/synthetic_statistics.json
```

All four example documents and their counts are invented. They demonstrate
input/output formats, not study performance. The example reduces replicate
counts and explicitly sets a four-document cohort; study defaults are 300
notes, 75 in each length group, 10,000 bootstraps, and 100,000 randomizations.

## Governed Study Inputs

Copy and fill in `examples/statistics/manuscript_config.template.json` with
paths to the authorized saved outputs, reference, cohort, and direct-baseline
audit. All paths are relative to the configuration file's directory. The
provided template evaluates exact/category performance for five configurations
and the four primary exact-code comparisons:

```bash
python scripts/analysis/evaluate_manuscript_statistics.py \
  --config examples/statistics/manuscript_config.template.json \
  --output outputs/manuscript_statistics.json
```

The placeholder files under `data/` must be supplied locally. The cohort CSV
requires `document_id,length_group` and exactly one row per test note. The CLI
sorts normalized document IDs, checks the expected cohort size and length
strata, and rejects duplicate IDs. Missing predictions are rejected by default. Do not substitute
an arbitrary set of 300 records: use the frozen test cohort. Reference or
prediction files may contain extra records; only explicitly listed cohort
members are analyzed. The study template explicitly sets
`missing_predictions: "empty"` to reproduce the legacy evaluation of absent
output keys: all reference items in that document remain false negatives. No
document is dropped. This matters because some saved outputs omit empty or
failed records. Each metric reports `missing_prediction_documents`. For newly
exported files, use explicit empty outputs and the default `"error"` policy.
Missing rows in counts CSVs and validation audits are always rejected.

The reference is a JSON list in the annotation export format (each row has
`document_id`). Prediction JSONs are dictionaries keyed by document ID. Each
condition has a unique `name`, an `input` path, and one of these `kind` values:

| Kind | Input and reference |
|---|---|
| `exact` | Code-entry list with `kcd_code` or `KCD Code`; reference `tab3_final_codes.after_merge` |
| `category` | Same input; count-preserving category matching as described above |
| `extraction` | Phase 1 `step3_filtering` versus `tab1_annotations` |
| `refinement` | Phase 1 `step4_expansion` versus `tab2_refined_terms`, including accepted original-entity expansions |
| `final_terms` | Phase 1 `step4_expansion` versus final-output reference terms |
| `counts_csv` | CSV with `document_id,tp,fp,fn`, including zero-count documents |
| `accuracy_csv` | CSV with `document_id,correct,total` for document-clustered accuracy intervals |

`reference_json` is needed for prediction-based kinds. `counts_csv` permits
other saved term/code endpoints to use the same inferential procedure without
exporting clinical text. `accuracy_csv` permits independent Phase 2 overall or
chapter-specific accuracy intervals; include zero-denominator documents in the
cohort to preserve document-level resampling. Replicates with no observations
for that chapter are omitted from its interval, and the valid replicate count
is reported. Accuracy conditions are not accepted in micro-F1 comparisons.

A direct-baseline code condition must include its `validation_audit` path so
invalid-code warnings are counted as false positives. Supply the complete audit
covering every test note, including notes with an empty warning list.

Each comparison defines `name`, `a`, `b`, `family`, and an explicit randomization
`seed`. The reported difference is A minus B. Define complete comparison
families in advance and compare the intended matching endpoints. Deleting a
comparison from a family changes the Holm correction.

## Study Seeds and Reproducibility

The cumulative/ablation analysis used bootstrap seed **20260829**, sorted test
document IDs, and lexicographically sorted length strata. The primary template
uses the following paired-randomization seeds:

| Comparison family | Seeds and order |
|---|---|
| CLEVER vs Controls 1, 2, 3, direct baseline | 20300830–20300833, in that order |
| Phase 3 vs Phase 2 | 20290830–20290833: Qwen3, Llama 3.3, Llama 3.1, gpt-oss |
| Final-code model pairs | 20270830–20270835: nested pairs in the same model order |

For other endpoints or subgroup analyses, use their recorded analysis seed and
cohort; the template does not assert that one seed reproduces every supplementary
analysis. Exact numerical reproduction requires the same saved predictions,
reference version, document ordering, matching rules, seeds, and replicate
counts. Configuration names do not affect the draws. The output records input
SHA-256 hashes, cohort sizes, settings, and NumPy version alongside metrics,
intervals, and raw/Holm-adjusted P values.
