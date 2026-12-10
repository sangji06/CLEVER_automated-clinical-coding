"""Run Control 3: guideline-related-content ablation with original KCD retrieval."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def validate_phase1_input(path, schema):
    """Reject an incompatible schema instead of silently retrieving no terms."""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    key = "step4_expansion" if schema == "guided" else "baseline_extraction"
    if not isinstance(data, dict) or not data or any(
        not isinstance(row, dict) or key not in row for row in data.values()
    ):
        raise ValueError(f"Expected {key} in every document for --phase1-schema {schema}.")


def main():
    parser = argparse.ArgumentParser(
        description="Run CLEVER Control 3: Control 1 Phase 1 output + original KCD retrieval + Phase 3 correction."
    )
    parser.add_argument(
        "--phase1-output",
        required=True,
        help="Control 1 phase1_predictions.json from run_control1_formal_guideline_ablation.py.",
    )
    parser.add_argument(
        "--phase1-schema", choices=("guided", "no_guideline"), default="guided",
        help="Use guided for the manuscript Control 1; no_guideline is only for the historical generic extraction output.",
    )
    parser.add_argument("--faiss-index", required=True, help="Original KCD SapBERT FAISS index directory.")
    parser.add_argument("--rules-csv", required=True, help="Rule CSV path.")
    parser.add_argument("--phase2-output", required=True, help="Path to save Control 3 Phase 2 JSON output.")
    parser.add_argument("--phase3-output", required=True, help="Path to save Control 3 Phase 3 JSON output.")
    parser.add_argument("--rule-log", required=True, help="Path to save applied-rule log CSV.")
    args = parser.parse_args()
    validate_phase1_input(args.phase1_output, args.phase1_schema)

    from clever.ablation.runner import run_phase2_and_phase3

    run_phase2_and_phase3(
        phase1_output=args.phase1_output,
        faiss_index=args.faiss_index,
        rules_csv=args.rules_csv,
        phase2_output=args.phase2_output,
        phase3_output=args.phase3_output,
        rule_log=args.rule_log,
        phase1_schema=args.phase1_schema,
    )


if __name__ == "__main__":
    main()

