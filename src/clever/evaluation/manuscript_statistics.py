"""Statistical kernels and matching rules used for the manuscript analysis.

Extracted from the study analysis without private paths, records, or outputs.
The bootstrap accepts explicit length strata rather than deriving them from
institutional document identifiers. Preserve document order and seeds for
numerically identical resampling. Validation is performed by the CLI.
"""
from __future__ import annotations

import math
import unicodedata
from collections import Counter, defaultdict

import numpy as np

def normalize_id(value: str) -> str:
    value = str(value)
    return value[:-4] if value.endswith(".txt") else value


def normalize_term(value: object) -> str:
    text = unicodedata.normalize("NFKC", "" if value is None else str(value))
    return "".join(text.lower().split())


def normalize_code(value: object) -> str:
    text = unicodedata.normalize("NFKC", "" if value is None else str(value))
    return text.strip().upper().replace(" ", "")


def metrics_from_counts(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def exact_set_counts(predicted: set[str], reference: set[str]) -> np.ndarray:
    return np.array([
        len(predicted & reference),
        len(predicted - reference),
        len(reference - predicted),
    ], dtype=float)


def multiset_counts(predicted: list[str], reference: list[str]) -> np.ndarray:
    pred_counter = Counter(predicted)
    ref_counter = Counter(reference)
    keys = set(pred_counter) | set(ref_counter)
    tp = sum(min(pred_counter[key], ref_counter[key]) for key in keys)
    fp = sum(max(0, pred_counter[key] - ref_counter[key]) for key in keys)
    fn = sum(max(0, ref_counter[key] - pred_counter[key]) for key in keys)
    return np.array([tp, fp, fn], dtype=float)


def entity_extraction_counts(model_row: dict, gt_row: dict) -> np.ndarray:
    predicted = {
        normalize_term(item.get("entity") or item.get("term"))
        for item in (model_row.get("step3_filtering") or [])
    }
    reference = {
        normalize_term(item.get("entity") or item.get("term"))
        for item in (gt_row.get("tab1_annotations") or [])
    }
    predicted.discard("")
    reference.discard("")
    return exact_set_counts(predicted, reference)


def entity_refinement_counts(model_row: dict, gt_row: dict) -> np.ndarray:
    model_terms: dict[str, dict] = {}
    for item in model_row.get("step4_expansion") or []:
        normalized = normalize_term(item.get("term") or item.get("entity"))
        if normalized and normalized not in model_terms:
            model_terms[normalized] = item

    valid_to_group: dict[str, str] = {}
    reference_groups: set[str] = set()
    for item in gt_row.get("tab2_refined_terms") or []:
        group_key = normalize_term(item.get("term"))
        if not group_key:
            continue
        reference_groups.add(group_key)
        valid_to_group[group_key] = group_key
        for source in item.get("original_entities") or []:
            alternative = source.get("expanded_term") or source.get("entity")
            normalized = normalize_term(alternative)
            if normalized:
                valid_to_group[normalized] = group_key

    matched_predictions = {term for term in model_terms if term in valid_to_group}
    covered_groups = {valid_to_group[term] for term in matched_predictions}
    tp = len(matched_predictions)
    fp = len(model_terms) - tp
    fn = len(reference_groups - covered_groups)
    return np.array([tp, fp, fn], dtype=float)


def final_term_counts(model_row: dict, gt_row: dict) -> np.ndarray:
    predicted = {
        normalize_term(item.get("term") or item.get("entity"))
        for item in (model_row.get("step4_expansion") or [])
    }
    reference = {
        normalize_term(item.get("Term"))
        for item in (gt_row.get("tab3_final_codes", {}).get("after_merge") or [])
    }
    predicted.discard("")
    reference.discard("")
    return exact_set_counts(predicted, reference)


def predicted_code_set(data: dict, doc_id: str) -> set[str]:
    values = data.get(doc_id) or []
    return {
        normalize_code(item.get("kcd_code") or item.get("KCD Code"))
        for item in values
        if normalize_code(item.get("kcd_code") or item.get("KCD Code"))
    }


def predicted_code_list(data: dict, doc_id: str) -> list[str]:
    values = data.get(doc_id) or []
    return [
        normalize_code(item.get("kcd_code") or item.get("KCD Code"))
        for item in values
        if normalize_code(item.get("kcd_code") or item.get("KCD Code"))
    ]


def gt_code_set(gt_row: dict) -> set[str]:
    return {
        normalize_code(item.get("KCD Code"))
        for item in (gt_row.get("tab3_final_codes", {}).get("after_merge") or [])
        if normalize_code(item.get("KCD Code"))
    }


def gt_code_list(gt_row: dict) -> list[str]:
    return [
        normalize_code(item.get("KCD Code"))
        for item in (gt_row.get("tab3_final_codes", {}).get("after_merge") or [])
        if normalize_code(item.get("KCD Code"))
    ]


def exact_code_counts(data: dict, doc_id: str, gt_row: dict) -> np.ndarray:
    return exact_set_counts(predicted_code_set(data, doc_id), gt_code_set(gt_row))


def block_code_counts(data: dict, doc_id: str, gt_row: dict) -> np.ndarray:
    predicted = [code.split(".")[0] for code in predicted_code_list(data, doc_id)]
    reference = [code.split(".")[0] for code in gt_code_list(gt_row)]
    return multiset_counts(predicted, reference)


def bootstrap_indices(strata: list[str], replicates: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    positions_by_length: dict[str, list[int]] = defaultdict(list)
    for position, stratum in enumerate(strata):
        positions_by_length[stratum].append(position)
    sampled_blocks = []
    for group in sorted(positions_by_length):
        positions = np.asarray(positions_by_length[group], dtype=int)
        sampled_blocks.append(rng.choice(positions, size=(replicates, len(positions)), replace=True))
    return np.concatenate(sampled_blocks, axis=1)


def bootstrap_metrics(counts: np.ndarray, indices: np.ndarray) -> dict:
    totals = counts[indices].sum(axis=1)
    tp, fp, fn = totals[:, 0], totals[:, 1], totals[:, 2]
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) != 0)
    recall = np.divide(tp, tp + fn, out=np.ones_like(tp), where=(tp + fn) != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) != 0)
    observed = metrics_from_counts(*counts.sum(axis=0))
    return {
        "precision": observed[0],
        "precision_ci_low": float(np.percentile(precision, 2.5)),
        "precision_ci_high": float(np.percentile(precision, 97.5)),
        "recall": observed[1],
        "recall_ci_low": float(np.percentile(recall, 2.5)),
        "recall_ci_high": float(np.percentile(recall, 97.5)),
        "f1": observed[2],
        "f1_ci_low": float(np.percentile(f1, 2.5)),
        "f1_ci_high": float(np.percentile(f1, 97.5)),
        "tp": int(counts[:, 0].sum()),
        "fp": int(counts[:, 1].sum()),
        "fn": int(counts[:, 2].sum()),
    }


def bootstrap_accuracy(correct_total: np.ndarray, indices: np.ndarray) -> dict:
    sampled = correct_total[indices].sum(axis=1)
    valid = sampled[:, 1] > 0
    values = sampled[valid, 0] / sampled[valid, 1]
    observed_total = correct_total.sum(axis=0)
    observed = observed_total[0] / observed_total[1] if observed_total[1] else math.nan
    return {
        "accuracy": float(observed),
        "ci_low": float(np.percentile(values, 2.5)) if len(values) else math.nan,
        "ci_high": float(np.percentile(values, 97.5)) if len(values) else math.nan,
        "correct": int(observed_total[0]),
        "n_pairs": int(observed_total[1]),
        "valid_bootstrap_replicates": int(valid.sum()),
    }


def bootstrap_delta(counts_a: np.ndarray, counts_b: np.ndarray, indices: np.ndarray) -> tuple[float, float, float]:
    totals_a = counts_a[indices].sum(axis=1)
    totals_b = counts_b[indices].sum(axis=1)

    def f1_vector(totals: np.ndarray) -> np.ndarray:
        tp, fp, fn = totals[:, 0], totals[:, 1], totals[:, 2]
        precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) != 0)
        recall = np.divide(tp, tp + fn, out=np.ones_like(tp), where=(tp + fn) != 0)
        return np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) != 0)

    delta = f1_vector(totals_a) - f1_vector(totals_b)
    observed = metrics_from_counts(*counts_a.sum(axis=0))[2] - metrics_from_counts(*counts_b.sum(axis=0))[2]
    return observed, float(np.percentile(delta, 2.5)), float(np.percentile(delta, 97.5))


def paired_permutation_p(
    counts_a: np.ndarray,
    counts_b: np.ndarray,
    replicates: int,
    seed: int,
) -> float:
    observed = metrics_from_counts(*counts_a.sum(axis=0))[2] - metrics_from_counts(*counts_b.sum(axis=0))[2]
    rng = np.random.default_rng(seed)
    base_a = counts_a.sum(axis=0)
    base_b = counts_b.sum(axis=0)
    difference = counts_b - counts_a
    extreme = 0
    completed = 0
    chunk_size = 5_000
    while completed < replicates:
        current = min(chunk_size, replicates - completed)
        swaps = rng.integers(0, 2, size=(current, len(counts_a)), dtype=np.int8)
        perm_a = base_a + swaps @ difference
        perm_b = base_b - swaps @ difference

        def f1_vector(totals: np.ndarray) -> np.ndarray:
            tp, fp, fn = totals[:, 0], totals[:, 1], totals[:, 2]
            precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) != 0)
            recall = np.divide(tp, tp + fn, out=np.ones_like(tp), where=(tp + fn) != 0)
            return np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) != 0)

        perm_delta = f1_vector(perm_a) - f1_vector(perm_b)
        extreme += int(np.sum(np.abs(perm_delta) >= abs(observed) - 1e-15))
        completed += current
    return (extreme + 1) / (replicates + 1)


def holm_adjust(p_values: list[float]) -> list[float]:
    count = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.zeros(count, dtype=float)
    running_max = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (count - rank) * p_values[index])
        running_max = max(running_max, candidate)
        adjusted[index] = running_max
    return adjusted.tolist()
