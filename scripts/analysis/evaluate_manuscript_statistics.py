#!/usr/bin/env python3
"""Run manuscript bootstrap/randomization analyses on governed saved results.

No inference or network calls. See docs/statistical_analysis.md for the schema.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from clever.evaluation import manuscript_statistics as stats


KINDS = {'exact', 'category', 'extraction', 'refinement', 'final_terms',
         'counts_csv', 'accuracy_csv'}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def unique_rows(rows, key):
    result = {}
    for row in rows:
        doc_id = stats.normalize_id(row[key]).strip()
        if not doc_id or doc_id in result:
            raise ValueError('Empty or duplicate document ID in input.')
        result[doc_id] = row
    return result


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return unique_rows(csv.DictReader(handle), 'document_id')


def read_predictions(path):
    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError('Prediction/audit JSON must be keyed by document ID.')
    result = {}
    for key, row in data.items():
        doc_id = stats.normalize_id(key).strip()
        if not doc_id or doc_id in result:
            raise ValueError('Empty or duplicate normalized prediction ID.')
        result[doc_id] = row
    return result


def require_coverage(data, ids):
    if any(doc_id not in data for doc_id in ids):
        raise ValueError('Input is missing documents from the explicit cohort; do not silently drop them.')


def positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f'{name} must be a positive integer.')
    return value


def run_analysis(config, base_dir):
    input_hashes = {}

    def input_path(value):
        path = (base_dir / value).resolve()
        input_hashes[str(value)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    cohort = read_csv(input_path(config['cohort_csv']))
    ids = sorted(cohort)
    expected = positive_integer(config.get('expected_documents', 300), 'expected_documents')
    if len(ids) != expected:
        raise ValueError(f'Expected {expected} cohort documents; found {len(ids)}.')
    strata = [cohort[i]['length_group'].strip() for i in ids]
    expected_strata = config.get('expected_strata',
                                {'Short': 75, 'Medium': 75, 'Long': 75, 'Very-Long': 75})
    if not all(strata) or Counter(strata) != expected_strata:
        raise ValueError('Cohort length strata differ from expected_strata.')
    n_boot = positive_integer(config.get('bootstrap_replicates', 10_000), 'bootstrap_replicates')
    n_perm = positive_integer(config.get('permutation_replicates', 100_000), 'permutation_replicates')
    seed = config.get('bootstrap_seed', 20260829)
    indices = stats.bootstrap_indices(strata, n_boot, seed)

    reference = None
    if 'reference_json' in config:
        reference = unique_rows(read_json(input_path(config['reference_json'])), 'document_id')
        require_coverage(reference, ids)
    arrays, kinds, metrics = {}, {}, []
    conditions = config['conditions']
    if not conditions:
        raise ValueError('At least one condition is required.')
    for condition in conditions:
        name, kind = condition['name'], condition['kind']
        if not name or name in arrays or kind not in KINDS:
            raise ValueError('Condition names must be unique and kinds must be supported.')
        path = input_path(condition['input'])
        missing_predictions = 0
        if kind in {'counts_csv', 'accuracy_csv'}:
            rows = read_csv(path)
            require_coverage(rows, ids)
            fields = ('correct', 'total') if kind == 'accuracy_csv' else ('tp', 'fp', 'fn')
            counts = np.asarray([[float(rows[i][k]) for k in fields] for i in ids])
        else:
            if reference is None:
                raise ValueError('reference_json is required for prediction-based conditions.')
            predictions = read_predictions(path)
            missing = [i for i in ids if i not in predictions]
            missing_policy = condition.get('missing_predictions', 'error')
            if missing_policy not in {'error', 'empty'}:
                raise ValueError('missing_predictions must be error or empty.')
            if missing and missing_policy == 'error':
                require_coverage(predictions, ids)
            missing_predictions = len(missing)
            for doc_id in missing:
                # Preserve the study's legacy behavior: an absent output is an
                # empty prediction, never a reason to exclude the reference note.
                predictions[doc_id] = [] if kind in {'exact', 'category'} else {
                    'step3_filtering': [], 'step4_expansion': []}
            if kind in {'exact', 'category'}:
                if any(not isinstance(predictions[i], list) for i in ids):
                    raise ValueError('Code predictions must be lists of code entries, including [] for empty outputs.')
                fn = stats.exact_code_counts if kind == 'exact' else stats.block_code_counts
                counts = np.vstack([fn(predictions, i, reference[i]) for i in ids])
            else:
                required_step = 'step3_filtering' if kind == 'extraction' else 'step4_expansion'
                if any(not isinstance(predictions[i], dict) or required_step not in predictions[i] for i in ids):
                    raise ValueError(f'Each Phase 1 result must explicitly contain {required_step}.')
                fn = {'extraction': stats.entity_extraction_counts,
                      'refinement': stats.entity_refinement_counts,
                      'final_terms': stats.final_term_counts}[kind]
                counts = np.vstack([fn(predictions[i], reference[i]) for i in ids])
            if condition.get('validation_audit'):
                if kind not in {'exact', 'category'}:
                    raise ValueError('validation_audit is only supported for code predictions.')
                audit = read_predictions(input_path(condition['validation_audit']))
                require_coverage(audit, ids)
                for pos, doc_id in enumerate(ids):
                    # The direct-generation analysis counts each invalid-code warning as an FP.
                    counts[pos, 1] += len(audit[doc_id].get('validation_warnings') or [])
        if not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.floor(counts)).any():
            raise ValueError('Counts must be finite, nonnegative integers.')
        if kind == 'accuracy_csv':
            if (counts[:, 0] > counts[:, 1]).any() or counts[:, 1].sum() == 0:
                raise ValueError('Accuracy requires correct <= total and a positive overall denominator.')
            values = stats.bootstrap_accuracy(counts, indices)
        else:
            values = stats.bootstrap_metrics(counts, indices)
        arrays[name], kinds[name] = counts, kind
        metrics.append({'condition': name, 'kind': kind, 'n_documents': len(ids),
                        'missing_prediction_documents': missing_predictions, **values})

    comparisons, families, seen = [], defaultdict(list), set()
    for item in config.get('comparisons', []):
        name, a, b, family = item['name'], item['a'], item['b'], item['family']
        if not name or name in seen or not family or a == b:
            raise ValueError('Comparisons need unique names, distinct conditions, and an explicit Holm family.')
        if a not in arrays or b not in arrays or 'accuracy_csv' in (kinds[a], kinds[b]):
            raise ValueError('Comparisons require two available TP/FP/FN conditions.')
        # Every comparison has an explicit seed; adding a condition cannot change existing draws.
        permutation_seed = item['seed']
        delta, low, high = stats.bootstrap_delta(arrays[a], arrays[b], indices)
        row = {'comparison': name, 'a': a, 'b': b, 'family': family,
               'condition_a_f1': stats.metrics_from_counts(*arrays[a].sum(axis=0))[2],
               'condition_b_f1': stats.metrics_from_counts(*arrays[b].sum(axis=0))[2],
               'delta_micro_f1': delta, 'delta_ci_low': low, 'delta_ci_high': high,
               'permutation_p': stats.paired_permutation_p(arrays[a], arrays[b], n_perm, permutation_seed),
               'seed': permutation_seed}
        families[family].append(len(comparisons))
        comparisons.append(row)
        seen.add(name)
    for positions in families.values():
        adjusted = stats.holm_adjust([comparisons[i]['permutation_p'] for i in positions])
        for pos, value in zip(positions, adjusted):
            comparisons[pos]['holm_family_size'] = len(positions)
            comparisons[pos]['holm_adjusted_permutation_p'] = value
    return {'settings': {'n_documents': len(ids), 'length_strata': dict(Counter(strata)),
                         'bootstrap_replicates': n_boot, 'permutation_replicates': n_perm,
                         'bootstrap_seed': seed, 'document_order': 'sorted normalized document_id',
                         'numpy_version': np.__version__, 'input_sha256': input_hashes},
            'metrics': metrics, 'comparisons': comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run_analysis(read_json(args.config), args.config.resolve().parent)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'Saved {len(result["metrics"])} conditions and {len(result["comparisons"])} comparisons to {args.output}')


if __name__ == '__main__':
    main()
