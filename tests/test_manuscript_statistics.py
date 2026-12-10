import importlib.util
import itertools
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from clever.evaluation import manuscript_statistics as stats

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('stats_cli', ROOT / 'scripts/analysis/evaluate_manuscript_statistics.py')
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class ManuscriptStatisticsTests(unittest.TestCase):
    def test_exact_and_category_multiplicity(self):
        ref = {'tab3_final_codes': {'after_merge': [{'KCD Code': 'C34.11'}, {'KCD Code': 'C34.19'}]}}
        pred = {'demo': [{'kcd_code': 'C34.9'}]}
        np.testing.assert_array_equal(stats.exact_code_counts(pred, 'demo', ref), [0, 1, 2])
        np.testing.assert_array_equal(stats.block_code_counts(pred, 'demo', ref), [1, 0, 1])
        pred = {'demo': [{'kcd_code': 'C34.11'}, {'kcd_code': 'C34.11'}]}
        np.testing.assert_array_equal(stats.exact_code_counts(pred, 'demo', ref), [1, 0, 1])
        np.testing.assert_array_equal(stats.block_code_counts(pred, 'demo', ref), [2, 0, 0])

    def test_stratified_bootstrap_and_pairing(self):
        strata = ['Short', 'Long', 'Short', 'Long']
        indices = stats.bootstrap_indices(strata, 100, 7)
        for row in indices:
            self.assertEqual(sum(strata[i] == 'Short' for i in row), 2)
        counts = np.array([[3, 1, 2], [5, 0, 1], [1, 2, 0], [4, 3, 2]], float)
        self.assertEqual(stats.bootstrap_delta(counts, counts, indices), (0., 0., 0.))
        self.assertEqual(stats.paired_permutation_p(counts, counts, 100, 7), 1.)

    def test_randomization_against_exact_micro_f1_enumeration(self):
        a = np.array([[9, 1, 0], [1, 0, 3], [3, 0, 1]], float)
        b = np.array([[2, 4, 7], [2, 0, 2], [1, 0, 3]], float)
        def micro(x):
            tp, fp, fn = x.sum(axis=0)
            return 2 * tp / (2 * tp + fp + fn)
        observed = micro(a) - micro(b)
        extreme = 0
        for bits in itertools.product([False, True], repeat=len(a)):
            mask = np.asarray(bits)[:, None]
            delta = micro(np.where(mask, b, a)) - micro(np.where(mask, a, b))
            extreme += abs(delta) >= abs(observed) - 1e-15
        self.assertAlmostEqual(stats.paired_permutation_p(a, b, 20_000, 19), extreme / 8, delta=.015)
        self.assertAlmostEqual(stats.bootstrap_delta(a, b, np.array([[0, 1, 2]]))[0], observed)

    def test_holm_family(self):
        np.testing.assert_allclose(stats.holm_adjust([.04, .001, .03, .2]), [.09, .004, .09, .2])

    def test_cli_and_missing_documents(self):
        base = ROOT / 'examples/statistics'
        cfg = json.loads((base / 'config.json').read_text())
        cfg.update(bootstrap_replicates=50, permutation_replicates=100)
        result = cli.run_analysis(cfg, base)
        self.assertAlmostEqual(result['metrics'][0]['f1'], 24 / 28)
        self.assertEqual(result['comparisons'][0]['holm_family_size'], 1)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'missing.csv'
            path.write_text('document_id,tp,fp,fn\nsynthetic_01,1,0,0\n')
            cfg['conditions'][0]['input'] = str(path)
            with self.assertRaisesRegex(ValueError, 'missing documents'):
                cli.run_analysis(cfg, base)

    def test_direct_invalid_codes_are_false_positives(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            (base / 'cohort.csv').write_text('document_id,length_group\ndemo,Short\n')
            (base / 'ref.json').write_text(json.dumps([{'document_id': 'demo', 'tab3_final_codes': {'after_merge': [{'KCD Code': 'R50.9'}]}}]))
            (base / 'pred.json').write_text(json.dumps({'demo': [{'kcd_code': 'R50.9'}]}))
            (base / 'audit.json').write_text(json.dumps({'demo': {'validation_warnings': ['invalid']}}))
            cfg = {'cohort_csv': 'cohort.csv', 'reference_json': 'ref.json', 'expected_documents': 1,
                   'expected_strata': {'Short': 1}, 'bootstrap_replicates': 10,
                   'conditions': [{'name': 'direct', 'kind': 'exact', 'input': 'pred.json', 'validation_audit': 'audit.json'}]}
            metric = cli.run_analysis(cfg, base)['metrics'][0]
            self.assertEqual((metric['tp'], metric['fp'], metric['fn']), (1, 1, 0))

    def test_duplicate_ids_and_invalid_counts(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'counts.csv'
            path.write_text('document_id,tp,fp,fn\ndemo.txt,1,0,0\ndemo,2,0,0\n')
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                cli.read_csv(path)
            cfg = json.loads((ROOT / 'examples/statistics/config.json').read_text())
            cfg.update(bootstrap_replicates=10, permutation_replicates=10)
            for invalid in ['-1', 'nan', '1.5']:
                path.write_text('document_id,tp,fp,fn\n' + ''.join(f'synthetic_0{i},{invalid},0,0\n' for i in range(1, 5)))
                cfg['conditions'][0]['input'] = str(path)
                with self.assertRaisesRegex(ValueError, 'nonnegative integers'):
                    cli.run_analysis(cfg, ROOT / 'examples/statistics')

    def test_legacy_missing_output_keeps_reference_false_negatives(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            (base / 'cohort.csv').write_text('document_id,length_group\ndemo,Short\n')
            (base / 'ref.json').write_text(json.dumps([{'document_id': 'demo',
                'tab3_final_codes': {'after_merge': [{'KCD Code': 'R50.9'}]}}]))
            (base / 'pred.json').write_text('{}')
            cfg = {'cohort_csv': 'cohort.csv', 'reference_json': 'ref.json',
                   'expected_documents': 1, 'expected_strata': {'Short': 1},
                   'bootstrap_replicates': 10, 'conditions': [
                       {'name': 'legacy', 'kind': 'exact', 'input': 'pred.json'}]}
            with self.assertRaisesRegex(ValueError, 'missing documents'):
                cli.run_analysis(cfg, base)
            cfg['conditions'][0]['missing_predictions'] = 'empty'
            metric = cli.run_analysis(cfg, base)['metrics'][0]
            self.assertEqual((metric['tp'], metric['fp'], metric['fn']), (0, 0, 1))
            self.assertEqual(metric['missing_prediction_documents'], 1)

    def test_accuracy_zero_denominator_bootstraps(self):
        result = stats.bootstrap_accuracy(np.array([[1, 2], [0, 0]], float), np.array([[0, 0], [1, 1], [0, 1]]))
        self.assertEqual(result['accuracy'], .5)
        self.assertEqual(result['valid_bootstrap_replicates'], 2)
        self.assertEqual((result['ci_low'], result['ci_high']), (.5, .5))

if __name__ == '__main__':
    unittest.main()
