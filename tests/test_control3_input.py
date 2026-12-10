import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('control3_cli', ROOT / 'scripts/ablation/run_control3_no_guideline_original_kcd.py')
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)

class Control3InputTests(unittest.TestCase):
    def test_default_routes_current_control1(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / 'predictions.json'
            source.write_text(json.dumps({'synthetic': {'step4_expansion': []}}))
            runner = types.ModuleType('clever.ablation.runner')
            runner.run_phase2_and_phase3 = Mock()
            args = ['control3', '--phase1-output', str(source), '--faiss-index', 'index', '--rules-csv', 'rules', '--phase2-output', 'p2', '--phase3-output', 'p3', '--rule-log', 'log']
            with patch.dict(sys.modules, {'clever.ablation.runner': runner}), patch.object(sys, 'argv', args):
                cli.main()
            self.assertEqual(runner.run_phase2_and_phase3.call_args.kwargs['phase1_schema'], 'guided')

    def test_legacy_schema_must_be_explicit(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / 'predictions.json'
            source.write_text(json.dumps({'synthetic': {'baseline_extraction': []}}))
            with self.assertRaisesRegex(ValueError, 'step4_expansion'):
                cli.validate_phase1_input(source, 'guided')
            cli.validate_phase1_input(source, 'no_guideline')

if __name__ == '__main__':
    unittest.main()
