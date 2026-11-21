"""Exercise deterministic sampling without importing Kaggle-only torch models."""
import ast
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

tree = ast.parse(Path('m3_expanded_comparison.py').read_text())
function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'expanded_sampling_schedule')
namespace = {'np': np, 'EXP_EPOCHS': 4, 'EXP_BATCH': 4}
exec(compile(ast.Module(body=[function], type_ignores=[]), '<sampling>', 'exec'), namespace)
schedule = namespace['expanded_sampling_schedule']


class ExpandedSamplingTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({'label_source': ['expert']*3 + ['report_weak']*22})

    def test_identical_seed_gives_identical_samples_for_both_models(self):
        np.testing.assert_array_equal(schedule(self.frame, 42), schedule(self.frame, 42))
        self.assertFalse(np.array_equal(schedule(self.frame, 42), schedule(self.frame, 43)))

    def test_every_batch_has_two_experts_and_two_weak_studies(self):
        draws = schedule(self.frame, 42)
        self.assertEqual(draws.shape, (4, 28))
        for batch in draws.reshape(-1, 4):
            self.assertEqual(int((batch < 3).sum()), 2)
            self.assertEqual(int((batch >= 3).sum()), 2)
            self.assertTrue(((batch >= 0) & (batch < len(self.frame))).all())

    def test_missing_source_fails_instead_of_silently_changing_protocol(self):
        with self.assertRaises(ValueError):
            schedule(self.frame.iloc[:3], 42)
        with self.assertRaises(ValueError):
            schedule(self.frame.iloc[3:], 42)


if __name__ == '__main__':
    unittest.main()
