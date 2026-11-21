import json
from pathlib import Path
import tempfile
import unittest
from m3_report_labels import TARGETS, parse_statuses, wilson_lower, build_fold_training_labels


class ReportLabelTests(unittest.TestCase):
    def test_compact_codes_preserve_unknowns(self):
        result = parse_statuses(json.dumps([1, 0, -1, 2] * 3))
        self.assertEqual(result['ACL'], 1)
        self.assertEqual(result['MCL'], 0)
        self.assertIsNone(result['Medial Meniscus'])
        self.assertIsNone(result['Lateral Meniscus'])
        with self.assertRaises(ValueError):
            parse_statuses(json.dumps([True] * 12))

    def test_silence_and_uncertainty_remain_unknown(self):
        obj = {t: 'not_mentioned' for t in TARGETS}
        obj.update(ACL='positive', MCL='negative', Effusion='uncertain')
        result = parse_statuses(json.dumps(obj))
        self.assertEqual(result['ACL'], 1)
        self.assertEqual(result['MCL'], 0)
        self.assertIsNone(result['Effusion'])
        self.assertIsNone(result['Fracture'])

    def test_malformed_or_incomplete_extraction_is_rejected(self):
        for text in ['{}', '[]', '{"ACL": true}', 'not JSON']:
            with self.assertRaises(ValueError):
                parse_statuses(text)
        obj = {t: 'not_mentioned' for t in TARGETS}
        obj['ACL'] = 'normal'
        with self.assertRaises(ValueError):
            parse_statuses(json.dumps(obj))

    def test_wilson_gate_penalizes_tiny_support(self):
        self.assertEqual(wilson_lower(0, 0), 0)
        self.assertLess(wilson_lower(1, 1), 0.5)
        self.assertGreater(wilson_lower(10, 10), 0.5)

    def test_fold_gates_cannot_see_validation_gold(self):
        import numpy as np
        import pandas as pd
        ids = [f'gold_{i}' for i in range(30)]
        gold = pd.DataFrame({'StudyInstanceUID': ids, **{t: [i % 2 for i in range(30)] for t in TARGETS}})
        folds = pd.DataFrame({'StudyInstanceUID': ids, 'fold': [i % 3 for i in range(30)]})
        weak = pd.concat([gold, pd.DataFrame([{'StudyInstanceUID': 'weak_1', **{t: 1.0 for t in TARGETS}}])], ignore_index=True)
        # Unknown label never enters the loss even when other signs pass.
        weak.loc[weak.StudyInstanceUID.eq('weak_1'), 'Fracture'] = np.nan
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            first, summary = build_fold_training_labels(gold, folds, weak, 0, directory)
            changed = gold.copy()
            val = folds['fold'].eq(0)
            changed.loc[val, TARGETS] = 1 - changed.loc[val, TARGETS]
            second, summary2 = build_fold_training_labels(changed, folds, weak, 0, directory)
            pd.testing.assert_frame_equal(first, second)
            self.assertEqual(summary, summary2)
            self.assertEqual(summary['weak_train'], 1)
            self.assertFalse(set(first.StudyInstanceUID) & set(folds.loc[val, 'StudyInstanceUID']))
            self.assertTrue(first.loc[first.label_source.eq('report_weak'), 'Fracture'].isna().all())
            self.assertEqual(first.loc[first.label_source.eq('report_weak'), 'loss_weight'].item(), 0.25)

    def test_no_labels_pass_is_valid_and_reported(self):
        import pandas as pd
        gold = pd.DataFrame({'StudyInstanceUID': ['g0', 'g1', 'g2'], **{t: [0, 1, 0] for t in TARGETS}})
        folds = pd.DataFrame({'StudyInstanceUID': ['g0', 'g1', 'g2'], 'fold': [0, 1, 2]})
        weak = pd.concat([gold, pd.DataFrame([{'StudyInstanceUID': 'w0', **{t: 1 for t in TARGETS}}])], ignore_index=True)
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            train, summary = build_fold_training_labels(gold, folds, weak, 0, directory)
            self.assertEqual(summary['weak_train'], 0)
            self.assertEqual(summary['status'], 'no_weak_labels_passed_gates')
            self.assertTrue(train.label_source.eq('expert').all())


if __name__ == '__main__':
    unittest.main()
