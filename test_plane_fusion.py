"""Local CPU tests for the plane-level fusion heads; no MRI data needed."""
import unittest

import numpy as np
import torch

from plane_fusion import (PLANE_FUSION_MODES, PlaneFusionHead, paired_macro_auc_bootstrap,
                             parameter_count, plane_fusion_runtime_checks, plane_scenarios)


class PlaneFusionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.h = torch.randn(5, 3, 512)

    def test_runtime_checks_pass(self):
        plane_fusion_runtime_checks()

    def test_seven_named_scenarios_match_missing_plane_study(self):
        scenarios = plane_scenarios()
        self.assertEqual(len(scenarios), 7)
        self.assertEqual(scenarios['all_planes'], (True, True, True))
        self.assertEqual(scenarios['missing_Sagittal_Coronal'], (False, False, True))
        self.assertTrue(all(any(mask) for mask in scenarios.values()))

    def test_attention_starts_as_concat_and_can_depart(self):
        concat = PlaneFusionHead('concat').eval()
        attention = PlaneFusionHead('cross_plane_attention').eval()
        attention.head.load_state_dict(concat.head.state_dict())
        self.assertTrue(torch.equal(concat(self.h), attention(self.h)))
        with torch.no_grad():
            attention.gate.fill_(1.)
        self.assertFalse(torch.allclose(concat(self.h), attention(self.h)))

    def test_concat_head_is_compatible_with_version11_head(self):
        # MatchedInputModel.head and SliceFusionHead.head share these keys.
        keys = set(PlaneFusionHead('concat').head.state_dict())
        self.assertEqual(keys, {'0.weight', '0.bias', '3.weight', '3.bias'})
        self.assertEqual(PlaneFusionHead('concat').head[0].in_features, 1536)

    def test_late_fusion_uses_only_available_planes(self):
        late = PlaneFusionHead('late').eval()
        mask = torch.tensor([[True, False, True]]).expand(5, 3)
        expected = (late.plane_heads[0](self.h[:, 0]) + late.plane_heads[2](self.h[:, 2])) / 2
        self.assertTrue(torch.allclose(late(self.h, mask), expected, atol=1e-6))

    def test_all_modes_train_and_reject_bad_input(self):
        for mode in PLANE_FUSION_MODES:
            model = PlaneFusionHead(mode).train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            loss = model(self.h).pow(2).mean()
            loss.backward()
            optimizer.step()
            self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
            bad = self.h.clone()
            bad[0, 0, 0] = float('nan')
            with self.assertRaises(ValueError):
                model(bad)
            with self.assertRaises(ValueError):
                model(self.h[:, :2])

    def test_parameter_counts_are_reported(self):
        counts = {mode: parameter_count(mode) for mode in PLANE_FUSION_MODES}
        self.assertEqual(counts['concat'], 1536 * 64 + 64 + 64 * 12 + 12)
        self.assertEqual(counts['late'], 3 * (512 * 64 + 64 + 64 * 12 + 12))
        self.assertGreater(counts['cross_plane_attention'], counts['concat'])

    def test_bootstrap_is_deterministic_and_zero_for_identical_models(self):
        rng = np.random.default_rng(1)
        y = (rng.random((40, 3)) > .5).astype(np.float32)
        p = rng.random((40, 3))
        lower, upper, draws = paired_macro_auc_bootstrap(y, p, p, np.random.default_rng(5), draws=50)
        self.assertEqual((lower, upper, draws), (0., 0., 50))
        q = rng.random((40, 3))
        first = paired_macro_auc_bootstrap(y, q, p, np.random.default_rng(5), draws=50)
        second = paired_macro_auc_bootstrap(y, q, p, np.random.default_rng(5), draws=50)
        self.assertEqual(first, second)


if __name__ == '__main__':
    unittest.main()
