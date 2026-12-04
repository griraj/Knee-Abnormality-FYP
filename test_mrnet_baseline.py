"""Local CPU tests for the MRNet-style baseline; a small stand-in replaces AlexNet."""
import unittest

import numpy as np
import torch
from torch import nn
from sklearn.metrics import roc_auc_score

from mrnet_baseline import (MRNetPlane, apply_plane_combiner, fit_plane_combiner,
                               mrnet_runtime_checks, paired_macro_auc_bootstrap)


def small_features():
    # Same contract as AlexNet.features: 3-channel image -> 256 feature maps.
    return nn.Sequential(nn.Conv2d(3, 256, 16, stride=16), nn.ReLU())


class MRNetBaselineTests(unittest.TestCase):
    def test_runtime_checks_pass(self):
        mrnet_runtime_checks(small_features)

    def test_slice_max_pooling_uses_most_activated_slice(self):
        torch.manual_seed(0)
        model = MRNetPlane(features=small_features()).eval()
        x = torch.randint(0, 50, (1, 8, 64, 64), dtype=torch.uint8)
        with torch.no_grad():
            per_slice = model.slice_embeddings(x)
            expected = model.classifier(per_slice.amax(1))
            self.assertTrue(torch.allclose(model(x), expected, atol=1e-6))
            # Reordering slices cannot change a max-pooled representation.
            self.assertTrue(torch.allclose(model(x[:, [1, 0, 2, 3, 4, 5, 6, 7]]), model(x), atol=1e-6))

    def test_rejects_wrong_input(self):
        model = MRNetPlane(features=small_features())
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 8, 64, 64))
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 3, 8, 64, 64, dtype=torch.uint8))
        wrong = MRNetPlane(features=nn.Conv2d(3, 128, 16, stride=16))
        with self.assertRaises(ValueError):
            wrong(torch.zeros(1, 8, 64, 64, dtype=torch.uint8))

    def test_combiner_requires_both_classes_and_learns_plane_weights(self):
        rng = np.random.default_rng(1)
        labels = (rng.random((50, 3)) > .5).astype(float)
        probabilities = rng.random((50, 3, 3))
        probabilities[:, 2, :] = labels * .7 + .15
        combiner = fit_plane_combiner(probabilities, labels)
        combined = apply_plane_combiner(combiner, probabilities)
        self.assertEqual(combined.shape, (50, 3))
        self.assertTrue(all(roc_auc_score(labels[:, j], combined[:, j]) == 1 for j in range(3)))
        labels[:, 0] = 1
        with self.assertRaises(ValueError):
            fit_plane_combiner(probabilities, labels)

    def test_one_training_step_updates_backbone_and_head(self):
        torch.manual_seed(2)
        model = MRNetPlane(features=small_features())
        before = [p.detach().clone() for p in model.parameters()]
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-2)
        loss = nn.functional.binary_cross_entropy_with_logits(
            model(torch.randint(0, 256, (2, 8, 64, 64), dtype=torch.uint8)), torch.ones(2, 12))
        loss.backward()
        optimizer.step()
        self.assertTrue(all(not torch.equal(a, b) for a, b in zip(before, model.parameters())))

    def test_bootstrap_identical_predictions_give_zero_interval(self):
        rng = np.random.default_rng(4)
        y = (rng.random((30, 2)) > .5).astype(float)
        p = rng.random((30, 2))
        self.assertEqual(paired_macro_auc_bootstrap(y, p, p, np.random.default_rng(0), draws=20), (0., 0., 20))


if __name__ == '__main__':
    unittest.main()
