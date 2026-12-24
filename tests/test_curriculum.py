"""Run from the repository root with PYTHONPATH=cat_seg/src:. python -m unittest discover -s tests."""
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from cat_seg.modeling.crop_rerank import _regions
from cat_seg.modeling.region_weight import region_weights, strength
from cat_seg.modeling.vocabulary import sample_vocabulary, segmentation_bce


class TestCurriculum(unittest.TestCase):
    def test_schedule_and_connectivity(self):
        self.assertEqual([strength(i) for i in (0, 1000, 2500, 4000, 79999)], [1, 1, .5, 0, 0])
        y = torch.tensor([[[1, 255, 0], [255, 1, 0], [1, 255, 1], [255, 255, 255], [1, 0, 0]]])
        w = region_weights(y, 255, 0)[..., 0]
        self.assertAlmostEqual(float(w[0, 4, 0] / w[0, 0, 0]), 2.)
        self.assertTrue(torch.equal(w[y == 255], torch.ones_like(w[y == 255])))
        self.assertTrue(torch.allclose(w.mean(), torch.tensor(1.)))
        self.assertTrue(torch.allclose(region_weights(y, 255, 2500)[..., 0], .5 * w + .5))
        self.assertIsNone(region_weights(y, 255, 4000))

    def test_weighted_loss_and_gradients(self):
        rng = torch.Generator().manual_seed(47355771)
        y = torch.tensor([[[0, 0, 170], [0, 255, 70]]])
        pixel = region_weights(y, 255, 0)
        logits = torch.randn(1, 171, 2, 3, generator=rng, requires_grad=True)
        for size in [64, 96, 128, 171]:
            ids, mapped, weights = sample_vocabulary(y, 171, 255, [size], rng)
            self.assertEqual(len(ids), size)
            valid = y != 255
            self.assertTrue(torch.equal(ids[mapped[valid]], y[valid]))
            self.assertTrue(torch.allclose(weights.sum(), torch.tensor(171.)))
            z = logits.index_select(1, ids)
            truth = F.one_hot(y.clamp_max(171), 172)[..., ids].float()
            per_class = F.binary_cross_entropy_with_logits(z.movedim(1, -1), truth, reduction="none")
            expected = ((per_class * weights).sum(-1, keepdim=True) * pixel).mean() / 171
            actual = segmentation_bce(z, mapped, 255, 171, weights * pixel)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(torch.autograd.grad(actual, logits, retain_graph=True)[0],
                                       torch.autograd.grad(expected, logits)[0])

    def test_large_vocabulary_pair_ids(self):
        a = np.ones((160, 160), dtype=np.uint16)
        b = np.full_like(a, 300)
        a[80:], b[80:] = 2, 44  # collision if the pair were encoded in 8 bits per class
        p = np.ones_like(a, dtype=np.float32)
        pairs = {(r[1], r[2]) for r in _regions(a, b, p, p * .75)}
        self.assertEqual(pairs, {(1, 300), (2, 44)})
