"""Unit tests for the parts of training and export that decide what the model learns and ships.

python -m unittest discover -s tests/py -v

These need PyTorch; they are skipped where it is not installed, so the rest of
the suite still runs with NumPy alone.
"""

from __future__ import annotations

import unittest

import numpy as np

try:
    import torch

    from doodle import export, train
    from doodle.model import DoodleNet, predict_logits, to_input
except ImportError:  # pragma: no cover - exercised only without PyTorch
    torch = None


def blob_batch(n: int = 64) -> torch.Tensor:
    """Images with a filled square in the middle, well clear of the edges."""
    batch = torch.zeros(n, 1, 28, 28)
    batch[:, :, 9:19, 9:19] = 1.0
    return batch


@unittest.skipIf(torch is None, "PyTorch is not installed")
class AugmentationTest(unittest.TestCase):
    def test_shift_moves_each_image_by_at_most_two_pixels_and_loses_no_ink(self):
        batch = blob_batch()
        shifted = train.random_shift(batch, torch.Generator().manual_seed(0))
        self.assertEqual(shifted.shape, batch.shape)
        torch.testing.assert_close(shifted.sum(dim=(1, 2, 3)), batch.sum(dim=(1, 2, 3)))
        offsets = set()
        for image in shifted[:, 0]:
            rows, cols = torch.nonzero(image, as_tuple=True)
            offsets.add((int(rows.min()) - 9, int(cols.min()) - 9))
        self.assertTrue(all(abs(dy) <= train.SHIFT and abs(dx) <= train.SHIFT for dy, dx in offsets), offsets)
        self.assertGreater(len(offsets), 5, "images are shifted independently")

    def test_tilt_with_nothing_to_do_changes_nothing(self):
        batch = blob_batch(8)
        same = train.random_tilt(batch, torch.Generator().manual_seed(0), degrees=0.0, squeeze=0.0)
        torch.testing.assert_close(same, batch, atol=1e-5, rtol=0)

    def test_tilt_leaves_about_a_third_untouched_and_never_grows_a_drawing(self):
        batch = blob_batch(600)
        tilted = train.random_tilt(batch, torch.Generator().manual_seed(0), degrees=20.0, squeeze=0.3)
        self.assertEqual(tilted.shape, batch.shape)
        untouched = ((tilted - batch).abs().amax(dim=(1, 2, 3)) < 1e-5).float().mean().item()
        self.assertAlmostEqual(untouched, 1 / 3, delta=0.07)
        self.assertTrue(bool((tilted >= -1e-6).all()) and bool((tilted <= 1 + 1e-6).all()))
        ink = tilted.sum(dim=(1, 2, 3))
        self.assertLessEqual(float(ink.max()), float(batch[0].sum()) * 1.02, "squeezing and tilting only shrink")
        self.assertGreater(float(ink.min()), float(batch[0].sum()) * 0.4)

    def test_the_same_seed_gives_the_same_images(self):
        batch = blob_batch(16)
        a = train.random_tilt(batch, torch.Generator().manual_seed(3), 20.0, 0.3)
        b = train.random_tilt(batch, torch.Generator().manual_seed(3), 20.0, 0.3)
        torch.testing.assert_close(a, b)


@unittest.skipIf(torch is None, "PyTorch is not installed")
class HandicapTest(unittest.TestCase):
    def logits(self) -> tuple[torch.Tensor, torch.Tensor]:
        # 100 drawings of class 0. Without the extra output all are right. The extra
        # output wins 10 of them by a margin of 0.32 and 5 more by a margin of 0.98.
        logits = torch.zeros(100, 3)
        logits[:, 0] = 2.0
        logits[:10, 2] = 2.32
        logits[10:15, 2] = 2.98
        return logits, torch.zeros(100, dtype=torch.int64)

    def test_no_handicap_when_the_cost_is_already_allowed(self):
        self.assertEqual(train.pick_handicap(*self.logits(), max_cost=0.2), 0.0)

    def test_the_smallest_handicap_that_meets_the_allowed_cost(self):
        # Allowing 5 points: the ten narrow losses must be won back, the five wide ones may stay.
        # The cost is then exactly the 5 points allowed, which must count as within the limit.
        self.assertEqual(train.pick_handicap(*self.logits(), max_cost=0.05), 0.35)
        # Allowing none: all fifteen must be won back.
        self.assertEqual(train.pick_handicap(*self.logits(), max_cost=0.0), 1.0)

    def test_limit_other_cost_lowers_the_extra_outputs_bias_by_the_handicap(self):
        torch.manual_seed(0)
        model = DoodleNet(num_classes=4)
        images = torch.randint(0, 256, (200, 784), dtype=torch.uint8)
        with torch.no_grad():
            model.classifier.bias[-1] += 5.0  # an extra output that claims nearly everything
            model.eval()
            before = model(to_input(images))
        labels = before[:, :-1].argmax(1)  # so that ignoring the extra output is 100% right
        bias_before = model.classifier.bias[-1].item()
        result = train.limit_other_cost(model, images, labels, max_cost=0.01)
        self.assertAlmostEqual(result["val_acc_ignoring_other"], 1.0)
        self.assertGreater(result["handicap"], 0)
        self.assertAlmostEqual(model.classifier.bias[-1].item(), bias_before - result["handicap"], places=5)
        self.assertGreaterEqual(train.accuracy(model, images, labels), 0.99)


def trained_looking_model(outputs: int = 7) -> DoodleNet:
    """A model whose batch norms hold statistics and weights unlike their initial ones, as after training."""
    torch.manual_seed(0)
    model = DoodleNet(outputs)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.weight.uniform_(0.5, 1.5)
                module.bias.uniform_(-0.5, 0.5)
                module.running_mean.uniform_(-0.5, 0.5)
                module.running_var.uniform_(0.2, 2.0)
    return model.eval()


@unittest.skipIf(torch is None, "PyTorch is not installed")
class ExportTest(unittest.TestCase):
    def setUp(self):
        self.model = trained_looking_model()
        rng = np.random.default_rng(0)
        # Mostly background, like a drawing, with ink up to the borders.
        self.images = (rng.integers(0, 256, (40, 784)) * (rng.random((40, 784)) < 0.3)).astype(np.uint8)

    def test_the_folded_network_computes_what_pytorch_computes(self):
        network = export.to_network(self.model)
        self.assertEqual(
            network.layers,
            [
                {"kind": "conv3x3", "in": 1, "out": 32, "pool": True},
                {"kind": "conv3x3", "in": 32, "out": 64, "pool": True},
                {"kind": "conv3x3", "in": 64, "out": 256, "pool": False},
                {"kind": "linear", "in": 256, "out": 7},
            ],
        )
        want = predict_logits(self.model, self.images)
        np.testing.assert_allclose(network.logits(self.images), want, atol=1e-4, rtol=0)

    def test_folding_uses_the_running_statistics_not_the_batch(self):
        # A model left in training mode would normalise with the batch's own mean; the export must not.
        self.model.train()
        network = export.to_network(self.model)
        self.model.eval()
        np.testing.assert_allclose(
            network.logits(self.images), predict_logits(self.model, self.images), atol=1e-4, rtol=0
        )

    def test_eight_bit_weights_stay_close_to_the_trained_ones(self):
        network = export.to_network(self.model)
        exact, rounded = network.logits(self.images), network.quantized().logits(self.images)
        self.assertGreater(np.abs(rounded - exact).max(), 0, "rounding changes something")
        self.assertLess(np.abs(rounded - exact).max(), 0.05 * np.abs(exact).max())

    def test_a_fixture_built_for_these_classes_is_accepted(self):
        fixture = {"samples": [{"category": "cat", "label": 0}, {"category": "fish", "label": 1}]}
        export.check_fixture(fixture, ["cat", "fish"])

    def test_a_fixture_built_for_other_classes_is_refused(self):
        fixture = {"samples": [{"category": "cat", "label": 0}, {"category": "fish", "label": 1}]}
        for names in (["fish", "cat"], ["cat", "dog"], ["cat"], ["cat", "fish", "dog"]):
            with self.subTest(names=names), self.assertRaisesRegex(SystemExit, "doodle.make_fixture"):
                export.check_fixture(fixture, names)


if __name__ == "__main__":
    unittest.main()
