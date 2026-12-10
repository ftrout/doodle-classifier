"""Unit tests for the shipped model's file format and its NumPy forward pass (doodle/runtime.py).

python -m unittest discover -s tests/py -v

NumPy only. ``tests/js/net.test.mjs`` makes the same checks of ``docs/net.js``.
"""

from __future__ import annotations

import base64
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from doodle import runtime
from doodle.runtime import Network

ROOT = Path(__file__).resolve().parent.parent.parent

LAYERS = [
    {"kind": "conv3x3", "in": 1, "out": 3, "pool": True},
    {"kind": "conv3x3", "in": 3, "out": 2, "pool": True},
    {"kind": "conv3x3", "in": 2, "out": 5},
    {"kind": "linear", "in": 5, "out": 4},
]


def random_network(layers: list[dict] = LAYERS, seed: int = 0) -> Network:
    rng = np.random.default_rng(seed)
    weights = [rng.normal(0, 0.4, runtime.weight_shape(layer)).astype(np.float32) for layer in layers]
    biases = [rng.normal(0, 0.2, layer["out"]).astype(np.float32) for layer in layers]
    return Network(layers, weights, biases)


def drawing_like(count: int, seed: int = 1) -> np.ndarray:
    """uint8 rows that are mostly background, with ink up to the borders."""
    rng = np.random.default_rng(seed)
    return (rng.integers(0, 256, (count, 784)) * (rng.random((count, 784)) < 0.3)).astype(np.uint8)


def textbook_logits(network: Network, image: np.ndarray) -> np.ndarray:
    """One image through the network, written as the loops in a textbook rather than for speed."""
    x = image.reshape(28, 28, 1).astype(np.float64) / 255.0
    for layer, weight, bias in zip(network.layers[:-1], network.weights, network.biases):
        side = x.shape[0]
        out = np.zeros((side, side, layer["out"]))
        for y in range(side):
            for col in range(side):
                total = bias.astype(np.float64).copy()
                for ky in range(3):
                    for kx in range(3):
                        iy, ix = y + ky - 1, col + kx - 1
                        if 0 <= iy < side and 0 <= ix < side:
                            total += x[iy, ix] @ weight[ky, kx].astype(np.float64)
                out[y, col] = np.maximum(total, 0)
        x = out
        if layer.get("pool"):
            half = side // 2
            x = np.array(
                [[x[2 * y : 2 * y + 2, 2 * c : 2 * c + 2].max(axis=(0, 1)) for c in range(half)] for y in range(half)]
            )
    return x.mean(axis=(0, 1)) @ network.weights[-1].astype(np.float64) + network.biases[-1]


class ForwardPassTest(unittest.TestCase):
    def test_matches_the_textbook_loops(self):
        network = random_network()
        images = np.concatenate([drawing_like(3), np.full((1, 784), 255, np.uint8), np.zeros((1, 784), np.uint8)])
        got = network.logits(images)
        self.assertEqual(got.shape, (5, 4))
        self.assertEqual(got.dtype, np.float32)
        for image, row in zip(images, got):
            np.testing.assert_allclose(row, textbook_logits(network, image), atol=1e-4, rtol=1e-4)

    def test_the_batch_an_image_is_in_does_not_change_its_result(self):
        network = random_network()
        images = drawing_like(7)
        together = network.logits(images)
        np.testing.assert_allclose(network.logits(images, batch_size=3), together, atol=1e-6, rtol=0)
        np.testing.assert_allclose(network.logits(images[4:5]), together[4:5], atol=1e-6, rtol=0)
        self.assertEqual(network.logits(images[:0]).shape, (0, 4))

    def test_weights_that_do_not_fit_the_layers_are_refused(self):
        network = random_network()
        with self.assertRaisesRegex(ValueError, "do not fit"):
            Network(LAYERS, [*network.weights[:-1], network.weights[-1].T], network.biases)
        with self.assertRaisesRegex(ValueError, "do not fit"):
            Network(LAYERS, network.weights, [*network.biases[:-1], network.biases[-1][:-1]])


class LayerCheckTest(unittest.TestCase):
    def test_networks_this_format_cannot_describe_are_refused(self):
        def changed(index: int, **change) -> list[dict]:
            return [{**layer, **change} if i == index else layer for i, layer in enumerate(LAYERS)]

        runtime.check_layers(LAYERS)
        for layers, message in (
            (LAYERS[-1:], "followed by one linear layer"),
            (LAYERS[:-1], "followed by one linear layer"),
            (changed(1, kind="linear"), "followed by one linear layer"),
            (changed(0, **{"in": 3}), "takes 3 channels but is given 1"),
            (changed(2, **{"in": 9}), "takes 9 channels but is given 2"),
            (changed(2, pool=True), "cannot halve a 7x7 image"),
            (changed(3, pool=True), "cannot halve"),
        ):
            with self.subTest(layers=layers), self.assertRaisesRegex(ValueError, message):
                runtime.check_layers(layers)
        with self.assertRaisesRegex(ValueError, "unknown kind of layer"):
            runtime.weight_shape({"kind": "conv5x5", "in": 1, "out": 1})


class QuantizeTest(unittest.TestCase):
    def test_each_output_gets_the_scale_that_uses_the_whole_int8_range(self):
        weights = np.array([[0.6, -0.02, 0.0], [-1.0, 0.012, 0.0], [0.25, 0.005, 0.0]], dtype=np.float32)
        values, scale = runtime.quantize(weights)
        self.assertEqual(values.dtype, np.int8)
        self.assertEqual(scale.dtype, np.float32)
        np.testing.assert_allclose(scale, [1.0 / 127, 0.02 / 127, 1.0])  # an all-zero output keeps a usable scale
        np.testing.assert_array_equal(values[:, 0], [76, -127, 32])
        np.testing.assert_array_equal(values[:, 1], [-127, 76, 32])
        np.testing.assert_array_equal(values[:, 2], [0, 0, 0])

    def test_rounding_moves_a_weight_by_at_most_half_a_step(self):
        weights = np.random.default_rng(0).normal(0, 1, (3, 3, 4, 6)).astype(np.float32)
        values, scale = runtime.quantize(weights)
        self.assertLessEqual(np.abs(values).max(), 127)
        self.assertTrue((np.abs(values.astype(np.float32) * scale - weights) <= scale / 2 + 1e-7).all())


class WeightFileTest(unittest.TestCase):
    def test_the_layout_is_the_documented_one(self):
        layers = [{"kind": "conv3x3", "in": 1, "out": 2}, {"kind": "linear", "in": 2, "out": 1}]
        conv = np.zeros((3, 3, 1, 2), dtype=np.float32)
        conv[0, 0, 0] = [1.27, -0.254]  # the first tap, both outputs
        conv[2, 2, 0] = [-0.01, 0.002]  # the last tap
        linear = np.array([[2.54], [-0.02]], dtype=np.float32)
        network = Network(layers, [conv, linear], [np.array([0.5, -0.5], np.float32), np.array([3.0], np.float32)])
        data = network.to_bytes()
        self.assertEqual(len(data), 8 * 2 + 8 * 1 + 18 + 2)
        # For every layer its scales then its biases, little-endian float32 ...
        np.testing.assert_allclose(np.frombuffer(data, "<f4", 6), [0.01, 0.002, 0.5, -0.5, 0.02, 3.0], rtol=1e-6)
        # ... then every layer's weights as int8: [ky, kx, in, out] with the output last, then [in, out].
        stored = np.frombuffer(data, np.int8, offset=24)
        np.testing.assert_array_equal(stored[:2], [127, -127])
        np.testing.assert_array_equal(stored[2:16], np.zeros(14))
        np.testing.assert_array_equal(stored[16:18], [-1, 1])
        np.testing.assert_array_equal(stored[18:], [127, -1])

    def test_a_file_reads_back_as_the_rounded_network(self):
        network = random_network()
        back = Network.from_bytes(LAYERS, network.to_bytes())
        for got, want in zip(back.weights, network.quantized().weights):
            np.testing.assert_array_equal(got, want)
        for got, want in zip(back.biases, network.biases):
            np.testing.assert_array_equal(got, want)  # biases are stored whole
        self.assertEqual(back.to_bytes(), network.to_bytes(), "rounding twice changes nothing")
        images = drawing_like(4)
        np.testing.assert_array_equal(back.logits(images), network.quantized().logits(images))

    def test_a_file_of_the_wrong_length_is_refused(self):
        data = random_network().to_bytes()
        for wrong in (data[:-1], data + b"\0", b""):
            with self.subTest(size=len(wrong)), self.assertRaisesRegex(ValueError, "these layers need"):
                Network.from_bytes(LAYERS, wrong)


class ManifestTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.model_dir = Path(directory.name)
        self.network = random_network()
        data = self.network.to_bytes()
        (self.model_dir / runtime.WEIGHTS_NAME).write_bytes(data)
        self.manifest = {
            "format": runtime.MANIFEST_FORMAT,
            "file": runtime.WEIGHTS_NAME,
            "sha256": runtime.sha256_of(self.model_dir / runtime.WEIGHTS_NAME),
            "layers": LAYERS,
        }
        self.write()

    def write(self, **change) -> None:
        text = json.dumps({**self.manifest, **change})
        (self.model_dir / runtime.MANIFEST_NAME).write_text(text, encoding="utf-8")

    def test_loads_the_network_its_manifest_describes(self):
        images = drawing_like(3)
        loaded = Network.load(self.model_dir)
        np.testing.assert_array_equal(loaded.logits(images), self.network.quantized().logits(images))

    def test_a_weight_file_that_is_not_the_one_described_is_refused(self):
        self.write(sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "is not the file"):
            Network.load(self.model_dir)

    def test_another_format_is_refused(self):
        self.write(format=1)
        with self.assertRaisesRegex(ValueError, "unsupported manifest format 1"):
            runtime.load_manifest(self.model_dir)

    def test_a_missing_manifest_says_how_to_make_one(self):
        (self.model_dir / runtime.MANIFEST_NAME).unlink()
        with self.assertRaisesRegex(FileNotFoundError, "doodle.export"):
            runtime.load_manifest(self.model_dir)


class ShippedModelTest(unittest.TestCase):
    """The files in docs/model/ belong together, and this code still computes what they record."""

    def test_the_fixture_outputs_are_reproduced_from_the_shipped_weights(self):
        model_dir = ROOT / "docs" / "model"
        manifest = runtime.load_manifest(model_dir)  # checks the weight file's hash
        network = Network.load(model_dir)
        self.assertEqual(network.outputs, len(manifest["labels"]))
        self.assertEqual((model_dir / manifest["file"]).stat().st_size, manifest["size_bytes"])
        fixture = json.loads((model_dir / "parity_fixture.json").read_text(encoding="utf-8"))
        bitmaps = np.stack([np.frombuffer(base64.b64decode(s["bitmap"]), np.uint8) for s in fixture["samples"]])
        expected = np.array([s["expected_logits"] for s in fixture["samples"]])
        # The recorded values are rounded to five decimals; BLAS builds differ in the last bits beyond that.
        np.testing.assert_allclose(network.logits(bitmaps), expected, atol=1e-4, rtol=0)


if __name__ == "__main__":
    unittest.main()
