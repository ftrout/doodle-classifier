"""Unit tests for doodle/partials.py and doodle/raster.py: unfinished drawings for training. NumPy only.

python -m unittest discover -s tests/py -v
"""

from __future__ import annotations

import base64
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from doodle import data, partials
from doodle.raster import strokes_to_bitmap

ROOT = Path(__file__).resolve().parent.parent.parent
# An "L": 100 units right, then 100 down; and a second stroke 100 units long.
L_SHAPE = [[[0, 100, 100], [0, 0, 100]], [[0, 100], [200, 200]]]


class CutStrokesTest(unittest.TestCase):
    def test_the_whole_path_is_the_whole_drawing(self):
        self.assertEqual(partials.cut_strokes(L_SHAPE, 1.0), [[[0, 100, 100], [0, 0, 100]], [[0, 100], [200, 200]]])

    def test_a_cut_at_a_corner_keeps_whole_segments(self):
        # A third of the 300-unit path is the first segment exactly.
        self.assertEqual(partials.cut_strokes(L_SHAPE, 1 / 3), [[[0, 100], [0, 0]]])
        self.assertEqual(partials.cut_strokes(L_SHAPE, 2 / 3), [[[0, 100, 100], [0, 0, 100]]])

    def test_a_cut_inside_a_segment_ends_part_of_the_way_along_it(self):
        ((xs, ys),) = partials.cut_strokes(L_SHAPE, 0.5)  # 150 units: half-way down the second segment
        self.assertEqual(xs, [0, 100, 100])
        np.testing.assert_allclose(ys, [0, 0, 50])

    def test_later_strokes_appear_only_once_the_pen_reaches_them(self):
        self.assertEqual(len(partials.cut_strokes(L_SHAPE, 0.6)), 1)
        both = partials.cut_strokes(L_SHAPE, 0.9)  # 270 units: 70 into the second stroke
        self.assertEqual(len(both), 2)
        np.testing.assert_allclose(both[1], [[0, 70], [200, 200]])

    def test_something_is_always_left(self):
        cut = partials.cut_strokes(L_SHAPE, 0.0)
        self.assertEqual(len(cut), 1)
        self.assertGreaterEqual(len(cut[0][0]), 1)

    def test_a_drawing_of_single_dots_survives(self):
        dots = [[[5], [5]], [[9], [9]]]
        self.assertEqual(partials.cut_strokes(dots, 0.5), [[[5.0], [5.0]], [[9.0], [9.0]]])


class NormalizeTest(unittest.TestCase):
    def test_moves_to_the_corner_and_fills_the_longer_side(self):
        ((xs, ys),) = partials.normalize([[[10, 60], [20, 30]]])
        np.testing.assert_allclose(xs, [0, 255])
        np.testing.assert_allclose(ys, [0, 51])

    def test_a_single_point_is_left_at_the_corner(self):
        self.assertEqual(partials.normalize([[[7], [7]]]), [[[0.0], [0.0]]])


class RenderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = json.loads((ROOT / "tests" / "fixtures" / "quickdraw_samples.json").read_text(encoding="utf-8"))
        cls.samples = fixture["samples"]

    def test_the_reference_renderer_reproduces_the_official_bitmaps(self):
        worst = 0.0
        for sample in self.samples:
            official = np.frombuffer(base64.b64decode(sample["bitmap"]), dtype=np.uint8).reshape(28, 28)
            rendered = strokes_to_bitmap(sample["strokes"])
            worst = max(worst, float(np.abs(rendered.astype(float) - official).mean()))
        self.assertLess(worst, 3.0, f"worst mean pixel error {worst:.2f}/255")

    def test_a_finished_stage_is_the_finished_drawing(self):
        sample = self.samples[0]
        whole = partials.render_stages(sample["strokes"], np.array([1.0]))[0]
        official = np.frombuffer(base64.b64decode(sample["bitmap"]), dtype=np.uint8)
        self.assertLess(np.abs(whole.astype(float) - official).mean(), 3.0)

    def test_stages_are_images_with_ink_that_fill_the_box(self):
        stages = partials.render_stages(self.samples[3]["strokes"], np.array([0.2, 0.6]))
        self.assertEqual((stages.shape, stages.dtype), ((2, 784), np.uint8))
        for stage in stages.reshape(2, 28, 28):
            self.assertEqual(stage.max(), 255)
            inked = np.argwhere(stage > 128)
            extent = (inked.max(axis=0) - inked.min(axis=0)).max()
            self.assertGreaterEqual(extent, 20, "whatever has been drawn is scaled up to fill the box")


class LoadPartialsTest(unittest.TestCase):
    def test_validation_drawings_are_whole_drawings_kept_out_of_training(self):
        with tempfile.TemporaryDirectory() as directory:
            for label, name in enumerate(["cat", "fish"]):
                # 20 drawings with 2 stages each; every pixel holds the drawing's number.
                stages = np.repeat(np.arange(20, dtype=np.uint8), 2 * 784).reshape(20, 2, 784) + 100 * label
                path = data.partial_path(name, Path(directory))
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, stages)
            parts = data.load_partials(Path(directory), ["cat", "fish"])
        train_x, train_y = parts["train"]
        val_x, val_y = parts["val"]
        self.assertEqual((len(train_x), len(val_x)), (2 * 18 * 2, 2 * 2 * 2))
        self.assertEqual(sorted(set(train_y.tolist())), [0, 1])
        self.assertEqual(set(train_x[:, 0].tolist()) & set(val_x[:, 0].tolist()), set())

    def test_a_missing_file_names_the_command_that_makes_it(self):
        with tempfile.TemporaryDirectory() as directory, self.assertRaisesRegex(FileNotFoundError, "doodle.partials"):
            data.load_partials(Path(directory), ["cat"])


if __name__ == "__main__":
    unittest.main()
