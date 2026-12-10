"""Unit tests for doodle/metrics.py: the numbers the reports are made of. NumPy only.

python -m unittest discover -s tests/py -v
"""

from __future__ import annotations

import unittest

import numpy as np

from doodle import metrics


class SoftmaxTest(unittest.TestCase):
    def test_rows_sum_to_one_and_keep_their_order(self):
        logits = np.array([[2.0, 1.0, 0.0], [0.0, 0.0, 5.0]])
        for temperature in (0.5, 1.0, 2.0):
            with self.subTest(temperature=temperature):
                p = metrics.softmax(logits, temperature)
                np.testing.assert_allclose(p.sum(axis=1), 1.0)
                np.testing.assert_array_equal(p.argmax(axis=1), [0, 2])

    def test_a_lower_temperature_is_more_confident(self):
        logits = np.array([[2.0, 1.0, 0.0]])
        sharp, plain, flat = (metrics.softmax(logits, t)[0, 0] for t in (0.5, 1.0, 2.0))
        self.assertGreater(sharp, plain)
        self.assertGreater(plain, flat)

    def test_huge_logits_do_not_overflow(self):
        p = metrics.softmax(np.array([[1e4, 0.0]]))
        np.testing.assert_allclose(p, [[1.0, 0.0]])


class CalibrationTest(unittest.TestCase):
    def test_error_is_zero_when_confidence_equals_accuracy(self):
        confidence = np.full(1000, 0.75)
        correct = np.arange(1000) < 750
        self.assertAlmostEqual(metrics.expected_calibration_error(confidence, correct), 0.0)

    def test_error_is_the_gap_when_the_model_is_overconfident(self):
        confidence = np.full(1000, 0.95)
        correct = np.arange(1000) < 600
        self.assertAlmostEqual(metrics.expected_calibration_error(confidence, correct), 0.35)

    def test_error_weights_each_confidence_by_how_often_it_occurs(self):
        confidence = np.concatenate([np.full(900, 0.99), np.full(100, 0.55)])
        correct = np.concatenate([np.ones(900, dtype=bool), np.zeros(100, dtype=bool)])
        self.assertAlmostEqual(metrics.expected_calibration_error(confidence, correct), 0.9 * 0.01 + 0.1 * 0.55)

    def test_fit_temperature_undoes_a_known_scaling(self):
        # Labels drawn from softmax(logits): those logits are calibrated as they are.
        rng = np.random.default_rng(0)
        logits = rng.normal(size=(20_000, 5)) * 2
        p = metrics.softmax(logits)
        labels = (p.cumsum(axis=1) > rng.random((len(p), 1))).argmax(axis=1)
        self.assertAlmostEqual(metrics.fit_temperature(logits, labels), 1.0, delta=0.05)
        # The same logits halved are under-confident: dividing them by 0.5 restores them.
        self.assertAlmostEqual(metrics.fit_temperature(logits / 2, labels), 0.5, delta=0.03)
        self.assertAlmostEqual(metrics.fit_temperature(logits * 2, labels), 2.0, delta=0.1)


class WilsonIntervalTest(unittest.TestCase):
    def test_contains_the_measured_share_and_narrows_with_more_data(self):
        low, high = metrics.wilson_interval(920, 1000)
        self.assertLess(low, 0.92)
        self.assertGreater(high, 0.92)
        wide = metrics.wilson_interval(92, 100)
        narrow = metrics.wilson_interval(9200, 10_000)
        self.assertGreater(wide[1] - wide[0], high - low)
        self.assertLess(narrow[1] - narrow[0], high - low)

    def test_matches_a_published_value(self):
        # 50 of 100 at 95%: 0.4038 to 0.5962.
        low, high = metrics.wilson_interval(50, 100)
        self.assertAlmostEqual(low, 0.4038, places=4)
        self.assertAlmostEqual(high, 0.5962, places=4)

    def test_stays_inside_zero_to_one_at_the_extremes(self):
        self.assertEqual(metrics.wilson_interval(0, 50)[0], 0.0)
        self.assertGreater(metrics.wilson_interval(0, 50)[1], 0.0)
        self.assertEqual(metrics.wilson_interval(50, 50)[1], 1.0)
        self.assertLess(metrics.wilson_interval(50, 50)[0], 1.0)
        self.assertEqual(metrics.wilson_interval(0, 0), [0.0, 1.0])


class ConfusionTest(unittest.TestCase):
    def test_counts_true_class_by_predicted_output(self):
        labels = np.array([0, 0, 1, 1, 1])
        predictions = np.array([0, 2, 1, 0, 2])  # output 2 is "something else"
        matrix = metrics.confusion_matrix(labels, predictions, num_classes=2, num_outputs=3)
        np.testing.assert_array_equal(matrix, [[1, 0, 1], [1, 1, 1]])

    def test_most_confused_ranks_pairs_by_mistakes_in_both_directions(self):
        matrix = np.array([[10, 3, 0], [1, 10, 0], [0, 2, 10]])
        pairs = metrics.most_confused(matrix, ["cat", "dog", "owl"])
        self.assertEqual([(p["a"], p["b"], p["errors"]) for p in pairs], [("cat", "dog", 4), ("dog", "owl", 2)])
        self.assertEqual((pairs[0]["a_as_b"], pairs[0]["b_as_a"]), (3, 1))


class UnknownReportTest(unittest.TestCase):
    def test_splits_drawings_into_unknown_stated_and_hedged(self):
        # Outputs: two classes and "something else" (index 2).
        probabilities = np.array(
            [
                [0.1, 0.1, 0.8],  # recognized as unknown
                [0.9, 0.05, 0.05],  # stated as a known class
                [0.5, 0.3, 0.2],  # a hedged guess: neither
                [0.05, 0.85, 0.1],  # stated
            ]
        )
        report = metrics.unknown_report(probabilities, other_index=2)
        self.assertEqual(report["images"], 4)
        self.assertEqual(report["recognized_as_unknown"], 0.25)
        self.assertEqual(report["stated_as_a_known_class"], 0.5)
        low, high = report["stated_as_a_known_class_ci95"]
        self.assertTrue(low < 0.5 < high)

    def test_a_model_without_the_extra_output_recognizes_nothing(self):
        report = metrics.unknown_report(np.array([[0.9, 0.1], [0.4, 0.6]]), other_index=None)
        self.assertEqual(report["recognized_as_unknown"], 0.0)
        self.assertEqual(report["stated_as_a_known_class"], 0.5)


class SpreadTest(unittest.TestCase):
    def test_mean_range_and_sample_deviation(self):
        entry = metrics.spread([0.90, 0.92, 0.94])
        self.assertEqual(entry["runs"], 3)
        self.assertAlmostEqual(entry["mean"], 0.92)
        self.assertEqual((entry["min"], entry["max"]), (0.90, 0.94))
        self.assertAlmostEqual(entry["std"], 0.02)

    def test_one_run_has_no_deviation(self):
        self.assertIsNone(metrics.spread([0.9])["std"])


if __name__ == "__main__":
    unittest.main()
