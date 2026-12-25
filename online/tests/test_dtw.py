import unittest

import numpy as np

from metrics.dtw import dtw_distance, evaluate_dtw


class DTWTest(unittest.TestCase):
    def test_identical_sequences_have_zero_distance(self):
        sequence = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 1.0]])

        result = dtw_distance(sequence, sequence)

        self.assertEqual(result.distance, 0.0)
        self.assertEqual(result.normalized_distance, 0.0)
        self.assertEqual(result.generated_length, 3)
        self.assertEqual(result.reference_length, 3)

    def test_translation_matches_reference_length_normalization(self):
        reference = np.zeros((5, 2), dtype=np.float64)
        generated = np.full((5, 2), 1.5, dtype=np.float64)

        result = dtw_distance(generated, reference)

        self.assertAlmostEqual(result.distance, 5 * np.sqrt(4.5))
        self.assertAlmostEqual(
            result.normalized_distance, np.sqrt(4.5)
        )

    def test_relative_coordinates_are_cumulatively_summed(self):
        generated = np.array([[2.0, 0.0], [0.0, 0.0]])
        reference = np.array([[1.0, 0.0], [1.0, 0.0]])

        result = dtw_distance(
            generated, reference, cumulative=True, normalize=False
        )

        self.assertAlmostEqual(result.distance, 1.0)

    def test_alignment_path_is_monotonic_and_closed(self):
        generated = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        reference = np.array([[0.0, 0.0], [2.0, 0.0]])

        result = dtw_distance(
            generated, reference, return_path=True
        )
        path = result.alignment_path

        self.assertIsNotNone(path)
        self.assertTrue(np.array_equal(path[0], [0, 0]))
        self.assertTrue(np.array_equal(path[-1], [2, 1]))
        self.assertTrue(np.all(np.diff(path[:, 0]) >= 0))
        self.assertTrue(np.all(np.diff(path[:, 1]) >= 0))

    def test_batch_uses_per_sample_reference_length(self):
        generated = [
            np.zeros((2, 2)),
            np.zeros((4, 2)),
        ]
        reference = [
            np.ones((2, 2)),
            np.ones((4, 2)),
        ]

        summary = evaluate_dtw(generated, reference)

        np.testing.assert_allclose(
            summary.normalized_distances,
            [np.sqrt(2.0), np.sqrt(2.0)],
        )
        self.assertAlmostEqual(
            summary.mean_normalized_distance, np.sqrt(2.0)
        )

    def test_padded_batch_respects_lengths(self):
        padded_generated = np.array(
            [
                [[0.0, 0.0], [99.0, 99.0]],
                [[1.0, 1.0], [2.0, 2.0]],
            ]
        )
        padded_reference = np.array(
            [
                [[0.0, 0.0], [-99.0, -99.0]],
                [[1.0, 1.0], [2.0, 2.0]],
            ]
        )

        summary = evaluate_dtw(
            padded_generated,
            padded_reference,
            generated_lengths=[1, 2],
            reference_lengths=[1, 2],
        )

        np.testing.assert_allclose(summary.distances, [0.0, 0.0])

    def test_sakoe_chiba_window_rejects_impossible_lengths(self):
        with self.assertRaises(ValueError):
            dtw_distance(
                np.zeros((5, 2)),
                np.zeros((1, 2)),
                window=1,
            )


if __name__ == "__main__":
    unittest.main()
