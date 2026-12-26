import sqlite3
import tempfile
import unittest
from pathlib import Path

from metrics.evaluate import read_sequences
from metrics.unimernet_inference import (
    compute_corpus_metrics,
    edit_counts,
    find_images,
    load_dataset_references,
    sample_id_from_path,
    tokenize_expression,
)


class EditCountsTests(unittest.TestCase):
    def test_substitution_deletion_and_insertion(self):
        self.assertEqual(edit_counts(("a", "b"), ("a", "c")).substitutions, 1)
        self.assertEqual(edit_counts(("a", "b"), ("a",)).deletions, 1)
        self.assertEqual(edit_counts(("a",), ("a", "b")).insertions, 1)

    def test_empty_sequences(self):
        self.assertEqual(edit_counts((), ()).distance, 0)
        self.assertEqual(edit_counts(("a", "b"), ()).deletions, 2)
        self.assertEqual(edit_counts((), ("a", "b")).insertions, 2)


class CorpusMetricsTests(unittest.TestCase):
    def test_micro_wer_and_exact_expression_rate(self):
        references = {
            "exact": "\\frac { 1 } { x }",
            "wrong": "y = 2",
            "empty_prediction": "a b",
        }
        predictions = {
            "exact": "\\frac   { 1 } { x }",
            "wrong": "y = 3 plus",
            "empty_prediction": "",
        }
        metrics = compute_corpus_metrics(references, predictions)

        # Canonical tokenization drops redundant single-token braces. The word
        # "plus" becomes four symbol insertions, for seven edits over eight
        # normalized reference tokens.
        self.assertEqual(metrics.edits.distance, 7)
        self.assertEqual(metrics.reference_token_count, 8)
        self.assertAlmostEqual(metrics.wer, 7 / 8)
        self.assertAlmostEqual(metrics.exp_rate, 1 / 3)

    def test_rejects_mismatched_sample_ids(self):
        with self.assertRaisesRegex(ValueError, "sample ID mismatch"):
            compute_corpus_metrics({"a": "x"}, {"b": "x"})

    def test_hmeg_protocol_counts_one_eos_per_expression(self):
        references = {"a": "x y", "b": "z"}
        predictions = {"a": "x q", "b": "z"}
        standard = compute_corpus_metrics(references, predictions)
        hmeg = compute_corpus_metrics(references, predictions, count_eos=True)

        self.assertEqual(standard.edits.distance, hmeg.edits.distance)
        self.assertEqual(standard.reference_token_count, 3)
        self.assertEqual(hmeg.reference_token_count, 5)
        self.assertAlmostEqual(standard.wer, 1 / 3)
        self.assertAlmostEqual(hmeg.wer, 1 / 5)
        self.assertEqual(standard.exp_rate, hmeg.exp_rate)


class FileFormatTests(unittest.TestCase):
    def test_hmer_caption_file(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            labels_path = root / "labels.txt"
            labels_path.write_text("a x + y\nb z\n", encoding="utf-8")
            references = read_sequences(labels_path)

        self.assertEqual(references, {"a": "x + y", "b": "z"})

    def test_compact_dataset_latex_matches_spaced_recognizer_output(self):
        compact = "$189 \\pm 66 + ((169 \\div 49) - (17 \\div 76))$"
        spaced = "1 8 9 \\pm 6 6 + ( ( 1 6 9 \\div 4 9 ) - ( 1 7 \\div 7 6 ) )"
        self.assertEqual(tokenize_expression(compact), tokenize_expression(spaced))

    def test_equivalent_latex_forms_are_normalized(self):
        equivalent_pairs = (
            (r"x^{2}", r"x^2"),
            (r"\dfrac{\pi}{2}", r"\frac\pi2"),
            (r"\left(x_i^2\right)", r"(x^2_i)"),
            (r"\sum\limits_{i=1}^{n}", r"\sum^{n}_{i=1}"),
            (r"\ldots", r"\cdots"),
        )
        for left, right in equivalent_pairs:
            with self.subTest(left=left, right=right):
                self.assertEqual(
                    tokenize_expression(left), tokenize_expression(right)
                )

    def test_distinct_mathematical_tokens_remain_distinct(self):
        self.assertNotEqual(
            tokenize_expression(r"x^2"), tokenize_expression(r"x^3")
        )

    def test_unmatched_brace_does_not_drop_following_tokens(self):
        self.assertIn("2", tokenize_expression(r"x^{2"))


class UniMERNetInferenceTests(unittest.TestCase):
    def test_project_512_suffix_is_removed_from_sample_id(self):
        image_path = Path("formula_123.512.png")
        self.assertEqual(sample_id_from_path(image_path), "formula_123")

    def test_image_discovery_is_recursive_and_filters_other_files(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            nested = root / "nested"
            nested.mkdir()
            first = root / "a.png"
            second = nested / "b.JPG"
            first.touch()
            second.touch()
            (root / "labels.txt").touch()

            self.assertEqual(find_images([root]), [first.resolve(), second.resolve()])

    def test_references_are_loaded_from_index_by_image_name(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_dir = Path(temporary_directory)
            database = sqlite3.connect(dataset_dir / "index.sqlite")
            database.execute(
                "CREATE TABLE samples (sample_id TEXT PRIMARY KEY, latex TEXT NOT NULL)"
            )
            database.execute(
                "INSERT INTO samples VALUES (?, ?)", ("formula_123", "$x + y$")
            )
            database.commit()
            database.close()

            references = load_dataset_references(
                [Path("formula_123.512.png")], dataset_dir
            )

        self.assertEqual(references, {"formula_123": "$x + y$"})


if __name__ == "__main__":
    unittest.main()
