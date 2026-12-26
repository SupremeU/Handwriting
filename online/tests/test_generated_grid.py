import tempfile
import unittest
from pathlib import Path

from metrics.generated_grid import (
    GeneratedImageGrid,
    gb2312_level1_characters,
)


class GeneratedImageGridTest(unittest.TestCase):
    def test_official_grid_size(self):
        self.assertEqual(len(gb2312_level1_characters()), 3755)
        self.assertEqual(60 * len(gb2312_level1_characters()), 225300)

    def _make_images(self, root, writers, characters):
        for writer in writers:
            for character in characters:
                (root / f"{writer}_{character}.png").touch()

    def test_complete_grid_has_writer_major_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._make_images(root, (0, 1), ("甲", "乙"))
            grid = GeneratedImageGrid(
                root,
                writer_ids=(0, 1),
                characters=("甲", "乙"),
            )
            self.assertEqual(len(grid), 4)
            self.assertEqual(
                [(path.name, writer, character) for path, writer, character in grid.samples],
                [
                    ("0_甲.png", 0, 0),
                    ("0_乙.png", 0, 1),
                    ("1_甲.png", 1, 0),
                    ("1_乙.png", 1, 1),
                ],
            )

    def test_incomplete_grid_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._make_images(root, (0,), ("甲",))
            with self.assertRaisesRegex(ValueError, "missing=3"):
                GeneratedImageGrid(
                    root,
                    writer_ids=(0, 1),
                    characters=("甲", "乙"),
                )

    def test_unexpected_images_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._make_images(root, (0,), ("甲",))
            (root / "0_乙.png").touch()
            with self.assertRaisesRegex(ValueError, "unexpected=1"):
                GeneratedImageGrid(
                    root,
                    writer_ids=(0,),
                    characters=("甲",),
                )


if __name__ == "__main__":
    unittest.main()
