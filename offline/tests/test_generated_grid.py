import tempfile
import unittest
from pathlib import Path

from metrics.generated_grid import (
    GeneratedImageGrid,
    gb2312_level1_characters,
)


class GeneratedImageGridTest(unittest.TestCase):
    def _make_images(self, root, writers, characters):
        paths = []
        for writer in writers:
            for character in characters:
                path = root / f"{writer}-{character}.png"
                path.touch()
                paths.append(path)
        return paths

    def test_official_grid_size(self):
        self.assertEqual(len(gb2312_level1_characters()), 3755)
        self.assertEqual(60 * len(gb2312_level1_characters()), 225300)

    def test_complete_grid_has_writer_major_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = self._make_images(root, (0, 1), ("甲", "乙"))
            grid = GeneratedImageGrid(
                paths,
                writer_ids=(0, 1),
                characters=("甲", "乙"),
            )
            self.assertEqual(len(grid), 4)
            self.assertEqual(
                [
                    (path.name, writer, character)
                    for path, writer, character in grid.samples
                ],
                [
                    ("0-甲.png", 0, 0),
                    ("0-乙.png", 0, 1),
                    ("1-甲.png", 1, 0),
                    ("1-乙.png", 1, 1),
                ],
            )

    def test_incomplete_grid_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = self._make_images(root, (0,), ("甲",))
            with self.assertRaisesRegex(ValueError, "missing=3"):
                GeneratedImageGrid(
                    paths,
                    writer_ids=(0, 1),
                    characters=("甲", "乙"),
                )

    def test_unexpected_images_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = self._make_images(root, (0,), ("甲", "乙"))
            with self.assertRaisesRegex(ValueError, "unexpected=1"):
                GeneratedImageGrid(
                    paths,
                    writer_ids=(0,),
                    characters=("甲",),
                )


if __name__ == "__main__":
    unittest.main()
