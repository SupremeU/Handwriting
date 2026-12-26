from pathlib import Path


EXPECTED_WRITERS = tuple(range(60))


def gb2312_level1_characters():
    characters = []
    for high in range(0xB0, 0xD8):
        for low in range(0xA1, 0xFF):
            if high == 0xD7 and low > 0xF9:
                break
            characters.append(bytes([high, low]).decode("gb2312"))
    return characters


class GeneratedImageGrid:
    """Index and validate a writer-by-character image evaluation grid."""

    def __init__(
        self,
        image_dir,
        *,
        writer_ids=EXPECTED_WRITERS,
        characters=None,
        require_complete=True,
    ):
        self.image_dir = Path(image_dir)
        self.writer_ids = tuple(int(writer_id) for writer_id in writer_ids)
        self.characters = tuple(
            gb2312_level1_characters()
            if characters is None
            else characters
        )
        self.writer_to_id = {
            writer_id: index
            for index, writer_id in enumerate(self.writer_ids)
        }
        self.char_to_id = {
            character: index
            for index, character in enumerate(self.characters)
        }

        expected_writers = set(self.writer_ids)
        expected_characters = set(self.characters)
        indexed = {}
        unexpected = []
        for path in sorted(self.image_dir.glob("*.png")):
            writer_text, separator, character = path.stem.partition("_")
            if not separator or not writer_text.isdigit():
                unexpected.append(path.name)
                continue
            writer_id = int(writer_text)
            if (
                writer_id not in expected_writers
                or character not in expected_characters
            ):
                unexpected.append(path.name)
                continue
            key = (writer_id, character)
            if key in indexed:
                raise ValueError(
                    f"Duplicate generated image for writer={writer_id}, "
                    f"character={character!r}"
                )
            indexed[key] = path

        missing = [
            (writer_id, character)
            for writer_id in self.writer_ids
            for character in self.characters
            if (writer_id, character) not in indexed
        ]
        self.expected_count = len(self.writer_ids) * len(self.characters)
        self.unexpected_files = unexpected
        self.missing_pairs = missing

        if require_complete and (missing or unexpected):
            details = [
                f"expected={self.expected_count}",
                f"found={len(indexed)}",
                f"missing={len(missing)}",
                f"unexpected={len(unexpected)}",
            ]
            examples = []
            if missing:
                examples.append(
                    "missing examples: "
                    + ", ".join(
                        f"{writer}_{character}"
                        for writer, character in missing[:5]
                    )
                )
            if unexpected:
                examples.append(
                    "unexpected examples: " + ", ".join(unexpected[:5])
                )
            suffix = f" ({'; '.join(examples)})" if examples else ""
            raise ValueError(
                "Generated metric images are not a complete "
                f"{len(self.writer_ids)}x{len(self.characters)} grid: "
                + ", ".join(details)
                + suffix
                + ". Regenerate with test.py --sample-size grid "
                "--store-type all."
            )

        self.samples = [
            (
                indexed[(writer_id, character)],
                self.writer_to_id[writer_id],
                self.char_to_id[character],
            )
            for writer_id in self.writer_ids
            for character in self.characters
            if (writer_id, character) in indexed
        ]

    def __len__(self):
        return len(self.samples)
