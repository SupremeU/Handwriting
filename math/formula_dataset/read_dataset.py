#!/usr/bin/env python3
r"""Random-access reader for the sharded formula dataset.

The reader uses ``index.sqlite`` to seek directly to members inside the
uncompressed TAR shards.  It does not extract or scan an entire shard.

Library example::

    from pathlib import Path
    from read_dataset import FormulaDataset

    with FormulaDataset(Path(__file__).parent) as dataset:
        sample_id = dataset.random_sample_id(symbol=r"\sqrt", seed=42)
        sample = dataset.read_sample(sample_id)
        print(sample["metadata"])
        print(sample["annotation"])
        print(sample["lg"])
        image_512_bytes = sample["image_512"]
        image_1024_bytes = sample["image_1024"]
        image_rect_bytes = sample["image_rect"]

Command-line examples::

    python3 read_dataset.py
    python3 read_dataset.py --seed 42
    python3 read_dataset.py --sample-id mathwriting_78682f9b09fbba7c
    python3 read_dataset.py --symbol '\sqrt' --seed 42
    python3 read_dataset.py --count-symbol '\sqrt'
    python3 read_dataset.py --sample-id SAMPLE_ID --extract ./samples
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import ctypes
import ctypes.util
import json
from pathlib import Path
import random
import sqlite3
from typing import Any, BinaryIO, Iterator


CORE_MEMBER_TYPES = ("image_512", "image_rect", "lg", "annotation")
MEMBER_TYPES = (*CORE_MEMBER_TYPES, "image_1024")


def _write_bbox_preview(
    image_path: Path,
    annotation: dict[str, Any],
    output_path: Path,
) -> None:
    """Draw ``bboxRect`` and object IDs onto a PNG using system Cairo."""
    library_name = ctypes.util.find_library("cairo")
    if library_name is None:
        raise RuntimeError("Cannot generate bbox preview: system Cairo was not found")
    cairo = ctypes.CDLL(library_name)
    pointer = ctypes.c_void_p
    number = ctypes.c_double

    cairo.cairo_image_surface_create_from_png.argtypes = [ctypes.c_char_p]
    cairo.cairo_image_surface_create_from_png.restype = pointer
    cairo.cairo_image_surface_get_width.argtypes = [pointer]
    cairo.cairo_image_surface_get_width.restype = ctypes.c_int
    cairo.cairo_image_surface_get_height.argtypes = [pointer]
    cairo.cairo_image_surface_get_height.restype = ctypes.c_int
    cairo.cairo_surface_status.argtypes = [pointer]
    cairo.cairo_surface_status.restype = ctypes.c_int
    cairo.cairo_surface_destroy.argtypes = [pointer]
    cairo.cairo_create.argtypes = [pointer]
    cairo.cairo_create.restype = pointer
    cairo.cairo_status.argtypes = [pointer]
    cairo.cairo_status.restype = ctypes.c_int
    cairo.cairo_destroy.argtypes = [pointer]
    cairo.cairo_set_source_rgba.argtypes = [pointer, number, number, number, number]
    cairo.cairo_set_line_width.argtypes = [pointer, number]
    cairo.cairo_rectangle.argtypes = [pointer, number, number, number, number]
    cairo.cairo_stroke.argtypes = [pointer]
    cairo.cairo_fill.argtypes = [pointer]
    cairo.cairo_select_font_face.argtypes = [
        pointer,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    cairo.cairo_set_font_size.argtypes = [pointer, number]
    cairo.cairo_move_to.argtypes = [pointer, number, number]
    cairo.cairo_show_text.argtypes = [pointer, ctypes.c_char_p]
    cairo.cairo_surface_write_to_png.argtypes = [pointer, ctypes.c_char_p]
    cairo.cairo_surface_write_to_png.restype = ctypes.c_int

    surface = cairo.cairo_image_surface_create_from_png(str(image_path).encode())
    if not surface or cairo.cairo_surface_status(surface) != 0:
        if surface:
            cairo.cairo_surface_destroy(surface)
        raise RuntimeError(f"Cairo could not open PNG: {image_path}")
    context = cairo.cairo_create(surface)
    if not context or cairo.cairo_status(context) != 0:
        cairo.cairo_surface_destroy(surface)
        raise RuntimeError(f"Cairo could not create drawing context for: {image_path}")

    palette = (
        (0.90, 0.10, 0.10),
        (0.05, 0.42, 0.90),
        (0.00, 0.62, 0.28),
        (0.74, 0.12, 0.72),
        (0.95, 0.45, 0.00),
        (0.00, 0.62, 0.68),
        (0.42, 0.22, 0.82),
    )
    width = cairo.cairo_image_surface_get_width(surface)
    height = cairo.cairo_image_surface_get_height(surface)
    font_size = max(10.0, min(15.0, height * 0.075))
    line_width = max(1.2, min(2.5, height / 90.0))
    objects = annotation.get("objects", [])

    try:
        # Draw every box first so labels remain readable on top.
        for index, obj in enumerate(objects):
            bbox = obj.get("bboxRect")
            if not isinstance(bbox, list) or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = (
                float(bbox[0]) * width,
                float(bbox[1]) * height,
                float(bbox[2]) * width,
                float(bbox[3]) * height,
            )
            red, green, blue = palette[index % len(palette)]
            cairo.cairo_set_source_rgba(context, red, green, blue, 0.95)
            cairo.cairo_set_line_width(context, line_width)
            cairo.cairo_rectangle(context, x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1))
            cairo.cairo_stroke(context)

        cairo.cairo_select_font_face(context, b"DejaVu Sans Mono", 0, 1)
        cairo.cairo_set_font_size(context, font_size)
        for index, obj in enumerate(objects):
            bbox = obj.get("bboxRect")
            object_id = str(obj.get("objectId", ""))
            if not object_id or not isinstance(bbox, list) or len(bbox) != 4:
                continue
            x1 = float(bbox[0]) * width
            y1 = float(bbox[1]) * height
            y2 = float(bbox[3]) * height
            label_width = min(width, max(18.0, font_size * 0.64 * len(object_id) + 5.0))
            label_height = font_size + 3.0
            label_x = min(max(0.0, x1), max(0.0, width - label_width))
            if y1 >= label_height + 1.0:
                label_y = y1 - label_height
            else:
                label_y = min(max(0.0, height - label_height), y2 + 1.0)
            red, green, blue = palette[index % len(palette)]
            cairo.cairo_set_source_rgba(context, red, green, blue, 0.90)
            cairo.cairo_rectangle(context, label_x, label_y, label_width, label_height)
            cairo.cairo_fill(context)
            cairo.cairo_set_source_rgba(context, 1.0, 1.0, 1.0, 1.0)
            cairo.cairo_move_to(context, label_x + 2.5, label_y + font_size)
            cairo.cairo_show_text(context, object_id.encode("utf-8"))

        status = cairo.cairo_surface_write_to_png(surface, str(output_path).encode())
        if status != 0:
            raise RuntimeError(f"Cairo failed to write PNG: {output_path} (status={status})")
    finally:
        cairo.cairo_destroy(context)
        cairo.cairo_surface_destroy(surface)


class FormulaDataset:
    """Read samples by byte offset without unpacking the TAR shards.

    Create one instance per process or data-loader worker.  A single instance
    is intentionally not thread-safe because it reuses seekable file handles.
    """

    def __init__(
        self,
        dataset_dir: str | Path | None = None,
        *,
        max_open_shards: int = 8,
    ) -> None:
        self.dataset_dir = Path(dataset_dir or Path(__file__).resolve().parent)
        self.shard_dir = self.dataset_dir / "shards"
        self.index_path = self.dataset_dir / "index.sqlite"
        if not self.index_path.is_file():
            raise FileNotFoundError(f"SQLite index not found: {self.index_path}")
        if not self.shard_dir.is_dir():
            raise FileNotFoundError(f"Shard directory not found: {self.shard_dir}")
        if max_open_shards < 1:
            raise ValueError("max_open_shards must be at least 1")

        # The finished index is immutable.  ``immutable=1`` keeps SQLite from
        # creating ``index.sqlite-wal`` and ``index.sqlite-shm`` side files.
        uri = f"{self.index_path.resolve().as_uri()}?mode=ro&immutable=1"
        self.db = sqlite3.connect(uri, uri=True)
        self.db.row_factory = sqlite3.Row
        self.max_open_shards = max_open_shards
        self._open_shards: OrderedDict[str, BinaryIO] = OrderedDict()

    def __enter__(self) -> "FormulaDataset":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        for handle in self._open_shards.values():
            handle.close()
        self._open_shards.clear()
        self.db.close()

    def __len__(self) -> int:
        return int(self.db.execute("SELECT COUNT(*) FROM samples").fetchone()[0])

    def get_metadata(self, sample_id: str) -> dict[str, Any]:
        row = self.db.execute(
            """
            SELECT sample_id, source, shard, latex, symbol_count,
                   rect_width, rect_height, has_matrix
            FROM samples
            WHERE sample_id = ?
            """,
            (sample_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Unknown sample_id: {sample_id}")
        metadata = dict(row)
        metadata["has_matrix"] = bool(metadata["has_matrix"])
        return metadata

    def iter_sample_ids(
        self,
        *,
        source: str | None = None,
        symbol: str | None = None,
    ) -> Iterator[str]:
        """Yield matching sample IDs without loading any TAR payloads."""
        sql = "SELECT s.sample_id FROM samples AS s"
        params: list[Any] = []
        where: list[str] = []
        if symbol is not None:
            sql += " JOIN sample_symbols AS ss ON ss.sample_id = s.sample_id"
            where.append("ss.symbol = ?")
            params.append(symbol)
        if source is not None:
            self._validate_source(source)
            where.append("s.source = ?")
            params.append(source)
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY s.rowid"
        for row in self.db.execute(sql, params):
            yield str(row[0])

    def random_sample_id(
        self,
        *,
        source: str | None = None,
        symbol: str | None = None,
        seed: int | None = None,
    ) -> str:
        """Choose a random matching sample without SQLite ``ORDER BY RANDOM``."""
        if source is not None:
            self._validate_source(source)

        from_sql = " FROM samples AS s"
        params: list[Any] = []
        where: list[str] = []
        if symbol is not None:
            from_sql += " JOIN sample_symbols AS ss ON ss.sample_id = s.sample_id"
            where.append("ss.symbol = ?")
            params.append(symbol)
        if source is not None:
            where.append("s.source = ?")
            params.append(source)
        where_sql = " WHERE " + " AND ".join(where) if where else ""

        count = int(
            self.db.execute("SELECT COUNT(*)" + from_sql + where_sql, params).fetchone()[0]
        )
        if count == 0:
            details = []
            if source is not None:
                details.append(f"source={source!r}")
            if symbol is not None:
                details.append(f"symbol={symbol!r}")
            raise LookupError("No matching samples: " + ", ".join(details))

        rng = random.Random(seed) if seed is not None else random.SystemRandom()
        offset = rng.randrange(count)
        row = self.db.execute(
            "SELECT s.sample_id" + from_sql + where_sql + " LIMIT 1 OFFSET ?",
            [*params, offset],
        ).fetchone()
        assert row is not None
        return str(row[0])

    def symbol_stats(self, symbol: str) -> dict[str, int]:
        """Return formula count and total occurrences for an exact LG symbol."""
        row = self.db.execute(
            """
            SELECT COUNT(*), COALESCE(SUM(occurrence_count), 0)
            FROM sample_symbols
            WHERE symbol = ?
            """,
            (symbol,),
        ).fetchone()
        return {"formula_count": int(row[0]), "occurrence_count": int(row[1])}

    def read_member(self, sample_id: str, member_type: str) -> bytes:
        """Read one indexed member as bytes."""
        if member_type not in MEMBER_TYPES:
            raise ValueError(
                f"Unknown member_type {member_type!r}; expected one of {MEMBER_TYPES}"
            )
        row = self.db.execute(
            """
            SELECT s.shard, m.offset, m.size
            FROM samples AS s
            JOIN members AS m ON m.sample_id = s.sample_id
            WHERE s.sample_id = ? AND m.member_type = ?
            """,
            (sample_id, member_type),
        ).fetchone()
        if row is None:
            if self.db.execute(
                "SELECT 1 FROM samples WHERE sample_id = ?", (sample_id,)
            ).fetchone() is None:
                raise KeyError(f"Unknown sample_id: {sample_id}")
            raise KeyError(f"Missing {member_type!r} member for {sample_id}")
        return self._read_at(str(row["shard"]), int(row["offset"]), int(row["size"]))

    def read_sample(self, sample_id: str) -> dict[str, Any]:
        """Read metadata and every indexed member for one sample."""
        metadata = self.get_metadata(sample_id)
        rows = self.db.execute(
            """
            SELECT member_type, member_name, offset, size
            FROM members
            WHERE sample_id = ?
            ORDER BY offset
            """,
            (sample_id,),
        ).fetchall()
        member_info = {str(row["member_type"]): dict(row) for row in rows}
        missing = set(CORE_MEMBER_TYPES) - set(member_info)
        if missing:
            raise RuntimeError(f"Sample {sample_id} is missing members: {sorted(missing)}")

        handle = self._shard_handle(str(metadata["shard"]))
        payloads: dict[str, bytes] = {}
        for member_type in member_info:
            info = member_info[member_type]
            handle.seek(int(info["offset"]))
            payload = handle.read(int(info["size"]))
            if len(payload) != int(info["size"]):
                raise EOFError(
                    f"Short read for {sample_id}/{member_type}: "
                    f"expected {info['size']}, got {len(payload)}"
                )
            payloads[member_type] = payload

        annotation = json.loads(payloads["annotation"].decode("utf-8"))
        lg = payloads["lg"].decode("utf-8")
        if annotation.get("sampleId") != sample_id:
            raise ValueError(
                f"Annotation sampleId mismatch: {annotation.get('sampleId')!r} != {sample_id!r}"
            )

        return {
            "metadata": metadata,
            "members": member_info,
            "image_512": payloads["image_512"],
            "image_1024": payloads.get("image_1024"),
            "image_rect": payloads["image_rect"],
            "lg": lg,
            "annotation": annotation,
        }

    def extract_sample(self, sample_id: str, output_dir: str | Path) -> list[Path]:
        """Write every indexed member and a bbox PNG to ``output_dir/sample_id/``."""
        self.get_metadata(sample_id)
        rows = self.db.execute(
            """
            SELECT member_type, member_name
            FROM members
            WHERE sample_id = ?
            ORDER BY offset
            """,
            (sample_id,),
        ).fetchall()
        member_names = {str(row["member_type"]): str(row["member_name"]) for row in rows}
        missing = set(CORE_MEMBER_TYPES) - set(member_names)
        if missing:
            raise RuntimeError(f"Sample {sample_id} is missing members: {sorted(missing)}")
        output = Path(output_dir) / sample_id
        output.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        payloads: dict[str, bytes] = {}
        for member_type in member_names:
            name = Path(member_names[member_type]).name
            path = output / name
            payload = self.read_member(sample_id, member_type)
            payloads[member_type] = payload
            path.write_bytes(payload)
            written.append(path)
        annotation = json.loads(payloads["annotation"].decode("utf-8"))
        rect_path = output / Path(member_names["image_rect"]).name
        bbox_path = output / f"{sample_id}.bbox.png"
        _write_bbox_preview(rect_path, annotation, bbox_path)
        written.append(bbox_path)
        return written

    def _read_at(self, shard: str, offset: int, size: int) -> bytes:
        handle = self._shard_handle(shard)
        handle.seek(offset)
        payload = handle.read(size)
        if len(payload) != size:
            raise EOFError(
                f"Short read from {shard} at {offset}: expected {size}, got {len(payload)}"
            )
        return payload

    def _shard_handle(self, shard: str) -> BinaryIO:
        if shard in self._open_shards:
            handle = self._open_shards.pop(shard)
            self._open_shards[shard] = handle
            return handle
        path = self.shard_dir / shard
        if not path.is_file():
            raise FileNotFoundError(f"Shard not found: {path}")
        handle = path.open("rb")
        self._open_shards[shard] = handle
        if len(self._open_shards) > self.max_open_shards:
            _, oldest = self._open_shards.popitem(last=False)
            oldest.close()
        return handle

    @staticmethod
    def _validate_source(source: str) -> None:
        if source not in {"crohme", "mathwriting"}:
            raise ValueError("source must be 'crohme' or 'mathwriting'")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Dataset root containing index.sqlite and shards/.",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--sample-id", help="Read this exact sample ID.")
    action.add_argument(
        "--symbol",
        help="Randomly read a sample containing this exact normalized LG symbol.",
    )
    action.add_argument(
        "--count-symbol",
        help="Only report formula and occurrence counts for this exact symbol.",
    )
    parser.add_argument("--source", choices=("crohme", "mathwriting"))
    parser.add_argument("--seed", type=int, help="Seed for reproducible random choice.")
    parser.add_argument(
        "--extract",
        type=Path,
        help="Create SAMPLE_ID/ here with all members and an object-ID bbox PNG.",
    )
    parser.add_argument("--show-lg", action="store_true", help="Print the complete LG.")
    parser.add_argument(
        "--show-json", action="store_true", help="Print the complete annotation JSON."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with FormulaDataset(args.dataset_dir) as dataset:
        if args.count_symbol is not None:
            stats = dataset.symbol_stats(args.count_symbol)
            print(json.dumps({"symbol": args.count_symbol, **stats}, ensure_ascii=False))
            return

        sample_id = args.sample_id or dataset.random_sample_id(
            source=args.source,
            symbol=args.symbol,
            seed=args.seed,
        )
        sample = dataset.read_sample(sample_id)
        metadata = sample["metadata"]
        objects = sample["annotation"]["objects"]
        relation_count = sum(
            line.startswith("R, ") for line in sample["lg"].splitlines()
        )
        summary = {
            **metadata,
            "annotation_object_count": len(objects),
            "lg_relation_count": relation_count,
            "image_512_bytes": len(sample["image_512"]),
            "image_1024_bytes": len(sample["image_1024"]) if sample["image_1024"] else None,
            "image_rect_bytes": len(sample["image_rect"]),
            "first_labels": [obj["label"] for obj in objects[:10]],
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))

        if args.show_lg:
            print("\n--- LG ---")
            print(sample["lg"], end="" if sample["lg"].endswith("\n") else "\n")
        if args.show_json:
            print("\n--- annotation JSON ---")
            print(json.dumps(sample["annotation"], ensure_ascii=False, indent=2))
        if args.extract is not None:
            paths = dataset.extract_sample(sample_id, args.extract)
            print("\nExtracted:")
            for path in paths:
                print(path)


if __name__ == "__main__":
    main()
