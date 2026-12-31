#!/usr/bin/env python3
"""Append native 1024px InkML renders to an existing formula dataset.

The 512px and rectangular images remain byte-for-byte unchanged. Each TAR
shard is replaced atomically after its new members have been written, and the
SQLite index is committed one shard at a time. Rerunning resumes the upgrade.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from io import BytesIO
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tarfile

import numpy as np


_renderer = None
_ink_root: Path | None = None


def _init_worker(renderer_path: str, ink_root: str) -> None:
    global _renderer, _ink_root
    spec = importlib.util.spec_from_file_location("inkml_renderer", renderer_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load renderer: {renderer_path}")
    _renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_renderer)
    _ink_root = Path(ink_root)


def _render_one(task: tuple[str, str]) -> tuple[str, bytes]:
    sample_id, source = task
    stem = sample_id.split("_", 1)[1]
    folder = "crohme" if source == "crohme" else "synthetic_non_matrix"
    assert _renderer is not None and _ink_root is not None
    inkml = _ink_root / folder / f"{stem}.inkml"
    traces = _renderer.parse_traces(inkml)
    high, _ = _renderer.render_high_resolution(traces, 2048, 512, 32, 1.0)
    blocks = np.frombuffer(high, dtype=np.uint8).reshape(1024, 2, 1024, 2)
    pixels = ((blocks.sum(axis=(1, 3), dtype=np.uint16) + 2) // 4).astype(np.uint8)
    png = _renderer.encode_grayscale_png(pixels.tobytes(), 1024, 1024)
    return sample_id, png


def _tar_member(tar: tarfile.TarFile, name: str, payload: bytes) -> tuple[int, int]:
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    info.mtime = 0
    info.mode = 0o644
    offset = tar.offset + tarfile.BLOCKSIZE
    tar.addfile(info, BytesIO(payload))
    return offset, len(payload)


def _existing_members(path: Path, expected_ids: set[str]) -> list[tuple[str, str, int, int]]:
    found = []
    with tarfile.open(path, "r:") as tar:
        for member in tar:
            if not member.name.endswith(".1024.png"):
                continue
            sample_id = member.name.removesuffix(".1024.png")
            if sample_id not in expected_ids:
                raise ValueError(f"Unexpected 1024 member in {path}: {member.name}")
            found.append((sample_id, member.name, member.offset_data, member.size))
    if found and {row[0] for row in found} != expected_ids:
        raise ValueError(f"Incomplete 1024 members in {path}: {len(found)}/{len(expected_ids)}")
    if len(found) != len({row[0] for row in found}):
        raise ValueError(f"Duplicate 1024 members in {path}")
    return found


def _write_manifest(path: Path, written: int, total: int) -> None:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    complete = written == total
    manifest["image1024"] = {
        "status": "complete" if complete else "building",
        "written": written,
        "total": total,
        "size": 1024,
        "highSize": 2048,
        "referenceSize": 512,
        "referencePadding": 32,
        "referenceStrokeWidth": 1.0,
        "nominalStrokeWidthAt1024": 2.0,
        "antialiasing": "area",
    }
    if complete and "image_1024" not in manifest["members"]:
        manifest["members"].append("image_1024")
    manifest["updatedAt"] = datetime.now(timezone.utc).isoformat()
    temporary = path.with_suffix(".json.partial")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    project_root = Path(__file__).resolve().parents[3]
    source_root = project_root / "Mathematics/Crohme/2023/processed_data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path(__file__).resolve().parents[1] / "formula_dataset")
    parser.add_argument("--ink-root", type=Path, default=source_root / "inkml")
    parser.add_argument("--renderer", type=Path, default=source_root / "render_inkml_512.py")
    parser.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 1))
    parser.add_argument("--limit-shards", type=int, default=0, help="Process only this many pending shards; zero means all.")
    args = parser.parse_args()
    if args.workers < 1 or args.limit_shards < 0:
        parser.error("--workers must be positive and --limit-shards must be non-negative")
    dataset_dir = args.dataset_dir.resolve()
    shard_dir = dataset_dir / "shards"
    manifest_path = dataset_dir / "manifest.json"
    for path in (dataset_dir / "index.sqlite", manifest_path, args.renderer):
        if not path.is_file():
            parser.error(f"File not found: {path}")
    if not shard_dir.is_dir() or not args.ink_root.is_dir():
        parser.error("Shard directory or InkML root not found")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    renderer_hash = hashlib.sha256(args.renderer.read_bytes()).hexdigest()
    if renderer_hash != manifest["rendererSha256"]:
        parser.error("Renderer SHA-256 does not match the dataset manifest")
    render_config = manifest["renderer"]
    if (render_config["squareSize"], render_config["highSize"], render_config["squarePadding"]) != (512, 2048, 32):
        parser.error("Dataset geometry differs from the expected 512/2048/32 renderer settings")
    if manifest.get("image1024", {}).get("referenceStrokeWidth", 1.0) != 1.0:
        parser.error("An existing 1024 upgrade uses a different stroke width")

    with sqlite3.connect(dataset_dir / "index.sqlite") as db:
        db.execute("PRAGMA busy_timeout=30000")
        groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for sample_id, source, shard in db.execute("SELECT sample_id, source, shard FROM samples ORDER BY rowid"):
            groups[shard].append((sample_id, source))
        total = sum(map(len, groups.values()))
        counts = dict(db.execute(
            "SELECT s.shard, COUNT(*) FROM members AS m JOIN samples AS s ON s.sample_id=m.sample_id "
            "WHERE m.member_type='image_1024' GROUP BY s.shard"
        ))
        written = sum(counts.values())
        _write_manifest(manifest_path, written, total)
        processed = 0
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(str(args.renderer.resolve()), str(args.ink_root.resolve())),
        ) as pool:
            for shard_name, tasks in groups.items():
                count = counts.get(shard_name, 0)
                if count == len(tasks):
                    continue
                if count:
                    raise RuntimeError(f"Partial index for {shard_name}: {count}/{len(tasks)}")
                if args.limit_shards and processed >= args.limit_shards:
                    break
                path = shard_dir / shard_name
                if not path.is_file():
                    raise FileNotFoundError(path)
                expected_ids = {sample_id for sample_id, _ in tasks}
                existing = _existing_members(path, expected_ids)
                if existing:
                    locations = existing
                    print(f"Recovering existing 1024 members in {shard_name}", flush=True)
                else:
                    temporary = path.with_suffix(".tar.partial")
                    temporary.unlink(missing_ok=True)
                    shutil.copyfile(path, temporary)
                    locations = []
                    try:
                        with tarfile.open(temporary, mode="a", format=tarfile.USTAR_FORMAT) as tar:
                            for index, (sample_id, png) in enumerate(pool.map(_render_one, tasks, chunksize=8), 1):
                                if sample_id != tasks[index - 1][0]:
                                    raise RuntimeError(f"Result order mismatch at {sample_id}")
                                member_name = f"{sample_id}.1024.png"
                                offset, size = _tar_member(tar, member_name, png)
                                locations.append((sample_id, member_name, offset, size))
                        if len(locations) != len(tasks):
                            raise RuntimeError(f"Only rendered {len(locations)}/{len(tasks)} for {shard_name}")
                        with temporary.open("rb") as handle:
                            os.fsync(handle.fileno())
                        temporary.replace(path)
                    except BaseException:
                        temporary.unlink(missing_ok=True)
                        raise
                with db:
                    db.executemany(
                        "INSERT INTO members (sample_id, member_type, member_name, offset, size) VALUES (?, 'image_1024', ?, ?, ?)",
                        locations,
                    )
                written += len(locations)
                processed += 1
                _write_manifest(manifest_path, written, total)
                print(f"completed {shard_name}: {len(locations)} images; {written}/{total}", flush=True)
        if written == total:
            print(f"Complete: {written} native 1024 images", flush=True)
        else:
            print(f"Paused: {written}/{total} native 1024 images", flush=True)


if __name__ == "__main__":
    main()
