"""Shared CROHME test prompts and resumable image output for model scripts."""

from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
import sqlite3
import sys
from typing import Callable

from crohme_test_ids import CROHME_TEST_IDS


SCRIPT_DIR = Path(__file__).resolve().parent


def _find_math_dir() -> Path:
    # Scripts may be copied from Handwriting/math/scripts to a separate
    # /data/<user>/scripts directory on a GPU server.
    candidates = (
        SCRIPT_DIR.parent,
        SCRIPT_DIR.parent / "math",
        SCRIPT_DIR.parent / "Handwriting" / "math",
    )
    return next(
        (path for path in candidates if (path / "formula_dataset" / "index.sqlite").is_file()),
        SCRIPT_DIR.parent,
    )


MATH_DIR = _find_math_dir()
_weights_candidates = (
    MATH_DIR.parent.parent / "weights" if MATH_DIR.name == "math" else SCRIPT_DIR.parent / "weights",
    SCRIPT_DIR.parent / "weights",
    MATH_DIR.parent / "weights",
)
WEIGHTS_ROOT = next((path for path in _weights_candidates if path.is_dir()), _weights_candidates[0])
YEARS = tuple(CROHME_TEST_IDS)
DEFAULT_PROMPT_TEMPLATE = (
    "A close-up image of one handwritten mathematical expression, centered "
    "on a perfectly uniform pure white (#FFFFFF) background with generous "
    "empty margins. Natural black pen strokes with slight human variation "
    "in line width. No paper texture, shadows, gradients, printed font, "
    "grid, diagram, or other text. Reproduce exactly the symbols, "
    "layout, superscripts, subscripts, and fractions in this LaTeX formula: "
    "{latex}"
)
DEFAULT_REFERENCE_PROMPT_TEMPLATE = (
    "Create a new image of the handwritten mathematical expression specified "
    "by this LaTeX formula: {latex}. Use the attached image only as a reference "
    "for handwriting style: pen stroke weight, slant, and spacing. The written "
    "symbols and layout must follow the new formula, not the reference image. "
    "Center the expression on a perfectly uniform pure white (#FFFFFF) "
    "background with empty margins. No paper texture, shadows, gradients, "
    "printed font, grid, diagram, or extra text."
)


def add_common_arguments(
    parser: argparse.ArgumentParser,
    *,
    model_dir_name: str,
    steps: int,
) -> None:
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=MATH_DIR / "formula_dataset",
        help="FormulaDataset directory containing index.sqlite",
    )
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=WEIGHTS_ROOT / model_dir_name,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=WEIGHTS_ROOT.parent / "generated" / model_dir_name,
    )
    parser.add_argument("--years", nargs="+", choices=YEARS, default=list(YEARS))
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=steps)
    parser.add_argument(
        "--mode", choices=("text", "style-reference"), default="text",
        help="Use LaTeX alone or add a random handwriting reference image",
    )
    parser.add_argument(
        "--reference-source", choices=("mathwriting", "crohme", "all"),
        default="mathwriting",
        help="Reference image pool; CROHME test IDs are excluded",
    )
    parser.add_argument(
        "--prompt-template",
        default=DEFAULT_PROMPT_TEMPLATE,
        help="Include {latex}; use '{latex}' to pass the raw LaTeX only",
    )
    parser.add_argument(
        "--reference-prompt-template",
        default=DEFAULT_REFERENCE_PROMPT_TEMPLATE,
        help="Prompt used with --mode style-reference; include {latex}",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show selected samples and prompts without loading a model",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate PNG files that already exist",
    )


def validate_arguments(args: argparse.Namespace) -> None:
    if args.offset < 0:
        raise ValueError("--offset must be non-negative")
    if args.limit is not None and args.limit < 0:
        raise ValueError("--limit must be non-negative")
    if args.steps < 1:
        raise ValueError("--steps must be positive")
    if args.width < 64 or args.height < 64:
        raise ValueError("--width and --height must be at least 64")
    if args.width % 16 or args.height % 16:
        raise ValueError("--width and --height must be divisible by 16")
    for name in ("prompt_template", "reference_prompt_template"):
        template = getattr(args, name)
        if "{latex}" not in template:
            raise ValueError(f"--{name.replace('_', '-')} must include {{latex}}")
        try:
            template.format(latex="x")
        except (KeyError, ValueError) as error:
            raise ValueError(f"Invalid --{name.replace('_', '-')}: {error}") from error


def load_test_samples(args: argparse.Namespace) -> list[dict[str, str | int]]:
    index_path = args.dataset_dir / "index.sqlite"
    if not index_path.is_file():
        raise FileNotFoundError(
            f"FormulaDataset index not found: {index_path}. "
            "Pass --dataset-dir with the directory containing index.sqlite."
        )
    database_uri = f"{index_path.resolve().as_uri()}?mode=ro&immutable=1"
    selected: list[dict[str, str | int]] = []
    seen_ids: set[str] = set()

    with sqlite3.connect(database_uri, uri=True) as connection:
        for year, sample_ids in CROHME_TEST_IDS.items():
            for sample_id in sample_ids:
                if year not in YEARS or not sample_id.startswith("crohme_"):
                    raise ValueError(f"Invalid test ID: {year}/{sample_id}")
                allowed_id_characters = (
                    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
                )
                if any(character not in allowed_id_characters for character in sample_id):
                    raise ValueError(f"Unsafe sample ID: {year}/{sample_id}")
                if sample_id in seen_ids:
                    raise ValueError(f"Repeated test sample ID: {sample_id}")
                seen_ids.add(sample_id)
                if year not in args.years:
                    continue
                row = connection.execute(
                    "SELECT latex FROM samples WHERE sample_id = ? AND source = 'crohme'",
                    (sample_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(f"No CROHME LaTeX for {sample_id} in {index_path}")
                latex = row[0].strip()
                if not latex:
                    raise ValueError(f"Empty LaTeX for {sample_id}")
                selected.append({"year": year, "sample_id": sample_id, "latex": latex})

    return selected[args.offset : None if args.limit is None else args.offset + args.limit]


def sample_seed(base_seed: int, sample_id: str) -> int:
    data = f"{base_seed}:{sample_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(data).digest()[:4], "big")


def load_reference_pool(args: argparse.Namespace) -> tuple[list[str], sqlite3.Connection]:
    """Load eligible IDs once; never use a CROHME test image as a reference."""
    index_path = args.dataset_dir / "index.sqlite"
    connection = sqlite3.connect(
        f"{index_path.resolve().as_uri()}?mode=ro&immutable=1", uri=True
    )
    test_ids = {sample_id for ids in CROHME_TEST_IDS.values() for sample_id in ids}
    if args.reference_source == "all":
        rows = connection.execute("SELECT sample_id FROM samples ORDER BY sample_id")
    else:
        rows = connection.execute(
            "SELECT sample_id FROM samples WHERE source = ? ORDER BY sample_id",
            (args.reference_source,),
        )
    ids = [row[0] for row in rows if row[0] not in test_ids]
    if not ids:
        connection.close()
        raise ValueError(f"No eligible {args.reference_source} reference images")
    return ids, connection


def choose_reference(
    sample: dict[str, str | int], pool: list[str], connection: sqlite3.Connection,
    base_seed: int,
) -> dict[str, str]:
    rng = random.Random(sample_seed(base_seed, str(sample["sample_id"]) + ":reference"))
    for _ in range(min(len(pool), 1000)):
        reference_id = pool[rng.randrange(len(pool))]
        row = connection.execute(
            "SELECT source, latex FROM samples WHERE sample_id = ?", (reference_id,)
        ).fetchone()
        if reference_id != sample["sample_id"] and row[1].strip() != sample["latex"]:
            return {"sample_id": reference_id, "source": row[0], "latex": row[1]}
    raise ValueError("Could not find a reference with different LaTeX")


def run_generation(
    args: argparse.Namespace,
    *,
    model_name: str,
    load_model: Callable[[argparse.Namespace], object],
    generate_image: Callable[[object, str, int, argparse.Namespace, object | None], object],
) -> None:
    validate_arguments(args)
    samples = load_test_samples(args)
    output_root = args.output_dir / "style_reference" if args.mode == "style-reference" else args.output_dir
    pending = []
    for sample in samples:
        output_path = output_root / str(sample["year"]) / f"{sample['sample_id']}.png"
        complete = output_path.is_file()
        if args.mode == "style-reference":
            complete = (
                complete
                and output_path.with_suffix(".json").is_file()
                and output_path.with_name(output_path.stem + ".reference.png").is_file()
            )
        if args.overwrite or not complete:
            pending.append((sample, output_path))
    print(
        f"{model_name}: selected={len(samples)} pending={len(pending)} "
        f"skipped={len(samples) - len(pending)} output={output_root}",
        flush=True,
    )
    reference_ids = None
    reference_db = None
    if args.mode == "style-reference" and pending:
        reference_ids, reference_db = load_reference_pool(args)
    template = (
        args.reference_prompt_template if args.mode == "style-reference"
        else args.prompt_template
    )
    if args.dry_run:
        for sample, output_path in pending[:3]:
            prompt = template.format(latex=sample["latex"])
            print(f"{sample['year']} {sample['sample_id']} -> {output_path}")
            print(f"  latex: {sample['latex']}")
            if reference_ids is not None:
                reference = choose_reference(sample, reference_ids, reference_db, args.seed)
                print(f"  reference: {reference['sample_id']} ({reference['source']})")
            print(f"  prompt: {prompt}")
        if reference_db is not None:
            reference_db.close()
        return
    if not pending:
        return
    if not args.weights_dir.is_dir():
        if reference_db is not None:
            reference_db.close()
        raise FileNotFoundError(
            f"Model weights not found: {args.weights_dir}. "
            "Pass --weights-dir with the downloaded model directory."
        )
    try:
        model = load_model(args)
        if args.mode == "style-reference":
            sys.path.insert(0, str(args.dataset_dir.resolve().parent))
            from formula_dataset.read_dataset import FormulaDataset
            dataset = FormulaDataset(args.dataset_dir)
        else:
            dataset = None
        try:
            for index, (sample, output_path) in enumerate(pending, start=1):
                sample_id = str(sample["sample_id"])
                latex = str(sample["latex"])
                prompt = template.format(latex=latex)
                seed = sample_seed(args.seed, sample_id)
                reference = None
                reference_image = None
                if dataset is not None:
                    from PIL import Image
                    reference = choose_reference(sample, reference_ids, reference_db, args.seed)
                    image_bytes = dataset.read_member(reference["sample_id"], "image_512")
                    with Image.open(BytesIO(image_bytes)) as loaded:
                        reference_image = loaded.convert("RGB")
                image = generate_image(model, prompt, seed, args, reference_image)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                partial_path = output_path.with_name(output_path.stem + ".partial.png")
                image.save(partial_path)
                metadata = {
                    "model": model_name,
                    "mode": args.mode,
                    "sample_id": sample_id,
                    "year": sample["year"],
                    "latex": latex,
                    "prompt": prompt,
                    "seed": seed,
                    "width": args.width,
                    "height": args.height,
                    "steps": args.steps,
                    "weights_dir": str(args.weights_dir.resolve()),
                }
                if reference is not None:
                    reference_path = output_path.with_name(output_path.stem + ".reference.png")
                    reference_image.save(reference_path)
                    metadata["reference"] = {**reference, "image_path": str(reference_path)}
                for name in ("guidance", "negative_prompt", "reference_strength"):
                    if hasattr(args, name):
                        metadata[name] = getattr(args, name)
                output_path.with_suffix(".json").write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                partial_path.replace(output_path)
                print(f"[{index}/{len(pending)}] {output_path}", flush=True)
        finally:
            if dataset is not None:
                dataset.close()
    finally:
        if reference_db is not None:
            reference_db.close()
