"""Run UniMERNet Base and optionally compute WER/ExpRate.

The model implementation comes from the official ``opendatalab/UniMERNet``
package. Model weights and tokenizer files are resolved relative to this
module, so inference never downloads a checkpoint implicitly.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence


MODEL_DIR = Path(__file__).resolve().parent / "weights" / "unimernet_base"
SOURCE_DIR = Path(__file__).resolve().parent / "UniMERNet"
DEFAULT_DATASET_DIR = Path(__file__).resolve().parent.parent / "formula_dataset"
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
LATEX_TOKEN_PATTERN = re.compile(
    r"\\begin\{[^{}]+\}|\\end\{[^{}]+\}|\\[A-Za-z]+|"
    r"\\[^A-Za-z\s]|[A-Za-z0-9]|[^\s]"
)
LATEX_TOKEN_ALIASES = {
    r"\ldots": r"\dots",
    r"\cdots": r"\dots",
    r"\to": r"\rightarrow",
    r"\longrightarrow": r"\rightarrow",
    r"\le": r"\leq",
    r"\leqslant": r"\leq",
    r"\ge": r"\geq",
    r"\geqslant": r"\geq",
    r"\ne": r"\neq",
    r"\vert": "|",
    r"\lvert": "|",
    r"\rvert": "|",
    r"\mid": "|",
    r"\Vert": r"\|",
    r"\lVert": r"\|",
    r"\rVert": r"\|",
    r"\lbrack": "[",
    r"\rbrack": "]",
    r"\lbrace": r"\{",
    r"\rbrace": r"\}",
    r"\widehat": r"\hat",
    r"\widetilde": r"\tilde",
    r"\dfrac": r"\frac",
    r"\tfrac": r"\frac",
    r"\cfrac": r"\frac",
    r"\ast": "*",
    r"\colon": ":",
    "'": r"\prime",
    "<": r"\lt",
    ">": r"\gt",
    "∣": "|",
}
# A few CROHME captions omitted the required separator after ``\gt`` or
# ``\lt``.  Keep this list exact: a general prefix split would corrupt valid
# commands such as ``\gtrsim``.
LATEX_TOKEN_EXPANSIONS = {
    r"\gtM": (r"\gt", "M"),
    r"\gtp": (r"\gt", "p"),
    r"\gty": (r"\gt", "y"),
    r"\ltN": (r"\lt", "N"),
    r"\ltl": (r"\lt", "l"),
    r"\ltq": (r"\lt", "q"),
}
LATEX_DELIMITER_SIZING_COMMANDS = {
    r"\left",
    r"\right",
    r"\middle",
    r"\big",
    r"\Big",
    r"\bigg",
    r"\Bigg",
    r"\bigl",
    r"\bigr",
    r"\Bigl",
    r"\Bigr",
    r"\biggl",
    r"\biggr",
    r"\Biggl",
    r"\Biggr",
}
LATEX_DROPPED_STYLE_COMMANDS = {
    r"\limits",
    r"\nolimits",
    r"\displaystyle",
    r"\textstyle",
    r"\scriptstyle",
    r"\scriptscriptstyle",
}
# These commands change typography or create a text box, but they are not
# symbol nodes in the CROHME/MathWriting label graph.  Their argument content
# remains part of the expression while the wrapper and its braces are removed.
LATEX_DROPPED_WRAPPER_COMMANDS = {
    r"\bf",
    r"\boldsymbol",
    r"\emph",
    r"\mathbb",
    r"\mathbf",
    r"\mathbin",
    r"\mathcal",
    r"\mathfrak",
    r"\mathit",
    r"\mathop",
    r"\mathrm",
    r"\mathsf",
    r"\mbox",
    r"\operatorname",
    r"\pmb",
    r"\smash",
    r"\text",
    r"\textbf",
    r"\textit",
    r"\textmd",
    r"\textnormal",
    r"\textrm",
    r"\textsc",
    r"\textsf",
    r"\texttt",
    r"\textup",
}
LATEX_INVISIBLE_SPACING = {
    "\\",
    r"\ ",
    r"\!",
    r"\,",
    r"\:",
    r"\;",
    r"\>",
    r"\/",
    r"\quad",
    r"\qquad",
    r"\enspace",
    r"\enskip",
    r"\thinspace",
    r"\negthinspace",
    r"\medspace",
    r"\thickspace",
}


@dataclass(frozen=True)
class EditCounts:
    """Minimum-edit alignment counts for one expression."""

    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0

    @property
    def distance(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    def __add__(self, other: "EditCounts") -> "EditCounts":
        if not isinstance(other, EditCounts):
            return NotImplemented
        return EditCounts(
            substitutions=self.substitutions + other.substitutions,
            deletions=self.deletions + other.deletions,
            insertions=self.insertions + other.insertions,
        )


@dataclass(frozen=True)
class SampleMetrics:
    sample_id: str
    reference: tuple[str, ...]
    prediction: tuple[str, ...]
    edits: EditCounts

    @property
    def exact(self) -> bool:
        return self.reference == self.prediction


@dataclass(frozen=True)
class CorpusMetrics:
    """Micro-averaged recognition metrics over a corpus."""

    sample_count: int
    reference_token_count: int
    exact_count: int
    edits: EditCounts
    samples: tuple[SampleMetrics, ...]
    count_eos: bool = False

    @property
    def wer(self) -> float:
        if self.reference_token_count == 0:
            if self.edits.distance == 0:
                return 0.0
            raise ZeroDivisionError(
                "WER is undefined when the corpus has no reference tokens"
            )
        return self.edits.distance / self.reference_token_count

    @property
    def exp_rate(self) -> float:
        if self.sample_count == 0:
            raise ZeroDivisionError("ExpRate is undefined for an empty corpus")
        return self.exact_count / self.sample_count

    def as_dict(self) -> dict[str, object]:
        return {
            "sample_count": self.sample_count,
            "reference_token_count": self.reference_token_count,
            "count_eos": self.count_eos,
            "exact_count": self.exact_count,
            "substitutions": self.edits.substitutions,
            "deletions": self.edits.deletions,
            "insertions": self.edits.insertions,
            "edit_distance": self.edits.distance,
            "wer": self.wer,
            "exp_rate": self.exp_rate,
        }


def _matching_brace_end(
    tokens: Sequence[str], start: int
) -> int | None:
    """Return the matching closing-brace index, or None if malformed."""

    depth = 0
    for index in range(start, len(tokens)):
        if tokens[index] == "{":
            depth += 1
        elif tokens[index] == "}":
            depth -= 1
            if depth == 0:
                return index
    return None


def _order_scripts(tokens: list[str]) -> list[str]:
    """Canonicalize adjacent sub/superscripts without changing their base."""

    ordered: list[str] = []
    index = 0
    while index < len(tokens):
        if tokens[index] in ("_", "^"):
            ordered.append(tokens[index])
            index += 1
            continue

        ordered.append(tokens[index])
        index += 1
        scripts: list[tuple[str, list[str]]] = []
        while index < len(tokens) and tokens[index] in ("_", "^"):
            marker = tokens[index]
            index += 1
            if index < len(tokens) and tokens[index] == "{":
                end = _matching_brace_end(tokens, index)
                if end is None:
                    operand = [tokens[index]]
                    index += 1
                else:
                    operand = tokens[index : end + 1]
                    index = end + 1
            elif index < len(tokens):
                operand = [tokens[index]]
                index += 1
            else:
                operand = []
            scripts.append((marker, operand))

        if len(scripts) > 1:
            scripts.sort(key=lambda item: 0 if item[0] == "^" else 1)
        for marker, operand in scripts:
            ordered.append(marker)
            ordered.extend(operand)
    return ordered


def _canonicalize_tokens(tokens: Sequence[str]) -> list[str]:
    cleaned: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        index += 1
        if token in LATEX_INVISIBLE_SPACING:
            continue
        if token in LATEX_DELIMITER_SIZING_COMMANDS:
            if index < len(tokens) and tokens[index] == ".":
                index += 1
            continue
        if token in LATEX_DROPPED_STYLE_COMMANDS:
            continue

        if token in LATEX_DROPPED_WRAPPER_COMMANDS:
            if index < len(tokens) and tokens[index] == "{":
                end = _matching_brace_end(tokens, index)
                if end is not None:
                    cleaned.extend(_canonicalize_tokens(tokens[index + 1 : end]))
                    index = end + 1
            continue

        expansion = LATEX_TOKEN_EXPANSIONS.get(token)
        if expansion is not None:
            cleaned.extend(LATEX_TOKEN_ALIASES.get(part, part) for part in expansion)
            continue

        cleaned.append(LATEX_TOKEN_ALIASES.get(token, token))

    normalized: list[str] = []
    index = 0
    while index < len(cleaned):
        token = cleaned[index]
        if token != "{":
            normalized.append(token)
            index += 1
            continue

        end = _matching_brace_end(cleaned, index)
        if end is None:
            normalized.append(token)
            index += 1
            continue
        inner = _canonicalize_tokens(cleaned[index + 1 : end])
        if len(inner) == 1:
            normalized.extend(inner)
        elif inner:
            normalized.append("{")
            normalized.extend(inner)
            normalized.append("}")
        index = end + 1
    return _order_scripts(normalized)


def canonicalize_latex_tokens(tokens: Sequence[str]) -> tuple[str, ...]:
    """Normalize equivalent LaTeX spellings into a canonical token sequence."""

    return tuple(_canonicalize_tokens(tokens))


def tokenize_expression(expression: str) -> tuple[str, ...]:
    """Split and canonicalize LaTeX for HMER metrics."""

    expression = strip_math_delimiters(expression)
    tokens = LATEX_TOKEN_PATTERN.findall(expression)
    return canonicalize_latex_tokens(tokens)


def strip_math_delimiters(expression: str) -> str:
    """Remove one outer pair of common TeX math delimiters."""

    expression = expression.strip()
    delimiter_pairs = (
        ("$$", "$$"),
        ("$", "$"),
        (r"\(", r"\)"),
        (r"\[", r"\]"),
    )
    for opening, closing in delimiter_pairs:
        if expression.startswith(opening) and expression.endswith(closing):
            return expression[len(opening) : -len(closing)].strip()
    return expression


def edit_counts(reference: Sequence[str], prediction: Sequence[str]) -> EditCounts:
    """Return one minimum Levenshtein alignment's S/D/I counts."""

    reference = tuple(reference)
    prediction = tuple(prediction)
    rows = len(reference) + 1
    columns = len(prediction) + 1
    costs = [[0] * columns for _ in range(rows)]
    steps: list[list[str | None]] = [[None] * columns for _ in range(rows)]

    for row in range(1, rows):
        costs[row][0] = row
        steps[row][0] = "D"
    for column in range(1, columns):
        costs[0][column] = column
        steps[0][column] = "I"

    for row in range(1, rows):
        for column in range(1, columns):
            if reference[row - 1] == prediction[column - 1]:
                candidates = (
                    (costs[row - 1][column - 1], "M"),
                    (costs[row - 1][column] + 1, "D"),
                    (costs[row][column - 1] + 1, "I"),
                )
            else:
                candidates = (
                    (costs[row - 1][column - 1] + 1, "S"),
                    (costs[row - 1][column] + 1, "D"),
                    (costs[row][column - 1] + 1, "I"),
                )
            costs[row][column], steps[row][column] = min(
                candidates, key=lambda item: item[0]
            )

    substitutions = deletions = insertions = 0
    row, column = len(reference), len(prediction)
    while row or column:
        step = steps[row][column]
        if step == "M":
            row -= 1
            column -= 1
        elif step == "S":
            substitutions += 1
            row -= 1
            column -= 1
        elif step == "D":
            deletions += 1
            row -= 1
        elif step == "I":
            insertions += 1
            column -= 1
        else:  # pragma: no cover
            raise RuntimeError(f"invalid edit step at ({row}, {column}): {step}")

    result = EditCounts(substitutions, deletions, insertions)
    assert result.distance == costs[-1][-1]
    return result


def compute_corpus_metrics(
    references: Mapping[str, str | Sequence[str]],
    predictions: Mapping[str, str | Sequence[str]],
    *,
    count_eos: bool = False,
) -> CorpusMetrics:
    """Compute corpus WER and ExpRate for exactly matching sample IDs."""

    reference_ids = set(references)
    prediction_ids = set(predictions)
    missing = sorted(reference_ids - prediction_ids)
    extra = sorted(prediction_ids - reference_ids)
    if missing or extra:
        details = []
        if missing:
            suffix = " ..." if len(missing) > 5 else ""
            details.append(f"missing predictions: {missing[:5]}{suffix}")
        if extra:
            suffix = " ..." if len(extra) > 5 else ""
            details.append(f"unknown predictions: {extra[:5]}{suffix}")
        raise ValueError("sample ID mismatch; " + "; ".join(details))
    if not references:
        raise ValueError("cannot evaluate an empty corpus")

    def tokens(value: str | Sequence[str]) -> tuple[str, ...]:
        if isinstance(value, str):
            return tokenize_expression(value)
        return tuple(value)

    samples = []
    total_edits = EditCounts()
    total_reference_tokens = 0
    exact_count = 0
    for sample_id, reference_value in references.items():
        reference = tokens(reference_value)
        prediction = tokens(predictions[sample_id])
        edits = edit_counts(reference, prediction)
        sample = SampleMetrics(sample_id, reference, prediction, edits)
        samples.append(sample)
        total_edits += edits
        total_reference_tokens += len(reference) + int(count_eos)
        exact_count += sample.exact

    return CorpusMetrics(
        sample_count=len(samples),
        reference_token_count=total_reference_tokens,
        exact_count=exact_count,
        edits=total_edits,
        samples=tuple(samples),
        count_eos=count_eos,
    )


def read_sequences(path: Path) -> dict[str, str]:
    """Read ``sample_id token token ...`` caption/prediction lines."""

    sequences: dict[str, str] = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split(maxsplit=1)
            sample_id = fields[0]
            expression = fields[1] if len(fields) == 2 else ""
            if sample_id in sequences:
                raise ValueError(
                    f"duplicate sample ID {sample_id!r} in {path}:{line_number}"
                )
            sequences[sample_id] = expression
    if not sequences:
        raise ValueError(f"no HMER sequences found in {path}")
    return sequences


def write_sample_csv(path: Path, metrics: CorpusMetrics) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "sample_id",
                "reference_tokens",
                "prediction_tokens",
                "substitutions",
                "deletions",
                "insertions",
                "edit_distance",
                "exact",
                "reference",
                "prediction",
            ]
        )
        for sample in metrics.samples:
            writer.writerow(
                [
                    sample.sample_id,
                    len(sample.reference),
                    len(sample.prediction),
                    sample.edits.substitutions,
                    sample.edits.deletions,
                    sample.edits.insertions,
                    sample.edits.distance,
                    int(sample.exact),
                    " ".join(sample.reference),
                    " ".join(sample.prediction),
                ]
            )


def evaluate_predictions(
    references: Mapping[str, str | Sequence[str]],
    predictions: Mapping[str, str | Sequence[str]],
    *,
    protocol: str = "hmeg",
    output_json: Path | None = None,
    sample_csv: Path | None = None,
) -> CorpusMetrics:
    """Compute, print, and optionally save WER/ExpRate results."""

    if protocol not in {"hmeg", "standard"}:
        raise ValueError(f"unknown evaluation protocol: {protocol}")
    metrics = compute_corpus_metrics(
        references, predictions, count_eos=protocol == "hmeg"
    )
    result = metrics.as_dict()
    result["protocol"] = protocol
    result["latex_normalization"] = "canonical-token-v2"
    print(f"Samples: {metrics.sample_count}")
    print(f"Protocol: {protocol} (count_eos={metrics.count_eos})")
    print(
        "Edits: "
        f"S={metrics.edits.substitutions} "
        f"D={metrics.edits.deletions} "
        f"I={metrics.edits.insertions} / "
        f"N={metrics.reference_token_count}"
    )
    print(f"WER: {metrics.wer:.6f} ({metrics.wer * 100:.2f}%)")
    print(f"ExpRate: {metrics.exp_rate:.6f} ({metrics.exp_rate * 100:.2f}%)")

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    if sample_csv is not None:
        write_sample_csv(sample_csv, metrics)
    return metrics


def _load_runtime():
    if not SOURCE_DIR.is_dir():
        raise RuntimeError(f"UniMERNet source repository is missing: {SOURCE_DIR}")
    source = str(SOURCE_DIR)
    if source not in sys.path:
        sys.path.insert(0, source)
    try:
        import torch
        from omegaconf import OmegaConf
        from PIL import Image
        from unimernet.models.unimernet.unimernet import UniMERModel
        from unimernet.processors.formula_processor import FormulaImageEvalProcessor
    except ImportError as error:
        raise RuntimeError(
            "UniMERNet inference dependencies are missing. Install the official "
            "package as described in metrics/README.md."
        ) from error
    return torch, OmegaConf, Image, UniMERModel, FormulaImageEvalProcessor


def load_model(device: str = "auto"):
    """Load UniMERNet Base and its official 192x672 evaluation processor."""

    torch, OmegaConf, _, UniMERModel, processor_class = _load_runtime()
    required = {
        "config.json",
        "preprocessor_config.json",
        "pytorch_model.pth",
        "tokenizer.json",
        "tokenizer_config.json",
    }
    missing_files = sorted(
        name for name in required if not (MODEL_DIR / name).is_file()
    )
    if missing_files:
        raise FileNotFoundError(
            f"incomplete UniMERNet checkpoint in {MODEL_DIR}: {missing_files}"
        )

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = UniMERModel(
        model_name="unimernet_base",
        model_config=OmegaConf.create(
            {"model_name": str(MODEL_DIR), "max_seq_len": 1536}
        ),
        tokenizer_name="unimernet_base",
        tokenizer_config=OmegaConf.create({"path": str(MODEL_DIR)}),
    )
    checkpoint = torch.load(
        MODEL_DIR / "pytorch_model.pth", map_location="cpu", weights_only=True
    )
    state_dict = checkpoint.get("model", checkpoint)
    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "checkpoint does not match UniMERNet Base: "
            f"missing={incompatible.missing_keys[:5]}, "
            f"unexpected={incompatible.unexpected_keys[:5]}"
        )
    model = model.to(torch.device(device)).eval()
    processor = processor_class(image_size=[192, 672])
    return model, processor, torch.device(device)


def find_images(inputs: Iterable[Path]) -> list[Path]:
    """Expand image files and directories into a stable, duplicate-free list."""

    images: list[Path] = []
    for item in inputs:
        if item.is_dir():
            images.extend(
                path
                for path in sorted(item.rglob("*"))
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
        elif item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(item)
        else:
            raise FileNotFoundError(f"not a supported image or directory: {item}")
    return list(dict.fromkeys(path.resolve() for path in images))


def sample_id_from_path(image_path: Path) -> str:
    """Return the dataset ID, removing the project's optional ``.512`` tag."""

    sample_id = image_path.stem
    return sample_id.removesuffix(".512")


def load_dataset_references(
    images: Iterable[Path], dataset_dir: Path = DEFAULT_DATASET_DIR
) -> dict[str, str]:
    """Look up ground-truth LaTeX in the dataset index by image filename."""

    index_path = dataset_dir / "index.sqlite"
    if not index_path.is_file():
        raise FileNotFoundError(f"dataset index not found: {index_path}")

    sample_ids = [sample_id_from_path(path) for path in images]
    seen = set()
    duplicates = set()
    for sample_id in sample_ids:
        if sample_id in seen:
            duplicates.add(sample_id)
        seen.add(sample_id)
    if duplicates:
        raise ValueError(f"duplicate image sample IDs: {sorted(duplicates)[:5]}")

    uri = f"{index_path.resolve().as_uri()}?mode=ro&immutable=1"
    references = {}
    missing = []
    with sqlite3.connect(uri, uri=True) as database:
        for sample_id in sample_ids:
            row = database.execute(
                "SELECT latex FROM samples WHERE sample_id = ?", (sample_id,)
            ).fetchone()
            if row is None:
                missing.append(sample_id)
            else:
                references[sample_id] = row[0]

    if missing:
        suffix = " ..." if len(missing) > 5 else ""
        raise ValueError(
            "image names not found in formula_dataset: "
            f"{missing[:5]}{suffix}; use --skip-metrics for external images"
        )
    return references


def recognize(
    images: Iterable[Path],
    device: str = "auto",
    batch_size: int = 1,
) -> list[dict[str, object]]:
    """Recognize images and return LaTeX plus the model's token sequence."""

    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    torch, _, Image, _, _ = _load_runtime()
    model, processor, target_device = load_model(device)
    image_paths = list(images)
    results = []
    for start in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[start : start + batch_size]
        processed = []
        for image_path in batch_paths:
            with Image.open(image_path) as raw_image:
                processed.append(processor(raw_image.convert("RGB")))
        image_batch = torch.stack(processed).to(target_device)
        with torch.inference_mode():
            output = model.generate({"image": image_batch})
        for index, image_path in enumerate(batch_paths):
            results.append(
                {
                    "sample_id": sample_id_from_path(image_path),
                    "image": str(image_path),
                    "prediction": output["pred_str"][index],
                    "tokens": [
                        token for token in output["pred_tokens"][index] if token
                    ],
                }
            )
        print(
            f"recognized {min(start + batch_size, len(image_paths))}/"
            f"{len(image_paths)}",
            file=sys.stderr,
        )
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--output", type=Path, help="write JSONL results to this file")
    parser.add_argument(
        "--caption-output",
        type=Path,
        help="write 'sample_id decoded-LaTeX' lines accepted by python -m metrics",
    )
    parser.add_argument(
        "--references",
        type=Path,
        help="optional caption file overriding automatic formula_dataset lookup",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help=f"dataset containing index.sqlite (default: {DEFAULT_DATASET_DIR})",
    )
    parser.add_argument(
        "--skip-metrics",
        action="store_true",
        help="only run recognition; do not look up LaTeX or compute metrics",
    )
    parser.add_argument(
        "--protocol",
        choices=("hmeg", "standard"),
        default="hmeg",
        help="WER denominator protocol (default: hmeg)",
    )
    parser.add_argument("--metrics-json", type=Path)
    parser.add_argument("--sample-csv", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_paths = find_images(args.images)
    if not image_paths:
        raise SystemExit("no supported images found")
    results = recognize(image_paths, args.device, args.batch_size)
    lines = [json.dumps(result, ensure_ascii=False) for result in results]
    if args.output is None and args.caption_output is None:
        print("\n".join(lines))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"wrote {len(results)} predictions to {args.output}")
    if args.caption_output is not None:
        args.caption_output.parent.mkdir(parents=True, exist_ok=True)
        captions = [
            f"{result['sample_id']} {result['prediction']}".rstrip()
            for result in results
        ]
        args.caption_output.write_text("\n".join(captions) + "\n", encoding="utf-8")
        print(f"wrote {len(results)} captions to {args.caption_output}")
    if not args.skip_metrics:
        predictions = {}
        for result in results:
            sample_id = str(result["sample_id"])
            if sample_id in predictions:
                raise ValueError(f"duplicate inferred sample ID: {sample_id}")
            predictions[sample_id] = str(result["prediction"])
        evaluate_predictions(
            (
                read_sequences(args.references)
                if args.references is not None
                else load_dataset_references(image_paths, args.dataset_dir)
            ),
            predictions,
            protocol=args.protocol,
            output_json=args.metrics_json,
            sample_csv=args.sample_csv,
        )
    elif args.metrics_json is not None or args.sample_csv is not None:
        raise ValueError("--metrics-json/--sample-csv cannot be used with --skip-metrics")


if __name__ == "__main__":
    main()
