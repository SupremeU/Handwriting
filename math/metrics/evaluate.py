#!/usr/bin/env python3
"""Evaluate existing HMER captions without rerunning UniMERNet inference."""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from .unimernet_inference import evaluate_predictions, read_sequences
except ImportError:  # Allow ``python metrics/evaluate.py ...``.
    from unimernet_inference import evaluate_predictions, read_sequences


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--sample-csv", type=Path)
    parser.add_argument(
        "--protocol",
        choices=("hmeg", "standard"),
        default="hmeg",
        help="WER denominator protocol (default: hmeg)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate_predictions(
        read_sequences(args.references),
        read_sequences(args.predictions),
        protocol=args.protocol,
        output_json=args.output_json,
        sample_csv=args.sample_csv,
    )


if __name__ == "__main__":
    main()
