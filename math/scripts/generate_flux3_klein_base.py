"""Generate CROHME test formulas with local FLUX 3 Image Klein Base weights."""

import argparse
from pathlib import Path
import sys

from crohme_generation_common import add_common_arguments, run_generation


def load_model(args):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("FLUX 3 reference inference requires CUDA")
    if args.source_repo is not None:
        if not (args.source_repo / "src" / "flux3" / "pipeline.py").is_file():
            raise FileNotFoundError(f"FLUX 3 source not found: {args.source_repo}/src/flux3")
        sys.path.insert(0, str((args.source_repo / "src").resolve()))
    try:
        from flux3.pipeline import Pipeline
    except ImportError as error:
        raise RuntimeError(
            "FLUX 3 requires the official inference package and its dependencies. "
            "Install it or pass --source-repo PATH."
        ) from error

    for required in ("model.safetensors", "ae.safetensors", "text_encoder"):
        if not (args.weights_dir / required).exists():
            raise FileNotFoundError(
                f"Missing FLUX 3 component: {args.weights_dir / required}"
            )
    # The reference package's public Models wrapper eagerly loads an extra
    # classifier. Its Pipeline reads these local base weights directly and is
    # reusable across the whole batch.
    return Pipeline(
        {"base": str(args.weights_dir)},
        str(args.weights_dir / "text_encoder"),
        str(args.weights_dir / "ae.safetensors"),
        offload=args.offload,
    )


def generate_image(model, prompt, seed, args, reference_image):
    if reference_image is not None:
        from flux3.pipeline import prepare_reference
        references = [prepare_reference(reference_image)[0]]
    else:
        references = []
    return model.generate(
        "base",
        prompt,
        references,
        args.width,
        args.height,
        args.steps,
        args.guidance,
        seed,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, model_dir_name="flux-3-image-klein-base", steps=50)
    parser.add_argument("--source-repo", type=Path)
    parser.add_argument("--guidance", type=float, default=4.0)
    parser.add_argument("--offload", action="store_true")
    run_generation(
        parser.parse_args(),
        model_name="flux-3-image-klein-base",
        load_model=load_model,
        generate_image=generate_image,
    )


if __name__ == "__main__":
    main()
