"""Generate CROHME test formulas with local LLaDA-Image Base weights."""

import argparse
from pathlib import Path
import sys

from crohme_generation_common import add_common_arguments, run_generation


def load_model(args):
    if args.source_repo is not None:
        if not (args.source_repo / "src" / "__init__.py").is_file():
            raise FileNotFoundError(f"LLaDA-Image source not found: {args.source_repo}/src")
        sys.path.insert(0, str(args.source_repo.resolve()))
    try:
        from src import LLaDAImagePipeline
    except ImportError as error:
        raise RuntimeError(
            "LLaDA-Image requires the official inference source and its dependencies. "
            "Install it or pass --source-repo PATH."
        ) from error
    import torch

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use a GPU machine or --device cpu")
    return LLaDAImagePipeline.from_pretrained(
        str(args.weights_dir),
        torch_dtype=(
            torch.bfloat16 if args.device.startswith("cuda") else torch.float32
        ),
        device=args.device,
    )


def generate_image(model, prompt, seed, args, reference_image):
    import torch

    if reference_image is not None and (args.width % 32 or args.height % 32):
        raise ValueError("LLaDA editing requires --width and --height divisible by 32")
    kwargs = dict(
        prompt=prompt,
        negative_prompt=args.negative_prompt,
        generation_mode="editing" if reference_image is not None else "text",
        height=args.height,
        width=args.width,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        generator=torch.Generator(device=args.device).manual_seed(seed),
    )
    if reference_image is not None:
        kwargs["image"] = reference_image
    return model(**kwargs).images[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, model_dir_name="LLaDA-Image", steps=50)
    parser.add_argument("--source-repo", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--guidance", type=float, default=5.0)
    parser.add_argument("--negative-prompt", default="")
    run_generation(
        parser.parse_args(),
        model_name="LLaDA-Image",
        load_model=load_model,
        generate_image=generate_image,
    )


if __name__ == "__main__":
    main()
