"""Generate CROHME test formulas with local Qwen-Image-2.1 weights."""

import argparse

from crohme_generation_common import add_common_arguments, run_generation


def load_model(args):
    import torch
    try:
        from diffusers import QwenImage21Pipeline
    except ImportError as error:
        raise RuntimeError(
            "Qwen-Image-2.1 requires a recent Diffusers version with "
            "QwenImage21Pipeline (and compatible Transformers/Accelerate)."
        ) from error

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use a GPU machine or --device cpu")
    pipe = QwenImage21Pipeline.from_pretrained(
        str(args.weights_dir),
        torch_dtype=(
            torch.bfloat16 if args.device.startswith("cuda") else torch.float32
        ),
        local_files_only=True,
    )
    if args.cpu_offload:
        if not args.device.startswith("cuda"):
            raise ValueError("--cpu-offload requires CUDA")
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(args.device)
    return pipe


def generate_image(model, prompt, seed, args, reference_image):
    import torch

    kwargs = dict(
        prompt=prompt,
        width=args.width,
        height=args.height,
        num_inference_steps=args.steps,
        generator=torch.Generator(device=args.device).manual_seed(seed),
    )
    if reference_image is not None:
        kwargs["image"] = reference_image
    return model(**kwargs).images[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, model_dir_name="Qwen-Image-2.1", steps=40)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu-offload", action="store_true")
    run_generation(
        parser.parse_args(),
        model_name="Qwen-Image-2.1",
        load_model=load_model,
        generate_image=generate_image,
    )


if __name__ == "__main__":
    main()
