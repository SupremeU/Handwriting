"""Generate CROHME test formulas with local Z-Image Base weights."""

import argparse

from crohme_generation_common import add_common_arguments, run_generation


def load_model(args):
    import torch
    try:
        if args.mode == "style-reference":
            from diffusers import ZImageImg2ImgPipeline as pipeline_class
        else:
            from diffusers import ZImagePipeline as pipeline_class
    except ImportError as error:
        raise RuntimeError(
            "Z-Image requires a recent Diffusers version with ZImagePipeline "
            "and ZImageImg2ImgPipeline for reference mode "
            "(and compatible Transformers/Accelerate)."
        ) from error

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use a GPU machine or --device cpu")
    pipe = pipeline_class.from_pretrained(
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
        negative_prompt=args.negative_prompt,
        width=args.width,
        height=args.height,
        cfg_normalization=False,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        generator=torch.Generator(device=args.device).manual_seed(seed),
    )
    if reference_image is not None:
        kwargs["image"] = reference_image
        kwargs["strength"] = args.reference_strength
    return model(**kwargs).images[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, model_dir_name="Z-Image", steps=50)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument("--guidance", type=float, default=4.0)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument(
        "--reference-strength", type=float, default=0.7,
        help="Z-Image img2img strength; higher values change more of the reference",
    )
    args = parser.parse_args()
    if not 0 < args.reference_strength < 1:
        parser.error("--reference-strength must be strictly between 0 and 1")
    run_generation(
        args,
        model_name="Z-Image",
        load_model=load_model,
        generate_image=generate_image,
    )


if __name__ == "__main__":
    main()
