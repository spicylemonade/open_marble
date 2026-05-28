#!/usr/bin/env python3
"""Batch clean rendered GS frames with FLUX.2 image-conditioned generation."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from diffusers import Flux2Pipeline, Flux2Transformer2DModel
from diffusers.utils import load_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance_scale", type=float, default=2.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    input_paths = sorted(input_dir.glob("view_*.png"))
    if not input_paths:
        raise FileNotFoundError(f"No view_*.png files found in {input_dir}")

    device = "cuda"
    dtype = torch.bfloat16
    repo_id = "diffusers/FLUX.2-dev-bnb-4bit"

    transformer = Flux2Transformer2DModel.from_pretrained(
        repo_id,
        subfolder="transformer",
        torch_dtype=dtype,
        device_map="cpu",
    )
    pipe = Flux2Pipeline.from_pretrained(
        repo_id,
        transformer=transformer,
        torch_dtype=dtype,
    )
    pipe.enable_model_cpu_offload()

    for offset, input_path in enumerate(input_paths):
        output_path = output_dir / input_path.name.replace(".png", "_flux2_clean.png")
        if output_path.exists():
            print(f"Skipping existing {output_path}")
            continue
        image = load_image(str(input_path)).resize((args.width, args.height))
        result = pipe(
            prompt=args.prompt,
            image=image,
            generator=torch.Generator(device=device).manual_seed(args.seed + offset),
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            width=args.width,
            height=args.height,
        ).images[0]
        result.save(output_path)
        print(output_path)


if __name__ == "__main__":
    main()
