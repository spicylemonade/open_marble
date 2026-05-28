#!/usr/bin/env python3
"""Clean a rendered GS frame with FLUX.2 image-conditioned generation."""

from __future__ import annotations

import argparse
import io
import os
from pathlib import Path

import requests
import torch
from diffusers import Flux2Pipeline, Flux2Transformer2DModel
from diffusers.utils import load_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_image", required=True)
    parser.add_argument("--output_image", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--guidance_scale", type=float, default=2.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--remote_text_encoder", action="store_true")
    return parser.parse_args()


def remote_text_encoder(prompt: str) -> torch.Tensor:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is required for FLUX.2 remote text encoder.")
    response = requests.post(
        "https://remote-text-encoder-flux-2.huggingface.co/predict",
        json={"prompt": prompt},
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        timeout=120,
    )
    response.raise_for_status()
    try:
        return torch.load(io.BytesIO(response.content), map_location="cpu", weights_only=False)
    except Exception as exc:
        content_type = response.headers.get("content-type", "")
        preview = response.content[:200].decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Remote text encoder returned unreadable payload ({content_type}): {preview}"
        ) from exc


def main() -> None:
    args = parse_args()
    output_image = Path(args.output_image).expanduser().resolve()
    output_image.parent.mkdir(parents=True, exist_ok=True)

    device = "cuda"
    dtype = torch.bfloat16
    repo_id = "diffusers/FLUX.2-dev-bnb-4bit"

    transformer = Flux2Transformer2DModel.from_pretrained(
        repo_id,
        subfolder="transformer",
        torch_dtype=dtype,
        device_map="cpu",
    )
    pipe_kwargs = {"transformer": transformer, "torch_dtype": dtype}
    if args.remote_text_encoder:
        pipe_kwargs["text_encoder"] = None
    pipe = Flux2Pipeline.from_pretrained(repo_id, **pipe_kwargs)
    pipe.enable_model_cpu_offload()

    input_image = load_image(args.input_image).resize((args.width, args.height))

    call_kwargs = {"prompt": args.prompt}
    if args.remote_text_encoder:
        call_kwargs = {"prompt_embeds": remote_text_encoder(args.prompt).to(device)}

    image = pipe(
        **call_kwargs,
        image=input_image,
        generator=torch.Generator(device=device).manual_seed(args.seed),
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        width=args.width,
        height=args.height,
    ).images[0]
    image.save(output_image)
    print(output_image)


if __name__ == "__main__":
    main()
