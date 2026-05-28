#!/usr/bin/env python3
"""Create a Lyra custom trajectory for a full orbit around a scene.

The first pose is identity, matching the source image camera. Subsequent poses
move the camera center around a horizontal circle while continuously looking at
the orbit target, so the camera itself turns through a full 360 degrees.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="Output .npz path")
    parser.add_argument("--num_frames", type=int, default=241)
    parser.add_argument("--image_height", type=int, default=480)
    parser.add_argument("--image_width", type=int, default=832)
    parser.add_argument("--target_depth", type=float, default=4.0)
    parser.add_argument("--radius", type=float, default=4.0)
    parser.add_argument("--height", type=float, default=0.0)
    parser.add_argument("--loops", type=float, default=1.0)
    parser.add_argument("--fov_degrees", type=float, default=55.0)
    parser.add_argument(
        "--clockwise",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Orbit direction when viewed from above.",
    )
    return parser.parse_args()


def look_at_w2c(camera_center: np.ndarray, target: np.ndarray) -> np.ndarray:
    forward = target - camera_center
    forward = forward / np.linalg.norm(forward)

    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(world_up, forward)
    right = right / np.linalg.norm(right)
    up = np.cross(forward, right)

    w2c = np.eye(4, dtype=np.float32)
    w2c[0, :3] = right
    w2c[1, :3] = up
    w2c[2, :3] = forward
    w2c[:3, 3] = -w2c[:3, :3] @ camera_center
    return w2c


def intrinsics_from_fov(height: int, width: int, fov_degrees: float) -> np.ndarray:
    fov = np.deg2rad(fov_degrees)
    focal = 0.5 * width / np.tan(0.5 * fov)
    k = np.array(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    return k


def main() -> None:
    args = parse_args()
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    target = np.array([0.0, float(args.height), float(args.target_depth)], dtype=np.float32)
    sign = -1.0 if args.clockwise else 1.0
    angles = np.linspace(
        np.pi,
        np.pi + sign * 2.0 * np.pi * float(args.loops),
        int(args.num_frames),
        dtype=np.float32,
    )

    w2c = np.empty((int(args.num_frames), 4, 4), dtype=np.float32)
    for idx, theta in enumerate(angles):
        center = target + np.array(
            [
                float(args.radius) * np.sin(theta),
                0.0,
                float(args.radius) * np.cos(theta),
            ],
            dtype=np.float32,
        )
        w2c[idx] = look_at_w2c(center, target)

    intrinsics = np.repeat(
        intrinsics_from_fov(args.image_height, args.image_width, args.fov_degrees)[None],
        int(args.num_frames),
        axis=0,
    )

    np.savez(
        output,
        w2c=w2c,
        intrinsics=intrinsics,
        image_height=np.array(args.image_height, dtype=np.int32),
        image_width=np.array(args.image_width, dtype=np.int32),
    )
    print(f"Saved {args.num_frames}-frame orbit trajectory to {output}")


if __name__ == "__main__":
    main()
