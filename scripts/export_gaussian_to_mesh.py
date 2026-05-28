#!/usr/bin/env python3
"""Convert Lyra/3DGS PLY output into mesh-friendly assets.

Lyra's official reconstruction exports Gaussian splats as a PLY. This helper
extracts the Gaussian centers, approximates vertex colors from the SH DC terms,
and optionally runs Open3D Poisson reconstruction to produce a triangle mesh.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

SH_C0 = 0.28209479177387814


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_ply", required=True, help="Lyra reconstructed_scene.ply")
    parser.add_argument("--output_dir", required=True, help="Directory for mesh exports")
    parser.add_argument("--max_points", type=int, default=2_000_000)
    parser.add_argument("--voxel_size", type=float, default=0.0)
    parser.add_argument("--poisson_depth", type=int, default=9)
    parser.add_argument("--density_quantile", type=float, default=0.02)
    parser.add_argument(
        "--orient_normals",
        action="store_true",
        help="Run global tangent-plane normal orientation before Poisson reconstruction.",
    )
    return parser.parse_args()


def gaussian_dc_to_rgb(vertices: np.ndarray) -> np.ndarray:
    if all(name in vertices.dtype.names for name in ("red", "green", "blue")):
        rgb = np.stack([vertices["red"], vertices["green"], vertices["blue"]], axis=1)
        return np.clip(rgb, 0, 255).astype(np.uint8)

    if all(name in vertices.dtype.names for name in ("f_dc_0", "f_dc_1", "f_dc_2")):
        dc = np.stack([vertices["f_dc_0"], vertices["f_dc_1"], vertices["f_dc_2"]], axis=1)
        rgb = np.clip(dc * SH_C0 + 0.5, 0.0, 1.0)
        return (rgb * 255.0).round().astype(np.uint8)

    return np.full((len(vertices), 3), 200, dtype=np.uint8)


def load_gaussian_centers(path: Path, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    ply = PlyData.read(str(path), mmap="r")
    vertices = ply["vertex"].data

    if max_points > 0 and len(vertices) > max_points:
        rng = np.random.default_rng(7)
        keep = np.sort(rng.choice(len(vertices), size=max_points, replace=False))
        vertices = vertices[keep]

    xyz = np.stack([vertices["x"], vertices["y"], vertices["z"]], axis=1).astype(np.float64)
    rgb = gaussian_dc_to_rgb(vertices)

    valid = np.isfinite(xyz).all(axis=1)
    xyz = xyz[valid]
    rgb = rgb[valid]

    return xyz, rgb


def save_colored_point_cloud(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    vertex = np.empty(
        len(points),
        dtype=[
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    vertex["x"], vertex["y"], vertex["z"] = points[:, 0], points[:, 1], points[:, 2]
    vertex["red"], vertex["green"], vertex["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]
    PlyData([PlyElement.describe(vertex, "vertex")]).write(str(path))


def export_open3d_mesh(
    output_dir: Path,
    points: np.ndarray,
    colors: np.ndarray,
    voxel_size: float,
    poisson_depth: int,
    density_quantile: float,
    orient_normals: bool,
) -> None:
    try:
        import open3d as o3d
    except ImportError as exc:
        raise SystemExit(
            "Open3D is not installed, so only the colored point cloud was exported. "
            "Install it with `pip install open3d` to enable triangle mesh output."
        ) from exc

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255.0)

    bbox = cloud.get_axis_aligned_bounding_box()
    diag = float(np.linalg.norm(bbox.get_extent()))
    if voxel_size <= 0:
        voxel_size = max(diag / 400.0, 1e-5)

    cloud = cloud.voxel_down_sample(voxel_size)
    cloud.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 8.0, max_nn=40)
    )
    if orient_normals:
        cloud.orient_normals_consistent_tangent_plane(30)

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        cloud, depth=poisson_depth
    )
    densities_np = np.asarray(densities)
    if len(densities_np) and 0.0 < density_quantile < 1.0:
        keep_threshold = np.quantile(densities_np, density_quantile)
        mesh.remove_vertices_by_mask(densities_np < keep_threshold)

    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    mesh.compute_vertex_normals()

    o3d.io.write_triangle_mesh(str(output_dir / "scene_mesh.ply"), mesh)
    o3d.io.write_triangle_mesh(str(output_dir / "scene_mesh.obj"), mesh)


def main() -> None:
    args = parse_args()
    input_ply = Path(args.input_ply).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    points, colors = load_gaussian_centers(input_ply, args.max_points)
    if len(points) == 0:
        raise RuntimeError(f"No valid vertices found in {input_ply}")

    save_colored_point_cloud(output_dir / "scene_point_cloud.ply", points, colors)
    export_open3d_mesh(
        output_dir=output_dir,
        points=points,
        colors=colors,
        voxel_size=args.voxel_size,
        poisson_depth=args.poisson_depth,
        density_quantile=args.density_quantile,
        orient_normals=args.orient_normals,
    )
    print(f"Exported mesh assets to {output_dir}")


if __name__ == "__main__":
    main()
