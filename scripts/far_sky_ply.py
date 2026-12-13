#!/usr/bin/env python3
"""Move SHARP sky Gaussians to far-field planes and optionally render them.

The source image and reviewed sky mask define the region. Original Gaussian
colors, opacity, rotations, and foreground geometry are preserved. Sky centers
move along their original camera rays and their scales grow proportionally so
their source-view footprints remain stable.
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData
from scipy.ndimage import binary_erosion
from scipy.spatial.transform import Rotation


def load_sky_grid(mask_path: Path, source_size: tuple[int, int], grid_size: int,
                  boundary_guard: int) -> np.ndarray:
    mask_image = Image.open(mask_path).convert("L")
    if mask_image.size != source_size:
        raise ValueError(
            f"Mask size {mask_image.size} does not match PLY source size {source_size}."
        )
    # SHARP resizes the input image to a square internal canvas before inference.
    mask = np.asarray(
        mask_image.resize((grid_size, grid_size), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    ) >= 128
    if boundary_guard > 0:
        mask = binary_erosion(mask, iterations=boundary_guard, border_value=0)
    return mask


def resize_gaussian_tangent_footprints(
    vertex: np.ndarray, indices: np.ndarray, xyz: np.ndarray, ratios: np.ndarray,
    chunk_size: int = 32768,
) -> None:
    """Scale covariance only in the plane perpendicular to each camera ray."""
    scales_names = ("scale_0", "scale_1", "scale_2")
    for start in range(0, len(indices), chunk_size):
        ids = indices[start : start + chunk_size]
        points = xyz[ids]
        ratio = ratios[ids]
        q = np.stack(
            [vertex[f"rot_{i}"][ids] for i in range(4)], axis=1
        ).astype(np.float64)
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        w, x, y, z = q.T
        rotations = np.empty((len(ids), 3, 3), dtype=np.float64)
        rotations[:, 0, 0] = 1 - 2 * (y*y + z*z)
        rotations[:, 0, 1] = 2 * (x*y - z*w)
        rotations[:, 0, 2] = 2 * (x*z + y*w)
        rotations[:, 1, 0] = 2 * (x*y + z*w)
        rotations[:, 1, 1] = 1 - 2 * (x*x + z*z)
        rotations[:, 1, 2] = 2 * (y*z - x*w)
        rotations[:, 2, 0] = 2 * (x*z - y*w)
        rotations[:, 2, 1] = 2 * (y*z + x*w)
        rotations[:, 2, 2] = 1 - 2 * (x*x + y*y)
        sigma = np.exp(np.stack([vertex[name][ids] for name in scales_names], axis=1))
        covariance = (rotations * sigma[:, None, :]**2) @ rotations.transpose(0, 2, 1)

        rays = points / np.maximum(np.linalg.norm(points, axis=1, keepdims=True), 1e-12)
        projector = np.eye(3)[None] - rays[:, :, None] * rays[:, None, :]
        transform = np.eye(3)[None] + (ratio[:, None, None] - 1.0) * projector
        covariance = transform @ covariance @ transform.transpose(0, 2, 1)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        reflected = np.linalg.det(eigenvectors) < 0
        eigenvectors[reflected, :, 0] *= -1
        new_sigma = np.sqrt(np.maximum(eigenvalues, 1e-16))
        new_q = Rotation.from_matrix(eigenvectors).as_quat()[:, [3, 0, 1, 2]]
        for axis, name in enumerate(scales_names):
            vertex[name][ids] = np.log(new_sigma[:, axis]).astype(vertex[name].dtype)
        for axis in range(4):
            vertex[f"rot_{axis}"][ids] = new_q[:, axis].astype(vertex[f"rot_{axis}"].dtype)


def edit_ply(
    input_path: Path,
    mask_path: Path,
    output_path: Path,
    source_size: tuple[int, int],
    layers: int,
    far_multiplier: float,
    boundary_guard: int,
    depth_compression: float,
    scale_mode: str,
) -> tuple[int, int, float]:
    ply = PlyData.read(input_path)
    vertex = ply["vertex"].data
    count = len(vertex)
    grid_area, remainder = divmod(count, layers)
    grid_size = math.isqrt(grid_area)
    if remainder or grid_size * grid_size != grid_area:
        raise ValueError(
            f"{count} vertices cannot be represented as {layers} square Gaussian layers; "
            "pass the correct --layers or use a compatible SHARP PLY."
        )
    mask = load_sky_grid(mask_path, source_size, grid_size, boundary_guard)
    selected = np.broadcast_to(mask, (layers, grid_size, grid_size)).copy().reshape(-1)
    if not selected.any() or selected.all():
        raise ValueError("Sky mask is empty or covers the whole Gaussian grid.")

    xyz = np.stack((vertex["x"], vertex["y"], vertex["z"]), axis=1).astype(np.float64)
    z = xyz[:, 2].reshape(layers, grid_size, grid_size)
    flat_mask = mask.reshape(-1)
    sky_depth = z.reshape(layers, -1)[:, flat_mask].reshape(-1)
    land_depth = z.reshape(layers, -1)[:, ~flat_mask].reshape(-1)
    sky_depth = sky_depth[np.isfinite(sky_depth) & (sky_depth > 1e-5)]
    land_depth = land_depth[np.isfinite(land_depth) & (land_depth > 1e-5)]
    if not len(sky_depth) or not len(land_depth):
        raise ValueError("Could not estimate positive sky and foreground depths.")
    reference_depth = max(float(np.percentile(sky_depth, 90)),
                          float(np.percentile(land_depth, 90)))
    far_plane = reference_depth * far_multiplier

    # Keep the original per-Gaussian depth ordering, but compress its spread
    # around a common far plane. Preserving ordering avoids color changes when
    # two SHARP layers overlap at the source viewpoint.
    sky_median = float(np.median(sky_depth))
    target_z = far_plane + depth_compression * (xyz[:, 2] - sky_median)
    target_z[~selected] = xyz[~selected, 2]
    original_z = xyz[:, 2].copy()
    valid = selected & np.isfinite(original_z) & (original_z > 1e-5)
    ratio = np.ones(count, dtype=np.float64)
    ratio[valid] = target_z[valid] / original_z[valid]
    xyz[valid] *= ratio[valid, None]

    # Preserve angular footprint without making each Gaussian's radial depth
    # extent enormous. The ray direction is the projection's null direction.
    if scale_mode == "tangent":
        resize_gaussian_tangent_footprints(
            vertex, np.flatnonzero(valid), xyz, ratio
        )
    elif scale_mode == "all_axes":
        for name in ("scale_0", "scale_1", "scale_2"):
            vertex[name][valid] += np.log(ratio[valid]).astype(vertex[name].dtype)
    vertex["x"][valid] = xyz[valid, 0].astype(vertex["x"].dtype)
    vertex["y"][valid] = xyz[valid, 1].astype(vertex["y"].dtype)
    vertex["z"][valid] = xyz[valid, 2].astype(vertex["z"].dtype)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ply.write(str(output_path))
    return int(mask.sum()), grid_size, far_plane


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-ply", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True,
                        help="Original image used to produce the SHARP PLY.")
    parser.add_argument("--sky-mask", type=Path, required=True,
                        help="Reviewed grayscale mask: white=sky, black=foreground.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--layers", type=int, default=2,
                        help="SHARP Gaussian layers (default model: 2).")
    parser.add_argument("--far-multipliers", type=float, nargs="+", default=[5, 20, 100])
    parser.add_argument("--boundary-guard", type=int, default=3,
                        help="Keep this many Gaussian-grid pixels at mask boundary unmodified.")
    parser.add_argument("--depth-compression", type=float, default=0.01,
                        help="Residual fraction of original sky depth variation (0=flat plane).")
    parser.add_argument("--scale-mode", choices=("tangent", "all_axes", "keep"),
                        default="tangent",
                        help="Tangent-plane scaling preserves screen footprint without excess depth thickness.")
    parser.add_argument("--render", action="store_true",
                        help="Render each variant with the `sharp` executable on PATH.")
    args = parser.parse_args()

    image_size = Image.open(args.image).size
    ply = PlyData.read(args.input_ply)
    size_element = ply["image_size"].data
    ply_size = (int(size_element[0][0]), int(size_element[1][0]))
    if image_size != ply_size:
        raise ValueError(f"Source image size {image_size} != PLY image_size {ply_size}.")
    if args.render and shutil.which("sharp") is None:
        raise RuntimeError("`sharp` is not on PATH; activate the SHARP environment first.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for multiplier in args.far_multipliers:
        if multiplier <= 1:
            raise ValueError("Far multipliers must be greater than 1.")
        label = f"far_{multiplier:g}x"
        variant_dir = args.output_dir / label
        variant_ply = variant_dir / f"{args.input_ply.stem}_{label}.ply"
        pixels, grid, far_plane = edit_ply(
            args.input_ply,
            args.sky_mask,
            variant_ply,
            image_size,
            args.layers,
            multiplier,
            args.boundary_guard,
            args.depth_compression,
            args.scale_mode,
        )
        print(
            f"{label}: grid={grid}x{grid}, adjusted={pixels} sky cells/layer, "
            f"far-plane={far_plane:.3f} scene units"
        )
        if args.render:
            subprocess.run(
                ["sharp", "render", "--input-path", str(variant_ply),
                 "--output-path", str(variant_dir / "render")],
                check=True,
            )


if __name__ == "__main__":
    main()
