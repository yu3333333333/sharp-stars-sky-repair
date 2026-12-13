#!/usr/bin/env python3
"""Composite a clean generated sky at infinity using SHARP camera rotations.

Translation is deliberately ignored for the sky. Per-frame camera orientation
reprojects the full sky plate with a rotation homography; SAM-derived per-frame
skyline masks keep SHARP's foreground mountains in front.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--background", type=Path, required=True,
                        help="Full generated clean-sky image, used as the entire infinity background.")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--skylines", type=Path, required=True,
                        help="SAM skyline array [frames,width], with y coordinates in video pixels.")
    parser.add_argument("--camera", type=Path, required=True,
                        help="SHARP camera rotations and base intrinsics exported from its PLY trajectory.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--feather", type=float, default=3.0,
                        help="Blend width in pixels, sky-side only, so SHARP land pixels stay intact.")
    parser.add_argument("--pad-x", type=float, default=0.18)
    parser.add_argument("--pad-y", type=float, default=0.08)
    args = parser.parse_args()

    cam = json.loads(args.camera.read_text())
    rotations = np.asarray(cam["rotations_world_to_camera"], dtype=np.float64)
    R0 = rotations[0]
    K_base = np.asarray(cam["K"], dtype=np.float64)
    base_w, base_h = map(int, cam["resolution_px"])
    horizons = np.load(args.skylines).astype(np.float32)

    reader = imageio.get_reader(str(args.video))
    fps = float(reader.get_meta_data().get("fps", 30.0))
    first = np.asarray(reader.get_data(0))[..., :3]
    height, width = first.shape[:2]
    if horizons.shape != (len(rotations), width):
        raise ValueError(f"Skyline array {horizons.shape}, expected {(len(rotations), width)}")
    if len(rotations) != int(reader.count_frames()):
        raise ValueError(f"Camera path has {len(rotations)} frames, video has {reader.count_frames()}")

    # SHARP's VideoWriter pads/resizes odd metadata dimensions to macroblock
    # dimensions. Scale intrinsics by the same decoded video-size ratio.
    scale = np.diag([width / base_w, height / base_h, 1.0])
    K = scale @ K_base
    K_inv = np.linalg.inv(K)
    plate = np.asarray(Image.open(args.background).convert("RGB"))
    plate = cv2.resize(plate, (width, height), interpolation=cv2.INTER_CUBIC)
    pad_x, pad_y = round(width * args.pad_x), round(height * args.pad_y)
    padded = cv2.copyMakeBorder(plate, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REFLECT_101)
    pad_to_source = np.array([[1.0, 0.0, -pad_x], [0.0, 1.0, -pad_y], [0.0, 0.0, 1.0]])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.comparison.parent.mkdir(parents=True, exist_ok=True)
    args.samples.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(args.output), fps=fps, codec="libx264", quality=8)
    compare_writer = imageio.get_writer(str(args.comparison), fps=fps, codec="libx264", quality=8)
    yy = np.arange(height, dtype=np.float32)[:, None]
    samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    rotations_degrees: list[float] = []
    try:
        for i, raw in enumerate(reader):
            frame = np.asarray(raw)[..., :3]
            R_rel = rotations[i] @ R0.T
            H = K @ R_rel @ K_inv
            H_padded = H @ pad_to_source
            rotated = cv2.warpPerspective(
                padded, H_padded, (width, height), flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REFLECT_101,
            )

            skyline = horizons[i]
            if skyline.size != width:
                skyline = cv2.resize(skyline[None, :], (width, 1), interpolation=cv2.INTER_LINEAR).ravel()
            if args.feather > 0:
                alpha = np.clip((skyline[None, :] - yy) / args.feather, 0.0, 1.0)[..., None]
            else:
                alpha = (yy < skyline[None, :])[..., None].astype(np.float32)
            corrected = frame.astype(np.float32) * (1.0 - alpha) + rotated.astype(np.float32) * alpha
            corrected = np.clip(corrected, 0, 255).astype(np.uint8)
            writer.append_data(corrected)
            compare_writer.append_data(np.concatenate((frame, corrected), axis=1))

            rotations_degrees.append(float(np.degrees(np.arctan2(R_rel[0, 2], R_rel[0, 0]))))
            if i in (0, 15, 30, 45):
                boundary = frame.copy()
                points = np.stack((np.arange(width), np.clip(np.rint(skyline), 0, height - 1)), axis=-1).astype(np.int32)
                cv2.polylines(boundary, [points.reshape(-1, 1, 2)], False, (0, 255, 40), 3)
                samples.append((frame, corrected, boundary))
            if i % 15 == 0:
                print(f"composited frame {i}, SHARP relative yaw {rotations_degrees[-1]:+.2f} deg", flush=True)
    finally:
        reader.close()
        writer.close()
        compare_writer.close()

    if samples:
        montage = np.concatenate([
            np.concatenate(row, axis=1) for row in samples
        ], axis=0)
        Image.fromarray(montage).save(args.samples, quality=92)
    print(f"wrote infinity-sky video: {args.output}")
    print(f"wrote comparison video: {args.comparison}")
    print(f"wrote sample montage: {args.samples}")
    print(f"relative camera yaw range: {min(rotations_degrees):+.2f} .. {max(rotations_degrees):+.2f} deg")


if __name__ == "__main__":
    main()
