#!/usr/bin/env python3
"""Track the foreground land through a SHARP clip with Meta SAM 2.1 and extract its skyline."""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.ndimage import binary_propagation, median_filter
from sam2.build_sam import build_sam2_video_predictor


def clean_narrow_spikes(lines: np.ndarray) -> tuple[np.ndarray, int]:
    """Remove narrow isolated boundary excursions while preserving broad valleys."""
    lines = lines.astype(np.float32, copy=True)
    cleaned = 0
    for _ in range(2):
        broad = median_filter(lines, size=(1, 41), mode="nearest")
        for fi in range(len(lines)):
            xs = np.flatnonzero(np.abs(lines[fi] - broad[fi]) > 12.0)
            runs: list[list[int]] = []
            for x in xs:
                if not runs or x > runs[-1][-1] + 1:
                    runs.append([int(x)])
                else:
                    runs[-1].append(int(x))
            for run in runs:
                if len(run) <= 20:
                    lines[fi, run] = broad[fi, run]
                    cleaned += len(run)
    return lines, cleaned


def keep_bottom_connected(mask: np.ndarray) -> np.ndarray:
    """Keep the tracked land connected to the bottom edge, dropping stray regions."""
    mask = np.asarray(mask, dtype=bool)
    bottom_seeds = np.zeros_like(mask)
    bottom_seeds[-1] = mask[-1]
    return binary_propagation(bottom_seeds, structure=np.ones((3, 3), dtype=bool), mask=mask)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path(
        "/home/ai2lab/.cache/segment-anything-2/sam2.1_hiera_base_plus.pt"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--seed-mask", type=Path, required=True,
                        help="Reviewed first-frame land mask (white=land, black=sky).")
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"SAM 2 checkpoint not found: {args.checkpoint}")
    reader = imageio.get_reader(str(args.video))
    frames = [np.asarray(frame)[..., :3] for frame in reader]
    reader.close()
    if not frames:
        raise RuntimeError("Video contains no frames")
    h, w = frames[0].shape[:2]
    anchor = 0

    predictor = build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_b+.yaml", str(args.checkpoint), device="cuda"
    )
    with tempfile.TemporaryDirectory(prefix="sam2_stars_frames_") as frame_dir:
        for idx, frame in enumerate(frames):
            Image.fromarray(frame).save(Path(frame_dir) / f"{idx:05d}.jpg", quality=95)
        state = predictor.init_state(frame_dir, offload_video_to_cpu=True)
        seed = Image.open(args.seed_mask).convert("L").resize((w, h), Image.Resampling.NEAREST)
        seed_mask = np.asarray(seed) >= 128
        predictor.add_new_mask(state, frame_idx=anchor, obj_id=1, mask=seed_mask)
        mask_logits: dict[int, np.ndarray] = {}
        directions = (False,) if anchor == 0 else (False, True)
        for reverse in directions:
            for frame_idx, object_ids, masks in predictor.propagate_in_video(
                state, start_frame_idx=anchor, reverse=reverse
            ):
                mask_logits[int(frame_idx)] = masks[0, 0].float().cpu().numpy()
                if frame_idx % 10 == 0:
                    print(f"propagated frame {frame_idx} ({'reverse' if reverse else 'forward'})", flush=True)
        predictor.reset_state(state)

    land_masks: list[np.ndarray] = []
    lines = np.empty((len(frames), w), dtype=np.float32)
    for idx in range(len(frames)):
        if idx not in mask_logits:
            raise RuntimeError(f"SAM 2 did not produce a mask for frame {idx}")
        mask = mask_logits[idx] > 0.0
        land = keep_bottom_connected(mask)
        # The skyline is the first bottom-connected land pixel in each column.
        for x in range(w):
            ys = np.flatnonzero(land[:, x])
            if ys.size == 0:
                lines[idx, x] = lines[idx, x - 1] if x else h * 0.5
            else:
                lines[idx, x] = ys[0]
        land_masks.append(land)

    # Remove temporal flicker, then only suppress narrow SAM boundary excursions.
    lines = median_filter(lines, size=(3, 5), mode="nearest").astype(np.float32)
    lines, cleaned = clean_narrow_spikes(lines)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, lines)

    samples = [0, len(frames) // 2, len(frames) - 1]
    cell_w, cell_h = w, h
    preview = Image.new("RGB", (cell_w * 3, cell_h * 2), (16, 16, 16))
    for order, idx in enumerate(samples):
        frame = Image.fromarray(frames[idx])
        draw = ImageDraw.Draw(frame)
        points_xy = [(x, int(round(y))) for x, y in enumerate(lines[idx])]
        draw.line(points_xy, fill=(0, 255, 60), width=3)
        target = Image.new("RGB", (cell_w, cell_h), (16, 16, 16))
        target.paste(frame, (0, 0))
        preview.paste(target, (order * cell_w, 0))
        overlay = np.zeros((h, w, 3), dtype=np.uint8)
        overlay[land_masks[idx]] = (40, 120, 255)
        blended = (frames[idx].astype(np.float32) * 0.58 + overlay.astype(np.float32) * 0.42).clip(0, 255).astype(np.uint8)
        Image.fromarray(blended).save(args.preview.with_name(f"{args.preview.stem}_mask_{idx:02d}.jpg"), quality=88)
    preview.save(args.preview, quality=90)
    print(f"SAM 2.1 frames={len(frames)} anchor={anchor} cleaned narrow pixels={cleaned}")
    print(f"skyline array: {args.output}")
    print(f"skyline preview: {args.preview}")


if __name__ == "__main__":
    main()
