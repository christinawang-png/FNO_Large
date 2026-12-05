#!/usr/bin/env python
from pathlib import Path

import numpy as np
import pandas as pd
import imageio.v2 as imageio


# ------------------------------------------------------------
# CHANGE THESE PATHS
# ------------------------------------------------------------

RENDER_DIR = Path(
    "/orcd/home/002/yuanxiuw/orcd/pool/"
    "implicit_surface_dataset/renders_surface_shell"
)

ALPHA_DIR = Path(
    "/orcd/home/002/yuanxiuw/orcd/pool/"
    "implicit_surface_dataset/alpha_surface_shell"
)

# Use the shard names produced by your test job.
JOB_ID = "shell_test"
LOCAL_SHARD_INDEX = 0

# Indices within this shard to inspect.
INDICES_TO_SAVE = [0, 1, 2, 3, 4, 5, 10, 20]

OUTPUT_DIR = Path("./inspect_shell_test_shard")


def save_rgb(path, image_chw):
    """Save float RGB image [3,H,W] in [0,1] as PNG."""
    image_hwc = np.transpose(image_chw, (1, 2, 0))

    imageio.imwrite(
        path,
        (
            np.clip(image_hwc, 0.0, 1.0) * 255.0 + 0.5
        ).astype(np.uint8),
    )


def save_alpha(path, alpha_hw):
    """Save float alpha [H,W] in [0,1] as grayscale RGB PNG."""
    alpha_rgb = np.repeat(
        alpha_hw[..., None],
        repeats=3,
        axis=2,
    )

    imageio.imwrite(
        path,
        (
            np.clip(alpha_rgb, 0.0, 1.0) * 255.0 + 0.5
        ).astype(np.uint8),
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    shard_tag = f"{JOB_ID}_shard_{LOCAL_SHARD_INDEX:04d}"

    rgb_path = RENDER_DIR / f"images_32x32_{shard_tag}.npy"
    alpha_path = ALPHA_DIR / f"alpha_32x32_{shard_tag}.npy"

    metadata_path = RENDER_DIR / f"metadata_{shard_tag}.csv"

    if not rgb_path.is_file():
        raise FileNotFoundError(f"RGB shard not found:\n{rgb_path}")

    if not alpha_path.is_file():
        raise FileNotFoundError(f"Alpha shard not found:\n{alpha_path}")

    rgb_shard = np.load(rgb_path, mmap_mode="r")
    alpha_shard = np.load(alpha_path, mmap_mode="r")

    print("RGB shard:", rgb_path)
    print("RGB shape:", rgb_shard.shape)
    print("Alpha shard:", alpha_path)
    print("Alpha shape:", alpha_shard.shape)

    if metadata_path.is_file():
        metadata = pd.read_csv(metadata_path)
        print("\nMetadata rows:", len(metadata))
        print(metadata.head())
    else:
        metadata = None
        print("\n[WARN] Metadata CSV not found:", metadata_path)

    for index in INDICES_TO_SAVE:
        if not (0 <= index < rgb_shard.shape[0]):
            print(
                f"[SKIP] index={index}: outside shard range "
                f"[0, {rgb_shard.shape[0] - 1}]"
            )
            continue

        rgb = np.asarray(rgb_shard[index], dtype=np.float32)
        alpha = np.asarray(alpha_shard[index], dtype=np.float32)

        prefix = f"idx_{index:04d}"

        save_rgb(
            OUTPUT_DIR / f"{prefix}_rgb.png",
            rgb,
        )

        save_alpha(
            OUTPUT_DIR / f"{prefix}_alpha.png",
            alpha,
        )

        # The RGB shard stores straight RGB. This preview shows RGB
        # composited over black using the separately stored alpha.
        visible_rgb = rgb * alpha[None, :, :]

        save_rgb(
            OUTPUT_DIR / f"{prefix}_over_black.png",
            visible_rgb,
        )

        if metadata is not None and index < len(metadata):
            row = metadata.iloc[index]

            print(
                f"\nindex={index}: "
                f"geometry_id={row['geometry_id']}, "
                f"view_idx={row['view_idx']}, "
                f"metallic={row['metallic']:.3f}, "
                f"roughness={row['roughness']:.3f}, "
                f"opacity={row['opacity']:.3f}, "
                f"env_id={row['env_id']}"
            )

    print("\nSaved previews to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()