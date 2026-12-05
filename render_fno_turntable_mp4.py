#!/usr/bin/env python3
"""
Render a turntable MP4 from the current surface-shell FNO.

The script chooses an existing dataset frame and retains its:
    - 8 implicit controls;
    - base color;
    - continuous metallic;
    - roughness;
    - specular;
    - opacity;
    - SH environment coefficients.

It changes only the camera azimuth theta across frames.

The FNO output is premultiplied RGB + alpha. Since the requested background
is black, visible RGB is exactly the predicted premultiplied RGB.

Examples
--------
Choose a random validation geometry/frame:

python render_fno_turntable_mp4.py \
    --dataset_root /orcd/home/002/yuanxiuw/orcd/pool/implicit_surface_dataset \
    --checkpoint ./checkpoints_surface_shell/best.pt \
    --output_mp4 ./turntables/validation_example.mp4 \
    --split val \
    --seed 42 \
    --frames 120 \
    --fps 30 \
    --output_resolution 512

Choose a particular geometry:

python render_fno_turntable_mp4.py \
    --dataset_root /orcd/home/002/yuanxiuw/orcd/pool/implicit_surface_dataset \
    --checkpoint ./checkpoints_surface_shell/best.pt \
    --output_mp4 ./turntables/geometry_001234.mp4 \
    --geometry_id 1234 \
    --frames 180 \
    --fps 30
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F


# ============================================================
# PATH SETUP
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
FNO_ROOT = SCRIPT_DIR.parent

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

if str(FNO_ROOT) not in sys.path:
    sys.path.insert(0, str(FNO_ROOT))


# ============================================================
# PROJECT IMPORTS
# ============================================================

from implicit_model import ImplicitFNOImageModel

from train_surface_shell_fno import (
    build_frame_table,
    build_raw_features,
    load_model_state,
    split_indices_by_geometry,
)


# ============================================================
# HELPERS
# ============================================================

CAMERA_FEATURE_NAMES = (
    "sin_phi",
    "cos_phi",
    "sin_theta",
    "cos_theta",
)


def config_value(config, name, default):
    if isinstance(config, dict):
        return config.get(name, default)

    return getattr(config, name, default)


def select_frame_row(
    frame_table,
    split_indices,
    split_name,
    geometry_id,
    row_index,
    seed,
):
    """
    Return one absolute row index from frame_table.

    Selection priority:
        1. explicit --row_index;
        2. explicit --geometry_id;
        3. random row from requested geometry-level split.
    """
    if row_index is not None:
        row_index = int(row_index)

        if not (0 <= row_index < len(frame_table)):
            raise IndexError(
                f"--row_index={row_index} is outside "
                f"[0, {len(frame_table) - 1}]"
            )

        return row_index

    if geometry_id is not None:
        matches = np.flatnonzero(
            frame_table["geometry_id"]
            .astype(np.int64)
            .to_numpy()
            == int(geometry_id)
        )

        if len(matches) == 0:
            raise KeyError(
                f"No dataset frames found for geometry_id={geometry_id}."
            )

        # Use the first stable metadata row for this geometry.
        return int(matches[0])

    candidates = np.asarray(
        split_indices[split_name],
        dtype=np.int64,
    )

    if len(candidates) == 0:
        raise RuntimeError(
            f"Split '{split_name}' has no frames."
        )

    rng = np.random.default_rng(seed)

    return int(rng.choice(candidates))


def save_png(path, rgb_chw):
    """Save [3,H,W] RGB float data in [0,1]."""
    if torch.is_tensor(rgb_chw):
        rgb_chw = rgb_chw.detach().cpu().numpy()

    rgb_hwc = np.transpose(rgb_chw, (1, 2, 0))

    imageio.imwrite(
        path,
        (
            np.clip(rgb_hwc, 0.0, 1.0)
            * 255.0
            + 0.5
        ).astype(np.uint8),
    )


def save_alpha_png(path, alpha_hw):
    """Save [H,W] alpha as an RGB grayscale PNG."""
    if torch.is_tensor(alpha_hw):
        alpha_hw = alpha_hw.detach().cpu().numpy()

    alpha_rgb = np.repeat(
        alpha_hw[..., None],
        repeats=3,
        axis=2,
    )

    imageio.imwrite(
        path,
        (
            np.clip(alpha_rgb, 0.0, 1.0)
            * 255.0
            + 0.5
        ).astype(np.uint8),
    )


def resize_chw(image_chw, output_resolution):
    """
    Bilinearly resize [C,H,W] to [C,R,R].
    """
    if output_resolution is None:
        return image_chw

    output_resolution = int(output_resolution)

    if (
        image_chw.shape[-2] == output_resolution
        and image_chw.shape[-1] == output_resolution
    ):
        return image_chw

    return F.interpolate(
        image_chw.unsqueeze(0),
        size=(output_resolution, output_resolution),
        mode="bilinear",
        align_corners=False,
    )[0]


def make_turntable_raw_features(
    base_raw_features,
    feature_names,
    phi,
    theta,
):
    """
    Copy selected raw conditioning values and change only camera direction.

    This preserves all selected ground-truth material, geometry, opacity,
    and SH environment values.
    """
    raw = np.asarray(
        base_raw_features,
        dtype=np.float32,
    ).copy()

    feature_index = {
        name: index
        for index, name in enumerate(feature_names)
    }

    missing = [
        name
        for name in CAMERA_FEATURE_NAMES
        if name not in feature_index
    ]

    if missing:
        raise KeyError(
            "Checkpoint/current dataset feature list is missing "
            f"camera features: {missing}"
        )

    raw[feature_index["sin_phi"]] = np.sin(phi)
    raw[feature_index["cos_phi"]] = np.cos(phi)
    raw[feature_index["sin_theta"]] = np.sin(theta)
    raw[feature_index["cos_theta"]] = np.cos(theta)

    return raw


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Render an MP4 turntable using one dataset sample's geometry, "
            "material, and lighting with a frozen surface-shell FNO."
        )
    )

    parser.add_argument(
        "--dataset_root",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="New 46-feature surface-shell FNO checkpoint.",
    )

    parser.add_argument(
        "--output_mp4",
        type=Path,
        required=True,
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        "--geometry_id",
        type=int,
        default=None,
        help=(
            "Use the first metadata frame belonging to this geometry."
        ),
    )

    group.add_argument(
        "--row_index",
        type=int,
        default=None,
        help="Use this absolute row index in the reconstructed frame table.",
    )

    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="val",
        help=(
            "Used only when neither --geometry_id nor --row_index is given."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help=(
            "Must match the training split seed to select from the same "
            "geometry-level split."
        ),
    )

    parser.add_argument(
        "--train_fraction",
        type=float,
        default=0.8,
    )

    parser.add_argument(
        "--val_fraction",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--test_fraction",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--frames",
        type=int,
        default=120,
    )

    parser.add_argument(
        "--fps",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--output_resolution",
        type=int,
        default=512,
        help=(
            "Video resolution. The FNO remains 32x32; this only upsamples "
            "the rendered prediction."
        ),
    )

    parser.add_argument(
        "--phi_degrees",
        type=float,
        default=60.0,
        help=(
            "Fixed polar angle for the turntable. "
            "90 degrees is an equatorial/side orbit."
        ),
    )

    parser.add_argument(
        "--theta_start_degrees",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--turns",
        type=float,
        default=1.0,
        help="Number of complete 360-degree revolutions.",
    )

    parser.add_argument(
        "--save_selected_target",
        action="store_true",
        help=(
            "Save the selected real dataset target RGB and alpha as PNGs "
            "beside the MP4."
        ),
    )

    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )

    return parser.parse_args()


# ============================================================
# MAIN
# ============================================================

def main():
    args = parse_args()

    if args.frames <= 1:
        raise ValueError("--frames must be at least 2.")

    if args.fps <= 0:
        raise ValueError("--fps must be positive.")

    if args.output_resolution <= 0:
        raise ValueError("--output_resolution must be positive.")

    if not args.checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found:\n{args.checkpoint}"
        )

    dataset_root = args.dataset_root.resolve()

    renders_dir = dataset_root / "renders_surface_shell"
    alpha_dir = dataset_root / "alpha_surface_shell"

    geometry_metadata_csv = (
        dataset_root
        / "geometry"
        / "metadata_geometries.csv"
    )

    args.output_mp4.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "Requested CUDA device, but CUDA is unavailable."
        )

    # --------------------------------------------------------
    # Load checkpoint/model.
    # --------------------------------------------------------

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=False,
    )

    checkpoint_feature_names = list(
        checkpoint["feature_names"]
    )

    param_mean = np.asarray(
        checkpoint["param_mean"],
        dtype=np.float32,
    )

    param_std = np.asarray(
        checkpoint["param_std"],
        dtype=np.float32,
    )

    config = checkpoint.get("config", {})

    image_height = int(
        config_value(config, "height", 32)
    )

    image_width = int(
        config_value(config, "width", 32)
    )

    fno_modes = int(
        config_value(config, "fno_modes", 16)
    )

    if len(param_mean) != 46:
        raise RuntimeError(
            "Expected a new 46-feature surface-shell checkpoint, "
            f"received {len(param_mean)} features."
        )

    model = ImplicitFNOImageModel(
        latent_dim=len(param_mean),
        image_height=image_height,
        image_width=image_width,
        fno_modes=fno_modes,
    ).to(device)

    load_model_state(model, checkpoint)
    model.eval()

    # --------------------------------------------------------
    # Rebuild current dataset features.
    # --------------------------------------------------------

    frame_table, ctrl_columns, sh_columns = build_frame_table(
        dataset_root=dataset_root,
        renders_dir=renders_dir,
        alpha_dir=alpha_dir,
        geometry_metadata_csv=geometry_metadata_csv,
    )

    raw_features, feature_names = build_raw_features(
        frame_table=frame_table,
        ctrl_columns=ctrl_columns,
        sh_columns=sh_columns,
    )

    if list(feature_names) != checkpoint_feature_names:
        raise RuntimeError(
            "Current dataset feature ordering differs from checkpoint.\n\n"
            f"Checkpoint:\n{checkpoint_feature_names}\n\n"
            f"Current:\n{list(feature_names)}"
        )

    if raw_features.shape[1] != len(param_mean):
        raise RuntimeError(
            "Feature dimension mismatch:\n"
            f"dataset={raw_features.shape[1]}, "
            f"checkpoint={len(param_mean)}"
        )

    # --------------------------------------------------------
    # Select one real dataset condition.
    # --------------------------------------------------------

    split_indices = split_indices_by_geometry(
        frame_table=frame_table,
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )

    selected_row_index = select_frame_row(
        frame_table=frame_table,
        split_indices=split_indices,
        split_name=args.split,
        geometry_id=args.geometry_id,
        row_index=args.row_index,
        seed=args.seed,
    )

    selected_metadata = frame_table.iloc[
        selected_row_index
    ]

    selected_raw_features = raw_features[
        selected_row_index
    ].copy()

    print("=" * 72)
    print("Surface-shell FNO turntable")
    print("Checkpoint:", args.checkpoint)
    print("Output MP4:", args.output_mp4)
    print("Device:", device)
    print(f"Selected frame-table row: {selected_row_index}")
    print(f"Geometry ID: {int(selected_metadata['geometry_id'])}")
    print(f"Dataset view index: {int(selected_metadata['view_idx'])}")
    print(
        "Material: "
        f"base_rgb=({float(selected_metadata['base_color_r']):.3f}, "
        f"{float(selected_metadata['base_color_g']):.3f}, "
        f"{float(selected_metadata['base_color_b']):.3f}), "
        f"metallic={float(selected_metadata['metallic']):.3f}, "
        f"roughness={float(selected_metadata['roughness']):.3f}, "
        f"opacity={float(selected_metadata['opacity']):.3f}"
    )
    print(
        f"Environment ID: {int(selected_metadata['env_id'])}"
    )
    print(f"Frames: {args.frames}, FPS: {args.fps}")
    print("=" * 72)

    # --------------------------------------------------------
    # Optionally save the actual selected training/validation target.
    # --------------------------------------------------------

    if args.save_selected_target:
        from train_surface_shell_fno import (
            SurfaceShellRenderDataset,
        )

        one_example_dataset = SurfaceShellRenderDataset(
            frame_table=frame_table,
            raw_features=raw_features,
            row_indices=np.asarray(
                [selected_row_index],
                dtype=np.int64,
            ),
            param_mean=param_mean,
            param_std=param_std,
            renders_dir=renders_dir,
            alpha_dir=alpha_dir,
            image_height=image_height,
            image_width=image_width,
        )

        _, selected_target_rgba, _, _ = one_example_dataset[0]

        target_rgb = selected_target_rgba[:3]
        target_alpha = selected_target_rgba[3]

        target_rgb_path = (
            args.output_mp4.parent
            / f"{args.output_mp4.stem}_selected_target_rgb.png"
        )

        target_alpha_path = (
            args.output_mp4.parent
            / f"{args.output_mp4.stem}_selected_target_alpha.png"
        )

        save_png(target_rgb_path, target_rgb)
        save_alpha_png(target_alpha_path, target_alpha)

        print("Saved selected dataset target:", target_rgb_path)

    # --------------------------------------------------------
    # Turntable render.
    # --------------------------------------------------------

    phi = np.deg2rad(float(args.phi_degrees))
    theta_start = np.deg2rad(
        float(args.theta_start_degrees)
    )

    total_theta_span = (
        2.0
        * np.pi
        * float(args.turns)
    )

    metadata_path = (
        args.output_mp4.parent
        / f"{args.output_mp4.stem}_metadata.json"
    )

    turntable_metadata = {
        "checkpoint": str(args.checkpoint),
        "dataset_root": str(dataset_root),
        "selected_row_index": int(selected_row_index),
        "selected_geometry_id": int(
            selected_metadata["geometry_id"]
        ),
        "selected_dataset_view_idx": int(
            selected_metadata["view_idx"]
        ),
        "frames": int(args.frames),
        "fps": int(args.fps),
        "fno_resolution": [image_width, image_height],
        "video_resolution": int(args.output_resolution),
        "phi_degrees": float(args.phi_degrees),
        "theta_start_degrees": float(
            args.theta_start_degrees
        ),
        "turns": float(args.turns),
        "background_rgb": [0.0, 0.0, 0.0],
        "selected_frame_metadata": {
            key: (
                value.item()
                if isinstance(value, np.generic)
                else value
            )
            for key, value in selected_metadata.to_dict().items()
        },
    }

    with open(metadata_path, "w") as file:
        json.dump(
            turntable_metadata,
            file,
            indent=2,
            default=str,
        )

    print("Writing video:", args.output_mp4)

    # imageio uses ffmpeg for MP4 output.
    # macro_block_size=1 avoids automatic resizing/cropping warnings for
    # uncommon output resolutions.
    with imageio.get_writer(
        args.output_mp4,
        fps=int(args.fps),
        codec="libx264",
        quality=8,
        macro_block_size=1,
    ) as writer:
        for frame_index in range(args.frames):
            # Exclude exact duplicate endpoint at 2*pi.
            fraction = float(frame_index) / float(args.frames)

            theta = theta_start + fraction * total_theta_span

            frame_raw_features = make_turntable_raw_features(
                base_raw_features=selected_raw_features,
                feature_names=feature_names,
                phi=phi,
                theta=theta,
            )

            normalized_features = (
                frame_raw_features - param_mean
            ) / np.maximum(param_std, 1e-6)

            params = torch.from_numpy(
                normalized_features.astype(
                    np.float32,
                    copy=False,
                )
            ).unsqueeze(0).to(device)

            with torch.inference_mode():
                predicted_rgba = model(params)[0]

            # Black background:
            #
            # visible_rgb = premultiplied_rgb +
            #               (1 - alpha) * black
            #             = premultiplied_rgb
            visible_rgb = predicted_rgba[:3].clamp(
                0.0,
                1.0,
            )

            visible_rgb = resize_chw(
                visible_rgb,
                args.output_resolution,
            )

            frame_hwc_u8 = (
                visible_rgb
                .permute(1, 2, 0)
                .detach()
                .cpu()
                .numpy()
            )

            frame_hwc_u8 = (
                np.clip(frame_hwc_u8, 0.0, 1.0)
                * 255.0
                + 0.5
            ).astype(np.uint8)

            writer.append_data(frame_hwc_u8)

            if (
                frame_index == 0
                or (frame_index + 1) % 20 == 0
                or frame_index == args.frames - 1
            ):
                print(
                    f"[{frame_index + 1}/{args.frames}] "
                    f"theta={np.rad2deg(theta):.2f} deg"
                )

    print("Saved MP4:", args.output_mp4)
    print("Saved metadata:", metadata_path)
    print("Done.")


if __name__ == "__main__":
    main()