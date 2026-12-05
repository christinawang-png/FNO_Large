#!/usr/bin/env python3
"""Visualize Surface Shell FNO predictions from a trained checkpoint."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from implicit_model import ImplicitFNOImageModel
from train_surface_shell_fno import (
    SurfaceShellRenderDataset,
    build_frame_table,
    build_raw_features,
    load_model_state,
    split_indices_by_geometry,
)


def config_value(config, name, default):
    if isinstance(config, dict):
        return config.get(name, default)

    return getattr(config, name, default)


def rgba(image):
    """
    Convert CHW/HWC tensor or NumPy data to clipped CHW RGBA.
    """
    image = torch.as_tensor(image).detach().float().cpu().numpy()
    image = np.squeeze(image)

    if image.ndim != 3:
        raise ValueError(
            f"Expected a 3D RGBA image, got shape {image.shape}."
        )

    if image.shape[-1] == 4:
        image = np.moveaxis(image, -1, 0)

    if image.shape[0] != 4:
        raise ValueError(
            f"Expected four RGBA channels, got shape {image.shape}."
        )

    return np.clip(image, 0.0, 1.0)


def main():
    parser = argparse.ArgumentParser(
        description="Visualize target/prediction pairs from a Surface FNO."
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
        help="Usually checkpoints_surface_shell/best.pt",
    )

    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="val",
    )

    parser.add_argument(
        "--num_samples",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help=(
            "Must match the training split seed to reproduce the same "
            "train/validation/test geometry split."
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
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )

    args = parser.parse_args()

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

    args.output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=False,
    )

    feature_names_from_checkpoint = list(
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

    # --------------------------------------------------------
    # Rebuild exactly the same frame table and feature order.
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

    if list(feature_names) != feature_names_from_checkpoint:
        raise RuntimeError(
            "Feature ordering differs from the checkpoint.\n"
            f"Checkpoint:\n{feature_names_from_checkpoint}\n\n"
            f"Current:\n{list(feature_names)}"
        )

    if raw_features.shape[1] != len(param_mean):
        raise RuntimeError(
            "Feature dimension differs from the checkpoint.\n"
            f"Features now: {raw_features.shape[1]}\n"
            f"Checkpoint mean: {len(param_mean)}"
        )

    # --------------------------------------------------------
    # Reconstruct the geometry-level split.
    # --------------------------------------------------------

    split_indices = split_indices_by_geometry(
        frame_table=frame_table,
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )

    candidate_rows = np.asarray(
        split_indices[args.split],
        dtype=np.int64,
    )

    if len(candidate_rows) == 0:
        raise RuntimeError(
            f"No examples found in split '{args.split}'."
        )

    sample_count = min(
        int(args.num_samples),
        len(candidate_rows),
    )

    rng = np.random.default_rng(args.seed)

    selected_rows = np.sort(
        rng.choice(
            candidate_rows,
            size=sample_count,
            replace=False,
        )
    )

    # --------------------------------------------------------
    # Rebuild dataset/model.
    # --------------------------------------------------------

    image_height = int(
        config_value(config, "height", 32)
    )

    image_width = int(
        config_value(config, "width", 32)
    )

    fno_modes = int(
        config_value(config, "fno_modes", 16)
    )

    dataset = SurfaceShellRenderDataset(
        frame_table=frame_table,
        raw_features=raw_features,
        row_indices=selected_rows,
        param_mean=param_mean,
        param_std=param_std,
        renders_dir=renders_dir,
        alpha_dir=alpha_dir,
        image_height=image_height,
        image_width=image_width,
    )

    device = torch.device(args.device)

    model = ImplicitFNOImageModel(
        latent_dim=len(param_mean),
        image_height=image_height,
        image_width=image_width,
        fno_modes=fno_modes,
    ).to(device)

    load_model_state(model, checkpoint)
    model.eval()

    print("=" * 72)
    print("Surface Shell FNO visualization")
    print("Checkpoint:", args.checkpoint)
    print("Split:", args.split)
    print("Examples:", sample_count)
    print("Device:", device)
    print("Output:", args.output_dir)
    print("=" * 72)

    # --------------------------------------------------------
    # Render comparison panels.
    # --------------------------------------------------------

    for local_index, row_index in enumerate(selected_rows):
        params, target_rgba, geometry_id, sample_id = (
            dataset[local_index]
        )

        with torch.inference_mode():
            prediction_rgba = model(
                params.unsqueeze(0).to(device)
            )

        target_rgba = rgba(target_rgba)
        prediction_rgba = rgba(prediction_rgba)

        target_rgb = target_rgba[:3]
        prediction_rgb = prediction_rgba[:3]

        target_alpha = target_rgba[3]
        prediction_alpha = prediction_rgba[3]

        rgb_abs_error = np.abs(
            target_rgb - prediction_rgb
        )

        alpha_abs_error = np.abs(
            target_alpha - prediction_alpha
        )

        rgb_mae = float(rgb_abs_error.mean())
        alpha_mae = float(alpha_abs_error.mean())

        metadata = frame_table.iloc[int(row_index)]

        fig, axes = plt.subplots(
            2,
            3,
            figsize=(12, 8),
            constrained_layout=True,
        )

        axes[0, 0].imshow(
            np.moveaxis(target_rgb, 0, -1),
            vmin=0.0,
            vmax=1.0,
        )
        axes[0, 0].set_title("Target premultiplied RGB")

        axes[0, 1].imshow(
            np.moveaxis(prediction_rgb, 0, -1),
            vmin=0.0,
            vmax=1.0,
        )
        axes[0, 1].set_title("Prediction premultiplied RGB")

        axes[0, 2].imshow(
            np.moveaxis(rgb_abs_error, 0, -1),
            vmin=0.0,
            vmax=1.0,
        )
        axes[0, 2].set_title(f"RGB abs. error\nMAE={rgb_mae:.5f}")

        axes[1, 0].imshow(
            target_alpha,
            cmap="gray",
            vmin=0.0,
            vmax=1.0,
        )
        axes[1, 0].set_title("Target alpha")

        axes[1, 1].imshow(
            prediction_alpha,
            cmap="gray",
            vmin=0.0,
            vmax=1.0,
        )
        axes[1, 1].set_title("Prediction alpha")

        alpha_error_image = axes[1, 2].imshow(
            alpha_abs_error,
            cmap="magma",
            vmin=0.0,
            vmax=1.0,
        )
        axes[1, 2].set_title(
            f"Alpha abs. error\nMAE={alpha_mae:.5f}"
        )

        fig.colorbar(
            alpha_error_image,
            ax=axes[1, 2],
            fraction=0.046,
            pad=0.04,
        )

        for axis in axes.flat:
            axis.axis("off")

        fig.suptitle(
            " | ".join(
                [
                    f"split={args.split}",
                    f"row={int(row_index)}",
                    f"geometry={int(geometry_id)}",
                    f"sample={int(sample_id)}",
                    f"view={int(metadata['view_idx'])}",
                    f"metallic={float(metadata['metallic']):.3f}",
                    f"roughness={float(metadata['roughness']):.3f}",
                    f"opacity={float(metadata['opacity']):.3f}",
                ]
            ),
            fontsize=10,
        )

        output_path = args.output_dir / (
            f"{args.split}_"
            f"row_{int(row_index):06d}_"
            f"geometry_{int(geometry_id):06d}_"
            f"view_{int(metadata['view_idx']):03d}.png"
        )

        fig.savefig(
            output_path,
            dpi=160,
            facecolor="white",
        )

        plt.close(fig)

        print(
            f"[{local_index + 1}/{sample_count}] "
            f"saved {output_path.name} | "
            f"rgb_mae={rgb_mae:.6f}, "
            f"alpha_mae={alpha_mae:.6f}"
        )

    print("Done.")


if __name__ == "__main__":
    main()