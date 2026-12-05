#!/usr/bin/env python3
"""
Fine-tune a trained surface-shell FNO with a mixed MSE/L1 premultiplied-RGBA
loss.

The fine-tuning objective is:

    total =
        (1 - l1_weight) * weighted_MSE
        + l1_weight * weighted_L1

where both MSE and L1 include foreground alpha weighting, and alpha has an
additional alpha_weight multiplier.

Example:

python finetune_surface_shell_l1.py \
    --dataset_root /orcd/home/002/yuanxiuw/orcd/pool/implicit_surface_dataset \
    --resume_checkpoint ./checkpoints_surface_shell/best.pt \
    --output_dir ./checkpoints_surface_shell_l1_finetune \
    --finetune_epochs 50 \
    --learning_rate 1e-4 \
    --l1_weight 0.75
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from implicit_model import ImplicitFNOImageModel

from train_surface_shell_fno import (
    SurfaceShellRenderDataset,
    build_frame_table,
    build_raw_features,
    load_model_state,
    split_indices_by_geometry,
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# MIXED MSE / L1 LOSS
# ============================================================

def mixed_premultiplied_rgba_loss(
    prediction,
    target,
    alpha_weight=2.0,
    foreground_weight=8.0,
    l1_weight=0.75,
):
    """
    Foreground-weighted mixed MSE/L1 loss for premultiplied RGBA.

    prediction and target:
        [B, 4, H, W]

    target:
        [alpha * R, alpha * G, alpha * B, alpha]

    l1_weight:
        0.0 -> pure weighted MSE
        1.0 -> pure weighted L1
    """
    if not (0.0 <= float(l1_weight) <= 1.0):
        raise ValueError(
            f"l1_weight must lie in [0, 1], got {l1_weight}"
        )

    predicted_rgb = prediction[:, :3]
    predicted_alpha = prediction[:, 3:4]

    target_rgb = target[:, :3]
    target_alpha = target[:, 3:4]

    pixel_weight = (
        1.0
        + float(foreground_weight) * target_alpha
    )

    rgb_mse = (
        pixel_weight
        * (predicted_rgb - target_rgb).square()
    ).mean()

    alpha_mse = (
        pixel_weight
        * (predicted_alpha - target_alpha).square()
    ).mean()

    rgb_l1 = (
        pixel_weight
        * (predicted_rgb - target_rgb).abs()
    ).mean()

    alpha_l1 = (
        pixel_weight
        * (predicted_alpha - target_alpha).abs()
    ).mean()

    mse_loss = rgb_mse + float(alpha_weight) * alpha_mse
    l1_loss = rgb_l1 + float(alpha_weight) * alpha_l1

    total = (
        (1.0 - float(l1_weight)) * mse_loss
        + float(l1_weight) * l1_loss
    )

    return {
        "total": total,
        "rgb": (
            (1.0 - float(l1_weight)) * rgb_mse
            + float(l1_weight) * rgb_l1
        ),
        "alpha": (
            (1.0 - float(l1_weight)) * alpha_mse
            + float(l1_weight) * alpha_l1
        ),
        "mse": mse_loss,
        "l1": l1_loss,
    }


# ============================================================
# TRAIN / EVALUATE
# ============================================================

def run_epoch(
    model,
    loader,
    device,
    optimizer,
    alpha_weight,
    foreground_weight,
    l1_weight,
):
    """
    optimizer=None means validation/test mode.

    AMP is intentionally not used because neuralop FNO spectral convolutions
    contain complex gradients and GradScaler cannot reliably unscale them.
    """
    is_training = optimizer is not None

    if is_training:
        model.train()
    else:
        model.eval()

    total_examples = 0

    total_loss = 0.0
    total_rgb = 0.0
    total_alpha = 0.0
    total_mse = 0.0
    total_l1 = 0.0

    for params, target_rgba, _, _ in loader:
        params = params.to(
            device,
            non_blocking=True,
        )

        target_rgba = target_rgba.to(
            device,
            non_blocking=True,
        )

        batch_size = params.shape[0]

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            prediction = model(params)

            losses = mixed_premultiplied_rgba_loss(
                prediction=prediction,
                target=target_rgba,
                alpha_weight=alpha_weight,
                foreground_weight=foreground_weight,
                l1_weight=l1_weight,
            )

            loss = losses["total"]

            if is_training:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                    error_if_nonfinite=True,
                )

                optimizer.step()

        total_examples += batch_size

        total_loss += float(losses["total"].detach()) * batch_size
        total_rgb += float(losses["rgb"].detach()) * batch_size
        total_alpha += float(losses["alpha"].detach()) * batch_size
        total_mse += float(losses["mse"].detach()) * batch_size
        total_l1 += float(losses["l1"].detach()) * batch_size

    if total_examples == 0:
        raise RuntimeError("Epoch had zero examples.")

    return {
        "loss": total_loss / total_examples,
        "rgb_loss": total_rgb / total_examples,
        "alpha_loss": total_alpha / total_examples,
        "mse_loss": total_mse / total_examples,
        "l1_loss": total_l1 / total_examples,
    }


# ============================================================
# CHECKPOINTING
# ============================================================

def save_checkpoint(
    checkpoint_path,
    model,
    optimizer,
    base_checkpoint_path,
    finetune_epoch,
    best_val_loss,
    feature_names,
    param_mean,
    param_std,
    args,
):
    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        {
            "finetune_epoch": int(finetune_epoch),
            "best_val_loss": float(best_val_loss),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),

            "feature_names": list(feature_names),
            "param_mean": np.asarray(
                param_mean,
                dtype=np.float32,
            ),
            "param_std": np.asarray(
                param_std,
                dtype=np.float32,
            ),

            "base_checkpoint": str(base_checkpoint_path),
            "loss_type": "mixed_mse_l1",
            "finetune_config": vars(args),
        },
        checkpoint_path,
    )


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune a surface-shell FNO using mixed MSE/L1 "
            "premultiplied RGBA loss."
        )
    )

    parser.add_argument(
        "--dataset_root",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--resume_checkpoint",
        type=Path,
        required=True,
        help=(
            "Existing surface-shell checkpoint, normally best.pt."
        ),
    )

    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help=(
            "New checkpoint directory. Do not reuse the original "
            "training directory."
        ),
    )

    parser.add_argument(
        "--finetune_epochs",
        type=int,
        default=50,
        help="Number of additional fine-tuning epochs.",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-5,
    )

    parser.add_argument(
        "--l1_weight",
        type=float,
        default=0.75,
        help=(
            "Fraction of mixed objective that is L1. "
            "0 = pure MSE; 1 = pure L1."
        ),
    )

    parser.add_argument(
        "--alpha_weight",
        type=float,
        default=2.0,
    )

    parser.add_argument(
        "--foreground_weight",
        type=float,
        default=8.0,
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
        "--seed",
        type=int,
        default=42,
        help=(
            "Must match the original training split seed if you want "
            "the exact same train/val/test geometry partitions."
        ),
    )

    parser.add_argument(
        "--save_every",
        type=int,
        default=5,
    )

    return parser.parse_args()


# ============================================================
# MAIN
# ============================================================

def main():
    args = parse_args()

    if args.finetune_epochs <= 0:
        raise ValueError(
            "--finetune_epochs must be positive."
        )

    if not (0.0 <= args.l1_weight <= 1.0):
        raise ValueError(
            "--l1_weight must be in [0, 1]."
        )

    if not args.resume_checkpoint.is_file():
        raise FileNotFoundError(
            f"Resume checkpoint not found:\n"
            f"{args.resume_checkpoint}"
        )

    set_seed(args.seed)

    dataset_root = args.dataset_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    renders_dir = dataset_root / "renders_surface_shell"
    alpha_dir = dataset_root / "alpha_surface_shell"

    geometry_metadata_csv = (
        dataset_root
        / "geometry"
        / "metadata_geometries.csv"
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for this FNO fine-tuning script."
        )

    device = torch.device("cuda")

    print("=" * 72)
    print("Surface-shell FNO mixed MSE/L1 fine-tuning")
    print("Dataset root:", dataset_root)
    print("Base checkpoint:", args.resume_checkpoint)
    print("Output directory:", output_dir)
    print("Device:", torch.cuda.get_device_name(0))
    print(f"Additional epochs: {args.finetune_epochs}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"L1 fraction: {args.l1_weight}")
    print("AMP: disabled for complex FNO gradients")
    print("=" * 72)

    # --------------------------------------------------------
    # Load source checkpoint.
    # --------------------------------------------------------

    source_checkpoint = torch.load(
        args.resume_checkpoint,
        map_location=device,
        weights_only=False,
    )

    source_feature_names = list(
        source_checkpoint["feature_names"]
    )

    # Important:
    # Use the original checkpoint normalization, not newly computed values.
    # This preserves the exact coordinate system expected by pretrained weights.
    param_mean = np.asarray(
        source_checkpoint["param_mean"],
        dtype=np.float32,
    )

    param_std = np.asarray(
        source_checkpoint["param_std"],
        dtype=np.float32,
    )

    source_config = source_checkpoint.get("config", {})

    image_height = int(source_config.get("height", 32))
    image_width = int(source_config.get("width", 32))
    fno_modes = int(source_config.get("fno_modes", 16))

    # --------------------------------------------------------
    # Rebuild dataset frame table and verify feature ordering.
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

    if list(feature_names) != source_feature_names:
        raise RuntimeError(
            "Current dataset feature ordering differs from the source "
            "checkpoint.\n\n"
            f"Checkpoint features:\n{source_feature_names}\n\n"
            f"Current features:\n{list(feature_names)}"
        )

    if raw_features.shape[1] != len(param_mean):
        raise RuntimeError(
            "Current feature dimension differs from the source checkpoint.\n"
            f"Current: {raw_features.shape[1]}\n"
            f"Checkpoint: {len(param_mean)}"
        )

    # --------------------------------------------------------
    # Geometry-level split.
    # --------------------------------------------------------

    split_indices = split_indices_by_geometry(
        frame_table=frame_table,
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )

    # Save a record of the exact split used for this fine-tune run.
    split_info = {
        "seed": args.seed,
        "base_checkpoint": str(args.resume_checkpoint),
        "feature_names": feature_names,
        "num_train_frames": int(len(split_indices["train"])),
        "num_val_frames": int(len(split_indices["val"])),
        "num_test_frames": int(len(split_indices["test"])),
        "train_geometry_ids": sorted(
            frame_table.iloc[
                split_indices["train"]
            ]["geometry_id"]
            .astype(int)
            .unique()
            .tolist()
        ),
        "val_geometry_ids": sorted(
            frame_table.iloc[
                split_indices["val"]
            ]["geometry_id"]
            .astype(int)
            .unique()
            .tolist()
        ),
        "test_geometry_ids": sorted(
            frame_table.iloc[
                split_indices["test"]
            ]["geometry_id"]
            .astype(int)
            .unique()
            .tolist()
        ),
    }

    with open(
        output_dir / "dataset_split_and_features.json",
        "w",
    ) as file:
        json.dump(split_info, file, indent=2)

    np.save(output_dir / "param_mean.npy", param_mean)
    np.save(output_dir / "param_std.npy", param_std)

    # --------------------------------------------------------
    # Datasets / loaders.
    # --------------------------------------------------------

    dataset_kwargs = {
        "frame_table": frame_table,
        "raw_features": raw_features,
        "param_mean": param_mean,
        "param_std": param_std,
        "renders_dir": renders_dir,
        "alpha_dir": alpha_dir,
        "image_height": image_height,
        "image_width": image_width,
    }

    train_dataset = SurfaceShellRenderDataset(
        row_indices=split_indices["train"],
        **dataset_kwargs,
    )

    val_dataset = SurfaceShellRenderDataset(
        row_indices=split_indices["val"],
        **dataset_kwargs,
    )

    test_dataset = SurfaceShellRenderDataset(
        row_indices=split_indices["test"],
        **dataset_kwargs,
    )

    loader_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": True,
    }

    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        **loader_kwargs,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )

    # --------------------------------------------------------
    # Model / fresh optimizer.
    # --------------------------------------------------------

    model = ImplicitFNOImageModel(
        latent_dim=raw_features.shape[1],
        image_height=image_height,
        image_width=image_width,
        fno_modes=fno_modes,
    ).to(device)

    load_model_state(model, source_checkpoint)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print(f"Trainable parameters: {parameter_count:,}")

    # Always start fresh because this is a changed objective.
    best_val_loss = float("inf")
    history = []

    # Save the exact starting state for reproducibility.
    save_checkpoint(
        checkpoint_path=output_dir / "initial_from_base.pt",
        model=model,
        optimizer=optimizer,
        base_checkpoint_path=args.resume_checkpoint,
        finetune_epoch=0,
        best_val_loss=best_val_loss,
        feature_names=feature_names,
        param_mean=param_mean,
        param_std=param_std,
        args=args,
    )

    # --------------------------------------------------------
    # Fine-tune.
    # --------------------------------------------------------

    for finetune_epoch in range(1, args.finetune_epochs + 1):
        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            device=device,
            optimizer=optimizer,
            alpha_weight=args.alpha_weight,
            foreground_weight=args.foreground_weight,
            l1_weight=args.l1_weight,
        )

        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            device=device,
            optimizer=None,
            alpha_weight=args.alpha_weight,
            foreground_weight=args.foreground_weight,
            l1_weight=args.l1_weight,
        )

        print(
            f"finetune {finetune_epoch:03d}/"
            f"{args.finetune_epochs} | "
            f"train={train_metrics['loss']:.7f} "
            f"(rgb={train_metrics['rgb_loss']:.7f}, "
            f"alpha={train_metrics['alpha_loss']:.7f}, "
            f"mse={train_metrics['mse_loss']:.7f}, "
            f"l1={train_metrics['l1_loss']:.7f}) | "
            f"val={val_metrics['loss']:.7f} "
            f"(rgb={val_metrics['rgb_loss']:.7f}, "
            f"alpha={val_metrics['alpha_loss']:.7f}, "
            f"mse={val_metrics['mse_loss']:.7f}, "
            f"l1={val_metrics['l1_loss']:.7f})"
        )

        history.append(
            {
                "finetune_epoch": finetune_epoch,

                "train_loss": train_metrics["loss"],
                "train_rgb_loss": train_metrics["rgb_loss"],
                "train_alpha_loss": train_metrics["alpha_loss"],
                "train_mse_loss": train_metrics["mse_loss"],
                "train_l1_loss": train_metrics["l1_loss"],

                "val_loss": val_metrics["loss"],
                "val_rgb_loss": val_metrics["rgb_loss"],
                "val_alpha_loss": val_metrics["alpha_loss"],
                "val_mse_loss": val_metrics["mse_loss"],
                "val_l1_loss": val_metrics["l1_loss"],
            }
        )

        save_checkpoint(
            checkpoint_path=output_dir / "latest.pt",
            model=model,
            optimizer=optimizer,
            base_checkpoint_path=args.resume_checkpoint,
            finetune_epoch=finetune_epoch,
            best_val_loss=best_val_loss,
            feature_names=feature_names,
            param_mean=param_mean,
            param_std=param_std,
            args=args,
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]

            save_checkpoint(
                checkpoint_path=output_dir / "best.pt",
                model=model,
                optimizer=optimizer,
                base_checkpoint_path=args.resume_checkpoint,
                finetune_epoch=finetune_epoch,
                best_val_loss=best_val_loss,
                feature_names=feature_names,
                param_mean=param_mean,
                param_std=param_std,
                args=args,
            )

            print(
                "  Saved new fine-tuning best checkpoint "
                f"(val={best_val_loss:.7f})."
            )

        if finetune_epoch % args.save_every == 0:
            save_checkpoint(
                checkpoint_path=(
                    output_dir
                    / f"finetune_epoch_{finetune_epoch:03d}.pt"
                ),
                model=model,
                optimizer=optimizer,
                base_checkpoint_path=args.resume_checkpoint,
                finetune_epoch=finetune_epoch,
                best_val_loss=best_val_loss,
                feature_names=feature_names,
                param_mean=param_mean,
                param_std=param_std,
                args=args,
            )

        pd.DataFrame(history).to_csv(
            output_dir / "history.csv",
            index=False,
        )

    # --------------------------------------------------------
    # Final test with best fine-tuned model.
    # --------------------------------------------------------

    best_checkpoint_path = output_dir / "best.pt"

    if best_checkpoint_path.is_file():
        best_checkpoint = torch.load(
            best_checkpoint_path,
            map_location=device,
            weights_only=False,
        )

        load_model_state(model, best_checkpoint)

    test_metrics = run_epoch(
        model=model,
        loader=test_loader,
        device=device,
        optimizer=None,
        alpha_weight=args.alpha_weight,
        foreground_weight=args.foreground_weight,
        l1_weight=args.l1_weight,
    )

    print("=" * 72)
    print("Final held-out geometry test after mixed MSE/L1 fine-tuning")
    print(f"Total loss: {test_metrics['loss']:.8f}")
    print(f"RGB loss:   {test_metrics['rgb_loss']:.8f}")
    print(f"Alpha loss: {test_metrics['alpha_loss']:.8f}")
    print(f"MSE term:   {test_metrics['mse_loss']:.8f}")
    print(f"L1 term:    {test_metrics['l1_loss']:.8f}")
    print(f"Best checkpoint: {best_checkpoint_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()