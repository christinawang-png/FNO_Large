#!/usr/bin/env python
"""
Train a surface-shell-only implicit FNO RGBA renderer.

Expected dataset layout:

implicit_surface_dataset/
├── geometry/
│   └── metadata_geometries.csv
├── renders_surface_shell/
│   ├── images_32x32_<job_id>_shard_0000.npy
│   └── metadata_<job_id>_shard_0000.csv
└── alpha_surface_shell/
    ├── alpha_32x32_<job_id>_shard_0000.npy
    └── metadata_alpha_<job_id>_shard_0000.csv

The model predicts premultiplied RGBA:

    [alpha * R, alpha * G, alpha * B, alpha]

Conditioning order:

    8 control values
    3 outer base-color values
    metallic
    roughness
    specular
    opacity
    sin(phi), cos(phi), sin(theta), cos(theta)
    27 order-2 RGB SH coefficients

Total feature dimension: 46.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from implicit_model import ImplicitFNOImageModel


# ============================================================
# CONSTANTS
# ============================================================

CTRL_RE = re.compile(r"^ctrl_(\d+)_(\d+)_(\d+)$")
SH_RE = re.compile(r"^sh_l(-?\d+)_m(-?\d+)_([rgb])$")

EXPECTED_FEATURE_DIM = 46


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# METADATA / FEATURE HELPERS
# ============================================================

def control_column_sort_key(name):
    match = CTRL_RE.match(name)

    if match is None:
        raise ValueError(f"Invalid control-grid column name: {name}")

    return tuple(int(value) for value in match.groups())


def sh_column_sort_key(name):
    match = SH_RE.match(name)

    if match is None:
        raise ValueError(f"Invalid SH column name: {name}")

    l, m, channel = match.groups()

    return (
        int(l),
        int(m),
        {"r": 0, "g": 1, "b": 2}[channel],
    )


def find_control_columns(df):
    columns = [
        column
        for column in df.columns
        if CTRL_RE.match(column)
    ]

    if len(columns) != 8:
        raise RuntimeError(
            "Expected eight control columns, found:\n"
            f"{columns}"
        )

    return sorted(columns, key=control_column_sort_key)


def find_sh_columns(df):
    columns = [
        column
        for column in df.columns
        if SH_RE.match(column)
    ]

    if len(columns) != 27:
        raise RuntimeError(
            "Expected 27 order-2 RGB SH columns, found "
            f"{len(columns)}:\n{columns}"
        )

    return sorted(columns, key=sh_column_sort_key)


def shard_path_from_id(
    directory,
    prefix,
    shard_id,
    height,
    width,
):
    """
    Convert metadata shard ID such as:

        surface_shell_g0_t0_0

    into a file path such as:

        images_32x32_surface_shell_g0_t0_shard_0000.npy
    """
    shard_id = str(shard_id)

    if "_" not in shard_id:
        raise ValueError(
            f"Unexpected shard ID: '{shard_id}'"
        )

    job_id, local_shard_text = shard_id.rsplit("_", 1)

    try:
        local_shard_index = int(local_shard_text)
    except ValueError as exc:
        raise ValueError(
            f"Cannot parse local shard index from '{shard_id}'"
        ) from exc

    filename = (
        f"{prefix}_{width}x{height}_{job_id}_"
        f"shard_{local_shard_index:04d}.npy"
    )

    return Path(directory) / filename


def load_all_metadata_csvs(directory, pattern):
    """
    Read every per-shard metadata CSV.

    Deliberately ignores files such as metadata_images_all_sharded.csv if
    they happen to exist, because only files matching the shard pattern are
    used.
    """
    directory = Path(directory)
    paths = sorted(directory.glob(pattern))

    if not paths:
        raise FileNotFoundError(
            f"No metadata CSV files found in:\n"
            f"  {directory}\n"
            f"Pattern:\n"
            f"  {pattern}"
        )

    print(
        f"Loading {len(paths):,} metadata CSV files from {directory}"
    )

    tables = [
        pd.read_csv(path, low_memory=False)
        for path in paths
    ]

    return pd.concat(
        tables,
        axis=0,
        ignore_index=True,
    )


def build_frame_table(
    dataset_root,
    renders_dir,
    alpha_dir,
    geometry_metadata_csv,
):
    """
    Join RGB metadata, alpha metadata, and geometry-control metadata.

    Returns a DataFrame with one row per render frame.
    """
    if not geometry_metadata_csv.is_file():
        raise FileNotFoundError(
            f"Geometry metadata not found:\n"
            f"  {geometry_metadata_csv}"
        )

    # The renderer writes:
    #
    # metadata_<job_id>_shard_0000.csv
    #
    # Do not use a broad metadata_*.csv pattern if an aggregate CSV exists.
    df_rgb = load_all_metadata_csvs(
        renders_dir,
        "metadata_*_shard_*.csv",
    )

    df_alpha = load_all_metadata_csvs(
        alpha_dir,
        "metadata_alpha_*_shard_*.csv",
    )

    df_geometry = pd.read_csv(
        geometry_metadata_csv,
        low_memory=False,
    )

    required_rgb = {
        "sample_id",
        "geometry_id",
        "shard_id",
        "idx_in_shard",
        "base_color_r",
        "base_color_g",
        "base_color_b",
        "metallic",
        "roughness",
        "specular",
        "opacity",
        "phi",
        "theta",
    }

    missing_rgb = required_rgb - set(df_rgb.columns)

    if missing_rgb:
        raise KeyError(
            "RGB metadata is missing columns:\n"
            f"{sorted(missing_rgb)}"
        )

    required_alpha = {
        "img_shard_id",
        "idx_in_img_shard",
        "alpha_shard_id",
        "idx_in_alpha_shard",
    }

    missing_alpha = required_alpha - set(df_alpha.columns)

    if missing_alpha:
        raise KeyError(
            "Alpha metadata is missing columns:\n"
            f"{sorted(missing_alpha)}"
        )

    required_geometry = {
        "geometry_id",
        "mesh_path",
    }

    missing_geometry = required_geometry - set(df_geometry.columns)

    if missing_geometry:
        raise KeyError(
            "Geometry metadata is missing columns:\n"
            f"{sorted(missing_geometry)}"
        )

    # --------------------------------------------------------
    # Standardize merge-key dtypes.
    # --------------------------------------------------------

    df_rgb["shard_id"] = df_rgb["shard_id"].astype(str)
    df_rgb["idx_in_shard"] = df_rgb["idx_in_shard"].astype(np.int64)

    df_alpha["img_shard_id"] = (
        df_alpha["img_shard_id"].astype(str)
    )

    df_alpha["idx_in_img_shard"] = (
        df_alpha["idx_in_img_shard"].astype(np.int64)
    )

    df_alpha["alpha_shard_id"] = (
        df_alpha["alpha_shard_id"].astype(str)
    )

    df_alpha["idx_in_alpha_shard"] = (
        df_alpha["idx_in_alpha_shard"].astype(np.int64)
    )

    # Alpha CSV has duplicated scene metadata by design. Retain only location
    # information for joining to RGB metadata.
    alpha_locator_columns = [
        "img_shard_id",
        "idx_in_img_shard",
        "alpha_shard_id",
        "idx_in_alpha_shard",
    ]

    df_alpha_locator = df_alpha[
        alpha_locator_columns
    ].copy()

    frame_table = df_rgb.merge(
        df_alpha_locator,
        how="inner",
        left_on=["shard_id", "idx_in_shard"],
        right_on=["img_shard_id", "idx_in_img_shard"],
        validate="one_to_one",
    )

    if len(frame_table) != len(df_rgb):
        raise RuntimeError(
            "Some RGB frames have no matching alpha record.\n"
            f"RGB rows: {len(df_rgb):,}\n"
            f"Joined rows: {len(frame_table):,}"
        )

    ctrl_columns = find_control_columns(df_geometry)

    geometry_subset = df_geometry[
        ["geometry_id", *ctrl_columns]
    ].copy()

    geometry_subset["geometry_id"] = (
        geometry_subset["geometry_id"].astype(np.int64)
    )

    frame_table["geometry_id"] = (
        frame_table["geometry_id"].astype(np.int64)
    )

    frame_table = frame_table.merge(
        geometry_subset,
        how="inner",
        on="geometry_id",
        validate="many_to_one",
    )

    if frame_table.empty:
        raise RuntimeError(
            "No frames remained after joining geometry metadata."
        )

    sh_columns = find_sh_columns(frame_table)

    numeric_columns = [
        "base_color_r",
        "base_color_g",
        "base_color_b",
        "metallic",
        "roughness",
        "specular",
        "opacity",
        "phi",
        "theta",
        *ctrl_columns,
        *sh_columns,
    ]

    for column in numeric_columns:
        frame_table[column] = pd.to_numeric(
            frame_table[column],
            errors="coerce",
        )

    if frame_table[numeric_columns].isna().any().any():
        bad_columns = frame_table[
            numeric_columns
        ].columns[
            frame_table[numeric_columns].isna().any()
        ].tolist()

        raise RuntimeError(
            "NaN values found in required numerical columns:\n"
            f"{bad_columns}"
        )

    # This script is specifically for the new shell data.
    if "render_mode" in frame_table.columns:
        modes = sorted(
            frame_table["render_mode"].astype(str).unique().tolist()
        )

        print("Available render modes:", modes)

        expected_modes = {"surface", "surface_shell"}

        if not set(modes).issubset(expected_modes):
            raise RuntimeError(
                "Unexpected render modes in the new dataset:\n"
                f"{modes}"
            )

    # Stable row ordering matters for deterministic splitting and debugging.
    frame_table = frame_table.sort_values(
        by=[
            "geometry_id",
            "view_idx",
            "shard_id",
            "idx_in_shard",
        ],
        kind="stable",
    ).reset_index(drop=True)

    print(
        f"Usable frames: {len(frame_table):,}\n"
        f"Unique geometries: "
        f"{frame_table['geometry_id'].nunique():,}"
    )

    return frame_table, ctrl_columns, sh_columns


def build_raw_features(
    frame_table,
    ctrl_columns,
    sh_columns,
):
    """
    Build the 46-dimensional surface-shell FNO feature matrix.

    Feature order:

        controls                         8
        base color                       3
        metallic                         1
        roughness                        1
        specular                         1
        opacity                          1
        sin/cos phi and theta            4
        SH coefficients                  27
                                      -----
                                        46
    """
    feature_blocks = []
    feature_names = []

    feature_blocks.append(
        frame_table[ctrl_columns].to_numpy(
            dtype=np.float32,
            copy=True,
        )
    )
    feature_names.extend(ctrl_columns)

    color_columns = [
        "base_color_r",
        "base_color_g",
        "base_color_b",
    ]

    feature_blocks.append(
        frame_table[color_columns].to_numpy(
            dtype=np.float32,
            copy=True,
        )
    )
    feature_names.extend(color_columns)

    material_columns = [
        "metallic",
        "roughness",
        "specular",
        "opacity",
    ]

    feature_blocks.append(
        frame_table[material_columns].to_numpy(
            dtype=np.float32,
            copy=True,
        )
    )
    feature_names.extend(material_columns)

    phi = frame_table["phi"].to_numpy(
        dtype=np.float32,
        copy=True,
    )

    theta = frame_table["theta"].to_numpy(
        dtype=np.float32,
        copy=True,
    )

    camera_features = np.stack(
        [
            np.sin(phi),
            np.cos(phi),
            np.sin(theta),
            np.cos(theta),
        ],
        axis=1,
    ).astype(np.float32)

    feature_blocks.append(camera_features)

    feature_names.extend(
        [
            "sin_phi",
            "cos_phi",
            "sin_theta",
            "cos_theta",
        ]
    )

    feature_blocks.append(
        frame_table[sh_columns].to_numpy(
            dtype=np.float32,
            copy=True,
        )
    )
    feature_names.extend(sh_columns)

    raw_features = np.concatenate(
        feature_blocks,
        axis=1,
    ).astype(np.float32, copy=False)

    if raw_features.shape[1] != EXPECTED_FEATURE_DIM:
        raise RuntimeError(
            f"Expected {EXPECTED_FEATURE_DIM} features, got "
            f"{raw_features.shape[1]}.\n"
            f"Feature names:\n{feature_names}"
        )

    if not np.all(np.isfinite(raw_features)):
        raise RuntimeError("Raw feature matrix contains NaN or Inf.")

    return raw_features, feature_names


# ============================================================
# GEOMETRY-LEVEL SPLITTING
# ============================================================

def split_indices_by_geometry(
    frame_table,
    train_fraction,
    val_fraction,
    test_fraction,
    seed,
):
    total_fraction = (
        float(train_fraction)
        + float(val_fraction)
        + float(test_fraction)
    )

    if not np.isclose(total_fraction, 1.0):
        raise ValueError(
            "train_fraction + val_fraction + test_fraction must equal 1.0"
        )

    geometry_ids = np.sort(
        frame_table["geometry_id"]
        .astype(np.int64)
        .unique()
    )

    if len(geometry_ids) < 3:
        raise RuntimeError(
            "Need at least three geometries for train/val/test."
        )

    rng = np.random.default_rng(seed)

    shuffled = geometry_ids.copy()
    rng.shuffle(shuffled)

    num_geometries = len(shuffled)

    num_train = int(round(train_fraction * num_geometries))
    num_val = int(round(val_fraction * num_geometries))

    num_train = max(
        1,
        min(num_train, num_geometries - 2),
    )

    num_val = max(
        1,
        min(num_val, num_geometries - num_train - 1),
    )

    train_geometries = set(shuffled[:num_train].tolist())

    val_geometries = set(
        shuffled[num_train:num_train + num_val].tolist()
    )

    test_geometries = set(
        shuffled[num_train + num_val:].tolist()
    )

    all_geometry_ids = frame_table[
        "geometry_id"
    ].to_numpy(dtype=np.int64)

    split_indices = {
        "train": np.flatnonzero(
            np.isin(all_geometry_ids, list(train_geometries))
        ).astype(np.int64),
        "val": np.flatnonzero(
            np.isin(all_geometry_ids, list(val_geometries))
        ).astype(np.int64),
        "test": np.flatnonzero(
            np.isin(all_geometry_ids, list(test_geometries))
        ).astype(np.int64),
    }

    print("Geometry-level split:")

    for name in ["train", "val", "test"]:
        geometry_count = len(
            frame_table.iloc[
                split_indices[name]
            ]["geometry_id"].unique()
        )

        print(
            f"  {name:5s}: "
            f"{geometry_count:6,} geometries, "
            f"{len(split_indices[name]):8,} frames"
        )

    return split_indices


def training_feature_statistics(raw_features, train_indices):
    train_features = raw_features[train_indices]

    mean = train_features.mean(axis=0).astype(np.float32)
    std = train_features.std(axis=0).astype(np.float32)

    # Constant features normalize to zero.
    std[std < 1e-6] = 1.0

    return mean, std


# ============================================================
# MEMORY-MAPPED DATASET
# ============================================================

class SurfaceShellRenderDataset(Dataset):
    """
    Memory-mapped RGB/alpha shard dataset.

    Returns:

        params:      [46]
        target_rgba: [4,H,W], premultiplied
        geometry_id: scalar long tensor
        sample_id:   scalar long tensor
    """

    def __init__(
        self,
        frame_table,
        raw_features,
        row_indices,
        param_mean,
        param_std,
        renders_dir,
        alpha_dir,
        image_height,
        image_width,
    ):
        self.frame_table = frame_table
        self.raw_features = raw_features

        self.row_indices = np.asarray(
            row_indices,
            dtype=np.int64,
        )

        self.param_mean = np.asarray(
            param_mean,
            dtype=np.float32,
        )

        self.param_std = np.asarray(
            param_std,
            dtype=np.float32,
        )

        self.renders_dir = Path(renders_dir)
        self.alpha_dir = Path(alpha_dir)

        self.image_height = int(image_height)
        self.image_width = int(image_width)

        self.shard_ids = (
            frame_table["shard_id"].astype(str).to_numpy()
        )

        self.idx_in_shard = frame_table[
            "idx_in_shard"
        ].to_numpy(dtype=np.int64)

        self.alpha_shard_ids = (
            frame_table["alpha_shard_id"].astype(str).to_numpy()
        )

        self.idx_in_alpha_shard = frame_table[
            "idx_in_alpha_shard"
        ].to_numpy(dtype=np.int64)

        self.geometry_ids = frame_table[
            "geometry_id"
        ].to_numpy(dtype=np.int64)

        self.sample_ids = frame_table[
            "sample_id"
        ].to_numpy(dtype=np.int64)

        # Each DataLoader worker owns its own memmap cache.
        self._rgb_shards = {}
        self._alpha_shards = {}

    def __getstate__(self):
        state = self.__dict__.copy()

        state["_rgb_shards"] = {}
        state["_alpha_shards"] = {}

        return state

    def __len__(self):
        return len(self.row_indices)

    def _get_rgb_shard(self, shard_id):
        if shard_id not in self._rgb_shards:
            path = shard_path_from_id(
                directory=self.renders_dir,
                prefix="images",
                shard_id=shard_id,
                height=self.image_height,
                width=self.image_width,
            )

            if not path.is_file():
                raise FileNotFoundError(
                    f"RGB shard not found:\n{path}"
                )

            self._rgb_shards[shard_id] = np.load(
                path,
                mmap_mode="r",
            )

        return self._rgb_shards[shard_id]

    def _get_alpha_shard(self, shard_id):
        if shard_id not in self._alpha_shards:
            path = shard_path_from_id(
                directory=self.alpha_dir,
                prefix="alpha",
                shard_id=shard_id,
                height=self.image_height,
                width=self.image_width,
            )

            if not path.is_file():
                raise FileNotFoundError(
                    f"Alpha shard not found:\n{path}"
                )

            self._alpha_shards[shard_id] = np.load(
                path,
                mmap_mode="r",
            )

        return self._alpha_shards[shard_id]

    def __getitem__(self, index):
        row_index = int(self.row_indices[index])

        rgb_shard = self._get_rgb_shard(
            self.shard_ids[row_index]
        )

        alpha_shard = self._get_alpha_shard(
            self.alpha_shard_ids[row_index]
        )

        rgb = np.asarray(
            rgb_shard[self.idx_in_shard[row_index]],
            dtype=np.float32,
        )

        alpha = np.asarray(
            alpha_shard[
                self.idx_in_alpha_shard[row_index]
            ],
            dtype=np.float32,
        )

        expected_rgb_shape = (
            3,
            self.image_height,
            self.image_width,
        )

        expected_alpha_shape = (
            self.image_height,
            self.image_width,
        )

        if rgb.shape != expected_rgb_shape:
            raise RuntimeError(
                f"Unexpected RGB shape {rgb.shape}; "
                f"expected {expected_rgb_shape}."
            )

        if alpha.shape != expected_alpha_shape:
            raise RuntimeError(
                f"Unexpected alpha shape {alpha.shape}; "
                f"expected {expected_alpha_shape}."
            )

        rgb = np.clip(rgb, 0.0, 1.0)
        alpha = np.clip(alpha, 0.0, 1.0)

        alpha_channel = alpha[None, :, :]
        premultiplied_rgb = rgb * alpha_channel

        target_rgba = np.concatenate(
            [
                premultiplied_rgb,
                alpha_channel,
            ],
            axis=0,
        ).astype(np.float32)

        params = (
            self.raw_features[row_index] - self.param_mean
        ) / self.param_std

        return (
            torch.from_numpy(
                params.astype(np.float32, copy=False)
            ),
            torch.from_numpy(target_rgba),
            torch.tensor(
                self.geometry_ids[row_index],
                dtype=torch.long,
            ),
            torch.tensor(
                self.sample_ids[row_index],
                dtype=torch.long,
            ),
        )


# ============================================================
# LOSS
# ============================================================

def premultiplied_rgba_loss(
    prediction,
    target,
    alpha_weight,
    foreground_weight,
):
    predicted_rgb = prediction[:, :3]
    predicted_alpha = prediction[:, 3:4]

    target_rgb = target[:, :3]
    target_alpha = target[:, 3:4]

    pixel_weight = (
        1.0
        + float(foreground_weight) * target_alpha
    )

    rgb_loss = (
        pixel_weight
        * (predicted_rgb - target_rgb).square()
    ).mean()

    alpha_loss = (
        pixel_weight
        * (predicted_alpha - target_alpha).square()
    ).mean()

    total_loss = (
        rgb_loss
        + float(alpha_weight) * alpha_loss
    )

    return {
        "total": total_loss,
        "rgb": rgb_loss,
        "alpha": alpha_loss,
    }


# ============================================================
# TRAINING / EVALUATION
# ============================================================

def run_epoch(
    model,
    loader,
    device,
    optimizer,
    scaler,
    use_amp,
    alpha_weight,
    foreground_weight,
):
    is_training = optimizer is not None

    if is_training:
        model.train()
    else:
        model.eval()

    total_examples = 0
    total_loss = 0.0
    total_rgb_loss = 0.0
    total_alpha_loss = 0.0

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
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp,
            ):
                prediction = model(params)

                losses = premultiplied_rgba_loss(
                    prediction=prediction,
                    target=target_rgba,
                    alpha_weight=alpha_weight,
                    foreground_weight=foreground_weight,
                )

                loss = losses["total"]

            if is_training:
                scaler.scale(loss).backward()

                # Important: unscale before clipping AMP gradients.
                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                )

                scaler.step(optimizer)
                scaler.update()

        total_examples += batch_size
        total_loss += (
            float(losses["total"].detach())
            * batch_size
        )

        total_rgb_loss += (
            float(losses["rgb"].detach())
            * batch_size
        )

        total_alpha_loss += (
            float(losses["alpha"].detach())
            * batch_size
        )

    if total_examples == 0:
        raise RuntimeError("Epoch received zero examples.")

    return {
        "loss": total_loss / total_examples,
        "rgb_loss": total_rgb_loss / total_examples,
        "alpha_loss": total_alpha_loss / total_examples,
    }


# ============================================================
# CHECKPOINTS
# ============================================================

def save_checkpoint(
    checkpoint_path,
    model,
    optimizer,
    epoch,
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
            "epoch": int(epoch),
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
            "config": vars(args),
        },
        checkpoint_path,
    )


def load_model_state(model, checkpoint):
    state = dict(checkpoint["model_state"])
    state.pop("_metadata", None)

    model.load_state_dict(state, strict=True)


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Train a surface-shell-only implicit FNO RGBA renderer."
        )
    )

    parser.add_argument(
        "--dataset_root",
        type=Path,
        default=Path(
            "/orcd/home/002/yuanxiuw/orcd/pool/"
            "implicit_surface_dataset_noncentered"
        ),
    )

    parser.add_argument(
        "--checkpoint_dir",
        type=Path,
        default=Path("/orcd/home/002/yuanxiuw/orcd/pool/checkpoints_surface_shell_noncentered"),
    )

    parser.add_argument("--height", type=int, default=32)
    parser.add_argument("--width", type=int, default=32)

    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=8)

    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-3,
    )

    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-5,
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

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--fno_modes",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--save_every",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--reset_optimizer",
        action="store_true",
    )

    parser.add_argument(
        "--no_amp",
        action="store_true",
    )

    return parser.parse_args()


# ============================================================
# MAIN
# ============================================================

def main():
    args = parse_args()
    set_seed(args.seed)

    dataset_root = args.dataset_root.resolve()

    geometry_dir = dataset_root / "geometry"
    renders_dir = dataset_root / "renders_surface_shell"
    alpha_dir = dataset_root / "alpha_surface_shell"

    geometry_metadata_csv = (
        geometry_dir / "metadata_geometries.csv"
    )

    checkpoint_dir = args.checkpoint_dir.resolve()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    use_amp = (
        device.type == "cuda"
        and not args.no_amp
    )

    print("=" * 72)
    print("Surface-shell implicit FNO training")
    print(f"Dataset root: {dataset_root}")
    print(f"Checkpoint dir: {checkpoint_dir}")
    print(f"Device: {device}")
    print(f"Mixed precision: {use_amp}")
    print(f"Resolution: {args.width}x{args.height}")
    print(f"Batch size: {args.batch_size}")
    print("=" * 72)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        torch.backends.cudnn.benchmark = True

    # --------------------------------------------------------
    # Build frame table and conditioning.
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

    split_indices = split_indices_by_geometry(
        frame_table=frame_table,
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )

    param_mean, param_std = training_feature_statistics(
        raw_features=raw_features,
        train_indices=split_indices["train"],
    )

    if len(feature_names) != EXPECTED_FEATURE_DIM:
        raise RuntimeError(
            f"Expected {EXPECTED_FEATURE_DIM} named features, got "
            f"{len(feature_names)}."
        )

    print(f"Feature dimension: {len(feature_names)}")

    for index, name in enumerate(feature_names):
        print(f"  [{index:02d}] {name}")

    # Save exact split membership and feature layout.
    split_info = {
        "seed": args.seed,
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
        checkpoint_dir / "dataset_split_and_features.json",
        "w",
    ) as file:
        json.dump(split_info, file, indent=2)

    np.save(
        checkpoint_dir / "param_mean.npy",
        param_mean,
    )

    np.save(
        checkpoint_dir / "param_std.npy",
        param_std,
    )

    # --------------------------------------------------------
    # Dataset / loaders.
    # --------------------------------------------------------

    dataset_kwargs = {
        "frame_table": frame_table,
        "raw_features": raw_features,
        "param_mean": param_mean,
        "param_std": param_std,
        "renders_dir": renders_dir,
        "alpha_dir": alpha_dir,
        "image_height": args.height,
        "image_width": args.width,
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
        "pin_memory": device.type == "cuda",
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
    # Model / optimizer.
    # --------------------------------------------------------

    model = ImplicitFNOImageModel(
        latent_dim=raw_features.shape[1],
        image_height=args.height,
        image_width=args.width,
        fno_modes=args.fno_modes,
    ).to(device)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print(f"Trainable parameters: {parameter_count:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp,
    )

    start_epoch = 0
    best_val_loss = float("inf")

    # --------------------------------------------------------
    # Optional resume.
    # --------------------------------------------------------

    if args.resume is not None:
        if not args.resume.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found:\n{args.resume}"
            )

        checkpoint = torch.load(
            args.resume,
            map_location=device,
            weights_only=False,
        )

        checkpoint_features = checkpoint.get("feature_names")

        if checkpoint_features != feature_names:
            raise RuntimeError(
                "Checkpoint feature layout is incompatible with this "
                "surface-shell dataset."
            )

        load_model_state(model, checkpoint)

        if (
            "optimizer_state" in checkpoint
            and not args.reset_optimizer
        ):
            optimizer.load_state_dict(
                checkpoint["optimizer_state"]
            )
        else:
            print("Using fresh optimizer.")

        start_epoch = int(checkpoint.get("epoch", 0))
        best_val_loss = float(
            checkpoint.get(
                "best_val_loss",
                float("inf"),
            )
        )

        print(
            f"Resumed from {args.resume}; "
            f"starting epoch {start_epoch + 1}."
        )

    # --------------------------------------------------------
    # Training.
    # --------------------------------------------------------

    history = []

    for epoch in range(start_epoch, args.epochs):
        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            device=device,
            optimizer=optimizer,
            scaler=scaler,
            use_amp=use_amp,
            alpha_weight=args.alpha_weight,
            foreground_weight=args.foreground_weight,
        )

        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            device=device,
            optimizer=None,
            scaler=scaler,
            use_amp=use_amp,
            alpha_weight=args.alpha_weight,
            foreground_weight=args.foreground_weight,
        )

        epoch_number = epoch + 1

        print(
            f"epoch {epoch_number:03d}/{args.epochs} | "
            f"train={train_metrics['loss']:.7f} "
            f"(rgb={train_metrics['rgb_loss']:.7f}, "
            f"alpha={train_metrics['alpha_loss']:.7f}) | "
            f"val={val_metrics['loss']:.7f} "
            f"(rgb={val_metrics['rgb_loss']:.7f}, "
            f"alpha={val_metrics['alpha_loss']:.7f})"
        )

        history.append(
            {
                "epoch": epoch_number,
                "train_loss": train_metrics["loss"],
                "train_rgb_loss": train_metrics["rgb_loss"],
                "train_alpha_loss": train_metrics["alpha_loss"],
                "val_loss": val_metrics["loss"],
                "val_rgb_loss": val_metrics["rgb_loss"],
                "val_alpha_loss": val_metrics["alpha_loss"],
            }
        )

        save_checkpoint(
            checkpoint_path=checkpoint_dir / "latest.pt",
            model=model,
            optimizer=optimizer,
            epoch=epoch_number,
            best_val_loss=best_val_loss,
            feature_names=feature_names,
            param_mean=param_mean,
            param_std=param_std,
            args=args,
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]

            save_checkpoint(
                checkpoint_path=checkpoint_dir / "best.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch_number,
                best_val_loss=best_val_loss,
                feature_names=feature_names,
                param_mean=param_mean,
                param_std=param_std,
                args=args,
            )

            print(
                f"  Saved best checkpoint: "
                f"{best_val_loss:.7f}"
            )

        if epoch_number % args.save_every == 0:
            save_checkpoint(
                checkpoint_path=(
                    checkpoint_dir
                    / f"epoch_{epoch_number:03d}.pt"
                ),
                model=model,
                optimizer=optimizer,
                epoch=epoch_number,
                best_val_loss=best_val_loss,
                feature_names=feature_names,
                param_mean=param_mean,
                param_std=param_std,
                args=args,
            )

        pd.DataFrame(history).to_csv(
            checkpoint_dir / "history.csv",
            index=False,
        )

    # --------------------------------------------------------
    # Final held-out geometry test.
    # --------------------------------------------------------

    best_path = checkpoint_dir / "best.pt"

    if best_path.is_file():
        checkpoint = torch.load(
            best_path,
            map_location=device,
            weights_only=False,
        )

        load_model_state(model, checkpoint)

    test_metrics = run_epoch(
        model=model,
        loader=test_loader,
        device=device,
        optimizer=None,
        scaler=scaler,
        use_amp=use_amp,
        alpha_weight=args.alpha_weight,
        foreground_weight=args.foreground_weight,
    )

    print("=" * 72)
    print("Final held-out geometry test metrics")
    print(f"Total loss: {test_metrics['loss']:.8f}")
    print(f"RGB loss:   {test_metrics['rgb_loss']:.8f}")
    print(f"Alpha loss: {test_metrics['alpha_loss']:.8f}")
    print(f"Best checkpoint: {best_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()