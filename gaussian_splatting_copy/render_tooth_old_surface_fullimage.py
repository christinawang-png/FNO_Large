#!/usr/bin/env python3
"""
Render a CT/shared-control-grid tooth using the OLD 47-feature surface FNO,
but with a simple full-image reference compositor.

This is intended as a diagnostic comparison:

    old surface FNO
    + old 47-feature conditioning, including sigma
    + no volume FNO
    + no surface/volume blend
    + full-image grid_sample patch placement
    + explicit premultiplied-alpha far-to-near compositing

Use this to separate:
    - old FNO prediction quality
from:
    - old tile/ROI renderer placement/compositing artifacts.

Expected shared-grid NPZ arrays:
    grid_x
    grid_y
    grid_z
    active_cell_indices_zyx
    active_cell_controls

Example:

python render_tooth_old_surface_fullimage.py \
    --grid_npz ./ct_preprocessed/ct_shared_control_grid.npz \
    --surface_checkpoint ./checkpoints_implicit_modes16_l1/surface/best.pt \
    --output_dir ./ct_preprocessed/old_surface_fullimage \
    --sigma 0.08 \
    --resolution 512
"""

from __future__ import annotations

import argparse
import math
import sys
import types
import pathlib
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn as nn


# ============================================================
# PATH SETUP
# ============================================================

REPO_DIR = Path(__file__).resolve().parent
FNO_ROOT = REPO_DIR.parent

sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(FNO_ROOT))


# Some old checkpoints may contain Python 3.13 pathlib._local objects.
if "pathlib._local" not in sys.modules:
    pathlib_local_compat = types.ModuleType("pathlib._local")
    pathlib_local_compat.Path = pathlib.Path
    pathlib_local_compat.PosixPath = pathlib.PosixPath
    pathlib_local_compat.WindowsPath = pathlib.WindowsPath
    sys.modules["pathlib._local"] = pathlib_local_compat


# ============================================================
# PROJECT IMPORTS
# ============================================================

from implicit_model import ImplicitFNOImageModel

from fixed_voxel_parameters import (
    FNO_FEATURE_DIM,
    FixedVoxelBlock,
    build_tensor_fno_vector,
)

from fixed_voxel_scene import FixedVoxelScene

from fixed_voxel_renderer import (
    camera_to_block_pose,
    project_fixed_block_center,
    run_fno_in_chunks,
)

from utils.graphics_utils import getProjectionMatrix


# ============================================================
# CONSTANTS
# ============================================================

NUM_GLOBAL_ENVS = 128
SH_ORDER = 2

FNO_RADIUS = 2.2


# ============================================================
# OLD SURFACE CHECKPOINT LOADING
# ============================================================

def load_old_surface_checkpoint(checkpoint_path, device):
    """
    Load an old surface checkpoint produced by train_implicit.py.

    Expected old feature dimension:

        8 controls
        1 sigma
        3 base RGB
        3 metallic / roughness / specular
        1 opacity
        4 camera features
        27 SH features
        ----------------
        47 total
    """
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Old surface checkpoint not found:\n{checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    config = checkpoint.get("config", {})

    checkpoint_mode = config.get(
        "mode",
        checkpoint.get("mode"),
    )

    if checkpoint_mode is not None and checkpoint_mode != "surface":
        raise RuntimeError(
            "This script requires an old SURFACE checkpoint, but the "
            f"checkpoint reports mode={checkpoint_mode!r}."
        )

    param_mean = np.asarray(
        checkpoint["param_mean"],
        dtype=np.float32,
    )

    param_std = np.asarray(
        checkpoint["param_std"],
        dtype=np.float32,
    )

    if len(param_mean) != FNO_FEATURE_DIM:
        raise RuntimeError(
            "This does not appear to be the old 47-feature checkpoint.\n"
            f"Expected {FNO_FEATURE_DIM} features, "
            f"checkpoint has {len(param_mean)}."
        )

    image_height = int(config.get("height", 32))
    image_width = int(config.get("width", 32))
    fno_modes = int(config.get("fno_modes", 16))

    model = ImplicitFNOImageModel(
        latent_dim=FNO_FEATURE_DIM,
        image_height=image_height,
        image_width=image_width,
        fno_modes=fno_modes,
    ).to(device)

    state = dict(checkpoint["model_state"])
    state.pop("_metadata", None)

    model.load_state_dict(state, strict=True)
    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    print(
        "Loaded OLD surface FNO: "
        f"features={FNO_FEATURE_DIM}, "
        f"patch={image_width}x{image_height}, "
        f"modes={fno_modes}"
    )

    return {
        "model": model,
        "param_mean": torch.tensor(
            param_mean,
            dtype=torch.float32,
            device=device,
        ),
        "param_std": torch.tensor(
            param_std,
            dtype=torch.float32,
            device=device,
        ),
        "height": image_height,
        "width": image_width,
    }


# ============================================================
# SH ENVIRONMENT BANK
# ============================================================

def sh_lm_list(order):
    return [
        (l, m)
        for l in range(order + 1)
        for m in range(-l, l + 1)
    ]


def sh_for_global_env(env_id, order=2):
    """
    Matches the original Blender renderer's deterministic SH family.
    """
    pairs = sh_lm_list(order)

    coeffs = np.zeros(
        (len(pairs), 3),
        dtype=np.float32,
    )

    u = env_id / max(1.0, float(NUM_GLOBAL_ENVS - 1))
    t = 2.0 * math.pi * u

    r = 0.5 + 0.4 * math.sin(t)
    g = 0.5 + 0.4 * math.sin(
        t + 2.0 * math.pi / 3.0
    )
    b = 0.5 + 0.4 * math.sin(
        t + 4.0 * math.pi / 3.0
    )

    rgb = np.array([r, g, b], dtype=np.float32)
    gray = np.full(3, rgb.mean(), dtype=np.float32)

    if u < 1.0 / 3.0:
        saturation = 0.1
    elif u < 2.0 / 3.0:
        saturation = 0.5
    else:
        saturation = 1.0

    rgb_scale = (1.0 - saturation) * gray + saturation * rgb

    coeffs[0] = rgb_scale * 0.4

    for index, (l, m) in enumerate(pairs):
        if l == 1 and m == -1:
            coeffs[index] = rgb_scale * (
                0.2 * math.sin(2.0 * math.pi * u)
            )

        elif l == 1 and m == 0:
            coeffs[index] = rgb_scale * (
                0.2 * math.cos(2.0 * math.pi * u)
            )

        elif l == 1 and m == 1:
            coeffs[index] = rgb_scale * (
                0.2 * math.sin(2.0 * math.pi * u + 1.0)
            )

        elif l == 2 and m == 0:
            coeffs[index] += rgb_scale * (
                0.05 * math.cos(4.0 * math.pi * u)
            )

    return coeffs


def build_sh_bank(device):
    bank = np.stack(
        [
            sh_for_global_env(env_id, SH_ORDER)
            for env_id in range(NUM_GLOBAL_ENVS)
        ],
        axis=0,
    )

    return torch.tensor(
        bank,
        dtype=torch.float32,
        device=device,
    )


# ============================================================
# SYNTHETIC CAMERA
# ============================================================

class SyntheticCamera:
    """
    Minimal 3DGS-compatible row-vector camera.

    It provides the fields required by:
        camera_to_block_pose()
        project_fixed_block_center()
    """

    def __init__(
        self,
        eye_xyz,
        target_xyz,
        image_width,
        image_height,
        fov_degrees,
        device,
    ):
        self.image_width = int(image_width)
        self.image_height = int(image_height)

        eye = torch.as_tensor(
            eye_xyz,
            dtype=torch.float32,
            device=device,
        )

        target = torch.as_tensor(
            target_xyz,
            dtype=torch.float32,
            device=device,
        )

        forward = target - eye
        forward = forward / forward.norm().clamp_min(1e-8)

        world_up = torch.tensor(
            [0.0, 0.0, 1.0],
            dtype=torch.float32,
            device=device,
        )

        if abs(float(torch.dot(forward, world_up))) > 0.98:
            world_up = torch.tensor(
                [0.0, 1.0, 0.0],
                dtype=torch.float32,
                device=device,
            )

        right = torch.linalg.cross(
            forward,
            world_up,
        )
        right = right / right.norm().clamp_min(1e-8)

        up = torch.linalg.cross(
            right,
            forward,
        )
        up = up / up.norm().clamp_min(1e-8)

        # Row-vector world-to-camera convention.
        world_view = torch.eye(
            4,
            dtype=torch.float32,
            device=device,
        )

        world_view[:3, 0] = right
        world_view[:3, 1] = up
        world_view[:3, 2] = forward

        world_view[3, 0] = -torch.dot(eye, right)
        world_view[3, 1] = -torch.dot(eye, up)
        world_view[3, 2] = -torch.dot(eye, forward)

        self.world_view_transform = world_view
        self.camera_center = eye

        fov_y = math.radians(float(fov_degrees))
        aspect = (
            float(self.image_width)
            / float(self.image_height)
        )

        fov_x = 2.0 * math.atan(
            math.tan(0.5 * fov_y) * aspect
        )

        projection = getProjectionMatrix(
            znear=0.01,
            zfar=1000.0,
            fovX=fov_x,
            fovY=fov_y,
        ).transpose(0, 1).to(device)

        self.full_proj_transform = (
            self.world_view_transform.unsqueeze(0)
            .bmm(projection.unsqueeze(0))
            .squeeze(0)
        )


# ============================================================
# FULL-IMAGE SURFACE-ONLY REFERENCE RENDERER
# ============================================================

class OldSurfaceFullImageRenderer(nn.Module):
    """
    Uses the OLD surface FNO and the OLD build_tensor_fno_vector().

    It intentionally does not instantiate/evaluate a volume model.

    The patch placement is reference-style full-image grid_sample:
        - straightforward;
        - easy to compare to tile/ROI output;
        - memory inefficient for large scenes.
    """

    def __init__(
        self,
        surface_bundle,
        fno_radius=FNO_RADIUS,
        fno_batch_size=16,
        flip_projection_y=False,
        flip_fno_vertical=False,
        min_projected_patch_size=1.0,
        active_slice_margin=128.0,
    ):
        super().__init__()

        self.surface_model = surface_bundle["model"]
        self.surface_mean = surface_bundle["param_mean"]
        self.surface_std = surface_bundle["param_std"]

        self.fno_radius = float(fno_radius)
        self.fno_batch_size = int(fno_batch_size)

        self.flip_projection_y = bool(flip_projection_y)
        self.flip_fno_vertical = bool(flip_fno_vertical)

        self.min_projected_patch_size = float(
            min_projected_patch_size
        )

        self.active_slice_margin = float(
            active_slice_margin
        )

    def _visible_records(self, camera, voxel_scene):
        records = []

        image_height = float(camera.image_height)
        image_width = float(camera.image_width)

        for key, block in voxel_scene.iter_blocks_with_keys():
            phi, theta, radius, _ = camera_to_block_pose(
                camera,
                block.center,
            )

            (
                center_x,
                center_y,
                ndc_depth,
                camera_depth,
                valid_w,
            ) = project_fixed_block_center(
                camera,
                block.center,
                flip_projection_y=self.flip_projection_y,
            )

            patch_size = (
                image_height
                * block.world_size
                * self.fno_radius
                / radius
            )

            visible = (
                bool(valid_w.detach())
                and float(ndc_depth.detach()) > 0.0
                and torch.isfinite(patch_size).item()
                and float(patch_size.detach())
                >= self.min_projected_patch_size
                and float(center_x.detach())
                >= -self.active_slice_margin
                and float(center_x.detach())
                <= image_width + self.active_slice_margin
                and float(center_y.detach())
                >= -self.active_slice_margin
                and float(center_y.detach())
                <= image_height + self.active_slice_margin
            )

            if not visible:
                continue

            # Exact old 47-feature surface conditioning, including sigma.
            surface_params = build_tensor_fno_vector(
                voxel_block=block,
                mode="surface",
                param_mean=self.surface_mean,
                param_std=self.surface_std,
                phi=phi,
                theta=theta,
                device=camera.camera_center.device,
                shared_sh=voxel_scene.global_sh,
            )

            records.append(
                {
                    "key": key,
                    "surface_params": surface_params,
                    "center_x": center_x,
                    "center_y": center_y,
                    "patch_size": patch_size,
                    "camera_depth": camera_depth,
                    "alive_weight": block.alive_weight,
                }
            )

        return records

    def forward(self, camera, voxel_scene):
        canvas_height = int(camera.image_height)
        canvas_width = int(camera.image_width)
        device = camera.camera_center.device

        records = self._visible_records(
            camera,
            voxel_scene,
        )

        if not records:
            return torch.zeros(
                1,
                4,
                canvas_height,
                canvas_width,
                dtype=torch.float32,
                device=device,
            )

        params = torch.cat(
            [
                record["surface_params"]
                for record in records
            ],
            dim=0,
        )

        patches = run_fno_in_chunks(
            model=self.surface_model,
            params=params,
            batch_size=self.fno_batch_size,
            use_activation_checkpointing=False,
        )

        if self.flip_fno_vertical:
            patches = torch.flip(
                patches,
                dims=[2],
            )

        alive_weights = torch.stack(
            [
                record["alive_weight"]
                for record in records
            ],
            dim=0,
        ).view(-1, 1, 1, 1)

        patches = alive_weights * patches

        center_x = torch.stack(
            [
                record["center_x"]
                for record in records
            ],
            dim=0,
        )

        center_y = torch.stack(
            [
                record["center_y"]
                for record in records
            ],
            dim=0,
        )

        patch_sizes = torch.stack(
            [
                record["patch_size"]
                for record in records
            ],
            dim=0,
        )

        camera_depths = torch.stack(
            [
                record["camera_depth"]
                for record in records
            ],
            dim=0,
        )

        # SyntheticCamera maps visible points to positive camera Z.
        # Larger Z = farther, so descending sort is far-to-near.
        sort_indices = torch.argsort(
            camera_depths.detach(),
            descending=True,
        )

        rgba = torch.zeros(
            1,
            4,
            canvas_height,
            canvas_width,
            dtype=patches.dtype,
            device=device,
        )

        # Pixel coordinates intentionally match the newer full-image
        # diagnostic renderer:
        #
        # local_x = 2 * (pixel_x - patch_center_x) / patch_size
        #
        # This is the reference convention you are comparing against.
        y_coords = torch.arange(
            canvas_height,
            device=device,
            dtype=patches.dtype,
        )

        x_coords = torch.arange(
            canvas_width,
            device=device,
            dtype=patches.dtype,
        )

        yy, xx = torch.meshgrid(
            y_coords,
            x_coords,
            indexing="ij",
        )

        for patch_index in sort_indices.detach().cpu().tolist():
            patch = patches[
                patch_index:patch_index + 1
            ]

            local_x = 2.0 * (
                (xx - center_x[patch_index])
                / patch_sizes[patch_index]
            )

            local_y = 2.0 * (
                (yy - center_y[patch_index])
                / patch_sizes[patch_index]
            )

            sample_grid = torch.stack(
                [local_x, local_y],
                dim=-1,
            ).unsqueeze(0)

            sampled_patch = torch.nn.functional.grid_sample(
                patch,
                sample_grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )

            patch_alpha = sampled_patch[:, 3:4]

            # Premultiplied-alpha far-to-near composition.
            rgba[:, :3] = (
                sampled_patch[:, :3]
                + (1.0 - patch_alpha) * rgba[:, :3]
            )

            rgba[:, 3:4] = (
                patch_alpha
                + (1.0 - patch_alpha) * rgba[:, 3:4]
            )

        return rgba.clamp(0.0, 1.0)


# ============================================================
# SHARED-GRID BLOCK CREATION
# ============================================================

def load_blocks_from_shared_grid(
    grid_npz_path,
    device,
    initial_global_sh,
    sigma,
    base_color,
    metallic,
    roughness,
    opacity,
    specular,
    world_size_policy,
):
    """
    Build fixed blocks from all active shared-grid cells.

    Controls retain the saved local ordering:

        ctrl_0_0_0, ctrl_0_0_1,
        ctrl_0_1_0, ctrl_0_1_1,
        ctrl_1_0_0, ctrl_1_0_1,
        ctrl_1_1_0, ctrl_1_1_1

    which is exactly the old 47-feature model's expected order.
    """
    grid_npz_path = Path(grid_npz_path)

    if not grid_npz_path.is_file():
        raise FileNotFoundError(
            f"Shared-grid NPZ not found:\n{grid_npz_path}"
        )

    data = np.load(grid_npz_path)

    required = {
        "grid_x",
        "grid_y",
        "grid_z",
        "active_cell_indices_zyx",
        "active_cell_controls",
    }

    missing = required - set(data.files)

    if missing:
        raise KeyError(
            f"Shared-grid NPZ missing arrays: {sorted(missing)}"
        )

    grid_x = np.asarray(data["grid_x"], dtype=np.float32)
    grid_y = np.asarray(data["grid_y"], dtype=np.float32)
    grid_z = np.asarray(data["grid_z"], dtype=np.float32)

    active_indices = np.asarray(
        data["active_cell_indices_zyx"],
        dtype=np.int32,
    )

    active_controls = np.asarray(
        data["active_cell_controls"],
        dtype=np.float32,
    )

    dx = np.diff(grid_x)
    dy = np.diff(grid_y)
    dz = np.diff(grid_z)

    cell_size_xyz = np.array(
        [
            float(dx.mean()),
            float(dy.mean()),
            float(dz.mean()),
        ],
        dtype=np.float32,
    )

    if np.any(cell_size_xyz <= 0.0):
        raise RuntimeError(
            f"Invalid cell sizes: {cell_size_xyz}"
        )

    if world_size_policy == "geometric_mean":
        world_size = float(
            np.cbrt(np.prod(cell_size_xyz))
        )

    elif world_size_policy == "mean":
        world_size = float(cell_size_xyz.mean())

    elif world_size_policy == "max":
        world_size = float(cell_size_xyz.max())

    else:
        raise ValueError(
            f"Unknown world_size_policy={world_size_policy!r}"
        )

    anisotropy = (
        float(cell_size_xyz.max())
        / float(cell_size_xyz.min())
    )

    print("=" * 72)
    print("Shared CT control grid")
    print(f"Active cells: {len(active_indices):,}")
    print("Cell size XYZ:", cell_size_xyz)
    print(f"Cell anisotropy: {anisotropy:.4f}")
    print(
        f"Scalar block size ({world_size_policy}): "
        f"{world_size:.6f}"
    )
    print("=" * 72)

    blocks = []

    for cell_index, controls in zip(
        active_indices,
        active_controls,
    ):
        z, y, x = [int(value) for value in cell_index]

        controls = np.asarray(
            controls,
            dtype=np.float32,
        )

        if not (
            float(controls.min()) < 0.0
            and float(controls.max()) > 0.0
        ):
            continue

        center = np.array(
            [
                0.5 * (grid_x[x] + grid_x[x + 1]),
                0.5 * (grid_y[y] + grid_y[y + 1]),
                0.5 * (grid_z[z] + grid_z[z + 1]),
            ],
            dtype=np.float32,
        )

        # The old trained controls are bounded to [-0.5, 0.5].
        controls = np.clip(
            controls,
            -0.5,
            0.5,
        )

        block = FixedVoxelBlock(
            center=center,
            world_size=world_size,
            ctrl_values=controls,
            sigma=float(sigma),
            base_color_r=float(base_color[0]),
            base_color_g=float(base_color[1]),
            base_color_b=float(base_color[2]),
            opacity=float(opacity),
            roughness=float(roughness),
            sh_values=initial_global_sh,

            # The old FNO was trained with metallic exactly 0 or 1.
            metallic=float(metallic),
            specular=float(specular),

            level=0,
            grid_index=(x, y, z),
            parent_key=None,

            initial_alive_probability=0.9999,
            initial_volume_probability=0.0001,
            optimize_environment=False,
        ).to(device)

        blocks.append(block)

    if not blocks:
        raise RuntimeError(
            "No active sign-changing cells produced blocks."
        )

    return blocks, grid_x, grid_y, grid_z


# ============================================================
# IMAGE OUTPUT
# ============================================================

def save_rgb(path, rgb_chw):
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


def save_alpha(path, alpha_hw):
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


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Render a CT shared grid with OLD surface FNO + "
            "full-image reference compositing."
        )
    )

    parser.add_argument(
        "--grid_npz",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--surface_checkpoint",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--fov_degrees",
        type=float,
        default=45.0,
    )

    parser.add_argument(
        "--camera_distance_scale",
        type=float,
        default=3.0,
        help=(
            "Camera distance as a multiple of grid bounding radius. "
            "Smaller makes the object larger."
        ),
    )

    parser.add_argument(
        "--environment_id",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--sigma",
        type=float,
        default=0.08,
        help=(
            "Old surface FNO still requires sigma conditioning. "
            "Valid range: [0.02, 0.70]."
        ),
    )

    parser.add_argument(
        "--base_color",
        type=float,
        nargs=3,
        default=[0.85, 0.70, 0.45],
        metavar=("R", "G", "B"),
    )

    parser.add_argument(
        "--metallic",
        type=float,
        choices=[0.0, 1.0],
        default=0.0,
        help=(
            "Old FNO was trained only at 0 or 1 metallic."
        ),
    )

    parser.add_argument(
        "--roughness",
        type=float,
        default=0.45,
    )

    parser.add_argument(
        "--opacity",
        type=float,
        default=0.95,
    )

    parser.add_argument(
        "--specular",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--fno_batch_size",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--world_size_policy",
        choices=["geometric_mean", "mean", "max"],
        default="geometric_mean",
    )

    parser.add_argument(
        "--flip_projection_y",
        action="store_true",
    )

    parser.add_argument(
        "--flip_fno_vertical",
        action="store_true",
    )

    return parser.parse_args()


# ============================================================
# MAIN
# ============================================================

def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for this rendering diagnostic."
        )

    if not (0.02 <= args.sigma <= 0.70):
        raise ValueError("--sigma must lie in [0.02, 0.70].")

    if not (0.10 <= args.roughness <= 0.90):
        raise ValueError(
            "--roughness must lie in [0.10, 0.90]."
        )

    if not (0.01 <= args.opacity <= 0.99):
        raise ValueError(
            "--opacity must lie in [0.01, 0.99]."
        )

    if not all(0.02 <= value <= 1.0 for value in args.base_color):
        raise ValueError(
            "All --base_color channels must lie in [0.02, 1.0]."
        )

    device = torch.device("cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    surface_bundle = load_old_surface_checkpoint(
        args.surface_checkpoint,
        device,
    )

    sh_bank = build_sh_bank(device)

    if not (0 <= args.environment_id < NUM_GLOBAL_ENVS):
        raise ValueError(
            f"--environment_id must be in "
            f"[0, {NUM_GLOBAL_ENVS - 1}]."
        )

    initial_global_sh = sh_bank[
        args.environment_id
    ].detach().clone()

    blocks, grid_x, grid_y, grid_z = (
        load_blocks_from_shared_grid(
            grid_npz_path=args.grid_npz,
            device=device,
            initial_global_sh=initial_global_sh,
            sigma=args.sigma,
            base_color=args.base_color,
            metallic=args.metallic,
            roughness=args.roughness,
            opacity=args.opacity,
            specular=args.specular,
            world_size_policy=args.world_size_policy,
        )
    )

    voxel_scene = FixedVoxelScene(
        blocks=blocks,
        initial_global_sh=initial_global_sh,
        optimize_sh=False,
        root_voxel_size=None,
    ).to(device)

    renderer = OldSurfaceFullImageRenderer(
        surface_bundle=surface_bundle,
        fno_radius=FNO_RADIUS,
        fno_batch_size=args.fno_batch_size,
        flip_projection_y=args.flip_projection_y,
        flip_fno_vertical=args.flip_fno_vertical,
        min_projected_patch_size=1.0,
        active_slice_margin=128.0,
    ).to(device)

    scene_min = np.array(
        [grid_x.min(), grid_y.min(), grid_z.min()],
        dtype=np.float32,
    )

    scene_max = np.array(
        [grid_x.max(), grid_y.max(), grid_z.max()],
        dtype=np.float32,
    )

    scene_center = 0.5 * (scene_min + scene_max)

    scene_radius = 0.5 * float(
        np.linalg.norm(scene_max - scene_min)
    )

    camera_distance = max(
        float(args.camera_distance_scale) * scene_radius,
        1.0,
    )

    print("=" * 72)
    print("OLD surface FNO + full-image compositor")
    print(f"Blocks: {len(voxel_scene):,}")
    print("Scene center:", scene_center)
    print(f"Scene radius: {scene_radius:.6f}")
    print(f"Camera distance: {camera_distance:.6f}")
    print(f"Resolution: {args.resolution}x{args.resolution}")
    print("=" * 72)

    view_directions = {
        "front": np.array([0.0, -1.0, 0.0], dtype=np.float32),
        "right": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "back": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "top": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        "perspective_a": np.array(
            [1.0, -1.0, 0.75],
            dtype=np.float32,
        ),
        "perspective_b": np.array(
            [-1.0, 1.0, 0.50],
            dtype=np.float32,
        ),
    }

    with torch.no_grad():
        for view_name, direction in view_directions.items():
            direction = direction / np.linalg.norm(direction)

            eye = scene_center + camera_distance * direction

            camera = SyntheticCamera(
                eye_xyz=eye,
                target_xyz=scene_center,
                image_width=args.resolution,
                image_height=args.resolution,
                fov_degrees=args.fov_degrees,
                device=device,
            )

            rgba = renderer(camera, voxel_scene)

            rgb_path = args.output_dir / (
                f"old_surface_{view_name}_rgb.png"
            )

            alpha_path = args.output_dir / (
                f"old_surface_{view_name}_alpha.png"
            )

            # RGB is premultiplied and therefore already visible over black.
            save_rgb(rgb_path, rgba[0, :3])
            save_alpha(alpha_path, rgba[0, 3])

            print(
                f"Saved {view_name}: "
                f"{rgb_path.name}, {alpha_path.name}"
            )

    print("Done.")


if __name__ == "__main__":
    main()