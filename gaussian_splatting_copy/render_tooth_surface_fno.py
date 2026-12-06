#!/usr/bin/env python3
"""
Render a fixed CT/tooth shared-control grid with the new 46-feature
surface-shell FNO and the memory-efficient tile/ROI compositor.

Default:
    TilePatchRenderer

Optional:
    --use_roi_renderer

This script uses only the surface FNO:
    - no volume checkpoint
    - no volume FNO evaluation
    - no sigma FNO feature
    - no surface/volume mixture gate
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

import types
import pathlib


# ============================================================
# PATH SETUP
# ============================================================

REPO_DIR = Path(__file__).resolve().parent
FNO_ROOT = REPO_DIR.parent

sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(FNO_ROOT))

# ============================================================
# PYTHON 3.13 CHECKPOINT PATH COMPATIBILITY
# ============================================================

if "pathlib._local" not in sys.modules:
    pathlib_local_compat = types.ModuleType("pathlib._local")

    pathlib_local_compat.Path = pathlib.Path
    pathlib_local_compat.PosixPath = pathlib.PosixPath
    pathlib_local_compat.WindowsPath = pathlib.WindowsPath

    sys.modules["pathlib._local"] = pathlib_local_compat
    setattr(pathlib, "_local", pathlib_local_compat)



# ============================================================
# PROJECT IMPORTS
# ============================================================

from implicit_model import ImplicitFNOImageModel

from fixed_voxel_parameters import FixedVoxelBlock
from fixed_voxel_scene import FixedVoxelScene

from surface_only_fixed_voxel_renderer import (
    SurfaceOnlyFixedVoxelRenderer,
)

from utils.graphics_utils import getProjectionMatrix


# ============================================================
# CONSTANTS
# ============================================================

NUM_GLOBAL_ENVS = 128
SH_ORDER = 2

FNO_RADIUS = 2.2


# ============================================================
# CHECKPOINT LOADING
# ============================================================

def load_surface_checkpoint(checkpoint_path, device):
    """
    Load the new surface-shell-only FNO checkpoint.

    Expected feature layout:

        controls                         8
        base color                       3
        metallic                         1
        roughness                        1
        specular                         1
        opacity                          1
        camera sin/cos features          4
        order-2 RGB SH                  27
                                       -----
                                        46
    """
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Surface checkpoint not found:\n{checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    param_mean = np.asarray(
        checkpoint["param_mean"],
        dtype=np.float32,
    )

    param_std = np.asarray(
        checkpoint["param_std"],
        dtype=np.float32,
    )

    feature_names = list(checkpoint["feature_names"])
    config = checkpoint.get("config", {})

    if len(param_mean) != 46:
        raise RuntimeError(
            "Expected a new 46-feature surface-shell checkpoint, "
            f"but checkpoint has {len(param_mean)} features."
        )

    image_height = int(config.get("height", 32))
    image_width = int(config.get("width", 32))
    fno_modes = int(config.get("fno_modes", 16))

    model = ImplicitFNOImageModel(
        latent_dim=len(param_mean),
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
        "Loaded surface-shell FNO: "
        f"features={len(param_mean)}, "
        f"patch={image_width}x{image_height}, "
        f"modes={fno_modes}"
    )

    return {
        "model": model,
        "feature_names": feature_names,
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
    Match the deterministic SH environment family used for training data.
    """
    pairs = sh_lm_list(order)

    coeffs = np.zeros(
        (len(pairs), 3),
        dtype=np.float32,
    )

    u = env_id / max(1.0, float(NUM_GLOBAL_ENVS - 1))
    t = 2.0 * math.pi * u

    red = 0.5 + 0.4 * math.sin(t)
    green = 0.5 + 0.4 * math.sin(
        t + 2.0 * math.pi / 3.0
    )
    blue = 0.5 + 0.4 * math.sin(
        t + 4.0 * math.pi / 3.0
    )

    rgb = np.array(
        [red, green, blue],
        dtype=np.float32,
    )

    gray = np.full(
        3,
        rgb.mean(),
        dtype=np.float32,
    )

    if u < 1.0 / 3.0:
        saturation = 0.1
    elif u < 2.0 / 3.0:
        saturation = 0.5
    else:
        saturation = 1.0

    rgb_scale = (
        (1.0 - saturation) * gray
        + saturation * rgb
    )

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
                0.2 * math.sin(
                    2.0 * math.pi * u + 1.0
                )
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
    Minimal camera compatible with FixedVoxelRenderer projection helpers.

    Uses 3DGS-style row-vector transforms and positive camera-space Z
    for visible forward points.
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

        # Prevent degeneracy for top/bottom views.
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

        world_view = torch.eye(
            4,
            dtype=torch.float32,
            device=device,
        )

        # Row-vector world-to-camera transform.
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
# FEATURE ORDER CHECK
# ============================================================

def expected_surface_feature_names():
    names = []

    for z in range(2):
        for y in range(2):
            for x in range(2):
                names.append(f"ctrl_{z}_{y}_{x}")

    names.extend(
        [
            "base_color_r",
            "base_color_g",
            "base_color_b",
            "metallic",
            "roughness",
            "specular",
            "opacity",
            "sin_phi",
            "cos_phi",
            "sin_theta",
            "cos_theta",
        ]
    )

    for l, m in sh_lm_list(SH_ORDER):
        for channel in ["r", "g", "b"]:
            names.append(f"sh_l{l}_m{m}_{channel}")

    return names


# ============================================================
# SHARED GRID -> FIXED BLOCKS
# ============================================================

def load_blocks_from_shared_grid(
    grid_npz_path,
    device,
    initial_global_sh,
    base_color,
    metallic,
    roughness,
    opacity,
    specular,
    world_size_policy,
):
    """
    Create one fixed surface block for each active/shared-grid cell.

    Required NPZ arrays:
        grid_x
        grid_y
        grid_z
        active_cell_indices_zyx
        active_cell_controls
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
            "Shared-grid NPZ is missing arrays: "
            f"{sorted(missing)}"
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

    if len(active_indices) != len(active_controls):
        raise RuntimeError(
            "Active cell indices and controls have different lengths."
        )

    dx = np.diff(grid_x)
    dy = np.diff(grid_y)
    dz = np.diff(grid_z)

    if (
        np.any(dx <= 0.0)
        or np.any(dy <= 0.0)
        or np.any(dz <= 0.0)
    ):
        raise RuntimeError("Grid coordinates must be strictly increasing.")

    cell_size_xyz = np.array(
        [
            float(dx.mean()),
            float(dy.mean()),
            float(dz.mean()),
        ],
        dtype=np.float32,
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
            f"Unknown world size policy: {world_size_policy}"
        )

    anisotropy = (
        float(cell_size_xyz.max())
        / float(cell_size_xyz.min())
    )

    print("=" * 72)
    print("Shared tooth control grid")
    print(f"Active cells: {len(active_indices):,}")
    print("Mean cell size XYZ:", cell_size_xyz)
    print(f"Cell anisotropy: {anisotropy:.4f}")
    print(
        f"Scalar block world size "
        f"({world_size_policy}): {world_size:.6f}"
    )

    if anisotropy > 1.10:
        print(
            "[WARN] Cells are noticeably non-cubic. "
            "FixedVoxelBlock uses one scalar world_size."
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

        if controls.shape != (8,):
            raise ValueError(
                f"Expected eight cell controls, got {controls.shape}"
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

        block = FixedVoxelBlock(
            center=center,
            world_size=world_size,
            ctrl_values=np.clip(controls, -0.5, 0.5),

            # This remains required by the old FixedVoxelBlock class,
            # but it is ignored by the new 46-feature surface FNO vector.
            sigma=0.08,

            base_color_r=float(base_color[0]),
            base_color_g=float(base_color[1]),
            base_color_b=float(base_color[2]),
            opacity=float(opacity),
            roughness=float(roughness),
            sh_values=initial_global_sh,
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
            "Render a shared tooth control grid with a new surface-only "
            "FNO and tile/ROI compositor."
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
        default=2.5,
        help=(
            "Camera distance as a multiple of the shared-grid "
            "bounding radius. Smaller makes the tooth larger."
        ),
    )

    parser.add_argument(
        "--environment_id",
        type=int,
        default=0,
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
        default=0.0,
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
        "--tile_size",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--tile_roi_margin",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--max_patches_per_tile",
        type=int,
        default=0,
        help="0 means no cap.",
    )

    parser.add_argument(
        "--use_roi_renderer",
        action="store_true",
        help=(
            "Use the tiled-ROI compositor instead of TilePatchRenderer."
        ),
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
            "CUDA is required for this FNO tooth renderer."
        )

    if not (0.0 <= args.metallic <= 1.0):
        raise ValueError("--metallic must be in [0, 1].")

    if not (0.10 <= args.roughness <= 0.90):
        raise ValueError("--roughness must be in [0.10, 0.90].")

    if not (0.01 <= args.opacity <= 0.99):
        raise ValueError("--opacity must be in [0.01, 0.99].")

    if not all(0.02 <= value <= 1.0 for value in args.base_color):
        raise ValueError(
            "Every --base_color value must be in [0.02, 1.0]."
        )

    if args.camera_distance_scale <= 0.0:
        raise ValueError(
            "--camera_distance_scale must be positive."
        )

    device = torch.device("cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Surface FNO
    # --------------------------------------------------------

    surface_bundle = load_surface_checkpoint(
        args.surface_checkpoint,
        device,
    )

    expected_names = expected_surface_feature_names()

    if surface_bundle["feature_names"] != expected_names:
        raise RuntimeError(
            "Checkpoint feature order does not match the new "
            "surface-only renderer.\n\n"
            f"Expected:\n{expected_names}\n\n"
            f"Checkpoint:\n{surface_bundle['feature_names']}"
        )

    # --------------------------------------------------------
    # Lighting / scene blocks
    # --------------------------------------------------------

    sh_bank = build_sh_bank(device)

    if not (0 <= args.environment_id < NUM_GLOBAL_ENVS):
        raise ValueError(
            f"--environment_id must be in "
            f"[0, {NUM_GLOBAL_ENVS - 1}]"
        )

    initial_global_sh = sh_bank[
        args.environment_id
    ].detach().clone()

    blocks, grid_x, grid_y, grid_z = (
        load_blocks_from_shared_grid(
            grid_npz_path=args.grid_npz,
            device=device,
            initial_global_sh=initial_global_sh,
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

    max_patches_per_tile = (
        None
        if args.max_patches_per_tile <= 0
        else int(args.max_patches_per_tile)
    )

    renderer = SurfaceOnlyFixedVoxelRenderer(
        surface_bundle=surface_bundle,
        fno_radius=FNO_RADIUS,
        fno_batch_size=args.fno_batch_size,
        flip_projection_y=args.flip_projection_y,
        flip_fno_vertical=args.flip_fno_vertical,

        # TilePatchRenderer is the default efficient path.
        use_tile_renderer=not args.use_roi_renderer,
        tile_size=args.tile_size,
        tile_roi_margin=args.tile_roi_margin,
        max_patches_per_tile=max_patches_per_tile,

        min_projected_patch_size=1.0,
        active_slice_margin=128.0,
        alive_cull_threshold=0.0,

        # No backward pass occurs in this script.
        use_fno_activation_checkpointing=False,

        # SyntheticCamera has positive forward Z:
        # larger Z means farther.
        camera_depth_sign=1.0,
    ).to(device)

    # --------------------------------------------------------
    # Camera orbit setup
    # --------------------------------------------------------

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

    compositor_name = (
        "ROI"
        if args.use_roi_renderer
        else "tile"
    )

    print("=" * 72)
    print("Tooth surface-only FNO renderer")
    print(f"Blocks: {len(voxel_scene):,}")
    print("Compositor:", compositor_name)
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

    # --------------------------------------------------------
    # Render/save views
    # --------------------------------------------------------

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

            rgba, _ = renderer(
                camera,
                voxel_scene,
            )

            rgb_path = args.output_dir / (
                f"tooth_{compositor_name}_{view_name}_rgb.png"
            )

            alpha_path = args.output_dir / (
                f"tooth_{compositor_name}_{view_name}_alpha.png"
            )

            # RGB is premultiplied and is therefore already composited
            # correctly over a black background.
            save_rgb(rgb_path, rgba[0, :3])
            save_alpha(alpha_path, rgba[0, 3])

            print(
                f"Saved {view_name}: "
                f"{rgb_path.name}, {alpha_path.name}"
            )

    print("Done.")


if __name__ == "__main__":
    main()