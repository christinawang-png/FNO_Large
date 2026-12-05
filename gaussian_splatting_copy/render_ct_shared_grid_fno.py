#!/usr/bin/env python
"""
Preview a fixed CT/shared-control-grid representation through the frozen
surface FNO renderer.

Input:
    ct_shared_control_grid.npz

Expected arrays:
    control_grid_zyx           [Z+1, Y+1, X+1]
    grid_x                     [X+1]
    grid_y                     [Y+1]
    grid_z                     [Z+1]
    active_cell_indices_zyx    [N, 3]
    active_cell_controls       [N, 8]

The script does NOT optimize anything. It creates fixed surface blocks from
the active cells and renders synthetic orbit-camera preview images.

Run:

    python render_ct_shared_grid_fno.py \
        --grid_npz ./ct_preprocessed/ct_shared_control_grid.npz \
        --output_dir ./ct_preprocessed/fno_previews

If the projection looks vertically inverted, rerun with:

    --flip_projection_y

If each local FNO patch looks vertically inverted, rerun with:

    --flip_fno_vertical
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from utils.graphics_utils import getProjectionMatrix

from fixed_voxel_scene import FixedVoxelScene
from fixed_voxel_parameters import FixedVoxelBlock
from fixed_voxel_renderer import FixedVoxelRenderer

# Reuse the exact checkpoint loader and SH-environment construction used by
# the current fixed-voxel optimizer.
#
# If your optimizer script has a different filename, change this import.
from optimize_fixed_voxel_scene import (
    DEFAULT_SURFACE_CHECKPOINT,
    DEFAULT_VOLUME_CHECKPOINT,
    FNO_RADIUS,
    build_sh_bank,
    load_fno_checkpoint,
)


# ============================================================
# SYNTHETIC 3DGS-COMPATIBLE CAMERA
# ============================================================

class SyntheticCamera:
    """
    Minimal camera object exposing exactly the fields used by
    FixedVoxelRenderer:

        camera_center
        world_view_transform
        full_proj_transform
        image_width
        image_height

    The renderer uses row-vector 3DGS transform conventions:

        point_h @ world_view_transform
        point_h @ full_proj_transform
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

        # Avoid degeneracy when camera direction is almost vertical.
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

        # Row-vector world-to-camera transform.
        #
        # A world point p maps to:
        #
        #   x_cam = dot(p - eye, right)
        #   y_cam = dot(p - eye, up)
        #   z_cam = dot(p - eye, forward)
        #
        # Positive camera Z is forward / visible.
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

        aspect = float(self.image_width) / float(self.image_height)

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
# IO HELPERS
# ============================================================

def save_rgb(path, rgb_chw):
    """Save RGB tensor/array with shape [3,H,W] as a PNG."""
    if torch.is_tensor(rgb_chw):
        rgb_chw = rgb_chw.detach().cpu().numpy()

    rgb_hwc = np.transpose(rgb_chw, (1, 2, 0))

    imageio.imwrite(
        path,
        (
            np.clip(rgb_hwc, 0.0, 1.0) * 255.0 + 0.5
        ).astype(np.uint8),
    )


def save_alpha(path, alpha_hw):
    """Save alpha [H,W] as a grayscale RGB PNG."""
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
            np.clip(alpha_rgb, 0.0, 1.0) * 255.0 + 0.5
        ).astype(np.uint8),
    )


# ============================================================
# SHARED-GRID BLOCK CONSTRUCTION
# ============================================================

def load_fixed_ct_blocks(
    grid_npz_path,
    device,
    initial_global_sh,
    sigma,
    base_color,
    opacity,
    roughness,
    metallic,
    specular,
    world_size_policy,
):
    """
    Load active shared-grid cells as fixed surface blocks.

    `world_size_policy` is needed because FixedVoxelBlock currently expects
    cubic voxels with one scalar side length.

    Recommended:
        Regenerate the shared grid with approximately cubic cells.

    For a quick preview when cell extents differ slightly:
        geometric_mean

    Other choices:
        max
        mean
    """
    grid_npz_path = Path(grid_npz_path)

    if not grid_npz_path.is_file():
        raise FileNotFoundError(
            f"Shared control-grid NPZ does not exist:\n  {grid_npz_path}"
        )

    data = np.load(grid_npz_path)

    required = {
        "control_grid_zyx",
        "grid_x",
        "grid_y",
        "grid_z",
        "active_cell_indices_zyx",
        "active_cell_controls",
    }

    missing = required - set(data.files)

    if missing:
        raise KeyError(
            "Shared-grid NPZ is missing arrays:\n"
            f"  {sorted(missing)}\n"
            f"Available arrays:\n  {sorted(data.files)}"
        )

    control_grid_zyx = np.asarray(
        data["control_grid_zyx"],
        dtype=np.float32,
    )

    grid_x = np.asarray(data["grid_x"], dtype=np.float32)
    grid_y = np.asarray(data["grid_y"], dtype=np.float32)
    grid_z = np.asarray(data["grid_z"], dtype=np.float32)

    active_indices_zyx = np.asarray(
        data["active_cell_indices_zyx"],
        dtype=np.int32,
    )

    active_controls = np.asarray(
        data["active_cell_controls"],
        dtype=np.float32,
    )

    if active_indices_zyx.ndim != 2 or active_indices_zyx.shape[1] != 3:
        raise ValueError(
            "Expected active_cell_indices_zyx shape [N,3], got "
            f"{active_indices_zyx.shape}"
        )

    if active_controls.ndim != 2 or active_controls.shape[1] != 8:
        raise ValueError(
            "Expected active_cell_controls shape [N,8], got "
            f"{active_controls.shape}"
        )

    if len(active_indices_zyx) != len(active_controls):
        raise RuntimeError(
            "Number of active cell indices and control vectors differs:\n"
            f"  indices:  {len(active_indices_zyx)}\n"
            f"  controls: {len(active_controls)}"
        )

    if len(active_indices_zyx) == 0:
        raise RuntimeError("The control grid contains zero active cells.")

    dx = np.diff(grid_x)
    dy = np.diff(grid_y)
    dz = np.diff(grid_z)

    if not (
        np.allclose(dx, dx[0])
        and np.allclose(dy, dy[0])
        and np.allclose(dz, dz[0])
    ):
        raise RuntimeError(
            "This preview script currently expects uniformly spaced control "
            "vertices along each axis."
        )

    cell_size_xyz = np.array(
        [float(dx[0]), float(dy[0]), float(dz[0])],
        dtype=np.float32,
    )

    if np.any(cell_size_xyz <= 0.0):
        raise RuntimeError(
            f"Invalid non-positive cell dimensions: {cell_size_xyz}"
        )

    if world_size_policy == "geometric_mean":
        world_size = float(np.cbrt(np.prod(cell_size_xyz)))
    elif world_size_policy == "mean":
        world_size = float(cell_size_xyz.mean())
    elif world_size_policy == "max":
        world_size = float(cell_size_xyz.max())
    else:
        raise ValueError(
            f"Unknown world_size_policy: {world_size_policy}"
        )

    anisotropy = (
        float(cell_size_xyz.max())
        / float(cell_size_xyz.min())
    )

    print("=" * 72)
    print("Shared CT control grid")
    print("Grid shape [Z,Y,X]:", control_grid_zyx.shape)
    print("Active surface cells:", f"{len(active_indices_zyx):,}")
    print("Cell size XYZ:", cell_size_xyz)
    print(f"Cell anisotropy: {anisotropy:.4f}")
    print(
        f"Chosen scalar FixedVoxelBlock world_size "
        f"({world_size_policy}): {world_size:.6f}"
    )

    if anisotropy > 1.10:
        print(
            "[WARN] Cells are noticeably non-cubic. The current FNO block "
            "representation uses one scalar world_size, so this is only an "
            "approximate preview. For a geometrically faithful FNO test, "
            "regenerate the control grid with approximately equal cell sizes."
        )

    print("=" * 72)

    blocks = []

    for cell_index, controls in zip(
        active_indices_zyx,
        active_controls,
    ):
        z, y, x = [int(value) for value in cell_index]

        # Cell center from adjacent shared vertex coordinates.
        center = np.array(
            [
                0.5 * (grid_x[x] + grid_x[x + 1]),
                0.5 * (grid_y[y] + grid_y[y + 1]),
                0.5 * (grid_z[z] + grid_z[z + 1]),
            ],
            dtype=np.float32,
        )

        # This matches:
        #
        # control_grid_zyx[z:z+2, y:y+2, x:x+2].reshape(-1)
        #
        # and the original training control order:
        #
        # ctrl_0_0_0, ctrl_0_0_1, ctrl_0_1_0, ctrl_0_1_1,
        # ctrl_1_0_0, ctrl_1_0_1, ctrl_1_1_0, ctrl_1_1_1.
        controls = np.clip(
            controls,
            -0.5,
            0.5,
        ).astype(np.float32)

        if not (
            float(controls.min()) < 0.0
            and float(controls.max()) > 0.0
        ):
            continue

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
            metallic=float(metallic),
            specular=float(specular),

            # Grid indices are stored XYZ in the fixed-voxel hierarchy.
            level=0,
            grid_index=(x, y, z),
            parent_key=None,

            # Fully active, forced to surface mode.
            initial_alive_probability=0.9999,
            initial_volume_probability=0.0001,
            optimize_environment=False,
        ).to(device)

        blocks.append(block)

    if not blocks:
        raise RuntimeError(
            "No valid sign-changing active cells remained after loading."
        )

    return blocks, grid_x, grid_y, grid_z


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Render a fixed CT shared-control-grid representation "
            "through frozen surface/volume FNO checkpoints."
        )
    )

    parser.add_argument(
        "--grid_npz",
        type=Path,
        required=True,
        help="Path to ct_shared_control_grid.npz.",
    )

    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--surface_checkpoint",
        type=Path,
        default=DEFAULT_SURFACE_CHECKPOINT,
    )

    parser.add_argument(
        "--volume_checkpoint",
        type=Path,
        default=DEFAULT_VOLUME_CHECKPOINT,
        help=(
            "Required by FixedVoxelRenderer even though all blocks are "
            "forced to surface mode."
        ),
    )

    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--fov_degrees", type=float, default=45.0)

    parser.add_argument(
        "--environment_id",
        type=int,
        default=0,
        help="One of the 128 deterministic training-style SH environments.",
    )

    parser.add_argument(
        "--sigma",
        type=float,
        default=0.08,
        help="Surface-FNO conditioning sigma; valid range is [0.02, 0.70].",
    )

    parser.add_argument(
        "--base_color",
        type=float,
        nargs=3,
        default=[0.85, 0.70, 0.45],
        metavar=("R", "G", "B"),
    )

    parser.add_argument("--opacity", type=float, default=0.95)
    parser.add_argument("--roughness", type=float, default=0.45)

    parser.add_argument(
        "--metallic",
        type=float,
        choices=[0.0, 1.0],
        default=0.0,
    )

    parser.add_argument("--specular", type=float, default=0.5)

    parser.add_argument("--fno_batch_size", type=int, default=16)

    parser.add_argument(
        "--world_size_policy",
        choices=["geometric_mean", "mean", "max"],
        default="geometric_mean",
        help=(
            "Approximation used if shared-grid cells are not cubic. "
            "Use geometric_mean initially."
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

    parser.add_argument(
        "--no_activation_checkpointing",
        action="store_true",
        help="Disable FNO activation checkpointing; uses more GPU memory.",
    )

    return parser.parse_args()


# ============================================================
# MAIN
# ============================================================

def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "This preview script expects CUDA because the frozen FNO "
            "renderer can be memory-intensive."
        )

    if not (0.02 <= args.sigma <= 0.70):
        raise ValueError("--sigma must be in [0.02, 0.70].")

    if not (0.01 <= args.opacity <= 0.99):
        raise ValueError("--opacity must be in [0.01, 0.99].")

    if not (0.10 <= args.roughness <= 0.90):
        raise ValueError("--roughness must be in [0.10, 0.90].")

    if not all(0.02 <= value <= 1.0 for value in args.base_color):
        raise ValueError(
            "Every --base_color channel must be in [0.02, 1.0]."
        )

    device = torch.device("cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Device:", device)
    print("Output:", args.output_dir)

    # --------------------------------------------------------
    # Frozen learned renderers
    # --------------------------------------------------------

    surface_bundle = load_fno_checkpoint(
        checkpoint_path=args.surface_checkpoint,
        device=device,
        expected_mode="surface",
    )

    volume_bundle = load_fno_checkpoint(
        checkpoint_path=args.volume_checkpoint,
        device=device,
        expected_mode="volume",
    )

    # --------------------------------------------------------
    # Fixed lighting / fixed CT blocks
    # --------------------------------------------------------

    sh_bank = build_sh_bank(device)

    if not (0 <= args.environment_id < sh_bank.shape[0]):
        raise ValueError(
            f"--environment_id must be in [0, {sh_bank.shape[0] - 1}]"
        )

    initial_global_sh = sh_bank[
        args.environment_id
    ].detach().clone()

    blocks, grid_x, grid_y, grid_z = load_fixed_ct_blocks(
        grid_npz_path=args.grid_npz,
        device=device,
        initial_global_sh=initial_global_sh,
        sigma=args.sigma,
        base_color=args.base_color,
        opacity=args.opacity,
        roughness=args.roughness,
        metallic=args.metallic,
        specular=args.specular,
        world_size_policy=args.world_size_policy,
    )

    voxel_scene = FixedVoxelScene(
        blocks=blocks,
        initial_global_sh=initial_global_sh,
        optimize_sh=False,
        root_voxel_size=None,
    ).to(device)

    print(
        f"Created {len(voxel_scene):,} fixed surface blocks."
    )

    # --------------------------------------------------------
    # FNO patch renderer
    # --------------------------------------------------------

    renderer = FixedVoxelRenderer(
        surface_bundle=surface_bundle,
        volume_bundle=volume_bundle,
        fno_radius=FNO_RADIUS,
        fno_batch_size=args.fno_batch_size,
        flip_projection_y=args.flip_projection_y,
        flip_fno_vertical=args.flip_fno_vertical,

        # ROI path is simpler for initial debugging.
        use_tile_renderer=False,

        min_projected_patch_size=1.0,
        active_slice_margin=128.0,
        alive_cull_threshold=0.0,
        use_fno_activation_checkpointing=(
            not args.no_activation_checkpointing
        ),

        # Synthetic camera uses positive Z forward/depth.
        camera_depth_sign=1.0,
    ).to(device)

    # --------------------------------------------------------
    # Synthetic orbit cameras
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

    # Enough distance to fit the object at 45-degree vertical FOV.
    camera_distance = max(2.5 * scene_radius, 1.0)

    print("Scene center:", scene_center)
    print("Scene radius:", scene_radius)
    print("Camera distance:", camera_distance)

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
    # Render and save previews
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

            rgba, diagnostics = renderer.render_scene(
                camera=camera,
                voxel_scene=voxel_scene,
                collect_diagnostics=False,
            )

            visible_rgb = rgba[:, :3]

            rgb_path = args.output_dir / (
                f"fno_{view_name}_rgb.png"
            )

            alpha_path = args.output_dir / (
                f"fno_{view_name}_alpha.png"
            )

            save_rgb(rgb_path, visible_rgb[0])
            save_alpha(alpha_path, rgba[0, 3])

            print(
                f"Saved {view_name}: "
                f"RGB={rgb_path.name}, "
                f"alpha={alpha_path.name}"
            )

    print("Done.")


if __name__ == "__main__":
    main()