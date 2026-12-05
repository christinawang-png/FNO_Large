#!/usr/bin/env python3
"""
Render a turntable MP4 of the full shared-grid tooth scene.

Uses:
    - new 46-feature surface-shell FNO;
    - shared-grid CT/tooth controls;
    - SurfaceOnlyFixedVoxelRenderer;
    - TilePatchRenderer by default;
    - black background;
    - no volume model or volume FNO.

Example:

python render_tooth_turntable_mp4.py \
    --grid_npz ./ct_preprocessed/ct_shared_control_grid.npz \
    --surface_checkpoint ./checkpoints_surface_shell/best.pt \
    --output_mp4 ./ct_preprocessed/tooth_turntable.mp4 \
    --frames 180 \
    --fps 30 \
    --resolution 512 \
    --phi_degrees 65 \
    --camera_distance_scale 2.5
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch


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

from fixed_voxel_scene import FixedVoxelScene

from render_tooth_surface_fno import (
    FNO_RADIUS,
    NUM_GLOBAL_ENVS,
    SyntheticCamera,
    build_sh_bank,
    expected_surface_feature_names,
    load_blocks_from_shared_grid,
    load_surface_checkpoint,
)

from surface_only_fixed_voxel_renderer import (
    SurfaceOnlyFixedVoxelRenderer,
)


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Render a black-background MP4 turntable of the complete "
            "shared-grid tooth scene using a surface-only FNO."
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
        "--output_mp4",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--frames",
        type=int,
        default=180,
    )

    parser.add_argument(
        "--fps",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--phi_degrees",
        type=float,
        default=65.0,
        help=(
            "Fixed camera polar angle. "
            "90 degrees gives a side/equatorial orbit."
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
        help="Number of full 360-degree camera revolutions.",
    )

    parser.add_argument(
        "--camera_distance_scale",
        type=float,
        default=2.5,
        help=(
            "Camera radius as a multiple of the shared-grid bounding radius. "
            "Smaller values make the tooth appear larger."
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
        help="0 means no per-tile patch cap.",
    )

    parser.add_argument(
        "--use_roi_renderer",
        action="store_true",
        help=(
            "Use the memory-efficient ROI path rather than the default "
            "TilePatchRenderer."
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
            "CUDA is required for the tooth turntable renderer."
        )

    if args.frames < 2:
        raise ValueError("--frames must be at least 2.")

    if args.fps <= 0:
        raise ValueError("--fps must be positive.")

    if args.resolution <= 0:
        raise ValueError("--resolution must be positive.")

    if args.camera_distance_scale <= 0.0:
        raise ValueError(
            "--camera_distance_scale must be positive."
        )

    if not (0 <= args.environment_id < NUM_GLOBAL_ENVS):
        raise ValueError(
            f"--environment_id must lie in "
            f"[0, {NUM_GLOBAL_ENVS - 1}]."
        )

    if not (0.0 <= args.metallic <= 1.0):
        raise ValueError("--metallic must be in [0, 1].")

    if not (0.10 <= args.roughness <= 0.90):
        raise ValueError("--roughness must be in [0.10, 0.90].")

    if not (0.01 <= args.opacity <= 0.99):
        raise ValueError("--opacity must be in [0.01, 0.99].")

    if not all(
        0.02 <= channel <= 1.0
        for channel in args.base_color
    ):
        raise ValueError(
            "All --base_color channels must be in [0.02, 1.0]."
        )

    if not args.grid_npz.is_file():
        raise FileNotFoundError(
            f"Shared-grid NPZ not found:\n{args.grid_npz}"
        )

    if not args.surface_checkpoint.is_file():
        raise FileNotFoundError(
            f"Surface checkpoint not found:\n"
            f"{args.surface_checkpoint}"
        )

    args.output_mp4.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device("cuda")

    # --------------------------------------------------------
    # Surface FNO checkpoint.
    # --------------------------------------------------------

    surface_bundle = load_surface_checkpoint(
        checkpoint_path=args.surface_checkpoint,
        device=device,
    )

    expected_features = expected_surface_feature_names()

    if surface_bundle["feature_names"] != expected_features:
        raise RuntimeError(
            "Checkpoint feature ordering does not match the expected "
            "46-feature surface-shell renderer.\n\n"
            f"Expected:\n{expected_features}\n\n"
            f"Checkpoint:\n{surface_bundle['feature_names']}"
        )

    # --------------------------------------------------------
    # Shared lighting and fixed scene blocks.
    # --------------------------------------------------------

    sh_bank = build_sh_bank(device)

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

        use_tile_renderer=not args.use_roi_renderer,
        tile_size=args.tile_size,
        tile_roi_margin=args.tile_roi_margin,
        max_patches_per_tile=max_patches_per_tile,

        min_projected_patch_size=1.0,
        active_slice_margin=128.0,
        alive_cull_threshold=0.0,

        # This script has no backward pass.
        use_fno_activation_checkpointing=False,

        # SyntheticCamera maps visible forward points to positive Z.
        camera_depth_sign=1.0,
    ).to(device)

    # --------------------------------------------------------
    # Full tooth-scene bounding box and camera orbit.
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

    phi = math.radians(float(args.phi_degrees))
    theta_start = math.radians(
        float(args.theta_start_degrees)
    )

    total_theta_span = (
        2.0 * math.pi * float(args.turns)
    )

    compositor_name = (
        "roi"
        if args.use_roi_renderer
        else "tile"
    )

    print("=" * 72)
    print("Shared-grid tooth FNO turntable")
    print("Grid:", args.grid_npz)
    print("Checkpoint:", args.surface_checkpoint)
    print("Output:", args.output_mp4)
    print(f"Active FNO cells: {len(voxel_scene):,}")
    print("Compositor:", compositor_name)
    print("Scene center:", scene_center)
    print(f"Scene radius: {scene_radius:.6f}")
    print(f"Camera distance: {camera_distance:.6f}")
    print(
        f"Frames={args.frames}, FPS={args.fps}, "
        f"resolution={args.resolution}"
    )
    print(
        f"phi={args.phi_degrees:.2f} degrees, "
        f"turns={args.turns:.2f}"
    )
    print("=" * 72)

    # --------------------------------------------------------
    # MP4 output.
    # --------------------------------------------------------

    with torch.no_grad():
        with imageio.get_writer(
            args.output_mp4,
            fps=int(args.fps),
            codec="libx264",
            quality=8,
            macro_block_size=1,
        ) as writer:
            for frame_index in range(args.frames):
                # Exclude duplicated final frame at theta=2*pi.
                fraction = (
                    float(frame_index)
                    / float(args.frames)
                )

                theta = theta_start + (
                    fraction * total_theta_span
                )

                direction = np.array(
                    [
                        math.sin(phi) * math.cos(theta),
                        math.sin(phi) * math.sin(theta),
                        math.cos(phi),
                    ],
                    dtype=np.float32,
                )

                eye = scene_center + (
                    camera_distance * direction
                )

                camera = SyntheticCamera(
                    eye_xyz=eye,
                    target_xyz=scene_center,
                    image_width=args.resolution,
                    image_height=args.resolution,
                    fov_degrees=args.fov_degrees
                    if hasattr(args, "fov_degrees")
                    else 45.0,
                    device=device,
                )

                rgba, _ = renderer(
                    camera,
                    voxel_scene,
                )

                # The rendered RGB is premultiplied. Over a black background:
                #
                # visible_rgb = premultiplied_rgb +
                #               (1 - alpha) * black
                #             = premultiplied_rgb.
                visible_rgb = rgba[
                    0,
                    :3,
                ].clamp(0.0, 1.0)

                frame_hwc = (
                    visible_rgb
                    .permute(1, 2, 0)
                    .detach()
                    .cpu()
                    .numpy()
                )

                frame_u8 = (
                    np.clip(frame_hwc, 0.0, 1.0)
                    * 255.0
                    + 0.5
                ).astype(np.uint8)

                writer.append_data(frame_u8)

                if (
                    frame_index == 0
                    or (frame_index + 1) % 20 == 0
                    or frame_index == args.frames - 1
                ):
                    print(
                        f"[{frame_index + 1}/{args.frames}] "
                        f"theta={math.degrees(theta):.2f} degrees"
                    )

    print("Saved MP4:", args.output_mp4)
    print("Done.")


if __name__ == "__main__":
    main()