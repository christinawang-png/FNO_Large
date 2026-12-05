#!/usr/bin/env python3
"""
Render a looping camera interpolation video from a saved shared-grid
optimization checkpoint.

The video path is:

    training camera A -> training camera B -> training camera A

The scene is rebuilt deterministically from the checkpoint's saved
initialization arguments and trained 3DGS model, then its optimized
scene_state is loaded.

Example:

python render_shared_grid_camera_loop.py \
    -s /path/to/colmap_dataset \
    --model_path /path/to/trained_3dgs_output \
    --checkpoint ./shared_grid_opt/checkpoint_iter_002000_final.pt \
    --surface_checkpoint ./checkpoints_surface_shell/best.pt \
    --camera_a 0 \
    --camera_b 20 \
    --output_mp4 ./shared_grid_opt/camera_0_to_20_loop.mp4 \
    --frames_per_leg 120 \
    --fps 30 \
    --video_resolution 512
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch


# ============================================================
# PATH SETUP
# ============================================================

REPO_DIR = Path(__file__).resolve().parent
FNO_ROOT = REPO_DIR.parent

sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(FNO_ROOT))


# ============================================================
# PROJECT IMPORTS
# ============================================================

from arguments import ModelParams
from scene import GaussianModel, Scene

from fixed_voxel_scene import FixedVoxelScene
from utils.graphics_utils import getProjectionMatrix

from optimize_shared_grid_scene import (
    SharedGridSurfaceRenderer,
    build_candidate_blocks,
    get_gaussian_rgb,
    inverse_tanh_controls,
)

from shared_grid_gaussian_init import (
    initialize_shared_grid_from_gaussians,
)

from render_tooth_surface_fno import (
    FNO_RADIUS,
    build_sh_bank,
    expected_surface_feature_names,
    load_surface_checkpoint,
)


# ============================================================
# CAMERA ORIENTATION INTERPOLATION
# ============================================================

def normalize_quaternion(quaternion):
    quaternion = np.asarray(quaternion, dtype=np.float64)

    norm = np.linalg.norm(quaternion)

    if norm < 1e-12:
        raise ValueError("Cannot normalize zero quaternion.")

    return quaternion / norm


def rotation_matrix_to_quaternion(rotation):
    """
    Convert a 3x3 rotation matrix to a unit quaternion [w, x, y, z].

    The matrix is interpreted as a standard orthonormal basis matrix.
    """
    rotation = np.asarray(rotation, dtype=np.float64)

    trace = float(np.trace(rotation))

    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0

        w = 0.25 * s
        x = (rotation[2, 1] - rotation[1, 2]) / s
        y = (rotation[0, 2] - rotation[2, 0]) / s
        z = (rotation[1, 0] - rotation[0, 1]) / s

    elif (
        rotation[0, 0] > rotation[1, 1]
        and rotation[0, 0] > rotation[2, 2]
    ):
        s = math.sqrt(
            1.0
            + rotation[0, 0]
            - rotation[1, 1]
            - rotation[2, 2]
        ) * 2.0

        w = (rotation[2, 1] - rotation[1, 2]) / s
        x = 0.25 * s
        y = (rotation[0, 1] + rotation[1, 0]) / s
        z = (rotation[0, 2] + rotation[2, 0]) / s

    elif rotation[1, 1] > rotation[2, 2]:
        s = math.sqrt(
            1.0
            + rotation[1, 1]
            - rotation[0, 0]
            - rotation[2, 2]
        ) * 2.0

        w = (rotation[0, 2] - rotation[2, 0]) / s
        x = (rotation[0, 1] + rotation[1, 0]) / s
        y = 0.25 * s
        z = (rotation[1, 2] + rotation[2, 1]) / s

    else:
        s = math.sqrt(
            1.0
            + rotation[2, 2]
            - rotation[0, 0]
            - rotation[1, 1]
        ) * 2.0

        w = (rotation[1, 0] - rotation[0, 1]) / s
        x = (rotation[0, 2] + rotation[2, 0]) / s
        y = (rotation[1, 2] + rotation[2, 1]) / s
        z = 0.25 * s

    return normalize_quaternion(
        np.array([w, x, y, z], dtype=np.float64)
    )


def quaternion_to_rotation_matrix(quaternion):
    """Convert unit quaternion [w, x, y, z] to a 3x3 rotation matrix."""
    w, x, y, z = normalize_quaternion(quaternion)

    return np.array(
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ],
        dtype=np.float64,
    )


def slerp(quaternion_a, quaternion_b, t):
    """
    Spherical interpolation between two unit quaternions.

    t=0 -> quaternion_a
    t=1 -> quaternion_b
    """
    qa = normalize_quaternion(quaternion_a)
    qb = normalize_quaternion(quaternion_b)

    dot = float(np.dot(qa, qb))

    # q and -q represent the same orientation. Pick shortest path.
    if dot < 0.0:
        qb = -qb
        dot = -dot

    dot = float(np.clip(dot, -1.0, 1.0))

    # Nearly identical: normalized linear interpolation is stable.
    if dot > 0.9995:
        return normalize_quaternion(
            qa + float(t) * (qb - qa)
        )

    angle = math.acos(dot)
    sin_angle = math.sin(angle)

    weight_a = math.sin((1.0 - float(t)) * angle) / sin_angle
    weight_b = math.sin(float(t) * angle) / sin_angle

    return normalize_quaternion(
        weight_a * qa + weight_b * qb
    )


# ============================================================
# INTERPOLATED 3DGS-STYLE CAMERA
# ============================================================

class InterpolatedCamera:
    """
    Camera compatible with SharedGridSurfaceRenderer.

    It exposes:

        camera_center
        world_view_transform
        full_proj_transform
        image_width
        image_height

    The input 3DGS cameras use row-vector transforms:

        world_point_h @ world_view_transform
        world_point_h @ full_proj_transform

    The upper-left 3x3 world-view block contains camera basis vectors as
    columns in this convention. We slerp this orthonormal basis and linearly
    interpolate camera centers and FOV values.
    """

    def __init__(
        self,
        camera_a,
        camera_b,
        t,
        *,
        image_width,
        image_height,
        device,
    ):
        t = float(t)

        self.image_width = int(image_width)
        self.image_height = int(image_height)

        center_a = (
            camera_a.camera_center.detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        center_b = (
            camera_b.camera_center.detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        center = (
            (1.0 - t) * center_a
            + t * center_b
        )

        basis_a = (
            camera_a.world_view_transform[:3, :3]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        basis_b = (
            camera_b.world_view_transform[:3, :3]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        quaternion_a = rotation_matrix_to_quaternion(basis_a)
        quaternion_b = rotation_matrix_to_quaternion(basis_b)

        basis = quaternion_to_rotation_matrix(
            slerp(quaternion_a, quaternion_b, t)
        )

        center_tensor = torch.tensor(
            center,
            dtype=torch.float32,
            device=device,
        )

        basis_tensor = torch.tensor(
            basis,
            dtype=torch.float32,
            device=device,
        )

        world_view = torch.eye(
            4,
            dtype=torch.float32,
            device=device,
        )

        # Preserve original 3DGS row-vector convention.
        world_view[:3, :3] = basis_tensor

        world_view[3, 0] = -torch.dot(
            center_tensor,
            basis_tensor[:, 0],
        )

        world_view[3, 1] = -torch.dot(
            center_tensor,
            basis_tensor[:, 1],
        )

        world_view[3, 2] = -torch.dot(
            center_tensor,
            basis_tensor[:, 2],
        )

        self.camera_center = center_tensor
        self.world_view_transform = world_view

        # Standard Gaussian Splatting camera objects use FoVx/FoVy.
        fov_x_a = float(camera_a.FoVx)
        fov_x_b = float(camera_b.FoVx)

        fov_y_a = float(camera_a.FoVy)
        fov_y_b = float(camera_b.FoVy)

        fov_x = (
            (1.0 - t) * fov_x_a
            + t * fov_x_b
        )

        fov_y = (
            (1.0 - t) * fov_y_a
            + t * fov_y_b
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
# OUTPUT HELPERS
# ============================================================

def rgba_to_black_background_rgb(rgba):
    """
    FNO RGB is premultiplied. Over black:

        visible_rgb = premultiplied_rgb
    """
    return rgba[:, :3].clamp(0.0, 1.0)


def make_video_frame(rgb_chw):
    """Convert [3,H,W] float image to uint8 HWC."""
    rgb_hwc = (
        rgb_chw.detach()
        .cpu()
        .numpy()
        .transpose(1, 2, 0)
    )

    return (
        np.clip(rgb_hwc, 0.0, 1.0)
        * 255.0
        + 0.5
    ).astype(np.uint8)


# ============================================================
# CHECKPOINT SCENE RECONSTRUCTION
# ============================================================

def checkpoint_arg(checkpoint_args, name, default=None):
    """
    Read a saved argparse value from checkpoint metadata.
    """
    if name in checkpoint_args:
        return checkpoint_args[name]

    if default is not None:
        return default

    raise KeyError(
        f"Checkpoint args do not contain required key '{name}'."
    )


def rebuild_shared_grid_scene(
    checkpoint,
    gaussian_model,
    *,
    device,
):
    """
    Deterministically rebuild fixed candidate topology from checkpoint args,
    then load optimized scene state.

    This requires the checkpoint to have been written by the rewritten
    optimize_shared_grid_scene.py script.
    """
    if "args" not in checkpoint:
        raise KeyError(
            "Checkpoint has no saved args. Cannot recreate grid topology."
        )

    checkpoint_args = checkpoint["args"]

    gaussian_xyz = gaussian_model.get_xyz.detach()
    gaussian_scales = gaussian_model.get_scaling.detach()
    gaussian_opacity = gaussian_model.get_opacity.detach().squeeze(-1)
    gaussian_rgb = get_gaussian_rgb(gaussian_model)

    saved_max_gaussians = checkpoint_arg(
        checkpoint_args,
        "max_gaussians",
        0,
    )

    max_gaussians = (
        None
        if int(saved_max_gaussians) <= 0
        else int(saved_max_gaussians)
    )

    initialization = initialize_shared_grid_from_gaussians(
        gaussian_xyz=gaussian_xyz,
        gaussian_scales=gaussian_scales,
        gaussian_opacity=gaussian_opacity,
        gaussian_rgb=gaussian_rgb,

        cell_size=float(
            checkpoint_arg(checkpoint_args, "cell_size")
        ),

        opacity_threshold=float(
            checkpoint_arg(
                checkpoint_args,
                "opacity_threshold",
                0.05,
            )
        ),

        max_scale_percentile=float(
            checkpoint_arg(
                checkpoint_args,
                "max_scale_percentile",
                0.95,
            )
        ),

        max_gaussians=max_gaussians,

        surface_density_threshold=float(
            checkpoint_arg(
                checkpoint_args,
                "surface_density_threshold",
            )
        ),

        candidate_density_threshold=float(
            checkpoint_arg(
                checkpoint_args,
                "candidate_density_threshold",
            )
        ),

        density_radius_cutoff=float(
            checkpoint_arg(
                checkpoint_args,
                "density_radius_cutoff",
                4.0,
            )
        ),

        dilation_cells=int(
            checkpoint_arg(
                checkpoint_args,
                "dilation_cells",
                1,
            )
        ),

        device=device,
    )

    saved_indices = checkpoint[
        "candidate_cell_indices_zyx"
    ].to(
        device=device,
        dtype=torch.long,
    )

    current_indices = (
        initialization.candidate_cell_indices_zyx
        .to(device=device, dtype=torch.long)
    )

    if not torch.equal(saved_indices, current_indices):
        raise RuntimeError(
            "Candidate-cell topology rebuilt from 3DGS does not match "
            "the checkpoint. Use the identical trained 3DGS checkpoint "
            "and initialization implementation/settings."
        )

    sh_bank = build_sh_bank(device)
    initial_global_sh = sh_bank[0].detach().clone()

    blocks, root_voxel_size = build_candidate_blocks(
        initialization,
        initial_global_sh,
        device,

        initial_opacity=0.5,
        initial_roughness=0.6,
        initial_metallic=0.0,
        initial_specular=0.5,
    )

    optimize_env = bool(
        checkpoint.get("optimize_env", False)
    )

    voxel_scene = FixedVoxelScene(
        blocks=blocks,
        initial_global_sh=initial_global_sh,
        optimize_sh=optimize_env,
        root_voxel_size=root_voxel_size,
    ).to(device)

    initial_controls = (
        initialization.shared_control_grid_zyx
        .detach()
        .clone()
    )

    voxel_scene.raw_shared_grid = torch.nn.Parameter(
        inverse_tanh_controls(initial_controls)
    )

    voxel_scene.register_buffer(
        "initial_shared_controls",
        initial_controls,
    )

    voxel_scene.load_state_dict(
        checkpoint["scene_state"],
        strict=True,
    )

    candidate_indices = (
        initialization.candidate_cell_indices_zyx
        .long()
        .to(device)
    )

    candidate_centers = torch.stack(
        [
            0.5
            * (
                initialization.grid_x[
                    candidate_indices[:, 2]
                ]
                + initialization.grid_x[
                    candidate_indices[:, 2] + 1
                ]
            ),

            0.5
            * (
                initialization.grid_y[
                    candidate_indices[:, 1]
                ]
                + initialization.grid_y[
                    candidate_indices[:, 1] + 1
                ]
            ),

            0.5
            * (
                initialization.grid_z[
                    candidate_indices[:, 0]
                ]
                + initialization.grid_z[
                    candidate_indices[:, 0] + 1
                ]
            ),
        ],
        dim=1,
    )

    candidate_world_sizes = torch.full(
        (candidate_indices.shape[0],),
        float(root_voxel_size),
        dtype=torch.float32,
        device=device,
    )

    return (
        voxel_scene,
        initialization,
        candidate_indices,
        candidate_centers,
        candidate_world_sizes,
    )


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Render a looping interpolation between two 3DGS training "
            "cameras using a saved shared-grid FNO scene checkpoint."
        )
    )

    lp = ModelParams(parser)

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help=(
            "Checkpoint written by optimize_shared_grid_scene.py."
        ),
    )

    parser.add_argument(
        "--surface_checkpoint",
        type=Path,
        required=True,
        help="Frozen 46-feature surface-shell FNO checkpoint.",
    )

    parser.add_argument(
        "--output_mp4",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--gaussian_iteration",
        type=int,
        default=None,
        help=(
            "Optional trained 3DGS iteration override. "
            "Default uses the value stored in the optimization checkpoint."
        ),
    )

    parser.add_argument(
        "--camera_a",
        type=int,
        required=True,
        help="Index in Scene.getTrainCameras(scale=1.0).",
    )

    parser.add_argument(
        "--camera_b",
        type=int,
        required=True,
        help="Index in Scene.getTrainCameras(scale=1.0).",
    )

    parser.add_argument(
        "--frames_per_leg",
        type=int,
        default=120,
        help=(
            "Frames for A->B and another frames_per_leg for B->A."
        ),
    )

    parser.add_argument(
        "--fps",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--video_resolution",
        type=int,
        default=512,
        help=(
            "Square render/video resolution. Named differently from "
            "3DGS ModelParams --resolution to avoid argparse conflict."
        ),
    )

    parser.add_argument(
        "--opacity_cap",
        type=float,
        default=0.99,
        help=(
            "Physical opacity cap used during video rendering. "
            "Use 0.99 for final-scene visualization."
        ),
    )

    parser.add_argument(
        "--fno_batch_size",
        type=int,
        default=16,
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
        help="0 means no explicit cap.",
    )

    parser.add_argument(
        "--camera_depth_sign",
        type=float,
        default=None,
        choices=[-1.0, 1.0],
        help=(
            "Optional depth-sign override. Default uses checkpoint args."
        ),
    )

    parser.add_argument(
        "--flip_projection_y",
        action="store_true",
        help=(
            "Override projection Y flip. If omitted, checkpoint setting "
            "is used."
        ),
    )

    parser.add_argument(
        "--flip_fno_vertical",
        action="store_true",
        help=(
            "Override local FNO vertical flip. If omitted, checkpoint "
            "setting is used."
        ),
    )

    return parser, lp


# ============================================================
# MAIN
# ============================================================

def main():
    parser, lp = parse_args()
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")

    if args.frames_per_leg < 2:
        raise ValueError(
            "--frames_per_leg must be at least 2."
        )

    if args.fps <= 0:
        raise ValueError("--fps must be positive.")

    if args.video_resolution <= 0:
        raise ValueError(
            "--video_resolution must be positive."
        )

    if not (0.01 <= args.opacity_cap <= 0.99):
        raise ValueError(
            "--opacity_cap must be in [0.01, 0.99]."
        )

    if not args.checkpoint.is_file():
        raise FileNotFoundError(
            f"Optimization checkpoint not found:\n{args.checkpoint}"
        )

    if not args.surface_checkpoint.is_file():
        raise FileNotFoundError(
            f"Surface checkpoint not found:\n"
            f"{args.surface_checkpoint}"
        )

    device = torch.device("cuda")

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=False,
    )

    checkpoint_args = checkpoint.get("args", {})

    args.output_mp4.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Frozen FNO.
    # --------------------------------------------------------

    surface_bundle = load_surface_checkpoint(
        args.surface_checkpoint,
        device,
    )

    if (
        surface_bundle["feature_names"]
        != expected_surface_feature_names()
    ):
        raise RuntimeError(
            "Surface checkpoint does not use expected 46-feature layout."
        )

    # --------------------------------------------------------
    # Load original trained 3DGS model and cameras.
    # --------------------------------------------------------

    scene_args = lp.extract(args)

    if not scene_args.model_path:
        raise ValueError(
            "Provide --model_path for the trained 3DGS output."
        )

    if args.gaussian_iteration is None:
        gaussian_iteration = int(
            checkpoint_arg(
                checkpoint_args,
                "gaussian_iteration",
                -1,
            )
        )
    else:
        gaussian_iteration = int(args.gaussian_iteration)

    gaussian_model = GaussianModel(args.sh_degree)

    scene = Scene(
        scene_args,
        gaussian_model,
        load_iteration=gaussian_iteration,
        shuffle=False,
        resolution_scales=[1.0],
    )

    train_cameras = scene.getTrainCameras(scale=1.0)

    if not (
        0 <= args.camera_a < len(train_cameras)
    ):
        raise IndexError(
            f"--camera_a={args.camera_a} is invalid for "
            f"{len(train_cameras)} training cameras."
        )

    if not (
        0 <= args.camera_b < len(train_cameras)
    ):
        raise IndexError(
            f"--camera_b={args.camera_b} is invalid for "
            f"{len(train_cameras)} training cameras."
        )

    camera_a = train_cameras[args.camera_a]
    camera_b = train_cameras[args.camera_b]

    # --------------------------------------------------------
    # Rebuild optimized shared-grid scene.
    # --------------------------------------------------------

    (
        voxel_scene,
        initialization,
        candidate_indices,
        candidate_centers,
        candidate_world_sizes,
    ) = rebuild_shared_grid_scene(
        checkpoint,
        gaussian_model,
        device=device,
    )

    saved_depth_sign = float(
        checkpoint_arg(
            checkpoint_args,
            "camera_depth_sign",
            -1.0,
        )
    )

    camera_depth_sign = (
        saved_depth_sign
        if args.camera_depth_sign is None
        else float(args.camera_depth_sign)
    )

    # These use checkpoint settings unless explicitly supplied as flags.
    flip_projection_y = (
        bool(args.flip_projection_y)
        or bool(
            checkpoint_arg(
                checkpoint_args,
                "flip_projection_y",
                False,
            )
        )
    )

    flip_fno_vertical = (
        bool(args.flip_fno_vertical)
        or bool(
            checkpoint_arg(
                checkpoint_args,
                "flip_fno_vertical",
                False,
            )
        )
    )

    max_patches_per_tile = (
        None
        if args.max_patches_per_tile <= 0
        else int(args.max_patches_per_tile)
    )

    renderer = SharedGridSurfaceRenderer(
        surface_bundle=surface_bundle,
        candidate_cell_indices_zyx=candidate_indices,
        candidate_centers_xyz=candidate_centers,
        candidate_world_sizes=candidate_world_sizes,

        fno_radius=FNO_RADIUS,
        fno_batch_size=args.fno_batch_size,

        tile_size=args.tile_size,
        tile_roi_margin=args.tile_roi_margin,
        max_patches_per_tile=max_patches_per_tile,

        camera_depth_sign=camera_depth_sign,
        flip_projection_y=flip_projection_y,
        flip_fno_vertical=flip_fno_vertical,

        surface_gate_sharpness=float(
            checkpoint_arg(
                checkpoint_args,
                "surface_gate_sharpness",
                20.0,
            )
        ),

        # Inference only; no need for activation checkpointing.
        use_fno_activation_checkpointing=False,
    ).to(device)

    # --------------------------------------------------------
    # Build seamless A->B->A interpolation path.
    # --------------------------------------------------------

    frames_per_leg = int(args.frames_per_leg)

    # Excluding endpoint avoids duplicated B at direction reversal.
    forward_t = np.linspace(
        0.0,
        1.0,
        frames_per_leg,
        endpoint=False,
    )

    # Starts at B, excludes final A because the video loops naturally
    # from final near-A frame back to first exact-A frame.
    reverse_t = np.linspace(
        1.0,
        0.0,
        frames_per_leg,
        endpoint=False,
    )

    interpolation_t = np.concatenate(
        [forward_t, reverse_t],
        axis=0,
    )

    print("=" * 72)
    print("Shared-grid camera interpolation loop")
    print("Optimization checkpoint:", args.checkpoint)
    print("Surface FNO:", args.surface_checkpoint)
    print(
        f"Training camera A: {args.camera_a} "
        f"({getattr(camera_a, 'image_name', 'unknown')})"
    )
    print(
        f"Training camera B: {args.camera_b} "
        f"({getattr(camera_b, 'image_name', 'unknown')})"
    )
    print(f"Total video frames: {len(interpolation_t)}")
    print(f"FPS: {args.fps}")
    print(f"Video resolution: {args.video_resolution}")
    print(f"Candidate cells: {len(voxel_scene):,}")
    print(f"Opacity cap: {args.opacity_cap:.3f}")
    print(f"Depth sign: {camera_depth_sign:+.1f}")
    print("=" * 72)

    # --------------------------------------------------------
    # Render MP4.
    # --------------------------------------------------------

    with torch.no_grad():
        with imageio.get_writer(
            args.output_mp4,
            fps=int(args.fps),
            codec="libx264",
            quality=8,
            macro_block_size=1,
        ) as writer:
            for frame_index, t in enumerate(interpolation_t):
                camera = InterpolatedCamera(
                    camera_a,
                    camera_b,
                    t,

                    image_width=args.video_resolution,
                    image_height=args.video_resolution,
                    device=device,
                )

                rgba = renderer(
                    camera,
                    voxel_scene,
                    opacity_cap=args.opacity_cap,
                )

                visible_rgb = rgba_to_black_background_rgb(rgba)

                writer.append_data(
                    make_video_frame(visible_rgb[0])
                )

                if (
                    frame_index == 0
                    or (frame_index + 1) % 20 == 0
                    or frame_index == len(interpolation_t) - 1
                ):
                    print(
                        f"[{frame_index + 1}/"
                        f"{len(interpolation_t)}] "
                        f"t={float(t):.4f}"
                    )

    metadata_path = (
        args.output_mp4.parent
        / f"{args.output_mp4.stem}_metadata.txt"
    )

    with open(metadata_path, "w") as file:
        file.write(
            f"optimization_checkpoint={args.checkpoint}\n"
        )
        file.write(
            f"surface_checkpoint={args.surface_checkpoint}\n"
        )
        file.write(
            f"gaussian_iteration={gaussian_iteration}\n"
        )
        file.write(f"camera_a={args.camera_a}\n")
        file.write(f"camera_b={args.camera_b}\n")
        file.write(
            f"frames_per_leg={frames_per_leg}\n"
        )
        file.write(f"fps={args.fps}\n")
        file.write(
            f"video_resolution={args.video_resolution}\n"
        )
        file.write(
            f"opacity_cap={args.opacity_cap}\n"
        )
        file.write(
            f"camera_depth_sign={camera_depth_sign}\n"
        )

    print("Saved MP4:", args.output_mp4)
    print("Saved metadata:", metadata_path)
    print("Done.")


if __name__ == "__main__":
    main()