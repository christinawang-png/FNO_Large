#!/usr/bin/env python3
"""
Test fixed shared-grid initialization from a trained 3DGS scene.

Pipeline:
    trained 3DGS Gaussians
        -> GPU-vectorized shared scalar-grid initialization
        -> initial sign-changing shared-grid cells
        -> frozen surface-only FNO patches
        -> memory-efficient tile/ROI compositing
        -> FNO render compared with actual 3DGS training-camera target

This is an initialization/render diagnostic only. It does not optimize.

Example:

python test_shared_grid_gaussian_initialization.py \
    -s /path/to/colmap_dataset \
    --model_path /path/to/trained_3dgs_output \
    --gaussian_iteration 30000 \
    --surface_checkpoint /path/to/checkpoints_surface_shell/best.pt \
    --output_dir ./shared_grid_3dgs_test \
    --cell_size 0.10 \
    --support_sigma 3.0 \
    --candidate_band_sigma 1.0 \
    --dilation_cells 1 \
    --initial_opacity 0.10 \
    --num_cameras 4 \
    --resolution 512

For tile rendering, do not add --use_roi_renderer.
For ROI rendering, add:
    --use_roi_renderer
"""

from __future__ import annotations

import argparse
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
# 3DGS / PROJECT IMPORTS
# ============================================================

from arguments import ModelParams
from scene import GaussianModel, Scene

from fixed_voxel_parameters import FixedVoxelBlock
from fixed_voxel_scene import FixedVoxelScene

from shared_grid_gaussian_init import (
    active_surface_cells_from_control_grid,
    initialize_shared_grid_from_gaussians,
    print_shared_grid_initialization_summary,
)

from surface_only_fixed_voxel_renderer import (
    SurfaceOnlyFixedVoxelRenderer,
)

from render_tooth_surface_fno import (
    FNO_RADIUS,
    NUM_GLOBAL_ENVS,
    build_sh_bank,
    expected_surface_feature_names,
    load_surface_checkpoint,
)


# ============================================================
# GAUSSIAN COLOR EXTRACTION
# ============================================================

@torch.no_grad()
def get_gaussian_rgb(gaussian_model):
    """
    Best-effort extraction of learned 3DGS RGB values in [0,1].

    Uses common GaussianModel APIs, then falls back to DC SH coefficients.
    """
    if hasattr(gaussian_model, "get_colors"):
        colors = gaussian_model.get_colors.detach()
        return colors.clamp(0.0, 1.0)

    if hasattr(gaussian_model, "get_rgb"):
        colors = gaussian_model.get_rgb.detach()
        return colors.clamp(0.0, 1.0)

    if hasattr(gaussian_model, "get_features"):
        features = gaussian_model.get_features.detach()

        # Standard 3DGS layout commonly has DC coefficient in [:, 0, :].
        if features.ndim == 3 and features.shape[1] >= 1:
            dc_coefficients = features[:, 0, :]

            try:
                from utils.sh_utils import SH2RGB

                return SH2RGB(dc_coefficients).clamp(0.0, 1.0)

            except Exception as exc:
                raise RuntimeError(
                    "Found Gaussian SH features but could not convert "
                    f"DC coefficients using SH2RGB: {exc}"
                ) from exc

    raise RuntimeError(
        "Could not extract Gaussian RGB values. Expected get_colors, "
        "get_rgb, or get_features with SH/DC coefficients."
    )


# ============================================================
# IMAGE OUTPUT
# ============================================================

def save_rgb(path, rgb_chw):
    """Save [3,H,W] float RGB data as PNG."""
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
    """Save [H,W] alpha data as grayscale RGB PNG."""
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


def resize_rgb_chw(rgb_chw, output_resolution):
    """
    Resize [3,H,W] to square output resolution for convenient comparison.
    """
    if output_resolution is None:
        return rgb_chw

    output_resolution = int(output_resolution)

    if (
        rgb_chw.shape[-2] == output_resolution
        and rgb_chw.shape[-1] == output_resolution
    ):
        return rgb_chw

    return torch.nn.functional.interpolate(
        rgb_chw.unsqueeze(0),
        size=(output_resolution, output_resolution),
        mode="bilinear",
        align_corners=False,
    )[0]


# ============================================================
# SHARED GRID SERIALIZATION
# ============================================================

@torch.no_grad()
def controls_for_cell_indices(
    control_grid_zyx,
    cell_indices_zyx,
):
    """
    Vectorized extraction of eight shared controls for cell indices [N,3].

    Output order matches the local FNO convention:

        ctrl_0_0_0, ctrl_0_0_1,
        ctrl_0_1_0, ctrl_0_1_1,
        ctrl_1_0_0, ctrl_1_0_1,
        ctrl_1_1_0, ctrl_1_1_1
    """
    z = cell_indices_zyx[:, 0].long()
    y = cell_indices_zyx[:, 1].long()
    x = cell_indices_zyx[:, 2].long()

    return torch.stack(
        [
            control_grid_zyx[z, y, x],
            control_grid_zyx[z, y, x + 1],
            control_grid_zyx[z, y + 1, x],
            control_grid_zyx[z, y + 1, x + 1],
            control_grid_zyx[z + 1, y, x],
            control_grid_zyx[z + 1, y, x + 1],
            control_grid_zyx[z + 1, y + 1, x],
            control_grid_zyx[z + 1, y + 1, x + 1],
        ],
        dim=1,
    )


@torch.no_grad()
def save_initialization_npz(
    output_path,
    initialization,
    active_cell_indices_zyx,
    active_cell_controls,
):
    """
    Save both broad candidates and initially visible sign-changing cells.

    The active arrays allow the existing tooth/shared-grid renderer format
    to inspect this initialization if desired.
    """
    np.savez_compressed(
        output_path,

        # Shared scalar field.
        control_grid_zyx=(
            initialization.shared_control_grid_zyx
            .detach()
            .cpu()
            .numpy()
        ),

        raw_signed_distance_sigma_zyx=(
            initialization.raw_signed_distance_sigma_zyx
            .detach()
            .cpu()
            .numpy()
        ),

        grid_x=initialization.grid_x.detach().cpu().numpy(),
        grid_y=initialization.grid_y.detach().cpu().numpy(),
        grid_z=initialization.grid_z.detach().cpu().numpy(),

        # Initially sign-changing F=0 cells.
        active_cell_indices_zyx=(
            active_cell_indices_zyx.detach().cpu().numpy()
        ),

        active_cell_controls=(
            active_cell_controls.detach().cpu().numpy()
        ),

        # Broad fixed optimization topology.
        candidate_cell_mask_zyx=(
            initialization.candidate_cell_mask_zyx
            .detach()
            .cpu()
            .numpy()
        ),

        candidate_cell_indices_zyx=(
            initialization.candidate_cell_indices_zyx
            .detach()
            .cpu()
            .numpy()
        ),

        candidate_cell_colors_rgb=(
            initialization.candidate_cell_colors_rgb
            .detach()
            .cpu()
            .numpy()
        ),

        candidate_cell_support=(
            initialization.candidate_cell_support
            .detach()
            .cpu()
            .numpy()
        ),

        cell_size_xyz=(
            initialization.cell_size_xyz
            .detach()
            .cpu()
            .numpy()
        ),

        gaussian_keep_indices=(
            initialization.gaussian_keep_indices
            .detach()
            .cpu()
            .numpy()
        ),
    )


# ============================================================
# FNO BLOCK CREATION
# ============================================================

@torch.no_grad()
def make_initial_surface_blocks(
    initialization,
    active_cell_indices_zyx,
    active_cell_controls,
    initial_global_sh,
    *,
    initial_opacity,
    initial_roughness,
    initial_metallic,
    initial_specular,
    world_size_policy,
    device,
):
    """
    Create FNO blocks only for initially sign-changing cells.

    Important:
        The future optimizer should instead retain all broad candidate cells.
        This render diagnostic only shows the initial visible F=0 support.
    """
    cell_size_xyz = initialization.cell_size_xyz

    if world_size_policy == "geometric_mean":
        world_size = float(
            torch.prod(cell_size_xyz).pow(1.0 / 3.0).item()
        )

    elif world_size_policy == "mean":
        world_size = float(cell_size_xyz.mean().item())

    elif world_size_policy == "max":
        world_size = float(cell_size_xyz.max().item())

    else:
        raise ValueError(
            f"Unknown world_size_policy={world_size_policy!r}"
        )

    grid_x = initialization.grid_x
    grid_y = initialization.grid_y
    grid_z = initialization.grid_z

    # Build an RGB color grid from broad candidate colors.
    #
    # Every initial surface cell is guaranteed to be in the candidate mask
    # because include_initial_surface_cells=True by default.
    color_grid_zyx = torch.zeros(
        *initialization.candidate_cell_mask_zyx.shape,
        3,
        dtype=torch.float32,
        device=device,
    )

    candidate_indices = initialization.candidate_cell_indices_zyx

    color_grid_zyx[
        candidate_indices[:, 0],
        candidate_indices[:, 1],
        candidate_indices[:, 2],
    ] = initialization.candidate_cell_colors_rgb

    z = active_cell_indices_zyx[:, 0].long()
    y = active_cell_indices_zyx[:, 1].long()
    x = active_cell_indices_zyx[:, 2].long()

    active_colors = color_grid_zyx[z, y, x]

    centers_xyz = torch.stack(
        [
            0.5 * (grid_x[x] + grid_x[x + 1]),
            0.5 * (grid_y[y] + grid_y[y + 1]),
            0.5 * (grid_z[z] + grid_z[z + 1]),
        ],
        dim=1,
    )

    blocks = []

    # Creating PyTorch Modules necessarily uses a Python loop. The expensive
    # Gaussian/grid initialization above is vectorized; this loop only builds
    # one registered block object per visible FNO cell.
    for index in range(active_cell_indices_zyx.shape[0]):
        cell_z, cell_y, cell_x = [
            int(value)
            for value in active_cell_indices_zyx[index].tolist()
        ]

        rgb = active_colors[index].clamp(0.02, 1.0)

        block = FixedVoxelBlock(
            center=centers_xyz[index],
            world_size=world_size,
            ctrl_values=active_cell_controls[index].clamp(
                -0.48,
                0.48,
            ),

            # Retained only because FixedVoxelBlock still has this legacy
            # constructor argument. The new 46-feature surface model ignores
            # sigma completely.
            sigma=0.08,

            base_color_r=float(rgb[0]),
            base_color_g=float(rgb[1]),
            base_color_b=float(rgb[2]),

            # Early transparent geometry phase.
            opacity=float(initial_opacity),

            roughness=float(initial_roughness),
            sh_values=initial_global_sh,
            metallic=float(initial_metallic),
            specular=float(initial_specular),

            level=0,
            grid_index=(cell_x, cell_y, cell_z),
            parent_key=None,

            initial_alive_probability=0.9999,
            initial_volume_probability=0.0001,
            optimize_environment=False,
        ).to(device)

        blocks.append(block)

    return blocks, world_size


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Initialize a fixed shared grid from trained 3DGS Gaussians "
            "and render initial surface-FNO previews."
        )
    )

    # Standard 3DGS source/model arguments.
    lp = ModelParams(parser)

    parser.add_argument(
        "--gaussian_iteration",
        type=int,
        default=-1,
        help=(
            "Trained 3DGS point-cloud iteration to load. "
            "-1 means latest, if supported by this 3DGS Scene implementation."
        ),
    )

    parser.add_argument(
        "--surface_checkpoint",
        type=Path,
        required=True,
        help="New 46-feature surface-shell FNO checkpoint.",
    )

    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
    )

    # --------------------------------------------------------
    # Fixed grid resolution/support.
    # --------------------------------------------------------

    parser.add_argument(
        "--cell_size",
        type=float,
        required=True,
        help=(
            "Fixed shared-grid cell size in 3DGS world coordinates. "
            "Start coarse, e.g. 0.10 or 0.15 depending on scene scale."
        ),
    )

    parser.add_argument(
        "--support_sigma",
        type=float,
        default=3.0,
        help=(
            "Normalized Gaussian-radius cutoff for initial inside support."
        ),
    )

    parser.add_argument(
        "--candidate_band_sigma",
        type=float,
        default=1.0,
        help=(
            "Additional normalized Gaussian-radius band for broad "
            "fixed candidate cells."
        ),
    )

    parser.add_argument(
        "--dilation_cells",
        type=int,
        default=1,
        help=(
            "Additional candidate-cell dilation after broad support selection."
        ),
    )

    parser.add_argument(
        "--opacity_threshold",
        type=float,
        default=0.02,
        help="Discard trained Gaussians below this learned opacity.",
    )

    parser.add_argument(
        "--max_gaussians",
        type=int,
        default=0,
        help=(
            "Optional debugging cap: retain only highest-opacity Gaussians. "
            "0 means no cap."
        ),
    )

    parser.add_argument(
        "--control_band_sigma",
        type=float,
        default=1.0,
        help=(
            "Normalized-distance width used to map support distance "
            "to initial control values."
        ),
    )

    parser.add_argument(
        "--control_max_abs",
        type=float,
        default=0.48,
        help=(
            "Maximum absolute initial control value; must be <= 0.5."
        ),
    )

    # --------------------------------------------------------
    # Initial FNO material/visibility.
    # --------------------------------------------------------

    parser.add_argument(
        "--initial_opacity",
        type=float,
        default=0.10,
        help=(
            "Low nonzero opacity for initial transparent geometry preview."
        ),
    )

    parser.add_argument(
        "--initial_roughness",
        type=float,
        default=0.60,
    )

    parser.add_argument(
        "--initial_metallic",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--initial_specular",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--environment_id",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--world_size_policy",
        choices=["geometric_mean", "mean", "max"],
        default="geometric_mean",
    )

    # --------------------------------------------------------
    # Renderer / preview arguments.
    # --------------------------------------------------------

    parser.add_argument(
        "--camera_start",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--num_cameras",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--preview_resolution",
        type=int,
        default=512,
        help=(
            "Saved FNO/target preview resolution. This is independent from "
            "the 3DGS ModelParams --resolution argument and the 32x32 FNO "
            "patch resolution."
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
        help="0 means no cap.",
    )

    parser.add_argument(
        "--use_roi_renderer",
        action="store_true",
        help=(
            "Use ROI compositing rather than the default tile compositor."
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
        "--point_batch_size",
        type=int,
        default=65536,
    )

    parser.add_argument(
        "--gaussian_batch_size",
        type=int,
        default=4096,
    )
    
    parser.add_argument(
        "--max_scale_percentile",
        type=float,
        default=0.95,
    )
    
    parser.add_argument(
        "--surface_density_threshold",
        type=float,
        default=0.10,
    )
    
    parser.add_argument(
        "--candidate_density_threshold",
        type=float,
        default=0.02,
    )
    
    parser.add_argument(
        "--density_radius_cutoff",
        type=float,
        default=4.0,
)

    return parser, lp


# ============================================================
# MAIN
# ============================================================

def main():
    parser, lp = parse_args()
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for shared-grid Gaussian initialization."
        )

    if args.cell_size <= 0.0:
        raise ValueError("--cell_size must be positive.")

    if args.num_cameras <= 0:
        raise ValueError("--num_cameras must be positive.")

    if not (0.01 <= args.initial_opacity <= 0.99):
        raise ValueError(
            "--initial_opacity must lie in [0.01, 0.99]."
        )

    if not (0.10 <= args.initial_roughness <= 0.90):
        raise ValueError(
            "--initial_roughness must lie in [0.10, 0.90]."
        )

    if not (0.0 <= args.initial_metallic <= 1.0):
        raise ValueError(
            "--initial_metallic must lie in [0, 1]."
        )

    if not (0 <= args.environment_id < NUM_GLOBAL_ENVS):
        raise ValueError(
            f"--environment_id must lie in "
            f"[0, {NUM_GLOBAL_ENVS - 1}]."
        )

    device = torch.device("cuda")

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load new surface-only FNO.
    # --------------------------------------------------------

    surface_bundle = load_surface_checkpoint(
        checkpoint_path=args.surface_checkpoint,
        device=device,
    )

    expected_features = expected_surface_feature_names()

    if surface_bundle["feature_names"] != expected_features:
        raise RuntimeError(
            "Surface checkpoint feature order does not match the "
            "new 46-feature surface-shell renderer."
        )

    # --------------------------------------------------------
    # Load trained 3DGS scene.
    # --------------------------------------------------------

    scene_args = lp.extract(args)

    if not scene_args.model_path:
        raise ValueError(
            "Provide --model_path pointing to the trained 3DGS output."
        )

    gaussian_model = GaussianModel(args.sh_degree)

    scene = Scene(
        scene_args,
        gaussian_model,
        load_iteration=args.gaussian_iteration,
        shuffle=False,
        resolution_scales=[1.0],
    )

    all_cameras = scene.getTrainCameras(scale=1.0)

    camera_end = min(
        int(args.camera_start) + int(args.num_cameras),
        len(all_cameras),
    )

    cameras = all_cameras[
        int(args.camera_start):camera_end
    ]

    if not cameras:
        raise RuntimeError(
            "No training cameras selected. Check --camera_start "
            "and --num_cameras."
        )

    print("=" * 72)
    print("3DGS shared-grid initialization test")
    print("3DGS model path:", scene_args.model_path)
    print("Requested Gaussian iteration:", args.gaussian_iteration)
    print(f"Selected cameras: {len(cameras)}")
    print("Output:", args.output_dir)
    print("=" * 72)

    # --------------------------------------------------------
    # Extract trained Gaussian attributes.
    # --------------------------------------------------------

    gaussian_xyz = gaussian_model.get_xyz.detach()
    gaussian_scales = gaussian_model.get_scaling.detach()

    gaussian_opacity = gaussian_model.get_opacity.detach()
    gaussian_rgb = get_gaussian_rgb(gaussian_model)

    print(
        "Loaded trained Gaussians:",
        f"{gaussian_xyz.shape[0]:,}"
    )

    print(
        "Gaussian scale range:",
        gaussian_scales.amin(dim=0).detach().cpu().tolist(),
        "to",
        gaussian_scales.amax(dim=0).detach().cpu().tolist(),
    )

    # --------------------------------------------------------
    # Shared grid initialization.
    # --------------------------------------------------------

    max_gaussians = (
        None
        if int(args.max_gaussians) <= 0
        else int(args.max_gaussians)
    )

    initialization = initialize_shared_grid_from_gaussians(
        gaussian_xyz=gaussian_xyz,
        gaussian_scales=gaussian_scales,
        gaussian_opacity=gaussian_opacity,
        gaussian_rgb=gaussian_rgb,
    
        cell_size=float(args.cell_size),
    
        opacity_threshold=float(args.opacity_threshold),
        max_scale_percentile=float(args.max_scale_percentile),
        max_gaussians=max_gaussians,
    
        surface_density_threshold=(
            float(args.surface_density_threshold)
        ),
    
        candidate_density_threshold=(
            float(args.candidate_density_threshold)
        ),
    
        density_radius_cutoff=float(args.density_radius_cutoff),
    
        control_max_abs=float(args.control_max_abs),
    
        dilation_cells=int(args.dilation_cells),
    
        point_batch_size=int(args.point_batch_size),
        gaussian_batch_size=int(args.gaussian_batch_size),
    
        device=device,
    )

    print_shared_grid_initialization_summary(initialization)

    controls = initialization.shared_control_grid_zyx

    initial_surface_mask = active_surface_cells_from_control_grid(
        controls
    )

    active_cell_indices_zyx = torch.nonzero(
        initial_surface_mask,
        as_tuple=False,
    ).to(torch.int64)

    if active_cell_indices_zyx.numel() == 0:
        raise RuntimeError(
            "No initial sign-changing cells were generated. "
            "Try increasing support_sigma, reducing control_band_sigma, "
            "or using a different cell_size."
        )

    active_cell_controls = controls_for_cell_indices(
        controls,
        active_cell_indices_zyx,
    )

    initialization_npz = (
        args.output_dir / "shared_grid_initialization.npz"
    )

    save_initialization_npz(
        output_path=initialization_npz,
        initialization=initialization,
        active_cell_indices_zyx=active_cell_indices_zyx,
        active_cell_controls=active_cell_controls,
    )

    print(
        "Saved initialization NPZ:",
        initialization_npz,
    )

    # --------------------------------------------------------
    # Make initial FNO blocks from initial surface cells.
    # --------------------------------------------------------

    sh_bank = build_sh_bank(device)

    initial_global_sh = sh_bank[
        int(args.environment_id)
    ].detach().clone()

    blocks, scalar_world_size = make_initial_surface_blocks(
        initialization=initialization,
        active_cell_indices_zyx=active_cell_indices_zyx,
        active_cell_controls=active_cell_controls,
        initial_global_sh=initial_global_sh,

        initial_opacity=float(args.initial_opacity),
        initial_roughness=float(args.initial_roughness),
        initial_metallic=float(args.initial_metallic),
        initial_specular=float(args.initial_specular),

        world_size_policy=args.world_size_policy,
        device=device,
    )

    voxel_scene = FixedVoxelScene(
        blocks=blocks,
        initial_global_sh=initial_global_sh,
        optimize_sh=False,
        root_voxel_size=float(scalar_world_size),
    ).to(device)

    print(
        "Initial visible FNO blocks:",
        f"{len(voxel_scene):,}"
    )

    # --------------------------------------------------------
    # Memory-efficient surface-only renderer.
    # --------------------------------------------------------

    max_patches_per_tile = (
        None
        if int(args.max_patches_per_tile) <= 0
        else int(args.max_patches_per_tile)
    )

    renderer = SurfaceOnlyFixedVoxelRenderer(
        surface_bundle=surface_bundle,
        fno_radius=FNO_RADIUS,
        fno_batch_size=int(args.fno_batch_size),

        flip_projection_y=bool(args.flip_projection_y),
        flip_fno_vertical=bool(args.flip_fno_vertical),

        use_tile_renderer=not bool(args.use_roi_renderer),
        tile_size=int(args.tile_size),
        tile_roi_margin=int(args.tile_roi_margin),
        max_patches_per_tile=max_patches_per_tile,

        min_projected_patch_size=1.0,
        active_slice_margin=128.0,
        alive_cull_threshold=0.0,

        use_fno_activation_checkpointing=False,

        # Standard 3DGS camera convention often requires -1.
        #
        # Your existing fixed-voxel optimizer exposes this as an argument.
        # If front/back alpha ordering looks wrong, rerun with the opposite
        # sign by changing this line.
        camera_depth_sign=1.0,
    ).to(device)

    # --------------------------------------------------------
    # Render selected actual training cameras.
    # --------------------------------------------------------

    preview_dir = args.output_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for camera_index, camera in enumerate(cameras):
            predicted_rgba, _ = renderer(
                camera,
                voxel_scene,
            )

            predicted_rgb = predicted_rgba[0, :3]
            predicted_alpha = predicted_rgba[0, 3]

            target_rgb = camera.original_image.detach().to(
                device=device,
                dtype=torch.float32,
            )

            predicted_rgb = resize_rgb_chw(
                predicted_rgb,
                args.preview_resolution,
            )

            target_rgb = resize_rgb_chw(
                target_rgb,
                args.preview_resolution,
            )

            predicted_alpha_rgb = torch.nn.functional.interpolate(
                predicted_alpha[None, None],
                size=(args.preview_resolution, args.preview_resolution,),
                mode="bilinear",
                align_corners=False,
            )[0, 0]

            prediction_path = preview_dir / (
                f"camera_{camera_index:02d}_fno_initial_rgb.png"
            )

            alpha_path = preview_dir / (
                f"camera_{camera_index:02d}_fno_initial_alpha.png"
            )

            target_path = preview_dir / (
                f"camera_{camera_index:02d}_target_rgb.png"
            )

            comparison_path = preview_dir / (
                f"camera_{camera_index:02d}_comparison.png"
            )

            save_rgb(prediction_path, predicted_rgb)
            save_alpha(alpha_path, predicted_alpha_rgb)
            save_rgb(target_path, target_rgb)

            comparison = torch.cat(
                [
                    target_rgb,
                    predicted_rgb,
                ],
                dim=2,
            )

            save_rgb(comparison_path, comparison)

            print(
                f"Saved camera {camera_index}: "
                f"{comparison_path.name}"
            )

    print("=" * 72)
    print("Initialization/render test complete.")
    print("Initialization:", initialization_npz)
    print("Previews:", preview_dir)
    print("=" * 72)


if __name__ == "__main__":
    main()