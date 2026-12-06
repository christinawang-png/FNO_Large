#!/usr/bin/env python3
"""
Optimize a fixed shared implicit grid initialized from trained 3DGS Gaussians.

Representation
--------------
    raw_shared_grid[z, y, x]
        -> controls = 0.5 * tanh(raw_shared_grid)

Every fixed candidate cell reads eight shared grid vertices. A cell is
geometrically empty when all eight values become positive or all become
negative. There is no topology mutation:

    - no split
    - no grow
    - no prune
    - no moving grid/cell positions

The renderer uses:
    - frozen 46-feature surface-shell FNO;
    - activation checkpointing;
    - memory-efficient TilePatchRenderer;
    - vectorized candidate projection and FNO feature construction.

Checkpointing
-------------
    --checkpoint_interval controls periodic save frequency.
    --preview_every controls preview frequency independently.
    --resume_checkpoint restores a prior checkpoint from this script.

Environment optimization
------------------------
    --optimize_env creates a learnable global SH residual.
    It remains frozen until --env_start_iters. If not specified,
    environment optimization starts after --opacity_warmup_iters.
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
import torch.nn as nn
import torch.nn.functional as F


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

from fixed_voxel_parameters import (
    COLOR_HIGH,
    COLOR_LOW,
    OPACITY_LOW,
    ROUGHNESS_HIGH,
    ROUGHNESS_LOW,
    FixedVoxelBlock,
    bounded,
)

from fixed_voxel_scene import FixedVoxelScene
from fixed_voxel_renderer import run_fno_in_chunks
from tile_patch_renderer import TilePatchRenderer

from shared_grid_gaussian_init import (
    active_surface_cells_from_control_grid,
    initialize_shared_grid_from_gaussians,
    print_shared_grid_initialization_summary,
)

from render_tooth_surface_fno import (
    FNO_RADIUS,
    NUM_GLOBAL_ENVS,
    build_sh_bank,
    expected_surface_feature_names,
    load_surface_checkpoint,
)


# ============================================================
# DEFAULTS
# ============================================================

SURFACE_GATE_SHARPNESS = 40.0

GRID_LR = 5e-1
COLOR_LR = 1e-1
MATERIAL_LR = 1e-2
ALIVE_LR = 1e-2
GLOBAL_SH_LR = 1e-2

MAX_GRAD_NORM = 1.0

GRID_ANCHOR_WEIGHT = 1e-5
ALIVE_REG_WEIGHT = 1e-5
GLOBAL_SH_REG_WEIGHT = 1e-3

INITIAL_OPACITY_CAP = 0.08
FINAL_OPACITY_CAP = 0.99
OPACITY_WARMUP_ITERS = 1000


# ============================================================
# 3DGS COLOR EXTRACTION
# ============================================================

@torch.no_grad()
def get_gaussian_rgb(gaussian_model):
    """Extract learned Gaussian RGB values in [0,1]."""
    if hasattr(gaussian_model, "get_colors"):
        return gaussian_model.get_colors.detach().clamp(0.0, 1.0)

    if hasattr(gaussian_model, "get_rgb"):
        return gaussian_model.get_rgb.detach().clamp(0.0, 1.0)

    if hasattr(gaussian_model, "get_features"):
        features = gaussian_model.get_features.detach()

        if features.ndim == 3 and features.shape[1] >= 1:
            from utils.sh_utils import SH2RGB

            return SH2RGB(
                features[:, 0, :]
            ).clamp(0.0, 1.0)

    raise RuntimeError(
        "Could not extract trained RGB colors from GaussianModel."
    )


# ============================================================
# SHARED-GRID HELPERS
# ============================================================

def inverse_tanh_controls(controls):
    """
    Initialize raw values for:

        controls = 0.5 * tanh(raw)
    """
    controls = controls.clamp(-0.48, 0.48)

    return torch.atanh(controls / 0.5)


def controls_for_cells(shared_controls_zyx, cell_indices_zyx):
    """
    Extract [N,8] controls in the FNO control ordering:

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
            shared_controls_zyx[z, y, x],
            shared_controls_zyx[z, y, x + 1],
            shared_controls_zyx[z, y + 1, x],
            shared_controls_zyx[z, y + 1, x + 1],
            shared_controls_zyx[z + 1, y, x],
            shared_controls_zyx[z + 1, y, x + 1],
            shared_controls_zyx[z + 1, y + 1, x],
            shared_controls_zyx[z + 1, y + 1, x + 1],
        ],
        dim=1,
    )


def soft_surface_gate(cell_controls, sharpness):
    """
    Differentiable approximation of a sign-changing/surface-containing cell.

    all positive -> near zero
    all negative -> near zero
    mixed signs  -> near one
    """
    minimum = cell_controls.amin(dim=1)
    maximum = cell_controls.amax(dim=1)

    has_negative = torch.sigmoid(
        float(sharpness) * (-minimum)
    )

    has_positive = torch.sigmoid(
        float(sharpness) * maximum
    )

    return has_negative * has_positive


def opacity_cap_for_iteration(
    iteration,
    warmup_iters,
    initial_cap,
    final_cap,
):
    """
    Hold a low opacity cap during warmup, then release it immediately.

    iteration < warmup_iters:
        opacity cap = initial_cap

    iteration >= warmup_iters:
        opacity cap = final_cap
    """
    if int(iteration) < int(warmup_iters):
        return float(initial_cap)

    return float(final_cap)


def environment_start_iteration(args):
    """
    By default, global SH starts optimizing after opacity warmup.
    """
    if args.env_start_iters is None:
        return int(args.opacity_warmup_iters)

    return int(args.env_start_iters)


# ============================================================
# FIXED CANDIDATE BLOCK CREATION
# ============================================================

@torch.no_grad()
def build_candidate_blocks(
    initialization,
    initial_global_sh,
    device,
    *,
    initial_opacity=0.5,
    initial_roughness=0.6,
    initial_metallic=0.0,
    initial_specular=0.5,
    world_size_policy="geometric_mean",
):
    """
    Create one registered FixedVoxelBlock for every broad candidate cell.

    The per-block `raw_ctrl` is not used later. Geometry is exclusively
    determined by the scene-level shared scalar grid.
    """
    candidate_indices = initialization.candidate_cell_indices_zyx
    candidate_colors = initialization.candidate_cell_colors_rgb

    cell_size_xyz = initialization.cell_size_xyz

    if world_size_policy == "geometric_mean":
        world_size = float(
            torch.prod(cell_size_xyz).pow(1.0 / 3.0)
        )

    elif world_size_policy == "mean":
        world_size = float(cell_size_xyz.mean())

    elif world_size_policy == "max":
        world_size = float(cell_size_xyz.max())

    else:
        raise ValueError(
            f"Unknown world_size_policy: {world_size_policy}"
        )

    grid_x = initialization.grid_x
    grid_y = initialization.grid_y
    grid_z = initialization.grid_z

    z = candidate_indices[:, 0].long()
    y = candidate_indices[:, 1].long()
    x = candidate_indices[:, 2].long()

    centers_xyz = torch.stack(
        [
            0.5 * (grid_x[x] + grid_x[x + 1]),
            0.5 * (grid_y[y] + grid_y[y + 1]),
            0.5 * (grid_z[z] + grid_z[z + 1]),
        ],
        dim=1,
    )

    blocks = []

    # This loop happens only once during scene construction.
    for index in range(candidate_indices.shape[0]):
        cell_z, cell_y, cell_x = [
            int(value)
            for value in candidate_indices[index].tolist()
        ]

        rgb = candidate_colors[index].clamp(0.02, 1.0)

        block = FixedVoxelBlock(
            center=centers_xyz[index],
            world_size=world_size,

            # Required by legacy constructor but ignored afterward.
            ctrl_values=torch.zeros(
                8,
                dtype=torch.float32,
                device=device,
            ),

            # Required by legacy constructor but not part of the new FNO.
            sigma=0.08,

            base_color_r=float(rgb[0]),
            base_color_g=float(rgb[1]),
            base_color_b=float(rgb[2]),

            opacity=float(initial_opacity),
            roughness=float(initial_roughness),

            sh_values=initial_global_sh,
            metallic=float(initial_metallic),
            specular=float(initial_specular),

            level=0,
            grid_index=(cell_x, cell_y, cell_z),
            parent_key=None,

            initial_alive_probability=0.999,
            initial_volume_probability=0.0001,
            optimize_environment=False,
        ).to(device)

        blocks.append(block)

    return blocks, world_size


# ============================================================
# VECTORIZED SHARED-GRID SURFACE RENDERER
# ============================================================

class SharedGridSurfaceRenderer(nn.Module):
    """
    Surface-only renderer for fixed shared-grid candidate cells.

    Projection, visibility, local camera features, geometry controls, and
    46-dimensional FNO feature construction are fully vectorized across
    candidate cells.

    FNO activation checkpointing stays enabled by default.
    """

    def __init__(
        self,
        surface_bundle,
        candidate_cell_indices_zyx,
        candidate_centers_xyz,
        candidate_world_sizes,
        *,
        fno_radius=FNO_RADIUS,
        fno_batch_size=16,
        tile_size=128,
        tile_roi_margin=16,
        max_patches_per_tile=None,
        camera_depth_sign=-1.0,
        flip_projection_y=False,
        flip_fno_vertical=False,
        surface_gate_sharpness=SURFACE_GATE_SHARPNESS,
        min_projected_patch_size=1.0,
        active_slice_margin=128.0,
        use_fno_activation_checkpointing=True,
    ):
        super().__init__()

        if camera_depth_sign == 0.0:
            raise ValueError(
                "camera_depth_sign cannot be zero."
            )

        self.surface_model = surface_bundle["model"]

        self.register_buffer(
            "surface_mean",
            torch.as_tensor(
                surface_bundle["param_mean"],
                dtype=torch.float32,
            ).reshape(-1),
        )

        self.register_buffer(
            "surface_std",
            torch.as_tensor(
                surface_bundle["param_std"],
                dtype=torch.float32,
            ).reshape(-1).clamp_min(1e-6),
        )

        if self.surface_mean.numel() != 46:
            raise RuntimeError(
                "Expected a 46-feature surface-shell checkpoint."
            )

        self.fno_radius = float(fno_radius)
        self.fno_batch_size = int(fno_batch_size)
        self.camera_depth_sign = float(camera_depth_sign)

        self.flip_projection_y = bool(flip_projection_y)
        self.flip_fno_vertical = bool(flip_fno_vertical)

        self.surface_gate_sharpness = float(
            surface_gate_sharpness
        )

        self.min_projected_patch_size = float(
            min_projected_patch_size
        )

        self.active_slice_margin = float(
            active_slice_margin
        )

        self.use_fno_activation_checkpointing = bool(
            use_fno_activation_checkpointing
        )

        self.register_buffer(
            "candidate_cell_indices_zyx",
            candidate_cell_indices_zyx.long().clone(),
        )

        self.register_buffer(
            "candidate_centers_xyz",
            candidate_centers_xyz.float().clone(),
        )

        self.register_buffer(
            "candidate_world_sizes",
            candidate_world_sizes.float().reshape(-1).clone(),
        )

        self.tile_renderer = TilePatchRenderer(
            tile_size=int(tile_size),
            roi_margin=int(tile_roi_margin),
            max_patches_per_tile=max_patches_per_tile,
        )

        self.surface_model.eval()

        for parameter in self.surface_model.parameters():
            parameter.requires_grad_(False)

    def _stack_block_appearance(self, scene, opacity_cap):
        """
        Stack all candidate-cell appearance parameters into tensors.

        Gradients remain connected to the corresponding FixedVoxelBlock
        parameters.
        """
        blocks = list(scene.blocks.values())

        base_color_r = torch.stack(
            [
                bounded(
                    block.raw_base_color_r,
                    COLOR_LOW,
                    COLOR_HIGH,
                )
                for block in blocks
            ]
        )

        base_color_g = torch.stack(
            [
                bounded(
                    block.raw_base_color_g,
                    COLOR_LOW,
                    COLOR_HIGH,
                )
                for block in blocks
            ]
        )

        base_color_b = torch.stack(
            [
                bounded(
                    block.raw_base_color_b,
                    COLOR_LOW,
                    COLOR_HIGH,
                )
                for block in blocks
            ]
        )

        roughness = torch.stack(
            [
                bounded(
                    block.raw_roughness,
                    ROUGHNESS_LOW,
                    ROUGHNESS_HIGH,
                )
                for block in blocks
            ]
        )

        opacity_fraction = torch.stack(
            [
                torch.sigmoid(block.raw_opacity)
                for block in blocks
            ]
        )

        opacity = OPACITY_LOW + (
            float(opacity_cap) - OPACITY_LOW
        ) * opacity_fraction

        alive = torch.stack(
            [
                block.alive_weight
                for block in blocks
            ]
        )

        metallic = torch.stack(
            [
                block.metallic_value
                for block in blocks
            ]
        )

        specular = torch.stack(
            [
                block.specular_value
                for block in blocks
            ]
        )

        return {
            "base_color_r": base_color_r,
            "base_color_g": base_color_g,
            "base_color_b": base_color_b,
            "roughness": roughness,
            "opacity": opacity,
            "alive": alive,
            "metallic": metallic,
            "specular": specular,
        }

    def _project_all_candidates(self, camera):
        """
        Vectorized 3DGS-style row-vector projection for all candidate centers.
        """
        centers = self.candidate_centers_xyz

        num_cells = centers.shape[0]
        device = centers.device
        dtype = centers.dtype

        point_h = torch.cat(
            [
                centers,
                torch.ones(
                    num_cells,
                    1,
                    dtype=dtype,
                    device=device,
                ),
            ],
            dim=1,
        )

        camera_space = point_h @ camera.world_view_transform
        camera_depth = camera_space[:, 2]

        clip = point_h @ camera.full_proj_transform

        clip_w = clip[:, 3]
        valid_w = clip_w > 1e-8

        safe_w = torch.where(
            valid_w,
            clip_w,
            torch.ones_like(clip_w),
        )

        ndc = clip[:, :3] / safe_w[:, None]

        center_x = (
            (ndc[:, 0] + 1.0)
            * 0.5
            * float(camera.image_width)
        )

        if self.flip_projection_y:
            center_y = (
                (ndc[:, 1] + 1.0)
                * 0.5
                * float(camera.image_height)
            )
        else:
            center_y = (
                (1.0 - ndc[:, 1])
                * 0.5
                * float(camera.image_height)
            )

        relative = (
            camera.camera_center[None, :]
            - centers
        )

        radius = torch.linalg.norm(
            relative,
            dim=1,
        ).clamp_min(1e-8)

        patch_size = (
            float(camera.image_height)
            * self.candidate_world_sizes
            * self.fno_radius
            / radius
        )

        phi = torch.acos(
            torch.clamp(
                relative[:, 2] / radius,
                -1.0,
                1.0,
            )
        )

        theta = torch.remainder(
            torch.atan2(
                relative[:, 1],
                relative[:, 0],
            ),
            2.0 * math.pi,
        )

        visible = (
            valid_w
            & (ndc[:, 2] > 0.0)
            & torch.isfinite(patch_size)
            & (patch_size >= self.min_projected_patch_size)
            & (center_x >= -self.active_slice_margin)
            & (
                center_x
                <= float(camera.image_width)
                + self.active_slice_margin
            )
            & (center_y >= -self.active_slice_margin)
            & (
                center_y
                <= float(camera.image_height)
                + self.active_slice_margin
            )
        )

        return {
            "center_x": center_x,
            "center_y": center_y,
            "camera_depth": camera_depth,
            "patch_size": patch_size,
            "phi": phi,
            "theta": theta,
            "visible": visible,
        }

    def _build_batched_features(
        self,
        scene,
        visible_indices,
        all_cell_controls,
        projection,
        appearance,
    ):
        """
        Build normalized [N_visible,46] FNO feature matrix.
        """
        controls = all_cell_controls[visible_indices]

        phi = projection["phi"][visible_indices]
        theta = projection["theta"][visible_indices]

        count = visible_indices.numel()

        shared_sh = scene.global_sh.reshape(
            1,
            -1,
        ).expand(count, -1)

        raw = torch.cat(
            [
                controls,  # 8

                appearance["base_color_r"][
                    visible_indices
                ][:, None],

                appearance["base_color_g"][
                    visible_indices
                ][:, None],

                appearance["base_color_b"][
                    visible_indices
                ][:, None],

                appearance["metallic"][
                    visible_indices
                ][:, None],

                appearance["roughness"][
                    visible_indices
                ][:, None],

                appearance["specular"][
                    visible_indices
                ][:, None],

                appearance["opacity"][
                    visible_indices
                ][:, None],

                torch.sin(phi)[:, None],
                torch.cos(phi)[:, None],
                torch.sin(theta)[:, None],
                torch.cos(theta)[:, None],

                shared_sh,  # 27
            ],
            dim=1,
        )

        if raw.shape[1] != 46:
            raise RuntimeError(
                f"Built {raw.shape[1]} features, expected 46."
            )

        return (
            raw - self.surface_mean[None, :]
        ) / self.surface_std[None, :]

    def forward(
        self,
        camera,
        scene,
        opacity_cap,
    ):
        """
        Render one camera.

        Note:
            All broad candidate cells remain in topology. Projection and
            feature construction are vectorized, but FNO evaluation only
            runs for cells visible in the current camera.
        """
        canvas_height = int(camera.image_height)
        canvas_width = int(camera.image_width)
        device = self.candidate_centers_xyz.device

        shared_controls = 0.5 * torch.tanh(
            scene.raw_shared_grid
        )

        all_cell_controls = controls_for_cells(
            shared_controls,
            self.candidate_cell_indices_zyx,
        )

        geometry_gate = soft_surface_gate(
            all_cell_controls,
            self.surface_gate_sharpness,
        )

        appearance = self._stack_block_appearance(
            scene,
            opacity_cap,
        )

        projection = self._project_all_candidates(camera)

        visible_indices = torch.nonzero(
            projection["visible"],
            as_tuple=False,
        ).squeeze(1)

        if visible_indices.numel() == 0:
            return torch.zeros(
                1,
                4,
                canvas_height,
                canvas_width,
                dtype=torch.float32,
                device=device,
            )

        params = self._build_batched_features(
            scene=scene,
            visible_indices=visible_indices,
            all_cell_controls=all_cell_controls,
            projection=projection,
            appearance=appearance,
        )

        patches = run_fno_in_chunks(
            model=self.surface_model,
            params=params,
            batch_size=self.fno_batch_size,

            # Keep activation checkpointing enabled.
            use_activation_checkpointing=(
                self.use_fno_activation_checkpointing
            ),
        )

        if self.flip_fno_vertical:
            patches = torch.flip(
                patches,
                dims=[2],
            )

        gates = (
            geometry_gate[visible_indices]
            * appearance["alive"][visible_indices]
        ).view(-1, 1, 1, 1)

        patches = gates * patches

        center_x = projection["center_x"][visible_indices]
        center_y = projection["center_y"][visible_indices]
        patch_size = projection["patch_size"][visible_indices]

        depths = (
            self.camera_depth_sign
            * projection["camera_depth"][visible_indices]
        )

        rgba = self.tile_renderer(
            patches=patches,
            center_x=center_x,
            center_y=center_y,
            patch_size=patch_size,
            depths=depths,
            image_height=canvas_height,
            image_width=canvas_width,
        )

        return rgba.clamp(0.0, 1.0)


# ============================================================
# LOSS / IMAGE OUTPUT
# ============================================================

def image_loss(predicted_rgba, target_rgb):
    """
    Compare premultiplied predicted RGB to target RGB over black.
    """
    predicted_rgb = predicted_rgba[:, :3].clamp(0.0, 1.0)
    target_rgb = target_rgb.clamp(0.0, 1.0)

    return (
        0.5 * F.l1_loss(predicted_rgb, target_rgb)
        + 0.5 * F.mse_loss(predicted_rgb, target_rgb)
    )


def save_rgb(path, rgb_chw):
    rgb_hwc = (
        rgb_chw.detach()
        .cpu()
        .numpy()
        .transpose(1, 2, 0)
    )

    imageio.imwrite(
        path,
        (
            np.clip(rgb_hwc, 0.0, 1.0)
            * 255.0
            + 0.5
        ).astype(np.uint8),
    )


def save_alpha(path, alpha_hw):
    alpha = alpha_hw.detach().cpu().numpy()

    alpha_rgb = np.repeat(
        alpha[..., None],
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
# OPTIMIZER / CHECKPOINT HELPERS
# ============================================================

def make_optimizer(
    voxel_scene,
    *,
    include_environment,
):
    """
    Create an optimizer matching the current environment phase.

    When the environment becomes active later, its parameter group is added
    without recreating/resetting Adam state for existing parameters.
    """
    color_parameters = []
    material_parameters = []
    alive_parameters = []

    for block in voxel_scene.blocks.values():
        color_parameters.extend(
            [
                block.raw_base_color_r,
                block.raw_base_color_g,
                block.raw_base_color_b,
            ]
        )

        material_parameters.extend(
            [
                block.raw_opacity,
                block.raw_roughness,
            ]
        )

        alive_parameters.append(block.raw_alive_logit)

    groups = [
        {
            "params": [voxel_scene.raw_shared_grid],
            "lr": GRID_LR,
            "name": "shared_grid",
        },
        {
            "params": color_parameters,
            "lr": COLOR_LR,
            "name": "colors",
        },
        {
            "params": material_parameters,
            "lr": MATERIAL_LR,
            "name": "materials",
        },
        {
            "params": alive_parameters,
            "lr": ALIVE_LR,
            "name": "alive",
        },
    ]

    if include_environment:
        groups.append(
            {
                "params": [
                    voxel_scene.lighting.raw_global_sh_delta
                ],
                "lr": GLOBAL_SH_LR,
                "name": "global_environment",
            }
        )

    return torch.optim.Adam(groups)


def save_shared_grid_checkpoint(
    checkpoint_path,
    *,
    voxel_scene,
    optimizer,
    iteration,
    initialization,
    surface_checkpoint,
    args,
    environment_optimizer_active,
):
    """
    Save complete fixed-topology state.

    Scene state includes:
        - raw shared scalar grid;
        - all candidate block appearance/alive parameters;
        - global SH residual;
        - initial grid buffer.

    Optimizer state includes Adam moments for all active groups.
    """
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "format_version": 1,
            "iteration": int(iteration),

            "scene_state": voxel_scene.state_dict(),
            "optimizer_state": optimizer.state_dict(),

            "candidate_cell_indices_zyx": (
                initialization.candidate_cell_indices_zyx
                .detach()
                .cpu()
            ),

            "grid_x": initialization.grid_x.detach().cpu(),
            "grid_y": initialization.grid_y.detach().cpu(),
            "grid_z": initialization.grid_z.detach().cpu(),

            "cell_size_xyz": (
                initialization.cell_size_xyz.detach().cpu()
            ),

            "surface_checkpoint": str(surface_checkpoint),

            "optimize_env": bool(args.optimize_env),

            "environment_optimizer_active": bool(
                environment_optimizer_active
            ),

            "args": vars(args),
        },
        checkpoint_path,
    )

    print("Saved checkpoint:", checkpoint_path)


def validate_resume_layout(checkpoint, initialization):
    """
    Verify the deterministic initialization recreated identical fixed topology.
    """
    required = {
        "iteration",
        "scene_state",
        "optimizer_state",
        "candidate_cell_indices_zyx",
        "grid_x",
        "grid_y",
        "grid_z",
    }

    missing = required - set(checkpoint.keys())

    if missing:
        raise KeyError(
            "Resume checkpoint missing keys: "
            f"{sorted(missing)}"
        )

    saved_indices = checkpoint[
        "candidate_cell_indices_zyx"
    ].to(
        device=initialization.candidate_cell_indices_zyx.device,
        dtype=torch.long,
    )

    current_indices = (
        initialization.candidate_cell_indices_zyx
        .to(dtype=torch.long)
    )

    if not torch.equal(saved_indices, current_indices):
        raise RuntimeError(
            "Candidate-cell topology differs from checkpoint. "
            "Resume requires identical 3DGS, fixed-grid initialization "
            "arguments, Gaussian filtering, and density thresholds."
        )

    for name, current_value in [
        ("grid_x", initialization.grid_x),
        ("grid_y", initialization.grid_y),
        ("grid_z", initialization.grid_z),
    ]:
        saved_value = checkpoint[name].to(
            device=current_value.device,
            dtype=current_value.dtype,
        )

        if not torch.allclose(
            saved_value,
            current_value,
            rtol=1e-5,
            atol=1e-6,
        ):
            raise RuntimeError(
                f"Fixed shared-grid mismatch for {name}. "
                "Resume must use the same initialization configuration."
            )


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Optimize a fixed shared implicit grid initialized from 3DGS."
        )
    )

    lp = ModelParams(parser)

    parser.add_argument(
        "--gaussian_iteration",
        type=int,
        default=-1,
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
        "--resume_checkpoint",
        type=Path,
        default=None,
        help=(
            "Optional checkpoint saved by this script. The same 3DGS "
            "checkpoint and initialization arguments must be supplied."
        ),
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=1000,
        help=(
            "Target final iteration count. On resume, optimization starts "
            "at saved_iteration + 1 and runs until this target."
        ),
    )

    parser.add_argument("--camera_start", type=int, default=0)
    parser.add_argument(
        "--num_cameras",
        type=int,
        default=0,
        help=(
            "Number of training cameras to include starting at --camera_start. "
            "Use 0 to include every remaining training camera."
        ),
    )
    parser.add_argument(
        "--cameras_per_step",
        type=int,
        default=1,
    )

    # Shared-grid initialization.
    parser.add_argument(
        "--cell_size",
        type=float,
        required=True,
    )

    parser.add_argument(
        "--opacity_threshold",
        type=float,
        default=0.05,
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

    parser.add_argument(
        "--dilation_cells",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--max_gaussians",
        type=int,
        default=0,
    )

    # Opacity schedule.
    parser.add_argument(
        "--initial_opacity_cap",
        type=float,
        default=INITIAL_OPACITY_CAP,
    )

    parser.add_argument(
        "--opacity_warmup_iters",
        type=int,
        default=OPACITY_WARMUP_ITERS,
    )

    # Environment schedule.
    parser.add_argument(
        "--optimize_env",
        action="store_true",
        help=(
            "Enable learnable global SH residual after environment start."
        ),
    )

    parser.add_argument(
        "--env_start_iters",
        type=int,
        default=None,
        help=(
            "Start global SH environment optimization at this iteration. "
            "Default: --opacity_warmup_iters."
        ),
    )

    parser.add_argument(
        "--env_reg_weight",
        type=float,
        default=GLOBAL_SH_REG_WEIGHT,
        help=(
            "Regularization weight for global SH deviation from "
            "initial environment lighting."
        ),
    )

    # Renderer.
    parser.add_argument(
        "--surface_gate_sharpness",
        type=float,
        default=SURFACE_GATE_SHARPNESS,
    )

    parser.add_argument(
        "--camera_depth_sign",
        type=float,
        default=-1.0,
        choices=[-1.0, 1.0],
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

    # Independent checkpoint/preview schedules.
    parser.add_argument(
        "--checkpoint_interval",
        type=int,
        default=250,
        help=(
            "Write periodic checkpoint every N iterations. "
            "0 disables periodic checkpointing."
        ),
    )

    parser.add_argument(
        "--preview_every",
        type=int,
        default=100,
        help=(
            "Write preview RGB/alpha/target every N iterations. "
            "0 disables previews."
        ),
    )

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--flip_projection_y",
        action="store_true",
    )

    parser.add_argument(
        "--flip_fno_vertical",
        action="store_true",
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

    if args.iterations <= 0:
        raise ValueError("--iterations must be positive.")

    if args.cell_size <= 0.0:
        raise ValueError("--cell_size must be positive.")

    if args.cameras_per_step <= 0:
        raise ValueError(
            "--cameras_per_step must be positive."
        )

    if not (0.01 <= args.initial_opacity_cap <= 0.99):
        raise ValueError(
            "--initial_opacity_cap must be in [0.01, 0.99]."
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda")

    # --------------------------------------------------------
    # TF32: faster Tensor Core math with float32 tensors.
    # --------------------------------------------------------

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    try:
        torch.set_float32_matmul_precision("high")
    except AttributeError:
        pass

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("Fixed shared-grid optimizer")
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "TF32 matmul:",
        torch.backends.cuda.matmul.allow_tf32,
    )
    print(
        "TF32 cuDNN:",
        torch.backends.cudnn.allow_tf32,
    )
    print("FNO activation checkpointing: enabled")
    print("=" * 72)

    # --------------------------------------------------------
    # Optional resume checkpoint.
    # --------------------------------------------------------

    resume_checkpoint = None

    if args.resume_checkpoint is not None:
        if not args.resume_checkpoint.is_file():
            raise FileNotFoundError(
                "Resume checkpoint not found:\n"
                f"{args.resume_checkpoint}"
            )

        print(
            "Loading resume checkpoint:",
            args.resume_checkpoint,
        )

        resume_checkpoint = torch.load(
            args.resume_checkpoint,
            map_location=device,
            weights_only=False,
        )

        # Older checkpoints from the first shared-grid prototype did not
        # record optimize_env. In that case, allow the current CLI flag to
        # decide whether delayed environment optimization is enabled.
        #
        # A checkpoint that explicitly had environment optimization enabled
        # must still be resumed with --optimize_env, because its optimizer
        # state may include a global-SH parameter group.
        saved_optimize_env = resume_checkpoint.get(
            "optimize_env",
            None,
        )

        if (
            saved_optimize_env is not None
            and bool(saved_optimize_env)
            and not bool(args.optimize_env)
        ):
            raise RuntimeError(
                "This checkpoint explicitly used environment optimization. "
                "Resume it with --optimize_env."
            )

        if saved_optimize_env is None:
            print(
                "[RESUME] Checkpoint predates environment optimization "
                "metadata. Using current --optimize_env="
                f"{bool(args.optimize_env)}."
            )

        elif (
            not bool(saved_optimize_env)
            and bool(args.optimize_env)
        ):
            print(
                "[RESUME] Checkpoint was saved before environment "
                "optimization was enabled. The current run will add global "
                "SH optimization when the environment schedule begins."
            )

    # --------------------------------------------------------
    # Frozen new surface-only FNO.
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
            "Surface checkpoint does not use expected 46-feature order."
        )

    # --------------------------------------------------------
    # Load trained 3DGS scene, cameras, and Gaussian attributes.
    # --------------------------------------------------------

    scene_args = lp.extract(args)

    gaussian_model = GaussianModel(args.sh_degree)

    scene = Scene(
        scene_args,
        gaussian_model,
        load_iteration=args.gaussian_iteration,
        shuffle=False,
        resolution_scales=[1.0],
    )

    all_cameras = scene.getTrainCameras(scale=1.0)

    if args.num_cameras <= 0:
        camera_end = len(all_cameras)
    else:
        camera_end = min(
            args.camera_start + args.num_cameras,
            len(all_cameras),
        )
    
    cameras = all_cameras[
        args.camera_start:camera_end
    ]

    if not cameras:
        raise RuntimeError("No cameras selected.")

    gaussian_xyz = gaussian_model.get_xyz.detach()
    gaussian_scales = gaussian_model.get_scaling.detach()
    gaussian_opacity = gaussian_model.get_opacity.detach().squeeze(-1)
    gaussian_rgb = get_gaussian_rgb(gaussian_model)

    max_gaussians = (
        None
        if args.max_gaussians <= 0
        else args.max_gaussians
    )

    initialization = initialize_shared_grid_from_gaussians(
        gaussian_xyz=gaussian_xyz,
        gaussian_scales=gaussian_scales,
        gaussian_opacity=gaussian_opacity,
        gaussian_rgb=gaussian_rgb,

        cell_size=args.cell_size,

        opacity_threshold=args.opacity_threshold,
        max_scale_percentile=args.max_scale_percentile,
        max_gaussians=max_gaussians,

        surface_density_threshold=(
            args.surface_density_threshold
        ),

        candidate_density_threshold=(
            args.candidate_density_threshold
        ),

        density_radius_cutoff=args.density_radius_cutoff,
        dilation_cells=args.dilation_cells,
        device=device,
    )

    print_shared_grid_initialization_summary(
        initialization
    )

    # --------------------------------------------------------
    # Build fixed candidate cells and shared scalar grid.
    # --------------------------------------------------------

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

    voxel_scene = FixedVoxelScene(
        blocks=blocks,
        initial_global_sh=initial_global_sh,

        # Parameter exists if requested, but remains frozen until schedule.
        optimize_sh=bool(args.optimize_env),

        root_voxel_size=root_voxel_size,
    ).to(device)

    initial_controls = (
        initialization.shared_control_grid_zyx
        .detach()
        .clone()
    )

    voxel_scene.raw_shared_grid = nn.Parameter(
        inverse_tanh_controls(initial_controls)
    )

    voxel_scene.register_buffer(
        "initial_shared_controls",
        initial_controls,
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

        camera_depth_sign=args.camera_depth_sign,

        flip_projection_y=args.flip_projection_y,
        flip_fno_vertical=args.flip_fno_vertical,

        surface_gate_sharpness=args.surface_gate_sharpness,

        # Explicitly remain enabled.
        use_fno_activation_checkpointing=True,
    ).to(device)

    # --------------------------------------------------------
    # Resume state or construct first optimizer.
    # --------------------------------------------------------

    start_iteration = 0
    env_start_iter = environment_start_iteration(args)

    if resume_checkpoint is not None:
        validate_resume_layout(
            resume_checkpoint,
            initialization,
        )

        voxel_scene.load_state_dict(
            resume_checkpoint["scene_state"],
            strict=True,
        )

        start_iteration = int(
            resume_checkpoint["iteration"]
        ) + 1

        if start_iteration >= args.iterations:
            raise ValueError(
                "Resume checkpoint iteration is already at or beyond "
                f"--iterations={args.iterations}. "
                "Increase --iterations."
            )

        # Older checkpoints do not contain this field. Their optimizer has
        # no environment parameter group, so begin with it inactive and add
        # it later according to --env_start_iters.
        environment_optimizer_active = bool(
            resume_checkpoint.get(
                "environment_optimizer_active",
                False,
            )
        )

        if (
            environment_optimizer_active
            and not args.optimize_env
        ):
            raise RuntimeError(
                "Resume checkpoint has an active global-environment "
                "optimizer group, but --optimize_env was not supplied."
            )

        if args.optimize_env:
            voxel_scene.lighting.raw_global_sh_delta.requires_grad_(
                environment_optimizer_active
            )

        optimizer = make_optimizer(
            voxel_scene,
            include_environment=environment_optimizer_active,
        )

        optimizer.load_state_dict(
            resume_checkpoint["optimizer_state"]
        )

        print(
            "Resume successful. "
            f"Starting at iteration {start_iteration}; "
            f"environment active={environment_optimizer_active}"
        )

    else:
        environment_optimizer_active = False

        if args.optimize_env:
            voxel_scene.lighting.raw_global_sh_delta.requires_grad_(
                False
            )

        optimizer = make_optimizer(
            voxel_scene,
            include_environment=False,
        )

    print(
        f"Candidate cells: {len(voxel_scene):,}"
    )

    print(
        "Shared grid [Z,Y,X]:",
        tuple(voxel_scene.raw_shared_grid.shape),
    )

    print(f"Training cameras: {len(cameras)}")

    if args.optimize_env:
        print(
            f"Environment optimization begins at iteration "
            f"{env_start_iter}."
        )
    else:
        print("Environment optimization: disabled.")

    preview_dir = args.output_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Main optimization loop.
    # --------------------------------------------------------
    camera_order = np.random.permutation(len(cameras)).tolist()

    for iteration in range(
        start_iteration,
        args.iterations,
    ):
        optimizer.zero_grad(set_to_none=True)

        # ----------------------------------------------------
        # Delayed global SH environment optimization.
        # ----------------------------------------------------

        if (
            args.optimize_env
            and not environment_optimizer_active
            and iteration >= env_start_iter
        ):
            voxel_scene.lighting.raw_global_sh_delta.requires_grad_(
                True
            )

            optimizer.add_param_group(
                {
                    "params": [
                        voxel_scene.lighting.raw_global_sh_delta
                    ],
                    "lr": GLOBAL_SH_LR,
                    "name": "global_environment",
                }
            )

            environment_optimizer_active = True

            print(
                f"[ENV SCHEDULE] iteration={iteration}: "
                "enabled global SH optimization"
            )

        opacity_cap = opacity_cap_for_iteration(
            iteration=iteration,
            warmup_iters=args.opacity_warmup_iters,
            initial_cap=args.initial_opacity_cap,
            final_cap=FINAL_OPACITY_CAP,
        )

        selected_count = min(
            args.cameras_per_step,
            len(cameras),
        )

        if len(camera_order) < selected_count:
            camera_order.extend(
                np.random.permutation(len(cameras)).tolist()
            )
        
        selected_camera_ids = [
            camera_order.pop()
            for _ in range(selected_count)
        ]

        total_image_loss = torch.zeros(
            (),
            dtype=torch.float32,
            device=device,
        )

        for camera_id in selected_camera_ids:
            camera = cameras[int(camera_id)]

            predicted_rgba = renderer(
                camera,
                voxel_scene,
                opacity_cap=opacity_cap,
            )

            target_rgb = camera.original_image.detach().to(
                device=device,
                dtype=predicted_rgba.dtype,
            )

            if target_rgb.ndim == 3:
                target_rgb = target_rgb.unsqueeze(0)

            camera_loss = image_loss(
                predicted_rgba,
                target_rgb,
            )

            scaled_loss = (
                camera_loss / float(selected_count)
            )

            scaled_loss.backward()

            total_image_loss += scaled_loss.detach()

        # ----------------------------------------------------
        # Shared-grid / alive / environment regularization.
        # ----------------------------------------------------

        controls = 0.5 * torch.tanh(
            voxel_scene.raw_shared_grid
        )

        grid_anchor_loss = (
            controls
            - voxel_scene.initial_shared_controls
        ).square().mean()

        alive_loss = torch.stack(
            [
                block.alive_weight
                for block in voxel_scene.blocks.values()
            ]
        ).mean()

        regularization = (
            GRID_ANCHOR_WEIGHT * grid_anchor_loss
            + ALIVE_REG_WEIGHT * alive_loss
        )

        environment_regularization = torch.zeros(
            (),
            dtype=torch.float32,
            device=device,
        )

        if args.optimize_env:
            global_sh_delta = (
                voxel_scene.global_sh
                - voxel_scene.lighting.initial_global_sh
            )

            environment_regularization = (
                float(args.env_reg_weight)
                * global_sh_delta.square().mean()
            )

            regularization = (
                regularization
                + environment_regularization
            )

        regularization.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            voxel_scene.parameters(),
            max_norm=MAX_GRAD_NORM,
            error_if_nonfinite=True,
        )

        optimizer.step()

        # ----------------------------------------------------
        # Logging.
        # ----------------------------------------------------

        if (
            iteration % 25 == 0
            or iteration == args.iterations - 1
        ):
            active_mask = active_surface_cells_from_control_grid(
                controls.detach()
            )

            environment_delta_norm = float(
                (
                    voxel_scene.global_sh
                    - voxel_scene.lighting.initial_global_sh
                )
                .detach()
                .norm()
                .cpu()
            )

            total_loss = (
                total_image_loss
                + regularization.detach()
            )

            print(
                f"iter={iteration:06d} "
                f"loss={total_loss.item():.6f} "
                f"image={total_image_loss.item():.6f} "
                f"reg={regularization.item():.6f} "
                f"env_reg={environment_regularization.item():.6f} "
                f"grad={grad_norm.item():.3e} "
                f"opacity_cap={opacity_cap:.3f} "
                f"sign_change_cells={int(active_mask.sum().item()):,} "
                f"env_active={environment_optimizer_active} "
                f"env_delta_norm={environment_delta_norm:.3e}"
            )

        # ----------------------------------------------------
        # Preview schedule: independent from checkpoints.
        # ----------------------------------------------------

        if (
            args.preview_every > 0
            and (
                iteration % args.preview_every == 0
                or iteration == args.iterations - 1
            )
        ):
            with torch.no_grad():
                preview_camera = cameras[0]

                rgba = renderer(
                    preview_camera,
                    voxel_scene,
                    opacity_cap=opacity_cap,
                )

                save_rgb(
                    preview_dir
                    / f"iter_{iteration:06d}_rgb.png",
                    rgba[0, :3],
                )

                save_alpha(
                    preview_dir
                    / f"iter_{iteration:06d}_alpha.png",
                    rgba[0, 3],
                )

                save_rgb(
                    preview_dir
                    / f"iter_{iteration:06d}_target.png",
                    preview_camera.original_image.detach(),
                )

                print(
                    f"Saved preview for iteration {iteration}."
                )

        # ----------------------------------------------------
        # Periodic checkpoint schedule: independent from previews.
        # ----------------------------------------------------

        if (
            args.checkpoint_interval > 0
            and iteration > 0
            and iteration % args.checkpoint_interval == 0
        ):
            save_shared_grid_checkpoint(
                args.output_dir
                / f"checkpoint_iter_{iteration:06d}.pt",

                voxel_scene=voxel_scene,
                optimizer=optimizer,
                iteration=iteration,
                initialization=initialization,
                surface_checkpoint=args.surface_checkpoint,
                args=args,

                environment_optimizer_active=(
                    environment_optimizer_active
                ),
            )

    # --------------------------------------------------------
    # Final checkpoint.
    # --------------------------------------------------------

    final_iteration = args.iterations - 1

    final_checkpoint_path = (
        args.output_dir
        / f"checkpoint_iter_{final_iteration:06d}_final.pt"
    )

    save_shared_grid_checkpoint(
        final_checkpoint_path,

        voxel_scene=voxel_scene,
        optimizer=optimizer,
        iteration=final_iteration,
        initialization=initialization,
        surface_checkpoint=args.surface_checkpoint,
        args=args,

        environment_optimizer_active=(
            environment_optimizer_active
        ),
    )

    print("Saved final checkpoint:", final_checkpoint_path)
    print("Done.")


if __name__ == "__main__":
    main()