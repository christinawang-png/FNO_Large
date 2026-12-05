#!/usr/bin/env python
"""
Memory-efficient surface-only fixed-voxel renderer.

Uses:
    - one frozen surface FNO;
    - the new 46-feature surface-shell conditioning layout;
    - existing TilePatchRenderer or tiled ROI compositor;
    - no volume FNO, no sigma conditioning, and no mode blending.

Expected surface-shell feature order:

    ctrl_0_0_0 ... ctrl_1_1_1                  8
    base_color_r, base_color_g, base_color_b    3
    metallic, roughness, specular               3
    opacity                                     1
    sin(phi), cos(phi), sin(theta), cos(theta)  4
    SH coefficients                             27
                                                ---
                                                46
"""

from __future__ import annotations

import torch
import torch.nn as nn

from fixed_voxel_renderer import (
    camera_to_block_pose,
    project_fixed_block_center,
    run_fno_in_chunks,
)
from tiled_roi_renderer import render_rois_to_tiled_canvas
from tile_patch_renderer import TilePatchRenderer


SURFACE_SHELL_FEATURE_DIM = 46


def build_surface_shell_fno_vector(
    voxel_block,
    param_mean,
    param_std,
    phi,
    theta,
    shared_sh=None,
):
    """
    Build one normalized [1, 46] feature vector for the new surface-shell FNO.

    This intentionally differs from the old build_tensor_fno_vector():

        - sigma is omitted;
        - only surface appearance is represented;
        - metallic is continuous;
        - there is no volume-mode feature handling.
    """
    values = voxel_block.common_values(shared_sh=shared_sh)

    phi = torch.as_tensor(
        phi,
        dtype=voxel_block.center.dtype,
        device=voxel_block.center.device,
    )

    theta = torch.as_tensor(
        theta,
        dtype=voxel_block.center.dtype,
        device=voxel_block.center.device,
    )

    scalars = []

    # Eight controls, flattened in [z, y, x] order.
    scalars.extend(values["ctrl"].reshape(-1).unbind())

    # Surface appearance.
    scalars.extend(
        [
            values["base_color_r"],
            values["base_color_g"],
            values["base_color_b"],
            voxel_block.metallic_value,
            values["roughness"],
            voxel_block.specular_value,
            values["opacity"],
        ]
    )

    # Camera direction.
    scalars.extend(
        [
            torch.sin(phi),
            torch.cos(phi),
            torch.sin(theta),
            torch.cos(theta),
        ]
    )

    # Order-2 RGB SH, flattened [9, 3] -> [27].
    scalars.extend(values["sh"].reshape(-1).unbind())

    raw = torch.stack(scalars)

    if raw.numel() != SURFACE_SHELL_FEATURE_DIM:
        raise RuntimeError(
            f"Constructed {raw.numel()} surface-shell features; "
            f"expected {SURFACE_SHELL_FEATURE_DIM}."
        )

    param_mean = torch.as_tensor(
        param_mean,
        dtype=raw.dtype,
        device=raw.device,
    ).reshape(-1)

    param_std = torch.as_tensor(
        param_std,
        dtype=raw.dtype,
        device=raw.device,
    ).reshape(-1).clamp_min(1e-6)

    if param_mean.numel() != SURFACE_SHELL_FEATURE_DIM:
        raise RuntimeError(
            "The surface checkpoint does not use the expected "
            f"{SURFACE_SHELL_FEATURE_DIM}-feature layout. "
            f"Checkpoint mean has {param_mean.numel()} features."
        )

    if param_std.numel() != SURFACE_SHELL_FEATURE_DIM:
        raise RuntimeError(
            "The surface checkpoint does not use the expected "
            f"{SURFACE_SHELL_FEATURE_DIM}-feature layout. "
            f"Checkpoint std has {param_std.numel()} features."
        )

    return ((raw - param_mean) / param_std).unsqueeze(0)


class SurfaceOnlyFixedVoxelRenderer(nn.Module):
    """
    Memory-efficient renderer for the new surface-shell FNO.

    It preserves the projection, patch-size, depth-sort, tile compositor,
    and ROI compositor conventions from FixedVoxelRenderer, while evaluating
    only one surface FNO patch per visible block.
    """

    def __init__(
        self,
        surface_bundle,
        fno_radius=2.2,
        fno_batch_size=16,
        flip_projection_y=False,
        flip_fno_vertical=False,
        use_tile_renderer=True,
        tile_size=128,
        tile_roi_margin=16,
        max_patches_per_tile=None,
        min_projected_patch_size=1.0,
        active_slice_margin=128.0,
        alive_cull_threshold=0.0,
        use_fno_activation_checkpointing=True,
        camera_depth_sign=1.0,
    ):
        super().__init__()

        if camera_depth_sign == 0.0:
            raise ValueError(
                "camera_depth_sign must be positive or negative, not zero."
            )

        self.surface_model = surface_bundle["model"]
        self.surface_mean = surface_bundle["param_mean"]
        self.surface_std = surface_bundle["param_std"]

        self.fno_radius = float(fno_radius)
        self.fno_batch_size = int(fno_batch_size)

        self.flip_projection_y = bool(flip_projection_y)
        self.flip_fno_vertical = bool(flip_fno_vertical)

        self.use_tile_renderer = bool(use_tile_renderer)

        self.min_projected_patch_size = float(
            min_projected_patch_size
        )

        self.active_slice_margin = float(active_slice_margin)

        self.alive_cull_threshold = float(
            alive_cull_threshold
        )

        self.use_fno_activation_checkpointing = bool(
            use_fno_activation_checkpointing
        )

        self.camera_depth_sign = float(camera_depth_sign)

        self.tile_renderer = TilePatchRenderer(
            tile_size=int(tile_size),
            roi_margin=int(tile_roi_margin),
            max_patches_per_tile=max_patches_per_tile,
        )

        self.surface_model.eval()

        for parameter in self.surface_model.parameters():
            parameter.requires_grad_(False)

    def _block_is_potentially_visible(
        self,
        camera,
        block,
    ):
        """
        Same fixed-placement visibility logic as FixedVoxelRenderer.
        """
        phi, theta, radius, relative = camera_to_block_pose(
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

        image_height = float(camera.image_height)
        image_width = float(camera.image_width)

        patch_size = (
            image_height
            * block.world_size
            * self.fno_radius
            / radius
        )

        visible = (
            bool(valid_w.detach())
            and float(ndc_depth.detach()) > 0.0
            and bool(torch.isfinite(patch_size).detach())
            and float(patch_size.detach())
            >= self.min_projected_patch_size
            and float(center_x.detach()) >= -self.active_slice_margin
            and float(center_x.detach())
            <= image_width + self.active_slice_margin
            and float(center_y.detach()) >= -self.active_slice_margin
            and float(center_y.detach())
            <= image_height + self.active_slice_margin
        )

        return (
            visible,
            center_x,
            center_y,
            ndc_depth,
            camera_depth,
            patch_size,
            radius,
            phi,
            theta,
            relative,
        )

    def _build_visible_records(
        self,
        camera,
        voxel_scene,
    ):
        records = []

        for key, block in voxel_scene.iter_blocks_with_keys():
            alive_weight = block.alive_weight

            if (
                float(alive_weight.detach())
                < self.alive_cull_threshold
            ):
                continue

            (
                visible,
                center_x,
                center_y,
                ndc_depth,
                camera_depth,
                patch_size,
                radius,
                phi,
                theta,
                relative,
            ) = self._block_is_potentially_visible(
                camera,
                block,
            )

            if not visible:
                continue

            surface_params = build_surface_shell_fno_vector(
                voxel_block=block,
                param_mean=self.surface_mean,
                param_std=self.surface_std,
                phi=phi,
                theta=theta,
                shared_sh=voxel_scene.global_sh,
            )

            records.append(
                {
                    "key": key,
                    "block": block,
                    "surface_params": surface_params,
                    "alive_weight": alive_weight,
                    "center_x": center_x,
                    "center_y": center_y,
                    "patch_size": patch_size,

                    # Larger compositing depth means farther.
                    "depth": (
                        self.camera_depth_sign * camera_depth
                    ),

                    # Optional diagnostics.
                    "camera_depth": camera_depth,
                    "radius": radius,
                    "ndc_depth": ndc_depth,
                    "phi": phi,
                    "theta": theta,
                    "relative": relative,
                }
            )

        return records

    def _evaluate_surface_patches(self, records):
        """
        Evaluate exactly one frozen surface FNO per visible block.
        """
        if not records:
            raise RuntimeError(
                "Cannot evaluate patches for zero visible records."
            )

        surface_params = torch.cat(
            [
                record["surface_params"]
                for record in records
            ],
            dim=0,
        )

        surface_patches = run_fno_in_chunks(
            model=self.surface_model,
            params=surface_params,
            batch_size=self.fno_batch_size,
            use_activation_checkpointing=(
                self.use_fno_activation_checkpointing
            ),
        )

        if self.flip_fno_vertical:
            surface_patches = torch.flip(
                surface_patches,
                dims=[2],
            )

        alive_weights = torch.stack(
            [
                record["alive_weight"]
                for record in records
            ],
            dim=0,
        ).view(-1, 1, 1, 1)

        # Surface patches are premultiplied RGBA.
        return alive_weights * surface_patches

    def render_scene(
        self,
        camera,
        voxel_scene,
        collect_diagnostics=False,
    ):
        canvas_height = int(camera.image_height)
        canvas_width = int(camera.image_width)
        device = camera.camera_center.device

        records = self._build_visible_records(
            camera=camera,
            voxel_scene=voxel_scene,
        )

        if not records:
            empty = torch.zeros(
                1,
                4,
                canvas_height,
                canvas_width,
                dtype=torch.float32,
                device=device,
            )

            return empty, []

        patches = self._evaluate_surface_patches(records)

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

        depths = torch.stack(
            [
                record["depth"]
                for record in records
            ],
            dim=0,
        )

        # Larger depth = farther.
        sort_indices = torch.argsort(
            depths.detach(),
            descending=True,
        )

        if self.use_tile_renderer:
            rgba = self.tile_renderer(
                patches=patches,
                center_x=center_x,
                center_y=center_y,
                patch_size=patch_sizes,
                depths=depths,
                image_height=canvas_height,
                image_width=canvas_width,
            )

        else:
            rgba = render_rois_to_tiled_canvas(
                sorted_patches=patches[sort_indices],
                sorted_center_x=center_x[sort_indices],
                sorted_center_y=center_y[sort_indices],
                sorted_patch_sizes=patch_sizes[sort_indices],
                canvas_height=canvas_height,
                canvas_width=canvas_width,
                tile_size=128,
                margin_pixels=16,
                max_roi_side=max(canvas_height, canvas_width),
            )

        diagnostics = []

        if collect_diagnostics:
            for record_index in sort_indices.detach().cpu().tolist():
                record = records[record_index]

                diagnostics.append(
                    {
                        "key": record["key"],
                        "center_x": record["center_x"],
                        "center_y": record["center_y"],
                        "patch_size": record["patch_size"],
                        "depth": record["depth"],
                        "camera_depth": record["camera_depth"],
                        "radius": record["radius"],
                        "ndc_depth": record["ndc_depth"],
                        "phi": record["phi"],
                        "theta": record["theta"],
                    }
                )

        return rgba.clamp(0.0, 1.0), diagnostics

    def forward(self, camera, voxel_scene):
        return self.render_scene(
            camera=camera,
            voxel_scene=voxel_scene,
            collect_diagnostics=False,
        )