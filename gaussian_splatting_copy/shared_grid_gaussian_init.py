#!/usr/bin/env python3
"""
Summed-density fixed shared-grid initialization from trained 3DGS Gaussians.

The implicit initialization field is:

    density_i(x) =
        opacity_i * exp(-0.5 * r_i(x)^2)

    summed_density(x) =
        sum_i density_i(x)

with:

    r_i(x)^2 =
        sum_a (((x_a - center_i,a) / scale_i,a)^2)

The shared implicit control field is:

    signed_density =
        surface_density_threshold - summed_density

    signed_density < 0:
        inside / negative controls

    signed_density > 0:
        outside / positive controls

    signed_density = 0:
        initial F = 0 surface

Unlike max-density support, summed density allows nearby/overlapping
Gaussians to fill support between their centers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# ============================================================
# OUTPUT CONTAINER
# ============================================================

@dataclass
class SharedGridInitialization:
    shared_control_grid_zyx: torch.Tensor
    raw_signed_distance_sigma_zyx: torch.Tensor

    grid_x: torch.Tensor
    grid_y: torch.Tensor
    grid_z: torch.Tensor

    candidate_cell_mask_zyx: torch.Tensor
    candidate_cell_indices_zyx: torch.Tensor

    candidate_cell_colors_rgb: torch.Tensor
    candidate_cell_support: torch.Tensor

    cell_size_xyz: torch.Tensor
    gaussian_keep_indices: torch.Tensor


# ============================================================
# INPUT PREPARATION
# ============================================================

def _float_tensor(value, device, name):
    tensor = torch.as_tensor(
        value,
        dtype=torch.float32,
        device=device,
    )

    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} contains NaN or Inf.")

    return tensor


def prepare_gaussian_initialization_inputs(
    gaussian_xyz,
    gaussian_scales,
    gaussian_opacity,
    gaussian_rgb,
    *,
    opacity_threshold: float = 0.05,
    min_scale: float = 1e-5,
    max_scale_percentile: float = 0.95,
    max_gaussians: Optional[int] = None,
    device: torch.device | str = "cuda",
):
    """
    Filter trained Gaussians before summed-density evaluation.

    Filters:
        - learned opacity threshold;
        - very large Gaussian primitives;
        - optional top-opacity Gaussian count for debugging.
    """
    device = torch.device(device)

    xyz = _float_tensor(
        gaussian_xyz,
        device,
        "gaussian_xyz",
    )

    scales = _float_tensor(
        gaussian_scales,
        device,
        "gaussian_scales",
    )

    opacity = _float_tensor(
        gaussian_opacity,
        device,
        "gaussian_opacity",
    ).reshape(-1)

    rgb = _float_tensor(
        gaussian_rgb,
        device,
        "gaussian_rgb",
    )

    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(
            f"gaussian_xyz must have shape [G,3], got {xyz.shape}"
        )

    if scales.shape != xyz.shape:
        raise ValueError(
            "gaussian_scales must match gaussian_xyz shape. "
            f"scales={scales.shape}, xyz={xyz.shape}"
        )

    if rgb.shape != xyz.shape:
        raise ValueError(
            "gaussian_rgb must match gaussian_xyz shape. "
            f"rgb={rgb.shape}, xyz={xyz.shape}"
        )

    if opacity.shape[0] != xyz.shape[0]:
        raise ValueError(
            "gaussian_opacity length does not match Gaussian count."
        )

    scales = scales.clamp_min(float(min_scale))
    opacity = opacity.clamp(0.0, 1.0)
    rgb = rgb.clamp(0.0, 1.0)

    original_indices = torch.arange(
        xyz.shape[0],
        device=device,
        dtype=torch.long,
    )

    # --------------------------------------------------------
    # Opacity filtering.
    # --------------------------------------------------------

    keep = opacity >= float(opacity_threshold)

    if not torch.any(keep):
        raise RuntimeError(
            "No Gaussians survived opacity filtering. "
            "Lower opacity_threshold."
        )

    xyz = xyz[keep]
    scales = scales[keep]
    opacity = opacity[keep]
    rgb = rgb[keep]
    original_indices = original_indices[keep]

    # --------------------------------------------------------
    # Filter excessively large Gaussians.
    # --------------------------------------------------------

    if not (0.0 < float(max_scale_percentile) <= 1.0):
        raise ValueError(
            "max_scale_percentile must lie in (0, 1]."
        )

    max_axis_scale = scales.amax(dim=1)

    scale_limit = torch.quantile(
        max_axis_scale,
        float(max_scale_percentile),
    )

    keep = max_axis_scale <= scale_limit

    if not torch.any(keep):
        raise RuntimeError(
            "No Gaussians survived scale filtering. "
            "Increase max_scale_percentile."
        )

    xyz = xyz[keep]
    scales = scales[keep]
    opacity = opacity[keep]
    rgb = rgb[keep]
    original_indices = original_indices[keep]

    # --------------------------------------------------------
    # Optional highest-opacity cap for debugging.
    # --------------------------------------------------------

    if max_gaussians is not None:
        max_gaussians = int(max_gaussians)

        if max_gaussians <= 0:
            raise ValueError(
                "max_gaussians must be positive or None."
            )

        if xyz.shape[0] > max_gaussians:
            selected = torch.topk(
                opacity,
                k=max_gaussians,
                largest=True,
                sorted=False,
            ).indices

            xyz = xyz[selected]
            scales = scales[selected]
            opacity = opacity[selected]
            rgb = rgb[selected]
            original_indices = original_indices[selected]

    return (
        xyz,
        scales,
        opacity,
        rgb,
        original_indices,
    )


# ============================================================
# SUMMED DENSITY / COLOR EVALUATION
# ============================================================

@torch.no_grad()
def evaluate_summed_opacity_weighted_density(
    query_xyz: torch.Tensor,
    gaussian_xyz: torch.Tensor,
    gaussian_scales: torch.Tensor,
    gaussian_opacity: torch.Tensor,
    *,
    density_radius_cutoff: float = 4.0,
    query_batch_size: int = 65536,
    gaussian_batch_size: int = 4096,
):
    """
    Evaluate summed opacity-weighted Gaussian density:

        D(x) = sum_i opacity_i * exp(-0.5 * r_i(x)^2)

    This batches both query points and Gaussians to limit memory.
    """
    if query_xyz.ndim != 2 or query_xyz.shape[1] != 3:
        raise ValueError(
            f"query_xyz must have shape [Q,3], got {query_xyz.shape}"
        )

    if density_radius_cutoff <= 0.0:
        raise ValueError(
            "density_radius_cutoff must be positive."
        )

    num_queries = query_xyz.shape[0]
    num_gaussians = gaussian_xyz.shape[0]

    result = torch.empty(
        num_queries,
        dtype=query_xyz.dtype,
        device=query_xyz.device,
    )

    radius_cutoff_sq = float(density_radius_cutoff) ** 2

    for query_start in range(
        0,
        num_queries,
        int(query_batch_size),
    ):
        query_end = min(
            query_start + int(query_batch_size),
            num_queries,
        )

        points = query_xyz[query_start:query_end]

        density_sum = torch.zeros(
            points.shape[0],
            dtype=query_xyz.dtype,
            device=query_xyz.device,
        )

        for gaussian_start in range(
            0,
            num_gaussians,
            int(gaussian_batch_size),
        ):
            gaussian_end = min(
                gaussian_start + int(gaussian_batch_size),
                num_gaussians,
            )

            means = gaussian_xyz[
                gaussian_start:gaussian_end
            ]

            scales = gaussian_scales[
                gaussian_start:gaussian_end
            ]

            opacity = gaussian_opacity[
                gaussian_start:gaussian_end
            ]

            normalized_delta = (
                points[:, None, :]
                - means[None, :, :]
            ) / scales[None, :, :]

            radius_sq = normalized_delta.square().sum(dim=-1)

            density = opacity[None, :] * torch.exp(
                -0.5 * radius_sq
            )

            density = torch.where(
                radius_sq <= radius_cutoff_sq,
                density,
                torch.zeros_like(density),
            )

            density_sum += density.sum(dim=1)

        result[query_start:query_end] = density_sum

    return result


@torch.no_grad()
def evaluate_gaussian_color_support(
    query_xyz: torch.Tensor,
    gaussian_xyz: torch.Tensor,
    gaussian_scales: torch.Tensor,
    gaussian_opacity: torch.Tensor,
    gaussian_rgb: torch.Tensor,
    *,
    density_radius_cutoff: float = 4.0,
    query_batch_size: int = 32768,
    gaussian_batch_size: int = 4096,
):
    """
    Compute summed-density-weighted color at query positions.

        weight_i =
            opacity_i * exp(-0.5 * r_i^2)

        color =
            sum(weight_i * rgb_i) / sum(weight_i)
    """
    if query_xyz.ndim != 2 or query_xyz.shape[1] != 3:
        raise ValueError(
            f"query_xyz must have shape [Q,3], got {query_xyz.shape}"
        )

    num_queries = query_xyz.shape[0]
    num_gaussians = gaussian_xyz.shape[0]

    output_rgb = torch.empty(
        num_queries,
        3,
        dtype=query_xyz.dtype,
        device=query_xyz.device,
    )

    output_support = torch.empty(
        num_queries,
        dtype=query_xyz.dtype,
        device=query_xyz.device,
    )

    fallback_rgb = gaussian_rgb.mean(dim=0).clamp(
        0.0,
        1.0,
    )

    radius_cutoff_sq = float(density_radius_cutoff) ** 2

    for query_start in range(
        0,
        num_queries,
        int(query_batch_size),
    ):
        query_end = min(
            query_start + int(query_batch_size),
            num_queries,
        )

        points = query_xyz[query_start:query_end]

        weighted_rgb_sum = torch.zeros(
            points.shape[0],
            3,
            dtype=query_xyz.dtype,
            device=query_xyz.device,
        )

        support_sum = torch.zeros(
            points.shape[0],
            dtype=query_xyz.dtype,
            device=query_xyz.device,
        )

        for gaussian_start in range(
            0,
            num_gaussians,
            int(gaussian_batch_size),
        ):
            gaussian_end = min(
                gaussian_start + int(gaussian_batch_size),
                num_gaussians,
            )

            means = gaussian_xyz[
                gaussian_start:gaussian_end
            ]

            scales = gaussian_scales[
                gaussian_start:gaussian_end
            ]

            opacity = gaussian_opacity[
                gaussian_start:gaussian_end
            ]

            rgb = gaussian_rgb[
                gaussian_start:gaussian_end
            ]

            normalized_delta = (
                points[:, None, :]
                - means[None, :, :]
            ) / scales[None, :, :]

            radius_sq = normalized_delta.square().sum(dim=-1)

            weights = opacity[None, :] * torch.exp(
                -0.5 * radius_sq
            )

            weights = torch.where(
                radius_sq <= radius_cutoff_sq,
                weights,
                torch.zeros_like(weights),
            )

            support_sum += weights.sum(dim=1)
            weighted_rgb_sum += weights @ rgb

        output_support[query_start:query_end] = support_sum

        output_rgb[query_start:query_end] = torch.where(
            support_sum[:, None] > 1e-8,
            weighted_rgb_sum / support_sum[:, None].clamp_min(
                1e-8
            ),
            fallback_rgb[None, :],
        )

    return output_rgb.clamp(0.0, 1.0), output_support


# ============================================================
# GRID EXTENTS / POSITIONS
# ============================================================

def summed_density_support_bounds(
    gaussian_xyz: torch.Tensor,
    gaussian_scales: torch.Tensor,
    gaussian_opacity: torch.Tensor,
    *,
    candidate_density_threshold: float,
    density_radius_cutoff: float,
    extra_margin_world: float = 0.0,
):
    """
    Build conservative bounds around Gaussians that could individually
    contribute at least the candidate threshold.

    Summed density can extend slightly beyond these bounds through overlap,
    so we add one additional scale-based expansion to remain conservative.
    """
    valid = gaussian_opacity >= float(
        candidate_density_threshold
    )

    if not torch.any(valid):
        raise RuntimeError(
            "No Gaussian opacity reaches candidate_density_threshold. "
            "Lower the threshold."
        )

    xyz = gaussian_xyz[valid]
    scales = gaussian_scales[valid]
    opacity = gaussian_opacity[valid]

    normalized_radius = torch.sqrt(
        (
            -2.0
            * torch.log(
                (
                    float(candidate_density_threshold)
                    / opacity.clamp_min(1e-8)
                ).clamp_min(1e-8)
            )
        ).clamp_min(0.0)
    )

    normalized_radius = normalized_radius.clamp(
        max=float(density_radius_cutoff)
    )

    # Extra 0.5 scale allows summed support from nearby Gaussians to exist
    # just beyond any one primitive's individual threshold extent.
    extent = (
        (normalized_radius[:, None] + 0.5) * scales
        + float(extra_margin_world)
    )

    world_min = (xyz - extent).amin(dim=0)
    world_max = (xyz + extent).amax(dim=0)

    if torch.any(world_max <= world_min):
        raise RuntimeError(
            "Invalid summed-density support bounds."
        )

    return world_min, world_max


def make_regular_grid_from_bounds(
    world_min: torch.Tensor,
    world_max: torch.Tensor,
    *,
    cell_size: Optional[float] = None,
    grid_cells_xyz: Optional[Tuple[int, int, int]] = None,
):
    """
    Construct one regular shared grid over world bounds.
    """
    if (cell_size is None) == (grid_cells_xyz is None):
        raise ValueError(
            "Provide exactly one of cell_size or grid_cells_xyz."
        )

    extent = world_max - world_min

    if cell_size is not None:
        if cell_size <= 0.0:
            raise ValueError("cell_size must be positive.")

        cell_counts = torch.ceil(
            extent / float(cell_size)
        ).to(torch.long).clamp_min(1)

    else:
        if len(grid_cells_xyz) != 3:
            raise ValueError(
                "grid_cells_xyz must have three values."
            )

        cell_counts = torch.tensor(
            grid_cells_xyz,
            dtype=torch.long,
            device=world_min.device,
        )

        if torch.any(cell_counts <= 0):
            raise ValueError(
                "grid_cells_xyz values must all be positive."
            )

    grid_x = torch.linspace(
        world_min[0],
        world_max[0],
        int(cell_counts[0].item()) + 1,
        dtype=torch.float32,
        device=world_min.device,
    )

    grid_y = torch.linspace(
        world_min[1],
        world_max[1],
        int(cell_counts[1].item()) + 1,
        dtype=torch.float32,
        device=world_min.device,
    )

    grid_z = torch.linspace(
        world_min[2],
        world_max[2],
        int(cell_counts[2].item()) + 1,
        dtype=torch.float32,
        device=world_min.device,
    )

    cell_size_xyz = torch.stack(
        [
            grid_x[1] - grid_x[0],
            grid_y[1] - grid_y[0],
            grid_z[1] - grid_z[0],
        ]
    )

    return grid_x, grid_y, grid_z, cell_size_xyz


def make_vertex_query_positions(
    grid_x: torch.Tensor,
    grid_y: torch.Tensor,
    grid_z: torch.Tensor,
):
    """Return grid vertices [V,3] in XYZ order."""
    zz, yy, xx = torch.meshgrid(
        grid_z,
        grid_y,
        grid_x,
        indexing="ij",
    )

    return torch.stack(
        [
            xx.reshape(-1),
            yy.reshape(-1),
            zz.reshape(-1),
        ],
        dim=1,
    )


def make_cell_center_query_positions(
    grid_x: torch.Tensor,
    grid_y: torch.Tensor,
    grid_z: torch.Tensor,
):
    """Return cell centers [C,3] in XYZ order."""
    center_x = 0.5 * (grid_x[:-1] + grid_x[1:])
    center_y = 0.5 * (grid_y[:-1] + grid_y[1:])
    center_z = 0.5 * (grid_z[:-1] + grid_z[1:])

    zz, yy, xx = torch.meshgrid(
        center_z,
        center_y,
        center_x,
        indexing="ij",
    )

    return torch.stack(
        [
            xx.reshape(-1),
            yy.reshape(-1),
            zz.reshape(-1),
        ],
        dim=1,
    )


# ============================================================
# CELL MASK HELPERS
# ============================================================

def active_surface_cells_from_control_grid(
    shared_control_grid_zyx: torch.Tensor,
):
    """
    Identify cells whose eight shared corner controls straddle zero.
    """
    c000 = shared_control_grid_zyx[:-1, :-1, :-1]
    c001 = shared_control_grid_zyx[:-1, :-1, 1:]
    c010 = shared_control_grid_zyx[:-1, 1:, :-1]
    c011 = shared_control_grid_zyx[:-1, 1:, 1:]
    c100 = shared_control_grid_zyx[1:, :-1, :-1]
    c101 = shared_control_grid_zyx[1:, :-1, 1:]
    c110 = shared_control_grid_zyx[1:, 1:, :-1]
    c111 = shared_control_grid_zyx[1:, 1:, 1:]

    min_control = torch.minimum(
        torch.minimum(
            torch.minimum(c000, c001),
            torch.minimum(c010, c011),
        ),
        torch.minimum(
            torch.minimum(c100, c101),
            torch.minimum(c110, c111),
        ),
    )

    max_control = torch.maximum(
        torch.maximum(
            torch.maximum(c000, c001),
            torch.maximum(c010, c011),
        ),
        torch.maximum(
            torch.maximum(c100, c101),
            torch.maximum(c110, c111),
        ),
    )

    return (min_control < 0.0) & (max_control > 0.0)


def dilate_cell_mask_zyx(
    mask_zyx: torch.Tensor,
    dilation_cells: int,
):
    """Dilation using a cubic max-pool kernel."""
    dilation_cells = int(dilation_cells)

    if dilation_cells < 0:
        raise ValueError(
            "dilation_cells must be nonnegative."
        )

    if dilation_cells == 0:
        return mask_zyx.bool()

    kernel_size = 2 * dilation_cells + 1

    pooled = F.max_pool3d(
        mask_zyx.float()[None, None],
        kernel_size=kernel_size,
        stride=1,
        padding=dilation_cells,
    )

    return pooled[0, 0] > 0.0


# ============================================================
# MAIN INITIALIZER
# ============================================================

@torch.no_grad()
def initialize_shared_grid_from_gaussians(
    gaussian_xyz,
    gaussian_scales,
    gaussian_opacity,
    gaussian_rgb,
    *,
    # Grid specification.
    cell_size: Optional[float] = None,
    grid_cells_xyz: Optional[Tuple[int, int, int]] = None,

    # Gaussian filtering.
    opacity_threshold: float = 0.05,
    max_scale_percentile: float = 0.95,
    max_gaussians: Optional[int] = None,

    # Summed density thresholds.
    surface_density_threshold: float = 0.10,
    candidate_density_threshold: float = 0.02,
    density_radius_cutoff: float = 4.0,
    extra_margin_world: float = 0.0,

    # Bounded FNO-control mapping.
    control_max_abs: float = 0.48,
    control_density_band: Optional[float] = None,

    # Broad fixed candidate topology.
    dilation_cells: int = 1,
    include_initial_surface_cells: bool = True,

    # Memory batching.
    point_batch_size: int = 65536,
    gaussian_batch_size: int = 4096,

    device: torch.device | str = "cuda",
):
    """
    Initialize one shared scalar grid from summed Gaussian density.

    Suggested initial values:

        opacity_threshold=0.05
        max_scale_percentile=0.95
        surface_density_threshold=0.10
        candidate_density_threshold=0.02
        density_radius_cutoff=4.0
        dilation_cells=1
    """
    device = torch.device(device)

    if not (
        0.0
        < candidate_density_threshold
        <= surface_density_threshold
        <= 1.0
    ):
        raise ValueError(
            "Require 0 < candidate_density_threshold <= "
            "surface_density_threshold <= 1."
        )

    if density_radius_cutoff <= 0.0:
        raise ValueError(
            "density_radius_cutoff must be positive."
        )

    if not (0.0 < control_max_abs <= 0.5):
        raise ValueError(
            "control_max_abs must lie in (0, 0.5]."
        )

    if control_density_band is None:
        control_density_band = max(
            float(surface_density_threshold)
            - float(candidate_density_threshold),
            1e-4,
        )

    if control_density_band <= 0.0:
        raise ValueError(
            "control_density_band must be positive."
        )

    (
        xyz,
        scales,
        opacity,
        rgb,
        kept_indices,
    ) = prepare_gaussian_initialization_inputs(
        gaussian_xyz=gaussian_xyz,
        gaussian_scales=gaussian_scales,
        gaussian_opacity=gaussian_opacity,
        gaussian_rgb=gaussian_rgb,
        opacity_threshold=opacity_threshold,
        max_scale_percentile=max_scale_percentile,
        max_gaussians=max_gaussians,
        device=device,
    )

    # --------------------------------------------------------
    # Build fixed shared vertex grid.
    # --------------------------------------------------------

    world_min, world_max = summed_density_support_bounds(
        gaussian_xyz=xyz,
        gaussian_scales=scales,
        gaussian_opacity=opacity,
        candidate_density_threshold=(
            candidate_density_threshold
        ),
        density_radius_cutoff=density_radius_cutoff,
        extra_margin_world=extra_margin_world,
    )

    (
        grid_x,
        grid_y,
        grid_z,
        cell_size_xyz,
    ) = make_regular_grid_from_bounds(
        world_min=world_min,
        world_max=world_max,
        cell_size=cell_size,
        grid_cells_xyz=grid_cells_xyz,
    )

    # --------------------------------------------------------
    # Evaluate summed density at shared grid vertices.
    # --------------------------------------------------------

    vertex_xyz = make_vertex_query_positions(
        grid_x,
        grid_y,
        grid_z,
    )

    vertex_density = evaluate_summed_opacity_weighted_density(
        query_xyz=vertex_xyz,
        gaussian_xyz=xyz,
        gaussian_scales=scales,
        gaussian_opacity=opacity,
        density_radius_cutoff=density_radius_cutoff,
        query_batch_size=point_batch_size,
        gaussian_batch_size=gaussian_batch_size,
    )

    # Negative inside; positive outside.
    signed_density = (
        float(surface_density_threshold)
        - vertex_density
    )

    vertex_controls = (
        float(control_max_abs)
        * (
            signed_density
            / float(control_density_band)
        ).clamp(-1.0, 1.0)
    )

    shared_control_grid_zyx = vertex_controls.reshape(
        len(grid_z),
        len(grid_y),
        len(grid_x),
    )

    raw_signed_density_zyx = signed_density.reshape(
        len(grid_z),
        len(grid_y),
        len(grid_x),
    )

    # --------------------------------------------------------
    # Candidate cells from summed density at cell centers.
    # --------------------------------------------------------

    cell_center_xyz = make_cell_center_query_positions(
        grid_x,
        grid_y,
        grid_z,
    )

    center_density = evaluate_summed_opacity_weighted_density(
        query_xyz=cell_center_xyz,
        gaussian_xyz=xyz,
        gaussian_scales=scales,
        gaussian_opacity=opacity,
        density_radius_cutoff=density_radius_cutoff,
        query_batch_size=point_batch_size,
        gaussian_batch_size=gaussian_batch_size,
    )

    cell_shape_zyx = (
        len(grid_z) - 1,
        len(grid_y) - 1,
        len(grid_x) - 1,
    )

    candidate_cell_mask_zyx = (
        center_density.reshape(cell_shape_zyx)
        >= float(candidate_density_threshold)
    )

    initial_surface_mask_zyx = (
        active_surface_cells_from_control_grid(
            shared_control_grid_zyx
        )
    )

    if include_initial_surface_cells:
        candidate_cell_mask_zyx = (
            candidate_cell_mask_zyx
            | initial_surface_mask_zyx
        )

    candidate_cell_mask_zyx = dilate_cell_mask_zyx(
        candidate_cell_mask_zyx,
        dilation_cells=dilation_cells,
    )

    candidate_cell_indices_zyx = torch.nonzero(
        candidate_cell_mask_zyx,
        as_tuple=False,
    ).to(torch.long)

    if candidate_cell_indices_zyx.numel() == 0:
        raise RuntimeError(
            "No candidate cells produced. Lower "
            "candidate_density_threshold or opacity_threshold."
        )

    # --------------------------------------------------------
    # Colors only for selected candidate-cell centers.
    # --------------------------------------------------------

    candidate_linear_indices = torch.nonzero(
        candidate_cell_mask_zyx.reshape(-1),
        as_tuple=False,
    ).squeeze(1)

    candidate_centers_xyz = cell_center_xyz[
        candidate_linear_indices
    ]

    (
        candidate_colors_rgb,
        candidate_support,
    ) = evaluate_gaussian_color_support(
        query_xyz=candidate_centers_xyz,
        gaussian_xyz=xyz,
        gaussian_scales=scales,
        gaussian_opacity=opacity,
        gaussian_rgb=rgb,
        density_radius_cutoff=density_radius_cutoff,
        query_batch_size=point_batch_size,
        gaussian_batch_size=gaussian_batch_size,
    )

    return SharedGridInitialization(
        shared_control_grid_zyx=shared_control_grid_zyx,
        raw_signed_distance_sigma_zyx=raw_signed_density_zyx,
        grid_x=grid_x,
        grid_y=grid_y,
        grid_z=grid_z,
        candidate_cell_mask_zyx=candidate_cell_mask_zyx,
        candidate_cell_indices_zyx=candidate_cell_indices_zyx,
        candidate_cell_colors_rgb=candidate_colors_rgb,
        candidate_cell_support=candidate_support,
        cell_size_xyz=cell_size_xyz,
        gaussian_keep_indices=kept_indices,
    )


# ============================================================
# DIAGNOSTICS / SAVING
# ============================================================

@torch.no_grad()
def print_shared_grid_initialization_summary(
    initialization: SharedGridInitialization,
):
    controls = initialization.shared_control_grid_zyx

    surface_mask = active_surface_cells_from_control_grid(
        controls
    )

    print("=" * 72)
    print("Summed-density shared-grid initialization")
    print(
        "Shared vertex grid [Z,Y,X]:",
        tuple(controls.shape),
    )
    print(
        "Cell grid [Z,Y,X]:",
        tuple(initialization.candidate_cell_mask_zyx.shape),
    )
    print(
        "Cell size XYZ:",
        initialization.cell_size_xyz.detach().cpu().tolist(),
    )
    print(
        "Control range:",
        f"[{controls.min().item():.4f}, "
        f"{controls.max().item():.4f}]",
    )
    print(
        "Initial sign-changing cells:",
        int(surface_mask.sum().item()),
    )
    print(
        "Broad candidate cells:",
        int(
            initialization.candidate_cell_mask_zyx.sum().item()
        ),
    )
    print(
        "Retained Gaussians:",
        int(initialization.gaussian_keep_indices.numel()),
    )
    print(
        "Candidate support range:",
        f"[{initialization.candidate_cell_support.min().item():.3e}, "
        f"{initialization.candidate_cell_support.max().item():.3e}]",
    )
    print("=" * 72)


@torch.no_grad()
def save_shared_grid_initialization_npz(
    path,
    initialization: SharedGridInitialization,
):
    """
    Save base initialization data for inspection.
    """
    np.savez_compressed(
        str(path),
        shared_control_grid_zyx=(
            initialization.shared_control_grid_zyx
            .detach()
            .cpu()
            .numpy()
        ),
        raw_signed_density_zyx=(
            initialization.raw_signed_distance_sigma_zyx
            .detach()
            .cpu()
            .numpy()
        ),
        grid_x=initialization.grid_x.detach().cpu().numpy(),
        grid_y=initialization.grid_y.detach().cpu().numpy(),
        grid_z=initialization.grid_z.detach().cpu().numpy(),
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