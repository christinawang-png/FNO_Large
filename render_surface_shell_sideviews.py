#!/usr/bin/env python
"""
Supplemental side/grazing-view renderer for the surface-shell dataset.

This script intentionally imports reusable functions/constants from the
existing render_surface_shell_dataset.py script, but does not modify it.

It writes additional shards into the SAME dataset folders:

    implicit_surface_dataset/
    ├── renders_surface_shell/
    └── alpha_surface_shell/

Therefore train_surface_shell_fno.py will discover these supplemental
examples automatically when it scans metadata_*_shard_*.csv files.

The distinction from the original renderer is the camera distribution:

    - Original renderer: approximately uniform full-sphere Fibonacci views.
    - This renderer: directions concentrated near a rotated great circle,
      producing mostly side/oblique/grazing views.

Run a small test:

blender -b -P render_surface_shell_sideviews.py -- \
    --task_id 0 \
    --num_tasks 1 \
    --job_id side_test \
    --max_geometries 20 \
    --num_views 16

For Slurm, ensure --job_id is UNIQUE PER TASK. For example:

    --job_id side_${SLURM_ARRAY_JOB_ID}_task${SLURM_ARRAY_TASK_ID}

Do not reuse a job ID from the original renderer, or shard filenames may
collide.
"""

import csv
import math
import os
import sys
from pathlib import Path

import bpy
import imageio.v2 as imageio
import numpy as np
import pandas as pd


# ============================================================
# IMPORT THE ORIGINAL SURFACE-SHELL RENDERER UTILITIES
# ============================================================
#
# This preserves the original file and ensures both dataset variants use:
#
#   - identical materials;
#   - identical SH environment generation;
#   - identical mesh + fixed backing shell construction;
#   - identical alpha/image shard conventions;
#   - identical metadata structure.
#
# This file must live beside render_surface_shell_dataset.py.
# ============================================================

# Ensure imports resolve relative to this script, not Slurm's working directory.
SCRIPT_DIR = Path(__file__).resolve().parent

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

print("Side-view renderer script directory:", SCRIPT_DIR)
print(
    "Expected original renderer file:",
    SCRIPT_DIR / "render_surface_shell_dataset.py",
)

from render_surface_shell_dataset import (
    ALPHA_DIR,
    BACKING_COLOR_SCALE,
    BACKING_OPACITY,
    BACKING_ROUGHNESS,
    CAMERA_RADIUS,
    DATASET_ROOT,
    ENV_DIR,
    ENV_H,
    ENV_W,
    GEOMETRY_METADATA_CSV,
    MAX_OPACITY,
    MIN_OPACITY,
    MESH_DIR,
    NUM_GLOBAL_ENVS,
    RENDER_DIR,
    RES_X,
    RES_Y,
    SAMPLES,
    SHARD_SIZE,
    SH_ORDER,
    SHELL_THICKNESS,
    TARGET_NUM_GEOMETRIES,
    clean_scene,
    clear_shape_objects,
    create_camera,
    direction_to_phi_theta,
    env_from_sh,
    load_mesh_with_shell,
    make_backing_material,
    make_outer_material,
    random_rotation_matrix,
    render_rgba,
    save_envmap,
    save_shard,
    set_camera_from_direction,
    set_env_texture,
    sh_for_global_env,
    sh_lm_list,
    update_materials,
)


# ============================================================
# SIDE/GRAZING CAMERA DISTRIBUTION
# ============================================================

def side_band_directions(
    num_views,
    max_abs_z=0.20,
):
    """
    Create directions concentrated around the XY-plane.

    Before the per-geometry random rotation, directions have:

        abs(z) <= max_abs_z

    Thus they are predominantly side-on rather than top/bottom views.

    A random 3D rotation is later applied to every geometry, so the side-view
    band is not globally tied to world XY. That avoids a fixed world-axis bias.

    Parameters
    ----------
    num_views:
        Number of supplementary views per geometry.

    max_abs_z:
        Maximum absolute z component before random rotation.

        0.0  -> exact great-circle / pure side views
        0.1  -> very grazing-side biased
        0.2  -> recommended default
        0.4  -> broader oblique range

    Returns
    -------
    list[np.ndarray]
        Unit XYZ directions.
    """
    if num_views <= 0:
        raise ValueError(
            f"num_views must be positive, got {num_views}"
        )

    if not (0.0 <= max_abs_z < 1.0):
        raise ValueError(
            "max_abs_z must lie in [0, 1), got "
            f"{max_abs_z}"
        )

    directions = []

    for view_index in range(num_views):
        angle = (
            2.0
            * math.pi
            * float(view_index)
            / float(num_views)
        )

        # Spread elevations smoothly through the configured narrow band.
        #
        # The half-step avoids placing every view exactly at the same
        # extrema and works for odd/even num_views.
        t = (
            (float(view_index) + 0.5)
            / float(num_views)
        )

        z = max_abs_z * math.sin(
            2.0 * math.pi * t
        )

        radial = math.sqrt(max(0.0, 1.0 - z * z))

        direction = np.array(
            [
                radial * math.cos(angle),
                radial * math.sin(angle),
                z,
            ],
            dtype=np.float64,
        )

        direction /= np.linalg.norm(direction)

        directions.append(direction)

    return directions


# ============================================================
# CLI / MAIN
# ============================================================

def main():
    task_id = 0
    num_tasks = 1
    job_id = "side_job0"

    max_geometries = None
    num_views = 16

    # Side-view concentration before each geometry's random rotation.
    grazing_z = 0.20

    argv = (
        sys.argv[sys.argv.index("--") + 1:]
        if "--" in sys.argv
        else []
    )

    if "--task_id" in argv:
        task_id = int(
            argv[argv.index("--task_id") + 1]
        )

    if "--num_tasks" in argv:
        num_tasks = int(
            argv[argv.index("--num_tasks") + 1]
        )

    if "--job_id" in argv:
        job_id = argv[
            argv.index("--job_id") + 1
        ]

    if "--max_geometries" in argv:
        max_geometries = int(
            argv[argv.index("--max_geometries") + 1]
        )

    if "--num_views" in argv:
        num_views = int(
            argv[argv.index("--num_views") + 1]
        )

    if "--grazing_z" in argv:
        grazing_z = float(
            argv[argv.index("--grazing_z") + 1]
        )

    if num_tasks <= 0:
        raise ValueError(
            f"num_tasks must be positive, got {num_tasks}"
        )

    if not (0 <= task_id < num_tasks):
        raise ValueError(
            f"task_id must be in [0, {num_tasks - 1}], "
            f"got {task_id}"
        )

    if num_views <= 0:
        raise ValueError(
            f"num_views must be positive, got {num_views}"
        )

    if not (0.0 <= grazing_z < 1.0):
        raise ValueError(
            "--grazing_z must lie in [0, 1)."
        )

    if not GEOMETRY_METADATA_CSV.is_file():
        raise FileNotFoundError(
            "Geometry metadata not found:\n"
            f"{GEOMETRY_METADATA_CSV}"
        )

    # --------------------------------------------------------
    # Read geometry rows.
    # --------------------------------------------------------

    with open(
        GEOMETRY_METADATA_CSV,
        "r",
        newline="",
    ) as file:
        all_rows = list(csv.DictReader(file))

    if not all_rows:
        raise RuntimeError(
            f"Geometry metadata is empty: {GEOMETRY_METADATA_CSV}"
        )

    required_fields = {
        "geometry_id",
        "mesh_path",
    }

    missing_fields = (
        required_fields - set(all_rows[0].keys())
    )

    if missing_fields:
        raise KeyError(
            "Geometry metadata missing required fields: "
            f"{sorted(missing_fields)}"
        )

    all_rows = sorted(
        all_rows,
        key=lambda row: int(row["geometry_id"]),
    )

    requested_geometry_count = (
        TARGET_NUM_GEOMETRIES
        if max_geometries is None
        else int(max_geometries)
    )

    selected_rows = all_rows[
        :requested_geometry_count
    ]

    # Same deterministic Slurm slicing convention as the original renderer.
    task_rows = selected_rows[task_id::num_tasks]

    if not task_rows:
        print("No geometries assigned to this task.")
        return

    print("=" * 72)
    print("Supplemental surface-shell side-view renderer")
    print(f"Dataset root: {DATASET_ROOT}")
    print(f"Selected geometries: {len(selected_rows):,}")
    print(f"Task: {task_id}/{num_tasks - 1}")
    print(f"Task geometries: {len(task_rows):,}")
    print(f"Supplemental views/geometry: {num_views}")
    print(f"Side/grazing band abs(z): <= {grazing_z:.3f}")
    print(
        "Expected images for task: "
        f"{len(task_rows) * num_views:,}"
    )
    print(f"Job ID: {job_id}")
    print("=" * 72)

    # --------------------------------------------------------
    # Blender setup.
    # --------------------------------------------------------

    scene = bpy.context.scene
    clean_scene()

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = SAMPLES

    scene.render.resolution_x = RES_X
    scene.render.resolution_y = RES_Y
    scene.render.resolution_percentage = 100

    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"

    scene.render.film_transparent = True

    scene.view_settings.view_transform = "Filmic"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    scene.cycles.transparent_max_bounces = 8

    outer_material = make_outer_material()
    backing_material = make_backing_material()

    # --------------------------------------------------------
    # SH environment bank.
    # --------------------------------------------------------

    global_env_sh = {}
    global_env_paths = {}

    for env_id in range(NUM_GLOBAL_ENVS):
        sh_coeffs = sh_for_global_env(
            env_id,
            order=SH_ORDER,
        )

        env_path = ENV_DIR / (
            f"env_e{env_id:03d}.png"
        )

        if not env_path.is_file():
            env = env_from_sh(
                ENV_H,
                ENV_W,
                sh_coeffs,
            )

            save_envmap(env, env_path)

        global_env_sh[env_id] = sh_coeffs
        global_env_paths[env_id] = env_path

    # --------------------------------------------------------
    # Output buffers.
    # --------------------------------------------------------

    rgb_shard = np.empty(
        (SHARD_SIZE, 3, RES_Y, RES_X),
        dtype=np.float32,
    )

    alpha_shard = np.empty(
        (SHARD_SIZE, RES_Y, RES_X),
        dtype=np.float32,
    )

    rgb_metadata_rows = []
    alpha_metadata_rows = []

    current_shard_count = 0
    local_shard_id = 0

    sh_pairs = sh_lm_list(SH_ORDER)

    base_side_directions = side_band_directions(
        num_views=num_views,
        max_abs_z=grazing_z,
    )

    temp_dir = RENDER_DIR / f"_tmp_{job_id}"
    temp_dir.mkdir(parents=True, exist_ok=True)

    def add_frame(
        rgb,
        alpha,
        metadata_row,
        alpha_metadata_row,
    ):
        nonlocal current_shard_count
        nonlocal local_shard_id
        nonlocal rgb_metadata_rows
        nonlocal alpha_metadata_rows

        if rgb.shape != (RES_Y, RES_X, 3):
            raise ValueError(
                f"Unexpected RGB shape: {rgb.shape}"
            )

        if alpha.shape != (RES_Y, RES_X):
            raise ValueError(
                f"Unexpected alpha shape: {alpha.shape}"
            )

        rgb_shard[current_shard_count] = np.transpose(
            rgb,
            (2, 0, 1),
        )

        alpha_shard[current_shard_count] = alpha

        # Same shard-ID convention as the original renderer.
        metadata_row["shard_id"] = (
            f"{job_id}_{local_shard_id}"
        )

        metadata_row["idx_in_shard"] = (
            current_shard_count
        )

        alpha_metadata_row["alpha_shard_id"] = (
            f"{job_id}_{local_shard_id}"
        )

        alpha_metadata_row["idx_in_alpha_shard"] = (
            current_shard_count
        )

        alpha_metadata_row["img_shard_id"] = (
            f"{job_id}_{local_shard_id}"
        )

        alpha_metadata_row["idx_in_img_shard"] = (
            current_shard_count
        )

        rgb_metadata_rows.append(metadata_row)
        alpha_metadata_rows.append(alpha_metadata_row)

        current_shard_count += 1

        if current_shard_count >= SHARD_SIZE:
            save_shard(
                rgb_array=rgb_shard,
                alpha_array=alpha_shard,
                rgb_rows=rgb_metadata_rows,
                alpha_rows=alpha_metadata_rows,
                count=current_shard_count,
                job_id=job_id,
                local_shard_id=local_shard_id,
            )

            current_shard_count = 0
            local_shard_id += 1

            rgb_metadata_rows = []
            alpha_metadata_rows = []

    # --------------------------------------------------------
    # Render assigned geometry meshes.
    # --------------------------------------------------------

    for row_number, geometry_row in enumerate(
        task_rows,
        start=1,
    ):
        geometry_id = int(
            geometry_row["geometry_id"]
        )

        mesh_path = geometry_row["mesh_path"]

        clear_shape_objects()

        try:
            mesh_obj, _ = load_mesh_with_shell(
                geometry_id=geometry_id,
                mesh_path_from_csv=mesh_path,
                outer_material=outer_material,
                backing_material=backing_material,
            )

        except Exception as exc:
            print(
                f"[WARN] geometry_id={geometry_id}: "
                f"mesh loading failed: {exc}"
            )
            continue

        origin = bpy.data.objects.new(
            f"origin_{geometry_id:06d}",
            None,
        )

        origin.location = (0.0, 0.0, 0.0)
        scene.collection.objects.link(origin)

        camera = create_camera(scene, origin)

        # A deterministic random rotation makes the side-view band different
        # for every geometry, rather than always lying in global XY.
        view_rng = np.random.RandomState(
            geometry_id + 20_000_029
        )

        rotation = random_rotation_matrix(view_rng)

        rotated_directions = [
            rotation @ direction
            for direction in base_side_directions
        ]

        for local_view_idx, direction in enumerate(
            rotated_directions
        ):
            set_camera_from_direction(
                camera,
                direction=direction,
                radius=CAMERA_RADIUS,
            )

            phi, theta = direction_to_phi_theta(direction)

            # Offset supplemental view IDs to avoid ambiguity with the
            # original view indices 0..15.
            #
            # This is not required for sharding, but makes metadata/debugging
            # clearer and also produces a distinct appearance seed.
            view_idx = 1000 + local_view_idx

            appearance_seed = (
                geometry_id * 100_003
                + view_idx * 101
                + 7_000_003
            ) % (2**32 - 1)

            appearance_rng = np.random.RandomState(
                appearance_seed
            )

            base_rgb = appearance_rng.uniform(
                0.02,
                1.0,
                size=3,
            )

            metallic = float(
                appearance_rng.uniform(0.0, 1.0)
            )

            roughness = float(
                appearance_rng.uniform(0.1, 0.9)
            )

            opacity = float(
                appearance_rng.uniform(
                    MIN_OPACITY,
                    MAX_OPACITY,
                )
            )

            env_id = int(
                appearance_rng.randint(
                    0,
                    NUM_GLOBAL_ENVS,
                )
            )

            sh_coeffs = global_env_sh[env_id]
            env_path = global_env_paths[env_id]

            set_env_texture(
                scene=scene,
                image_path=env_path,
                strength=1.0,
            )

            outer_rgb, backing_rgb = update_materials(
                outer_material=outer_material,
                backing_material=backing_material,
                base_rgb=base_rgb,
                metallic=metallic,
                roughness=roughness,
                outer_opacity=opacity,
            )

            image_path = temp_dir / (
                f"side_shell_{job_id}_{os.getpid()}_"
                f"g{geometry_id:06d}_"
                f"v{view_idx:04d}.png"
            )

            image = render_rgba(
                scene,
                image_path,
            )

            if image.shape != (RES_Y, RES_X, 4):
                print(
                    f"[WARN] Bad image: geometry_id={geometry_id}, "
                    f"view={view_idx}, shape={image.shape}"
                )
                continue

            rgb = image[:, :, :3]
            alpha = image[:, :, 3]

            metadata_row = {
                "sample_id": geometry_id,
                "geometry_id": geometry_id,
                "mesh_path": mesh_path,

                # Keep "surface_shell", so your current training validation
                # accepts it without modification.
                "render_mode": "surface_shell",

                "view_idx": view_idx,
                "view_distribution": "side_grazing_band",
                "grazing_z_max": float(grazing_z),

                "env_id": env_id,
                "env_path": str(env_path),

                "base_color_r": float(outer_rgb[0]),
                "base_color_g": float(outer_rgb[1]),
                "base_color_b": float(outer_rgb[2]),

                "metallic": metallic,
                "roughness": roughness,
                "specular": 0.5,
                "opacity": opacity,

                "shell_thickness": SHELL_THICKNESS,
                "backing_opacity": BACKING_OPACITY,
                "backing_roughness": BACKING_ROUGHNESS,
                "backing_color_scale": BACKING_COLOR_SCALE,

                "backing_color_r": float(backing_rgb[0]),
                "backing_color_g": float(backing_rgb[1]),
                "backing_color_b": float(backing_rgb[2]),

                "phi": phi,
                "theta": theta,
                "radius": CAMERA_RADIUS,
            }

            alpha_metadata_row = {
                "sample_id": geometry_id,
                "geometry_id": geometry_id,
                "mesh_path": mesh_path,
                "render_mode": "surface_shell",

                "view_idx": view_idx,
                "view_distribution": "side_grazing_band",
                "grazing_z_max": float(grazing_z),

                "opacity": opacity,
                "shell_thickness": SHELL_THICKNESS,
                "backing_opacity": BACKING_OPACITY,

                "phi": phi,
                "theta": theta,
                "radius": CAMERA_RADIUS,
            }

            for sh_index, (l, m) in enumerate(sh_pairs):
                r_coeff, g_coeff, b_coeff = sh_coeffs[
                    sh_index
                ]

                metadata_row[
                    f"sh_l{l}_m{m}_r"
                ] = float(r_coeff)

                metadata_row[
                    f"sh_l{l}_m{m}_g"
                ] = float(g_coeff)

                metadata_row[
                    f"sh_l{l}_m{m}_b"
                ] = float(b_coeff)

            add_frame(
                rgb=rgb,
                alpha=alpha,
                metadata_row=metadata_row,
                alpha_metadata_row=alpha_metadata_row,
            )

        print(
            f"[{row_number}/{len(task_rows)}] completed "
            f"geometry_id={geometry_id}"
        )

    # --------------------------------------------------------
    # Save final partial shard.
    # --------------------------------------------------------

    if current_shard_count > 0:
        save_shard(
            rgb_array=rgb_shard,
            alpha_array=alpha_shard,
            rgb_rows=rgb_metadata_rows,
            alpha_rows=alpha_metadata_rows,
            count=current_shard_count,
            job_id=job_id,
            local_shard_id=local_shard_id,
        )

    print("Done.")


if __name__ == "__main__":
    main()