#!/usr/bin/env python
"""
Surface-only dataset renderer for implicit 2x2x2 B-spline meshes.

For every geometry mesh:

    - load marching-cubes mesh;
    - add an outer reflective/Principled surface material;
    - add a fixed-thickness, inward, rough non-metallic backing shell;
    - render NUM_VIEWS_PER_GEOMETRY views;
    - save RGB and alpha arrays in NPY shards;
    - save matching metadata CSVs.

Expected geometry layout:

implicit_surface_dataset/
└── geometry/
    ├── metadata_geometries.csv
    └── meshes/
        ├── mesh_geom_000001.npz
        └── ...

Run with Blender:

blender -b -P render_surface_shell_dataset.py -- \
    --task_id 0 \
    --num_tasks 1 \
    --job_id surface_shell_job0

For a small test:

blender -b -P render_surface_shell_dataset.py -- \
    --task_id 0 \
    --num_tasks 1 \
    --job_id test \
    --max_geometries 20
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
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_ROOT = (
    Path("/orcd/home/002/yuanxiuw/orcd/pool")
    / "implicit_surface_dataset_noncentered"
)

GEOMETRY_DIR = DATASET_ROOT / "geometry"
MESH_DIR = GEOMETRY_DIR / "meshes"
GEOMETRY_METADATA_CSV = GEOMETRY_DIR / "metadata_geometries.csv"

RENDER_DIR = DATASET_ROOT / "renders_surface_shell"
ALPHA_DIR = DATASET_ROOT / "alpha_surface_shell"

RENDER_DIR.mkdir(parents=True, exist_ok=True)
ALPHA_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# Geometry / view selection
# ------------------------------------------------------------

TARGET_NUM_GEOMETRIES = 20000
GEOMETRY_SELECTION_SEED = 2026

NUM_VIEWS_PER_GEOMETRY = 16
CAMERA_RADIUS = 2.2

# ------------------------------------------------------------
# Render settings
# ------------------------------------------------------------

RES_X = 32
RES_Y = 32
SAMPLES = 512

MIN_OPACITY = 0.01
MAX_OPACITY = 0.99

# ------------------------------------------------------------
# Fixed backing shell
# ------------------------------------------------------------
#
# The canonical local mesh occupies approximately [-0.5, 0.5]^3,
# so its local side length is 1.0.
#
# This is intentionally fixed for every training geometry. Therefore it
# does NOT become an FNO conditioning feature.
#
# Start around 0.02-0.04. At 32x32, very small values may be invisible.
# If the backing looks like a dark rim, reduce this value or increase
# BACKING_COLOR_SCALE.
SHELL_THICKNESS = 0.04

# Backing material is deliberately non-metallic and very rough.
BACKING_ROUGHNESS = 0.95
BACKING_OPACITY = 0.85
BACKING_COLOR_SCALE = 0.92

# ------------------------------------------------------------
# Environments
# ------------------------------------------------------------

NUM_GLOBAL_ENVS = 128
ENV_DIR = DATASET_ROOT / "envmaps"
ENV_DIR.mkdir(parents=True, exist_ok=True)

ENV_H = 32
ENV_W = 32
SH_ORDER = 2

# ------------------------------------------------------------
# Output shards
# ------------------------------------------------------------

SHARD_SIZE = 5000


# ============================================================
# PATH / SCENE HELPERS
# ============================================================

def resolve_csv_path(path_from_csv, base_dir):
    """Resolve metadata paths recorded as absolute or relative strings."""
    path = Path(str(path_from_csv))

    if path.is_absolute():
        return path

    candidate = base_dir / path
    if candidate.is_file():
        return candidate

    candidate = base_dir.parent / path
    if candidate.is_file():
        return candidate

    return base_dir / path


def clean_scene():
    """Remove scene objects and unused data blocks."""
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()

    for collection in [
        bpy.data.meshes,
        bpy.data.cameras,
        bpy.data.materials,
    ]:
        for data_block in list(collection):
            if not data_block.users:
                collection.remove(data_block)


def clear_shape_objects():
    """
    Remove only scene objects from the previous geometry.

    Materials/world/images may remain cached and reusable.
    """
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    for mesh in list(bpy.data.meshes):
        if not mesh.users:
            bpy.data.meshes.remove(mesh)

    for camera in list(bpy.data.cameras):
        if not camera.users:
            bpy.data.cameras.remove(camera)


# ============================================================
# CAMERA HELPERS
# ============================================================

def create_camera(scene, target_obj):
    """Create a perspective camera tracking target_obj."""
    camera_data = bpy.data.cameras.new(name="Camera")
    camera_obj = bpy.data.objects.new("Camera", camera_data)

    scene.collection.objects.link(camera_obj)
    scene.camera = camera_obj

    track = camera_obj.constraints.new(type="TRACK_TO")
    track.target = target_obj
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"

    return camera_obj


def set_camera_from_direction(camera, direction, radius):
    """Place camera at radius times a normalized XYZ direction."""
    direction = np.asarray(direction, dtype=np.float64)
    direction = direction / np.linalg.norm(direction)

    camera.location = (
        float(radius * direction[0]),
        float(radius * direction[1]),
        float(radius * direction[2]),
    )


def direction_to_phi_theta(direction):
    """
    Convert a camera direction to the FNO training convention:

        x = r sin(phi) cos(theta)
        y = r sin(phi) sin(theta)
        z = r cos(phi)
    """
    x, y, z = np.asarray(direction, dtype=np.float64)

    phi = math.acos(float(np.clip(z, -1.0, 1.0)))
    theta = math.atan2(float(y), float(x))

    if theta < 0.0:
        theta += 2.0 * math.pi

    return float(phi), float(theta)


def fibonacci_sphere_directions(num_views):
    """Approximately uniform deterministic directions on a sphere."""
    directions = []
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))

    for index in range(num_views):
        z = 1.0 - 2.0 * ((index + 0.5) / num_views)
        radius_xy = math.sqrt(max(0.0, 1.0 - z * z))
        angle = golden_angle * index

        directions.append(
            np.array(
                [
                    radius_xy * math.cos(angle),
                    radius_xy * math.sin(angle),
                    z,
                ],
                dtype=np.float64,
            )
        )

    return directions


def random_rotation_matrix(rng):
    """
    Sample a uniform random 3D rotation matrix from a random unit quaternion.
    """
    u1, u2, u3 = rng.uniform(0.0, 1.0, size=3)

    qx = math.sqrt(1.0 - u1) * math.sin(2.0 * math.pi * u2)
    qy = math.sqrt(1.0 - u1) * math.cos(2.0 * math.pi * u2)
    qz = math.sqrt(u1) * math.sin(2.0 * math.pi * u3)
    qw = math.sqrt(u1) * math.cos(2.0 * math.pi * u3)

    rotation = np.array(
        [
            [
                1.0 - 2.0 * (qy * qy + qz * qz),
                2.0 * (qx * qy - qz * qw),
                2.0 * (qx * qz + qy * qw),
            ],
            [
                2.0 * (qx * qy + qz * qw),
                1.0 - 2.0 * (qx * qx + qz * qz),
                2.0 * (qy * qz - qx * qw),
            ],
            [
                2.0 * (qx * qz - qy * qw),
                2.0 * (qy * qz + qx * qw),
                1.0 - 2.0 * (qx * qx + qy * qy),
            ],
        ],
        dtype=np.float64,
    )

    return rotation


# ============================================================
# SH ENVIRONMENT MAPS
# ============================================================

def sh_lm_list(order):
    return [
        (l, m)
        for l in range(order + 1)
        for m in range(-l, l + 1)
    ]


def sh_basis_dir_l2(x, y, z):
    """Real SH basis through order 2."""
    c0 = 0.28209479177387814
    c1 = 0.4886025119029199
    c2 = 1.0925484305920792
    c3 = 0.31539156525252005
    c4 = 0.5462742152960396

    basis = np.empty(9, dtype=np.float32)

    basis[0] = c0
    basis[1] = -c1 * y
    basis[2] = c1 * z
    basis[3] = -c1 * x
    basis[4] = c2 * x * y
    basis[5] = -c2 * y * z
    basis[6] = c3 * (3.0 * z * z - 1.0)
    basis[7] = -c2 * x * z
    basis[8] = c4 * (x * x - y * y)

    return basis


def sh_for_global_env(env_id, order=2):
    """Match the deterministic SH environment family used previously."""
    pairs = sh_lm_list(order)
    coeffs = np.zeros((len(pairs), 3), dtype=np.float32)

    u = env_id / max(1.0, float(NUM_GLOBAL_ENVS - 1))
    t = 2.0 * math.pi * u

    red = 0.5 + 0.4 * math.sin(t)
    green = 0.5 + 0.4 * math.sin(t + 2.0 * math.pi / 3.0)
    blue = 0.5 + 0.4 * math.sin(t + 4.0 * math.pi / 3.0)

    rgb = np.array([red, green, blue], dtype=np.float32)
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


def env_from_sh(height, width, sh_coeffs):
    """Create an RGB lat-long environment map from SH coefficients."""
    env = np.zeros((height, width, 3), dtype=np.float32)

    dtheta = math.pi / height
    dphi = 2.0 * math.pi / width

    for row in range(height):
        theta = (row + 0.5) * dtheta
        sin_theta = math.sin(theta)
        cos_theta = math.cos(theta)

        for col in range(width):
            phi = (col + 0.5) * dphi

            x = sin_theta * math.cos(phi)
            y = sin_theta * math.sin(phi)
            z = cos_theta

            basis = sh_basis_dir_l2(x, y, z)
            env[row, col] = (sh_coeffs.T @ basis).astype(np.float32)

    env -= env.min()

    if env.max() > 0.0:
        env /= env.max()

    return env


def save_envmap(env, filepath):
    """Save environment map as uint8 PNG."""
    imageio.imwrite(
        filepath,
        (
            np.clip(env, 0.0, 1.0) * 255.0
        ).astype(np.uint8),
    )


def set_env_texture(scene, image_path, strength=1.0):
    """Set the Blender world to one environment map."""
    world = scene.world

    if world is None:
        world = bpy.data.worlds.new("World")
        scene.world = world

    world.use_nodes = True

    nodes = world.node_tree.nodes
    links = world.node_tree.links

    for node in list(nodes):
        nodes.remove(node)

    output_node = nodes.new("ShaderNodeOutputWorld")
    background_node = nodes.new("ShaderNodeBackground")
    environment_node = nodes.new("ShaderNodeTexEnvironment")

    background_node.inputs["Strength"].default_value = float(strength)

    environment_node.image = bpy.data.images.load(
        str(image_path),
        check_existing=True,
    )

    links.new(
        environment_node.outputs["Color"],
        background_node.inputs["Color"],
    )

    links.new(
        background_node.outputs["Background"],
        output_node.inputs["Surface"],
    )


# ============================================================
# MATERIALS
# ============================================================

def make_outer_material():
    """
    Transparent + Principled outer material.

    Outer alpha is controlled by the sampled opacity.
    """
    material = bpy.data.materials.new("OuterReflectiveMaterial")
    material.use_nodes = True

    nodes = material.node_tree.nodes
    links = material.node_tree.links

    for node in list(nodes):
        nodes.remove(node)

    output_node = nodes.new("ShaderNodeOutputMaterial")
    principled = nodes.new("ShaderNodeBsdfPrincipled")
    transparent = nodes.new("ShaderNodeBsdfTransparent")
    mix = nodes.new("ShaderNodeMixShader")

    principled.name = "OuterPrincipled"
    mix.name = "OuterOpacityMix"

    links.new(transparent.outputs["BSDF"], mix.inputs[1])
    links.new(principled.outputs["BSDF"], mix.inputs[2])
    links.new(mix.outputs["Shader"], output_node.inputs["Surface"])

    return material


def make_backing_material():
    """
    Fixed rough, non-metallic, partially opaque backing material.

    This material is used on the inward surface created by Solidify.
    """
    material = bpy.data.materials.new("InnerBackingMaterial")
    material.use_nodes = True

    nodes = material.node_tree.nodes
    links = material.node_tree.links

    for node in list(nodes):
        nodes.remove(node)

    output_node = nodes.new("ShaderNodeOutputMaterial")
    principled = nodes.new("ShaderNodeBsdfPrincipled")
    transparent = nodes.new("ShaderNodeBsdfTransparent")
    mix = nodes.new("ShaderNodeMixShader")

    principled.name = "BackingPrincipled"
    mix.name = "BackingOpacityMix"

    links.new(transparent.outputs["BSDF"], mix.inputs[1])
    links.new(principled.outputs["BSDF"], mix.inputs[2])
    links.new(mix.outputs["Shader"], output_node.inputs["Surface"])

    return material


def update_materials(
    outer_material,
    backing_material,
    base_rgb,
    metallic,
    roughness,
    outer_opacity,
):
    """Update outer and backing material parameters for one rendered view."""
    outer_nodes = outer_material.node_tree.nodes
    backing_nodes = backing_material.node_tree.nodes

    outer_principled = outer_nodes["OuterPrincipled"]
    outer_mix = outer_nodes["OuterOpacityMix"]

    backing_principled = backing_nodes["BackingPrincipled"]
    backing_mix = backing_nodes["BackingOpacityMix"]

    red, green, blue = [float(value) for value in base_rgb]

    outer_principled.inputs["Base Color"].default_value = (
        red,
        green,
        blue,
        1.0,
    )
    outer_principled.inputs["Metallic"].default_value = float(metallic)
    outer_principled.inputs["Roughness"].default_value = float(roughness)

    if "Specular" in outer_principled.inputs:
        outer_principled.inputs["Specular"].default_value = 0.5
    elif "Specular IOR Level" in outer_principled.inputs:
        outer_principled.inputs["Specular IOR Level"].default_value = 0.5

    outer_mix.inputs["Fac"].default_value = float(outer_opacity)

    # Fixed diffuse-like backing: same general hue, slightly darker.
    backing_rgb = np.clip(
        BACKING_COLOR_SCALE * np.asarray(base_rgb, dtype=np.float32),
        0.0,
        1.0,
    )

    backing_principled.inputs["Base Color"].default_value = (
        float(backing_rgb[0]),
        float(backing_rgb[1]),
        float(backing_rgb[2]),
        1.0,
    )
    backing_principled.inputs["Metallic"].default_value = 0.0
    backing_principled.inputs["Roughness"].default_value = BACKING_ROUGHNESS

    if "Specular" in backing_principled.inputs:
        backing_principled.inputs["Specular"].default_value = 0.5
    elif "Specular IOR Level" in backing_principled.inputs:
        backing_principled.inputs["Specular IOR Level"].default_value = 0.5

    backing_mix.inputs["Fac"].default_value = BACKING_OPACITY

    return (
        (red, green, blue),
        tuple(float(value) for value in backing_rgb),
    )


# ============================================================
# MESH / SHELL CREATION
# ============================================================

def load_mesh_with_shell(
    geometry_id,
    mesh_path_from_csv,
    outer_material,
    backing_material,
):
    """
    Load one NPZ marching-cubes mesh, center it, and add an inward backing
    shell through a Solidify modifier.

    Original mesh faces use material index 0: outer reflective material.
    New Solidify faces use material index 1: inner backing material.
    """
    mesh_path = resolve_csv_path(
        mesh_path_from_csv,
        GEOMETRY_DIR,
    )

    if not mesh_path.is_file():
        raise FileNotFoundError(f"Mesh not found: {mesh_path}")

    mesh_npz = np.load(mesh_path)

    if "verts" in mesh_npz:
        verts = mesh_npz["verts"].astype(np.float32)
    elif "verts_xyz" in mesh_npz:
        verts = mesh_npz["verts_xyz"].astype(np.float32)
    else:
        raise KeyError(
            f"Mesh NPZ has no verts/verts_xyz array: {mesh_path}"
        )

    faces = mesh_npz["faces"].astype(np.int32)

    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError(f"Unexpected vertices shape: {verts.shape}")

    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"Unexpected faces shape: {faces.shape}")

    centered_verts = verts

    blender_mesh = bpy.data.meshes.new(
        f"surface_mesh_{geometry_id:06d}"
    )
    blender_mesh.from_pydata(
        centered_verts.tolist(),
        [],
        faces.tolist(),
    )
    blender_mesh.update()

    mesh_obj = bpy.data.objects.new(
        f"surface_object_{geometry_id:06d}",
        blender_mesh,
    )
    bpy.context.scene.collection.objects.link(mesh_obj)

    # Material slot 0: original F=0 outer surface.
    # Material slot 1: generated inward backing surface.
    mesh_obj.data.materials.append(outer_material)
    mesh_obj.data.materials.append(backing_material)

    bpy.context.view_layer.objects.active = mesh_obj
    mesh_obj.select_set(True)
    bpy.ops.object.shade_smooth()
    mesh_obj.select_set(False)

    shell_modifier = mesh_obj.modifiers.new(
        name="FixedInnerBackingShell",
        type="SOLIDIFY",
    )

    # Negative thickness offsets the generated shell inward for a normally
    # oriented marching-cubes mesh.
    shell_modifier.thickness = -float(SHELL_THICKNESS)

    # Original surface remains material 0. Generated shell receives material 1.
    shell_modifier.material_offset = 1
    shell_modifier.material_offset_rim = 1

    shell_modifier.use_even_offset = True
    shell_modifier.use_quality_normals = True

    return mesh_obj, np.zeros(3, dtype=np.float32)


# ============================================================
# SHARD HELPERS
# ============================================================

def render_rgba(scene, filepath):
    """Render one temporary PNG and return float32 RGBA in [0,1]."""
    scene.render.filepath = str(filepath)

    bpy.ops.render.render(write_still=True)

    image = imageio.imread(filepath).astype(np.float32) / 255.0

    if filepath.is_file():
        filepath.unlink()

    return image


def save_shard(
    rgb_array,
    alpha_array,
    rgb_rows,
    alpha_rows,
    count,
    job_id,
    local_shard_id,
):
    """Save one RGB shard, one alpha shard, and their metadata CSVs."""
    if count <= 0:
        return

    shard_tag = f"{job_id}_shard_{local_shard_id:04d}"

    rgb_path = RENDER_DIR / (
        f"images_{RES_X}x{RES_Y}_{shard_tag}.npy"
    )

    alpha_path = ALPHA_DIR / (
        f"alpha_{RES_X}x{RES_Y}_{shard_tag}.npy"
    )

    rgb_csv_path = RENDER_DIR / f"metadata_{shard_tag}.csv"
    alpha_csv_path = ALPHA_DIR / f"metadata_alpha_{shard_tag}.csv"

    np.save(rgb_path, rgb_array[:count])
    np.save(alpha_path, alpha_array[:count])

    pd.DataFrame(rgb_rows).to_csv(rgb_csv_path, index=False)
    pd.DataFrame(alpha_rows).to_csv(alpha_csv_path, index=False)

    print(f"Saved RGB shard: {rgb_path}")
    print(f"Saved alpha shard: {alpha_path}")


# ============================================================
# MAIN
# ============================================================

def main():
    task_id = 0
    num_tasks = 1
    job_id = "job0"
    max_geometries = None

    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []

    if "--task_id" in argv:
        task_id = int(argv[argv.index("--task_id") + 1])

    if "--num_tasks" in argv:
        num_tasks = int(argv[argv.index("--num_tasks") + 1])

    if "--job_id" in argv:
        job_id = argv[argv.index("--job_id") + 1]

    if "--max_geometries" in argv:
        max_geometries = int(
            argv[argv.index("--max_geometries") + 1]
        )

    if not (0 <= task_id < num_tasks):
        raise ValueError(
            f"task_id must be in [0, {num_tasks - 1}], got {task_id}"
        )

    if not GEOMETRY_METADATA_CSV.is_file():
        raise FileNotFoundError(
            f"Geometry metadata not found: {GEOMETRY_METADATA_CSV}"
        )

    # --------------------------------------------------------
    # Read geometry metadata
    # --------------------------------------------------------

    with open(GEOMETRY_METADATA_CSV, "r", newline="") as file:
        all_rows = list(csv.DictReader(file))

    required_fields = {
        "geometry_id",
        "mesh_path",
    }

    missing_fields = required_fields - set(all_rows[0].keys())

    if missing_fields:
        raise KeyError(
            "Geometry metadata missing fields: "
            f"{sorted(missing_fields)}"
        )

    all_rows = sorted(
        all_rows,
        key=lambda row: int(row["geometry_id"]),
    )

    requested_count = (
        TARGET_NUM_GEOMETRIES
        if max_geometries is None
        else int(max_geometries)
    )

    selected_rows = all_rows[:requested_count]
    task_rows = selected_rows[task_id::num_tasks]

    if not task_rows:
        print("No geometries assigned to this task.")
        return

    print("=" * 72)
    print("Surface-only shell dataset renderer")
    print(f"Geometry metadata: {GEOMETRY_METADATA_CSV}")
    print(f"Selected geometries: {len(selected_rows):,}")
    print(f"Task: {task_id}/{num_tasks - 1}")
    print(f"Task geometries: {len(task_rows):,}")
    print(f"Views per geometry: {NUM_VIEWS_PER_GEOMETRY}")
    print(
        "Expected images for task: "
        f"{len(task_rows) * NUM_VIEWS_PER_GEOMETRY:,}"
    )
    print(f"Shell thickness: {SHELL_THICKNESS}")
    print("=" * 72)

    # --------------------------------------------------------
    # Blender setup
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

    # Required so transparent material contributes to the PNG alpha channel.
    scene.render.film_transparent = True

    scene.view_settings.view_transform = "Filmic"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    scene.cycles.transparent_max_bounces = 8

    outer_material = make_outer_material()
    backing_material = make_backing_material()

    # --------------------------------------------------------
    # Deterministic global environment bank
    # --------------------------------------------------------

    global_env_sh = {}
    global_env_paths = {}

    for env_id in range(NUM_GLOBAL_ENVS):
        sh_coeffs = sh_for_global_env(env_id, order=SH_ORDER)
        env_path = ENV_DIR / f"env_e{env_id:03d}.png"

        if not env_path.is_file():
            env = env_from_sh(ENV_H, ENV_W, sh_coeffs)
            save_envmap(env, env_path)

        global_env_sh[env_id] = sh_coeffs
        global_env_paths[env_id] = env_path

    # --------------------------------------------------------
    # Output buffers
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
    base_directions = fibonacci_sphere_directions(
        NUM_VIEWS_PER_GEOMETRY
    )

    temp_dir = RENDER_DIR / f"_tmp_{job_id}"
    temp_dir.mkdir(parents=True, exist_ok=True)

    def add_frame(rgb, alpha, metadata_row, alpha_metadata_row):
        nonlocal current_shard_count
        nonlocal local_shard_id
        nonlocal rgb_metadata_rows
        nonlocal alpha_metadata_rows

        if rgb.shape != (RES_Y, RES_X, 3):
            raise ValueError(f"Unexpected RGB shape: {rgb.shape}")

        if alpha.shape != (RES_Y, RES_X):
            raise ValueError(f"Unexpected alpha shape: {alpha.shape}")

        rgb_shard[current_shard_count] = np.transpose(
            rgb,
            (2, 0, 1),
        )

        alpha_shard[current_shard_count] = alpha

        metadata_row["shard_id"] = f"{job_id}_{local_shard_id}"
        metadata_row["idx_in_shard"] = current_shard_count

        alpha_metadata_row["alpha_shard_id"] = (
            f"{job_id}_{local_shard_id}"
        )
        alpha_metadata_row["idx_in_alpha_shard"] = (
            current_shard_count
        )

        alpha_metadata_row["img_shard_id"] = (
            f"{job_id}_{local_shard_id}"
        )
        alpha_metadata_row["idx_in_img_shard"] = current_shard_count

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
    # Render all assigned geometries
    # --------------------------------------------------------

    for row_number, geometry_row in enumerate(task_rows, start=1):
        geometry_id = int(geometry_row["geometry_id"])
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

        view_rng = np.random.RandomState(
            geometry_id + 10_000_019
        )

        rotation = random_rotation_matrix(view_rng)

        rotated_directions = [
            rotation @ direction
            for direction in base_directions
        ]

        for view_idx, direction in enumerate(rotated_directions):
            set_camera_from_direction(
                camera,
                direction=direction,
                radius=CAMERA_RADIUS,
            )

            phi, theta = direction_to_phi_theta(direction)

            appearance_seed = (
                geometry_id * 100_003
                + view_idx * 101
            ) % (2**32 - 1)

            appearance_rng = np.random.RandomState(
                appearance_seed
            )

            base_rgb = appearance_rng.uniform(
                0.02,
                1.0,
                size=3,
            )

            # Continuous metallic now.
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
                f"surface_shell_{job_id}_{os.getpid()}_"
                f"g{geometry_id:06d}_v{view_idx:03d}.png"
            )

            image = render_rgba(scene, image_path)

            if image.shape != (RES_Y, RES_X, 4):
                print(
                    f"[WARN] Bad image for geometry_id={geometry_id}, "
                    f"view={view_idx}: shape={image.shape}"
                )
                continue

            rgb = image[:, :, :3]
            alpha = image[:, :, 3]

            metadata_row = {
                # sample_id is retained for compatibility with old utilities.
                # Here one geometry has one sample ID.
                "sample_id": geometry_id,
                "geometry_id": geometry_id,
                "mesh_path": mesh_path,
                "render_mode": "surface_shell",
                "view_idx": view_idx,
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
                "backing_color_r": backing_rgb[0],
                "backing_color_g": backing_rgb[1],
                "backing_color_b": backing_rgb[2],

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

                "opacity": opacity,
                "shell_thickness": SHELL_THICKNESS,
                "backing_opacity": BACKING_OPACITY,

                "phi": phi,
                "theta": theta,
                "radius": CAMERA_RADIUS,
            }

            for sh_index, (l, m) in enumerate(sh_pairs):
                r_coeff, g_coeff, b_coeff = sh_coeffs[sh_index]

                metadata_row[f"sh_l{l}_m{m}_r"] = float(r_coeff)
                metadata_row[f"sh_l{l}_m{m}_g"] = float(g_coeff)
                metadata_row[f"sh_l{l}_m{m}_b"] = float(b_coeff)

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
    # Final partial shard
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