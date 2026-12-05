#!/usr/bin/env python
"""
Generate and render small shared-grid merge test scenes.

Each case consists of a shared 2x2x1 trilinear grid:

    cells:     X=2, Y=2, Z=1
    vertices:  X=3, Y=3, Z=2

The control values are shared between cells. A globally assembled dense
piecewise-trilinear field is sampled, marching cubes is run ONCE across
the entire domain, and Blender renders the resulting single mesh.

This gives a clean Blender reference for later comparison against the
multi-cell FNO patch renderer.

Outputs per case:
    output_dir/
    ├── controls/
    │   ├── plane_diagonal_shared_grid.npz
    │   ├── plane_tilted_shared_grid.npz
    │   └── ...
    └── previews/
        └── <case_name>/
            ├── front.png
            ├── side.png
            ├── grazing.png
            ├── perspective.png
            └── scene.blend

Run:

blender -b -P render_shared_grid_merge_previews.py -- \
    --output_dir ./shared_grid_merge_debug \
    --resolution 512 \
    --samples 64

For a quick test:

blender -b -P render_shared_grid_merge_previews.py -- \
    --output_dir ./shared_grid_merge_debug \
    --resolution 256 \
    --samples 16
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bpy
import imageio.v2 as imageio
import numpy as np
from mathutils import Vector
from scipy.interpolate import RegularGridInterpolator
from skimage.measure import marching_cubes


# ============================================================
# CONFIGURATION
# ============================================================

# Shared-grid topology.
NUM_CELLS_X = 2
NUM_CELLS_Y = 2
NUM_CELLS_Z = 1

# Make cells visibly large for debugging.
CELL_WORLD_SIZE = 1.0

# FNO-like control levels used by your current dataset.
CTRL_LEVELS = np.array(
    [-0.5, -1.0 / 6.0, 1.0 / 6.0, 0.5],
    dtype=np.float32,
)

# Keep this True when comparing later with the current four-level FNO.
#
# If False, controls remain continuous and Blender represents the exact
# plane/analytic field more faithfully, but the test is out-of-distribution
# for the current FNO.
QUANTIZE_CONTROLS = False

# Scale every analytic field to lie approximately within this range before
# optional quantization. It preserves signs and avoids endpoint saturation.
CONTROL_TARGET_MAX_ABS = 0.48

# Backing shell used for previews.
SHELL_THICKNESS = 0.04
BACKING_OPACITY = 0.85
BACKING_ROUGHNESS = 0.95
BACKING_COLOR_SCALE = 0.92

# Fixed preview material.
BASE_COLOR = (0.80, 0.62, 0.32)
METALLIC = 0.20
ROUGHNESS = 0.42
OUTER_OPACITY = 0.92

# Dense reconstruction samples per cell. Larger values only affect the
# Blender reference mesh, not the saved control grid.
SAMPLES_PER_CELL = 64


# ============================================================
# SHARED-GRID TEST CASES
# ============================================================

def normalize(vector):
    vector = np.asarray(vector, dtype=np.float64)
    return vector / np.linalg.norm(vector)


CASE_SPECS = [
    {
        "name": "plane_diagonal",
        "type": "plane",
        "normal": normalize([0.72, 0.45, 0.53]),
        "offset": 0.0,
    },
    {
        "name": "plane_tilted",
        "type": "plane",
        "normal": normalize([0.20, 0.84, 0.50]),
        "offset": 0.10,
    },
    {
        # A plane whose normal is strongly X-oriented. It is useful when
        # viewed from +/-Y directions because it tends to create difficult
        # edge/side silhouettes across the two X-adjacent cells.
        "name": "plane_side_stress",
        "type": "plane",
        "normal": normalize([0.93, 0.12, 0.35]),
        "offset": -0.05,
    },
    {
        # Mild nonlinear shared field. This creates a curved merge case while
        # retaining one globally continuous scalar field.
        "name": "mild_curved_merge",
        "type": "curved",
    },
]


# ============================================================
# ARGUMENTS
# ============================================================

def parse_args():
    argv = sys.argv[
        sys.argv.index("--") + 1:
    ] if "--" in sys.argv else []

    parser = argparse.ArgumentParser()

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
        "--samples",
        type=int,
        default=64,
        help="Cycles samples.",
    )

    parser.add_argument(
        "--engine",
        choices=[
            "CYCLES",
            "BLENDER_EEVEE",
            "BLENDER_EEVEE_NEXT",
        ],
        default="BLENDER_EEVEE",
    )

    parser.add_argument(
        "--case",
        action="append",
        default=None,
        help=(
            "Optional case name to render. May be supplied multiple times. "
            "Default: render every case."
        ),
    )

    return parser.parse_args(argv)


# ============================================================
# SHARED CONTROL GRID
# ============================================================

def make_grid_coordinates():
    """
    Return fixed regular shared-grid vertex coordinates.

    Grid order:
        control_grid_zyx[z, y, x]
    """
    extent_x = NUM_CELLS_X * CELL_WORLD_SIZE
    extent_y = NUM_CELLS_Y * CELL_WORLD_SIZE
    extent_z = NUM_CELLS_Z * CELL_WORLD_SIZE

    grid_x = np.linspace(
        -0.5 * extent_x,
        0.5 * extent_x,
        NUM_CELLS_X + 1,
        dtype=np.float32,
    )

    grid_y = np.linspace(
        -0.5 * extent_y,
        0.5 * extent_y,
        NUM_CELLS_Y + 1,
        dtype=np.float32,
    )

    grid_z = np.linspace(
        -0.5 * extent_z,
        0.5 * extent_z,
        NUM_CELLS_Z + 1,
        dtype=np.float32,
    )

    return grid_x, grid_y, grid_z


def evaluate_case_field(spec, x, y, z):
    """
    Evaluate one analytic shared scalar field.

    The output is later globally linearly scaled and optionally quantized.
    """
    if spec["type"] == "plane":
        nx, ny, nz = spec["normal"]
        return (
            nx * x
            + ny * y
            + nz * z
            - float(spec["offset"])
        )

    if spec["type"] == "curved":
        # Mild continuous curved field. It remains globally defined over all
        # cells, so there is no control discontinuity at cell boundaries.
        return (
            0.55 * x
            + 0.30 * y
            + 0.35 * z
            + 0.22 * x * y
            - 0.14 * y * z
            - 0.05
        )

    raise ValueError(f"Unknown case type: {spec['type']}")


def quantize_controls(values):
    """
    Quantize controls to the current four FNO training levels.
    """
    distances = np.abs(
        values[..., None]
        - CTRL_LEVELS[None, None, None, :]
    )

    nearest = np.argmin(distances, axis=-1)

    return CTRL_LEVELS[nearest]


def make_shared_controls(spec):
    """
    Sample one analytic field at every shared grid vertex.

    Returns:
        control_grid_zyx [Z+1, Y+1, X+1]
        grid_x, grid_y, grid_z
    """
    grid_x, grid_y, grid_z = make_grid_coordinates()

    zz, yy, xx = np.meshgrid(
        grid_z,
        grid_y,
        grid_x,
        indexing="ij",
    )

    raw = evaluate_case_field(
        spec,
        xx,
        yy,
        zz,
    ).astype(np.float32)

    max_abs = float(np.abs(raw).max())

    if max_abs <= 1e-8:
        raise RuntimeError(
            f"Degenerate all-zero field for case {spec['name']}"
        )

    controls = (
        CONTROL_TARGET_MAX_ABS
        * raw
        / max_abs
    ).astype(np.float32)

    if QUANTIZE_CONTROLS:
        controls = quantize_controls(controls).astype(
            np.float32
        )

    return controls, grid_x, grid_y, grid_z


def active_cells_from_controls(control_grid_zyx):
    """
    Return active cell indices and local eight-control vectors.

    Control order matches your existing local FNO convention:
        ctrl_0_0_0 ... ctrl_1_1_1
    """
    active_indices = []
    active_controls = []

    num_cells_z = control_grid_zyx.shape[0] - 1
    num_cells_y = control_grid_zyx.shape[1] - 1
    num_cells_x = control_grid_zyx.shape[2] - 1

    for z in range(num_cells_z):
        for y in range(num_cells_y):
            for x in range(num_cells_x):
                corners = control_grid_zyx[
                    z:z + 2,
                    y:y + 2,
                    x:x + 2,
                ]

                if (
                    float(corners.min()) < 0.0
                    and float(corners.max()) > 0.0
                ):
                    active_indices.append((z, y, x))
                    active_controls.append(
                        corners.reshape(-1).copy()
                    )

    if not active_indices:
        return (
            np.empty((0, 3), dtype=np.int32),
            np.empty((0, 8), dtype=np.float32),
        )

    return (
        np.asarray(active_indices, dtype=np.int32),
        np.asarray(active_controls, dtype=np.float32),
    )


# ============================================================
# GLOBAL PIECEWISE-TRILINEAR MESH
# ============================================================

def reconstruct_global_mesh(
    control_grid_zyx,
    grid_x,
    grid_y,
    grid_z,
):
    """
    Reconstruct one globally assembled mesh from the shared scalar grid.

    This is intentionally NOT per-cell marching cubes. The global scalar
    field is sampled continuously and marching cubes is applied once, so the
    resulting Blender reference mesh does not contain artificial cell seams.
    """
    interpolator = RegularGridInterpolator(
        points=(grid_z, grid_y, grid_x),
        values=control_grid_zyx,
        method="linear",
        bounds_error=True,
    )

    dense_x = np.linspace(
        grid_x[0],
        grid_x[-1],
        NUM_CELLS_X * SAMPLES_PER_CELL + 1,
        dtype=np.float32,
    )

    dense_y = np.linspace(
        grid_y[0],
        grid_y[-1],
        NUM_CELLS_Y * SAMPLES_PER_CELL + 1,
        dtype=np.float32,
    )

    dense_z = np.linspace(
        grid_z[0],
        grid_z[-1],
        NUM_CELLS_Z * SAMPLES_PER_CELL + 1,
        dtype=np.float32,
    )

    zz, yy, xx = np.meshgrid(
        dense_z,
        dense_y,
        dense_x,
        indexing="ij",
    )

    query_zyx = np.stack(
        [
            zz.reshape(-1),
            yy.reshape(-1),
            xx.reshape(-1),
        ],
        axis=1,
    )

    dense_field_zyx = interpolator(
        query_zyx
    ).reshape(
        len(dense_z),
        len(dense_y),
        len(dense_x),
    ).astype(np.float32)

    if not (
        float(dense_field_zyx.min()) < 0.0
        and float(dense_field_zyx.max()) > 0.0
    ):
        raise RuntimeError(
            "Reconstructed global grid has no sign-changing surface."
        )

    spacing_zyx = (
        float(dense_z[1] - dense_z[0]),
        float(dense_y[1] - dense_y[0]),
        float(dense_x[1] - dense_x[0]),
    )

    verts_zyx, faces, _, _ = marching_cubes(
        dense_field_zyx,
        level=0.0,
        spacing=spacing_zyx,
    )

    # marching_cubes starts at array coordinate (0,0,0).
    verts_zyx += np.array(
        [
            dense_z[0],
            dense_y[0],
            dense_x[0],
        ],
        dtype=np.float32,
    )

    # Array axis order Z,Y,X -> Blender/world coordinate X,Y,Z.
    verts_xyz = verts_zyx[:, [2, 1, 0]].astype(
        np.float32
    )

    return verts_xyz, faces.astype(np.int32)


# ============================================================
# BLENDER UTILITIES
# ============================================================

def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    for collection in [
        bpy.data.meshes,
        bpy.data.materials,
        bpy.data.cameras,
        bpy.data.lights,
    ]:
        for item in list(collection):
            if item.users == 0:
                collection.remove(item)


def look_at(obj, target):
    direction = Vector(target) - obj.location

    obj.rotation_euler = direction.to_track_quat(
        "-Z",
        "Y",
    ).to_euler()


def create_mesh_object(verts_xyz, faces):
    mesh = bpy.data.meshes.new("SharedGridMergeMesh")

    mesh.from_pydata(
        verts_xyz.tolist(),
        [],
        faces.tolist(),
    )

    mesh.update()

    obj = bpy.data.objects.new(
        "SharedGridMergeObject",
        mesh,
    )

    bpy.context.scene.collection.objects.link(obj)

    return obj


def make_outer_material():
    material = bpy.data.materials.new(
        "OuterReflectiveMaterial"
    )

    material.use_nodes = True

    nodes = material.node_tree.nodes
    links = material.node_tree.links

    for node in list(nodes):
        nodes.remove(node)

    output = nodes.new("ShaderNodeOutputMaterial")
    principled = nodes.new("ShaderNodeBsdfPrincipled")
    transparent = nodes.new("ShaderNodeBsdfTransparent")
    mix = nodes.new("ShaderNodeMixShader")

    principled.name = "OuterPrincipled"
    mix.name = "OuterOpacityMix"

    links.new(transparent.outputs["BSDF"], mix.inputs[1])
    links.new(principled.outputs["BSDF"], mix.inputs[2])
    links.new(mix.outputs["Shader"], output.inputs["Surface"])

    return material


def make_backing_material():
    material = bpy.data.materials.new(
        "InnerBackingMaterial"
    )

    material.use_nodes = True

    nodes = material.node_tree.nodes
    links = material.node_tree.links

    for node in list(nodes):
        nodes.remove(node)

    output = nodes.new("ShaderNodeOutputMaterial")
    principled = nodes.new("ShaderNodeBsdfPrincipled")
    transparent = nodes.new("ShaderNodeBsdfTransparent")
    mix = nodes.new("ShaderNodeMixShader")

    principled.name = "BackingPrincipled"
    mix.name = "BackingOpacityMix"

    links.new(transparent.outputs["BSDF"], mix.inputs[1])
    links.new(principled.outputs["BSDF"], mix.inputs[2])
    links.new(mix.outputs["Shader"], output.inputs["Surface"])

    return material


def update_materials(
    outer_material,
    backing_material,
):
    outer_nodes = outer_material.node_tree.nodes
    backing_nodes = backing_material.node_tree.nodes

    outer = outer_nodes["OuterPrincipled"]
    outer_mix = outer_nodes["OuterOpacityMix"]

    backing = backing_nodes["BackingPrincipled"]
    backing_mix = backing_nodes["BackingOpacityMix"]

    outer.inputs["Base Color"].default_value = (
        BASE_COLOR[0],
        BASE_COLOR[1],
        BASE_COLOR[2],
        1.0,
    )

    outer.inputs["Metallic"].default_value = METALLIC
    outer.inputs["Roughness"].default_value = ROUGHNESS

    if "Specular" in outer.inputs:
        outer.inputs["Specular"].default_value = 0.5
    elif "Specular IOR Level" in outer.inputs:
        outer.inputs["Specular IOR Level"].default_value = 0.5

    outer_mix.inputs["Fac"].default_value = OUTER_OPACITY

    backing_color = np.clip(
        BACKING_COLOR_SCALE
        * np.asarray(BASE_COLOR, dtype=np.float32),
        0.0,
        1.0,
    )

    backing.inputs["Base Color"].default_value = (
        float(backing_color[0]),
        float(backing_color[1]),
        float(backing_color[2]),
        1.0,
    )

    backing.inputs["Metallic"].default_value = 0.0
    backing.inputs["Roughness"].default_value = BACKING_ROUGHNESS

    if "Specular" in backing.inputs:
        backing.inputs["Specular"].default_value = 0.5
    elif "Specular IOR Level" in backing.inputs:
        backing.inputs["Specular IOR Level"].default_value = 0.5

    backing_mix.inputs["Fac"].default_value = BACKING_OPACITY


def add_shell_modifier(mesh_obj):
    """
    Add the same general outer+backing shell idea as your surface dataset.

    use_rim=False is intentional: plane-like test meshes may be open at the
    outer test-domain boundary, and caps would create distracting geometry.
    """
    modifier = mesh_obj.modifiers.new(
        "InnerBackingShell",
        "SOLIDIFY",
    )

    modifier.thickness = -float(SHELL_THICKNESS)
    modifier.material_offset = 1
    modifier.material_offset_rim = 1

    modifier.use_even_offset = True
    modifier.use_quality_normals = True

    # Do not close the artificial boundary of an open test plane.
    modifier.use_rim = False


def create_camera(scene, center, radius):
    camera_data = bpy.data.cameras.new("Camera")
    camera_data.type = "PERSP"
    camera_data.lens = 50.0

    camera = bpy.data.objects.new("Camera", camera_data)

    bpy.context.scene.collection.objects.link(camera)
    scene.camera = camera

    return camera


def add_area_light(
    name,
    location,
    target,
    energy,
    size,
    color,
):
    data = bpy.data.lights.new(name, type="AREA")
    data.energy = float(energy)
    data.shape = "DISK"
    data.size = float(size)
    data.color = color

    light = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(light)

    light.location = location
    look_at(light, target)

    return light


def setup_world(scene):
    world = bpy.data.worlds.new("MergeDebugWorld")
    world.use_nodes = True

    background = world.node_tree.nodes.get("Background")

    background.inputs["Color"].default_value = (
        0.045,
        0.045,
        0.055,
        1.0,
    )

    background.inputs["Strength"].default_value = 0.25

    scene.world = world


def mesh_center_radius(verts_xyz):
    vmin = verts_xyz.min(axis=0)
    vmax = verts_xyz.max(axis=0)

    center = 0.5 * (vmin + vmax)
    extent = vmax - vmin

    radius = 0.5 * float(np.linalg.norm(extent))
    radius = max(radius, 1e-3)

    return center, radius


def render_case(
    scene,
    case_name,
    verts_xyz,
    faces,
    output_dir,
):
    """
    Build one Blender scene and render multiple diagnostic camera views.
    """
    clear_scene()

    setup_world(scene)

    outer_material = make_outer_material()
    backing_material = make_backing_material()

    update_materials(
        outer_material,
        backing_material,
    )

    mesh_obj = create_mesh_object(
        verts_xyz,
        faces,
    )

    mesh_obj.data.materials.append(outer_material)
    mesh_obj.data.materials.append(backing_material)

    bpy.context.view_layer.objects.active = mesh_obj
    mesh_obj.select_set(True)
    bpy.ops.object.shade_smooth()
    mesh_obj.select_set(False)

    add_shell_modifier(mesh_obj)

    center, radius = mesh_center_radius(verts_xyz)

    # Studio-style preview lighting.
    add_area_light(
        name="KeyLight",
        location=center + np.array(
            [2.5, -2.5, 3.0],
            dtype=np.float32,
        ) * radius,
        target=center,
        energy=1000.0,
        size=2.0 * radius,
        color=(1.0, 0.85, 0.72),
    )

    add_area_light(
        name="FillLight",
        location=center + np.array(
            [-2.5, -1.5, 1.2],
            dtype=np.float32,
        ) * radius,
        target=center,
        energy=500.0,
        size=2.0 * radius,
        color=(0.65, 0.78, 1.0),
    )

    add_area_light(
        name="RimLight",
        location=center + np.array(
            [1.0, 2.5, 2.0],
            dtype=np.float32,
        ) * radius,
        target=center,
        energy=800.0,
        size=1.5 * radius,
        color=(1.0, 1.0, 1.0),
    )

    camera = create_camera(
        scene,
        center,
        radius,
    )

    # The "grazing" view is intentionally almost parallel to the broad
    # plane-like test surfaces. You can modify these directions later.
    view_directions = {
        "front": np.array([0.0, -1.0, 0.0]),
        "side": np.array([1.0, 0.0, 0.0]),
        "grazing": np.array([1.0, -0.12, 0.08]),
        "perspective": np.array([1.0, -1.0, 0.65]),
    }

    case_preview_dir = output_dir / "previews" / case_name
    case_preview_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    camera_distance = 3.0 * radius

    for view_name, direction in view_directions.items():
        direction = np.asarray(
            direction,
            dtype=np.float64,
        )

        direction /= np.linalg.norm(direction)

        camera.location = Vector(
            center + camera_distance * direction
        )

        look_at(camera, center)

        output_path = case_preview_dir / (
            f"{view_name}.png"
        )

        scene.render.filepath = str(output_path)

        bpy.ops.render.render(write_still=True)

        print(f"Saved preview: {output_path}")

    blend_path = case_preview_dir / "scene.blend"

    bpy.ops.wm.save_as_mainfile(
        filepath=str(blend_path)
    )


# ============================================================
# MAIN
# ============================================================

def main():
    args = parse_args()

    output_dir = args.output_dir.resolve()
    controls_dir = output_dir / "controls"

    output_dir.mkdir(parents=True, exist_ok=True)
    controls_dir.mkdir(parents=True, exist_ok=True)

    selected_names = None

    if args.case:
        selected_names = set(args.case)

        known_names = {
            spec["name"]
            for spec in CASE_SPECS
        }

        unknown = selected_names - known_names

        if unknown:
            raise ValueError(
                f"Unknown requested case(s): {sorted(unknown)}. "
                f"Available: {sorted(known_names)}"
            )

    scene = bpy.context.scene

    # Older Blender versions do not recognize BLENDER_EEVEE_NEXT.
    available_engines = {
        item.identifier
        for item in bpy.types.RenderSettings.bl_rna.properties[
            "engine"
        ].enum_items
    }

    engine = args.engine

    if (
        engine == "BLENDER_EEVEE_NEXT"
        and engine not in available_engines
    ):
        print(
            "[WARN] BLENDER_EEVEE_NEXT unavailable; "
            "falling back to BLENDER_EEVEE."
        )

        engine = "BLENDER_EEVEE"

    if engine not in available_engines:
        raise RuntimeError(
            f"Blender engine '{engine}' is unavailable. "
            f"Available engines: {sorted(available_engines)}"
        )

    scene.render.engine = engine

    scene.render.resolution_x = int(args.resolution)
    scene.render.resolution_y = int(args.resolution)
    scene.render.resolution_percentage = 100

    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"

    scene.render.film_transparent = True

    scene.view_settings.view_transform = "Filmic"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    if engine == "CYCLES":
        scene.cycles.device = "CPU"
        scene.cycles.samples = int(args.samples)

        try:
            scene.cycles.use_denoising = True
        except AttributeError:
            pass

    print("=" * 72)
    print("Shared-grid merge Blender reference renderer")
    print("Output:", output_dir)
    print(
        "Shared cells [X,Y,Z]:",
        (NUM_CELLS_X, NUM_CELLS_Y, NUM_CELLS_Z),
    )
    print("Cell world size:", CELL_WORLD_SIZE)
    print("Quantized controls:", QUANTIZE_CONTROLS)
    print("Control levels:", CTRL_LEVELS.tolist())
    print("Render engine:", engine)
    print("=" * 72)

    rendered_case_count = 0

    for spec in CASE_SPECS:
        case_name = spec["name"]

        if (
            selected_names is not None
            and case_name not in selected_names
        ):
            continue

        controls, grid_x, grid_y, grid_z = (
            make_shared_controls(spec)
        )

        active_indices, active_controls = (
            active_cells_from_controls(controls)
        )

        if len(active_indices) == 0:
            print(
                f"[WARN] {case_name}: zero active cells; skipping."
            )
            continue

        verts_xyz, faces = reconstruct_global_mesh(
            controls,
            grid_x,
            grid_y,
            grid_z,
        )

        control_path = controls_dir / (
            f"{case_name}_shared_grid.npz"
        )

        np.savez_compressed(
            control_path,
            control_grid_zyx=controls,
            grid_x=grid_x,
            grid_y=grid_y,
            grid_z=grid_z,
            active_cell_indices_zyx=active_indices,
            active_cell_controls=active_controls,
            cell_world_size=np.float32(CELL_WORLD_SIZE),
            quantized_controls=np.bool_(QUANTIZE_CONTROLS),
            control_levels=CTRL_LEVELS,
            case_name=np.asarray(case_name),
        )

        print(
            f"\nCase: {case_name}\n"
            f"  control shape [Z,Y,X]: {controls.shape}\n"
            f"  control range: "
            f"[{controls.min():.4f}, {controls.max():.4f}]\n"
            f"  active cells: {len(active_indices)}\n"
            f"  mesh verts/faces: "
            f"{len(verts_xyz):,} / {len(faces):,}\n"
            f"  saved controls: {control_path}"
        )

        render_case(
            scene=scene,
            case_name=case_name,
            verts_xyz=verts_xyz,
            faces=faces,
            output_dir=output_dir,
        )

        rendered_case_count += 1

    print("=" * 72)
    print(
        f"Finished {rendered_case_count} shared-grid merge cases."
    )
    print("Controls:", controls_dir)
    print("Previews:", output_dir / "previews")
    print("=" * 72)


if __name__ == "__main__":
    main()