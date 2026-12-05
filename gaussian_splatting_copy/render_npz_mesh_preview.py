#!/usr/bin/env python
"""
Render several preview images from a mesh stored in an NPZ file.

Expected NPZ arrays:
    - verts_xyz: [N, 3] float vertices   OR  verts: [N, 3]
    - faces:     [M, 3] integer triangles

Run with Blender in background mode:

    blender -b -P render_npz_mesh_preview.py -- \
        --mesh_npz /path/to/ct_marching_cubes_mesh.npz \
        --output_dir /path/to/preview_output

Optional:
    --resolution 512
    --engine BLENDER_EEVEE_NEXT
    --smooth
"""

import argparse
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


# ============================================================
# ARGUMENTS
# ============================================================

def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mesh_npz",
        type=Path,
        required=True,
        help="NPZ containing verts_xyz or verts, plus faces.",
    )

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
        "--engine",
        type=str,
        default="BLENDER_EEVEE",
        choices=["BLENDER_EEVEE", "BLENDER_WORKBENCH", "CYCLES"],
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=64,
        help="Cycles samples if --engine CYCLES is selected.",
    )

    parser.add_argument(
        "--smooth",
        action="store_true",
        help="Apply smooth shading to the mesh.",
    )

    parser.add_argument(
        "--background",
        type=float,
        default=0.04,
        help="Gray world-background intensity in [0, 1].",
    )

    return parser.parse_args(argv)


# ============================================================
# BLENDER HELPERS
# ============================================================

def clear_scene():
    """Delete everything from the current Blender scene."""
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    for datablocks in [
        bpy.data.meshes,
        bpy.data.materials,
        bpy.data.cameras,
        bpy.data.lights,
    ]:
        for item in list(datablocks):
            if item.users == 0:
                datablocks.remove(item)


def load_npz_mesh(npz_path: Path):
    """Load vertices/faces from the exported preprocessing NPZ."""
    if not npz_path.is_file():
        raise FileNotFoundError(f"Mesh NPZ does not exist:\n  {npz_path}")

    data = np.load(npz_path)

    if "verts_xyz" in data:
        verts = data["verts_xyz"]
    elif "verts" in data:
        verts = data["verts"]
    else:
        raise KeyError(
            "NPZ must contain either 'verts_xyz' or 'verts'. "
            f"Available arrays: {list(data.keys())}"
        )

    if "faces" not in data:
        raise KeyError(
            f"NPZ has no 'faces' array. Available arrays: {list(data.keys())}"
        )

    faces = data["faces"]

    verts = np.asarray(verts, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32)

    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError(f"Expected vertices [N,3], got {verts.shape}")

    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"Expected faces [M,3], got {faces.shape}")

    if len(verts) == 0 or len(faces) == 0:
        raise RuntimeError(
            f"Mesh is empty: {len(verts)} vertices, {len(faces)} faces."
        )

    return verts, faces


def create_mesh_object(verts: np.ndarray, faces: np.ndarray):
    """Create one Blender mesh object."""
    mesh = bpy.data.meshes.new("CT_MarchingCubesMesh")
    mesh.from_pydata(verts.tolist(), [], faces.tolist())
    mesh.update()

    obj = bpy.data.objects.new("CT_Mesh", mesh)
    bpy.context.scene.collection.objects.link(obj)

    return obj


def make_material():
    """Create a simple opaque tooth-like material."""
    material = bpy.data.materials.new("ToothMaterial")
    material.use_nodes = True

    nodes = material.node_tree.nodes
    principled = nodes.get("Principled BSDF")

    # Slightly warm/off-white material.
    principled.inputs["Base Color"].default_value = (
        0.80,
        0.64,
        0.40,
        1.0,
    )
    principled.inputs["Roughness"].default_value = 0.42
    principled.inputs["Metallic"].default_value = 0.0

    return material


def set_world_background(gray_value: float):
    """Set a neutral dark gray environment."""
    gray_value = float(np.clip(gray_value, 0.0, 1.0))

    world = bpy.data.worlds.new("PreviewWorld")
    world.use_nodes = True

    background = world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (
        gray_value,
        gray_value,
        gray_value,
        1.0,
    )
    background.inputs["Strength"].default_value = 0.25

    bpy.context.scene.world = world


def add_area_light(name, location, energy, size, color=(1.0, 1.0, 1.0)):
    """Create an area light."""
    light_data = bpy.data.lights.new(name=name, type="AREA")
    light_data.energy = float(energy)
    light_data.shape = "DISK"
    light_data.size = float(size)
    light_data.color = color

    light_obj = bpy.data.objects.new(name, light_data)
    bpy.context.scene.collection.objects.link(light_obj)
    light_obj.location = location

    return light_obj


def point_object_at(obj, target_xyz):
    """
    Orient a camera/light so local -Z looks at target_xyz.
    """
    direction = Vector(target_xyz) - obj.location
    obj.rotation_euler = direction.to_track_quat(
        "-Z",
        "Y",
    ).to_euler()


def mesh_center_and_radius(verts: np.ndarray):
    """
    Return bounding-box center and a robust scene radius.
    """
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)

    center = 0.5 * (vmin + vmax)
    extent = vmax - vmin

    radius = 0.5 * float(np.linalg.norm(extent))
    radius = max(radius, 1e-3)

    return center, radius, vmin, vmax


def create_camera(center, radius):
    """Create a perspective camera."""
    camera_data = bpy.data.cameras.new("PreviewCamera")
    camera_obj = bpy.data.objects.new("PreviewCamera", camera_data)

    bpy.context.scene.collection.objects.link(camera_obj)
    bpy.context.scene.camera = camera_obj

    camera_data.type = "PERSP"
    camera_data.lens = 50.0

    # Camera distance chosen to fit the bounding sphere with margin.
    camera_distance = 3.0 * radius

    return camera_obj, camera_distance


# ============================================================
# MAIN
# ============================================================

def main():
    args = parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    verts, faces = load_npz_mesh(args.mesh_npz)

    print("=" * 72)
    print("CT mesh preview renderer")
    print(f"Mesh:     {args.mesh_npz}")
    print(f"Vertices: {len(verts):,}")
    print(f"Faces:    {len(faces):,}")
    print(f"Output:   {args.output_dir}")
    print("=" * 72)

    clear_scene()

    scene = bpy.context.scene
    scene.render.engine = args.engine

    scene.render.resolution_x = args.resolution
    scene.render.resolution_y = args.resolution
    scene.render.resolution_percentage = 100

    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    # Neutral display transform for easier inspection.
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    if args.engine == "CYCLES":
        scene.cycles.samples = args.samples
        scene.cycles.use_denoising = True

    set_world_background(args.background)

    mesh_obj = create_mesh_object(verts, faces)

    material = make_material()
    mesh_obj.data.materials.append(material)

    if args.smooth:
        bpy.context.view_layer.objects.active = mesh_obj
        mesh_obj.select_set(True)
        bpy.ops.object.shade_smooth()
        mesh_obj.select_set(False)

    center, radius, vmin, vmax = mesh_center_and_radius(verts)

    print("Bounding box min:", vmin)
    print("Bounding box max:", vmax)
    print("Mesh center:", center)
    print("Bounding radius:", radius)

    # --------------------------------------------------------
    # Lighting
    # --------------------------------------------------------
    #
    # Positions are initially arbitrary, then aimed at mesh center.
    # Scale everything relative to the mesh bounding radius.
    # --------------------------------------------------------

    key_light = add_area_light(
        name="KeyLight",
        location=center + np.array([2.0, -2.0, 2.5]) * radius,
        energy=900.0,
        size=2.0 * radius,
        color=(1.0, 0.85, 0.70),
    )
    point_object_at(key_light, center)

    fill_light = add_area_light(
        name="FillLight",
        location=center + np.array([-2.5, -1.0, 1.0]) * radius,
        energy=500.0,
        size=2.0 * radius,
        color=(0.65, 0.78, 1.0),
    )
    point_object_at(fill_light, center)

    rim_light = add_area_light(
        name="RimLight",
        location=center + np.array([0.5, 2.5, 2.0]) * radius,
        energy=700.0,
        size=1.5 * radius,
        color=(1.0, 1.0, 1.0),
    )
    point_object_at(rim_light, center)

    camera, camera_distance = create_camera(center, radius)

    # Camera directions in XYZ world coordinates.
    # The first four provide a simple useful set of diagnostics.
    view_directions = {
        "front": np.array([0.0, -1.0, 0.0], dtype=np.float32),
        "right": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "back": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "top": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        "perspective_a": np.array([1.0, -1.0, 0.65], dtype=np.float32),
        "perspective_b": np.array([-1.0, 1.0, 0.45], dtype=np.float32),
    }

    for view_name, direction in view_directions.items():
        direction /= np.linalg.norm(direction)

        camera.location = Vector(
            center + camera_distance * direction
        )

        point_object_at(camera, center)

        output_path = args.output_dir / f"preview_{view_name}.png"
        scene.render.filepath = str(output_path)

        bpy.ops.render.render(write_still=True)

        print(f"Saved: {output_path}")

    # Save a Blender scene file too, which is convenient for manual inspection.
    blend_path = args.output_dir / "ct_mesh_preview_scene.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    print(f"Saved Blender scene: {blend_path}")
    print("Done.")


if __name__ == "__main__":
    main()