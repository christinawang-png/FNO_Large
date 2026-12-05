#!/bin/bash
#SBATCH --job-name=blender_preview_ct
#SBATCH --nodes=1
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --time=1:00:00

cd "$HOME"

blender-5.1.0-linux-x64/blender -b -P FNO_Large/gaussian_splatting_copy/render_npz_mesh_preview.py -- \
    --mesh_npz FNO_Large/gaussian_splatting_copy/ct_preprocessed/ct_marching_cubes_mesh.npz \
    --output_dir FNO_Large/gaussian_splatting_copy/ct_preprocessed/blender_previews \
    --resolution 512 \
    --smooth