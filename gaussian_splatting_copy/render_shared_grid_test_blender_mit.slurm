#!/bin/bash
#SBATCH --job-name=blender_preview_ct
#SBATCH --nodes=1
#SBATCH --partition=mit_normal_gpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --time=1:00:00

cd "$HOME"

blender-5.1.0-linux-x64/blender -b --python-use-system-env -P FNO_Large/gaussian_splatting_copy/render_shared_grid_merge_previews.py -- \
    --output_dir ./shared_grid_merge_debug \
    --resolution 512 \
    --samples 64 \
    --case plane_diagonal