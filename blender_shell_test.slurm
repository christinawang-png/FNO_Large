#!/bin/bash
#SBATCH --job-name=blender_test_render
#SBATCH --nodes=1
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=1:00:00

cd "$HOME"

blender-5.1.0-linux-x64/blender -b -P FNO_Large/render_surface_shell_dataset.py -- \
    --task_id 0 \
    --num_tasks 1 \
    --job_id shell_test \
    --max_geometries 20