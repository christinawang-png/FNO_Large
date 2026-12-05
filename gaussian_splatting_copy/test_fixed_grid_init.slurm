#!/bin/bash
#SBATCH --job-name=render_initialization_preview
#SBATCH --nodes=1
#SBATCH --partition=mit_normal_gpu
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=20G
#SBATCH --time=0:10:00

cd "$HOME/FNO_Large/gaussian_splatting_copy"

source ./setup_gs_env.sh

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "SLURM_GPUS=${SLURM_GPUS:-<unset>}"
echo "SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-<unset>}"
echo "Hostname: $(hostname)"

python test_shared_grid_gaussian_initialization.py \
    -s /home/yuanxiuw/orcd/pool/nerf_synthetic_processed/hotdog_black \
    --model_path ./output/scene_rgb_test_fixed_voxels \
    --gaussian_iteration 50000 \
    --surface_checkpoint /orcd/home/002/yuanxiuw/orcd/pool/checkpoints_surface_shell_noncentered/best.pt \
    --output_dir ./shared_grid_3dgs_test_4 \
    --cell_size 0.02 \
    --opacity_threshold 0.05 \
    --max_scale_percentile 0.95 \
    --surface_density_threshold 0.00005 \
    --candidate_density_threshold 0.00005 \
    --density_radius_cutoff 4.0 \
    --dilation_cells 2 \
    --initial_opacity 0.03 \
    --flip_projection_y \
    --preview_resolution 512