#!/bin/bash
#SBATCH --job-name=neural_renderer_test_simple_fixed_voxels_splitting
#SBATCH --nodes=1
#SBATCH --partition=mit_normal_gpu
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=20G
#SBATCH --time=6:00:00
#SBATCH --exclude=node3006

cd "$HOME/FNO_Large/gaussian_splatting_copy"

source ./setup_gs_env.sh

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "SLURM_GPUS=${SLURM_GPUS:-<unset>}"
echo "SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-<unset>}"
echo "Hostname: $(hostname)"

python render_tooth_old_surface_fullimage.py \
    --grid_npz ./ct_preprocessed/ct_shared_control_grid.npz \
    --surface_checkpoint /orcd/home/002/yuanxiuw/FNO_Large/checkpoints_implicit_modes16_l1/surface/best.pt \
    --output_dir ./ct_preprocessed/old_surface_fullimage \
    --resolution 512 \
    --sigma 0.08 \
    --base_color 0.85 0.70 0.45 \
    --metallic 0.0 \
    --roughness 0.45 \
    --opacity 0.95 \
    --environment_id 0 \
    --camera_distance_scale 2.5