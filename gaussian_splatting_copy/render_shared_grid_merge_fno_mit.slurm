#!/bin/bash
#SBATCH --job-name=neural_renderer_test_simple_fixed_voxels_splitting
#SBATCH --nodes=1
#SBATCH --partition=mit_normal_gpu
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=20G
#SBATCH --time=0:01:00

cd "$HOME/FNO_Large/gaussian_splatting_copy"

source ./setup_gs_env.sh

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "SLURM_GPUS=${SLURM_GPUS:-<unset>}"
echo "SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-<unset>}"
echo "Hostname: $(hostname)"

python render_shared_grid_merge_fno.py \
    --grid_npz ./shared_grid_merge_debug/controls/plane_diagonal_shared_grid.npz \
    --surface_checkpoint /orcd/home/002/yuanxiuw/orcd/pool/checkpoints_surface_shell_noncentered/best.pt \
    --output_dir ./shared_grid_merge_debug/fno_plane_diagonal_tile_non_centered \
    --resolution 512 \
    --camera_distance_scale 3.0 \
    --environment_id 0