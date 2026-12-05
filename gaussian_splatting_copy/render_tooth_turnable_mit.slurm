#!/bin/bash
#SBATCH --job-name=render_tooth_video
#SBATCH --nodes=1
#SBATCH --partition=mit_normal_gpu
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=20G
#SBATCH --time=4:00:00

cd "$HOME/FNO_Large/gaussian_splatting_copy"

source ./setup_gs_env.sh

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "SLURM_GPUS=${SLURM_GPUS:-<unset>}"
echo "SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-<unset>}"
echo "Hostname: $(hostname)"

python render_tooth_turntable_mp4.py \
    --grid_npz ./ct_preprocessed/ct_shared_control_grid.npz \
    --surface_checkpoint /orcd/home/002/yuanxiuw/orcd/pool/checkpoints_surface_shell_noncentered/best.pt \
    --output_mp4 ./ct_preprocessed/tooth_tile_turntable.mp4 \
    --frames 180 \
    --fps 30 \
    --resolution 512 \
    --phi_degrees 65 \
    --camera_distance_scale 2.5 \
    --environment_id 0