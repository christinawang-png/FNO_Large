#!/bin/bash
#SBATCH --job-name=render_train_test
#SBATCH --nodes=1
#SBATCH --partition=mit_normal_gpu
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=30G
#SBATCH --time=6:00:00

cd "$HOME/FNO_Large/gaussian_splatting_copy"

source ./setup_gs_env.sh

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "SLURM_GPUS=${SLURM_GPUS:-<unset>}"
echo "SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-<unset>}"
echo "Hostname: $(hostname)"

python render_shared_grid_camera_loop.py \
    -s /home/yuanxiuw/orcd/pool/nerf_synthetic_processed/hotdog_black \
    --model_path ./output/scene_rgb_test_fixed_voxels \
    --checkpoint ./shared_grid_opt_continued_env/checkpoint_iter_004000.pt \
    --surface_checkpoint /orcd/home/002/yuanxiuw/orcd/pool/checkpoints_surface_shell_noncentered/best.pt \
    --camera_a 0 \
    --camera_b 20 \
    --output_mp4 ./shared_grid_opt/camera_0_to_20_loop.mp4 \
    --frames_per_leg 120 \
    --fps 30 \
    --video_resolution 512