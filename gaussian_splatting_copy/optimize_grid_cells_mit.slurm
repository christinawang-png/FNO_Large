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

python optimize_shared_grid_scene.py \
    -s /home/yuanxiuw/orcd/pool/nerf_synthetic_processed/hotdog_black \
    --model_path ./output/scene_rgb_test_fixed_voxels \
    --gaussian_iteration 50000 \
    --surface_checkpoint /orcd/home/002/yuanxiuw/orcd/pool/checkpoints_surface_shell_noncentered/best.pt \
    --output_dir /orcd/home/002/yuanxiuw/orcd/pool/shared_grid_opt_all_cameras_sparse_initialization_no_opacity_warmup \
    --cell_size 0.1 \
    --fno_batch_size 512 \
    --opacity_threshold 0.05 \
    --max_scale_percentile 0.95 \
    --surface_density_threshold 0.1 \
    --candidate_density_threshold 0.002 \
    --dilation_cells 2 \
    --iterations 5000 \
    --initial_opacity_cap 0.03\
    --opacity_warmup_iters 1 \
    --preview_every 100 \
    --flip_projection_y \
    --optimize_env \
    --env_start_iters 5000 \
    --checkpoint_interval 100\
    --camera_start 0 \
    --num_cameras 0 \
    --cameras_per_step 20 \
    --resume_checkpoint /orcd/home/002/yuanxiuw/orcd/pool/shared_grid_opt_all_cameras_sparse_initialization_no_opacity_warmup/checkpoint_iter_000500.pt