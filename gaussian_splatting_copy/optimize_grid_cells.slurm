#!/bin/bash
#SBATCH --job-name=neural_renderer_test
#SBATCH --nodes=1
#SBATCH --partition=gpu,seas_gpu
#SBATCH --cpus-per-task=1
#SBATCH --gpus=nvidia_a100-sxm4-80gb:1
#SBATCH --mem=20G
#SBATCH --time=12:00:00
#SBATCH --mail-user=yuanxiuwang@fas.harvard.edu

cd "/n/home13/yuanxiuwang/FNO_Large/gaussian_splatting_copy/"
source "/n/helmod/apps/centos7/Core/Anaconda3/2021.05-jupyterood-fasrc01/x/etc/profile.d/conda.sh"
conda activate /n/home13/yuanxiuwang/.conda/envs/gaussian_splatting_cu124

module load gcc/12.2.0-fasrc01

source ./setup_gs_env.sh

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "SLURM_GPUS=${SLURM_GPUS:-<unset>}"
echo "SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-<unset>}"
echo "Hostname: $(hostname)"

python optimize_shared_grid_scene.py \
    -s /n/holylfs05/LABS/pfister_lab/Lab/coxfs01/pfister_lab2/Lab/yuanxiuwang/nerf_synthetic_processed/hotdog_black \
    --model_path ./output/scene_rgb_test_fixed_voxels \
    --gaussian_iteration 50000 \
    --surface_checkpoint=/n/holylfs05/LABS/pfister_lab/Lab/coxfs01/pfister_lab2/Lab/yuanxiuwang/best_surface_new.pt \
    --output_dir /n/holylfs05/LABS/pfister_lab/Lab/coxfs01/pfister_lab2/Lab/yuanxiuwang/shared_grid_opt_all_cameras_sparse_initialization_no_opacity_warmup \
    --cell_size 0.05 \
    --fno_batch_size 512 \
    --opacity_threshold 0.05 \
    --max_scale_percentile 0.95 \
    --surface_density_threshold 0.05 \
    --candidate_density_threshold 0.002 \
    --dilation_cells 2 \
    --iterations 210 \
    --initial_opacity_cap 0.03\
    --opacity_warmup_iters 1 \
    --preview_every 20 \
    --flip_projection_y \
    --optimize_env \
    --env_start_iters 5000 \
    --checkpoint_interval 10\
    --camera_start 0 \
    --num_cameras 0 \
    --cameras_per_step 20 \
    --resume_checkpoint /n/holylfs05/LABS/pfister_lab/Lab/coxfs01/pfister_lab2/Lab/yuanxiuwang/shared_grid_opt_all_cameras_sparse_initialization_no_opacity_warmup/checkpoint_iter_000140.pt