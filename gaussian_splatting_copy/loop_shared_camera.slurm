#!/bin/bash
#SBATCH --job-name=neural_renderer_test
#SBATCH --nodes=1
#SBATCH --partition=gpu,seas_gpu
#SBATCH --cpus-per-task=1
#SBATCH --gpus=nvidia_a100-sxm4-80gb:1
#SBATCH --mem=20G
#SBATCH --time=6:00:00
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

python render_shared_grid_camera_loop.py \
    -s /n/holylfs05/LABS/pfister_lab/Lab/coxfs01/pfister_lab2/Lab/yuanxiuwang/nerf_synthetic_processed/hotdog_black \
    --model_path ./output/scene_rgb_test_fixed_voxels \
    --checkpoint /n/holylfs05/LABS/pfister_lab/Lab/coxfs01/pfister_lab2/Lab/yuanxiuwang/shared_grid_opt_all_cameras_sparse_initialization_no_opacity_warmup/checkpoint_iter_000140.pt \
    --surface_checkpoint /n/holylfs05/LABS/pfister_lab/Lab/coxfs01/pfister_lab2/Lab/yuanxiuwang/best_surface_new.pt \
    --camera_a 0 \
    --camera_b 20 \
    --output_mp4 ./shared_grid_opt_new/camera_0_to_20_loop.mp4 \
    --frames_per_leg 120 \
    --fps 30 \
    --video_resolution 512