#!/bin/bash
#SBATCH --job-name=test_train_surface
#SBATCH --nodes=1
#SBATCH --partition=mit_normal_gpu
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=20G
#SBATCH --time=6:00:00

cd "$HOME/FNO_Large"

python visualize_surface_shell_fno.py \
    --dataset_root /orcd/home/002/yuanxiuw/orcd/pool/implicit_surface_dataset \
    --checkpoint /orcd/home/002/yuanxiuw/orcd/pool/checkpoints_surface_shell/best.pt \
    --output_dir /orcd/home/002/yuanxiuw/orcd/pool/visualizations_surface_shell/val \
    --split val \
    --num_samples 24 \
    --seed 42