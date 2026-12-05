#!/bin/bash
#SBATCH --job-name=test_train_surface
#SBATCH --nodes=1
#SBATCH --partition=mit_normal_gpu
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=20G
#SBATCH --time=6:00:00

cd "$HOME/FNO_Large"

python train_surface_shell_fno.py --no_amp \
    --resume "/orcd/home/002/yuanxiuw/orcd/pool/checkpoints_surface_shell_noncentered/best.pt"\
    --epochs 470 \
    --learning_rate 1e-4