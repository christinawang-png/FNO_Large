#!/bin/bash
#SBATCH --job-name=test_train_surface
#SBATCH --nodes=1
#SBATCH --partition=mit_normal_gpu
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=20G
#SBATCH --time=6:00:00

cd "$HOME/FNO_Large"

python finetune_surface_shell_l1.py \
    --dataset_root /orcd/home/002/yuanxiuw/orcd/pool/implicit_surface_dataset \
    --resume /orcd/home/002/yuanxiuw/orcd/pool/checkpoints_surface_shell/best.pt \
    --output_dir /orcd/home/002/yuanxiuw/orcd/pool/checkpoints_surface_shell_mixed_l1_0_5 \
    --finetune_epochs 40 \
    --batch_size 1024 \
    --num_workers 8 \
    --learning_rate 1e-4 \
    --l1_weight 0.5 \
    --alpha_weight 2.0 \
    --foreground_weight 8.0 \
    --seed 42