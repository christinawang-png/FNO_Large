#!/bin/bash
#SBATCH --job-name=test_surface_video
#SBATCH --nodes=1
#SBATCH --partition=mit_normal_gpu
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=20G
#SBATCH --time=00:05:00

cd "$HOME/FNO_Large"

python render_fno_turntable_mp4.py \
    --dataset_root /orcd/home/002/yuanxiuw/orcd/pool/implicit_surface_dataset \
    --checkpoint /orcd/home/002/yuanxiuw/orcd/pool/checkpoints_surface_shell_noncentered/best.pt \
    --output_mp4 ./turntables/fno_validation_turntable_345.mp4 \
    --split val \
    --seed 42 \
    --frames 120 \
    --fps 30 \
    --output_resolution 512 \
    --phi_degrees 90 \
    --save_selected_target \
    --geometry_id 345