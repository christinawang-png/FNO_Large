#!/bin/bash
#SBATCH --job-name=shard_render
#SBATCH --nodes=1
#SBATCH --partition=mit_normal,mit_normal_gpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=2:00:00

cd "$HOME/FNO_Large"

python bend_plane_params.py