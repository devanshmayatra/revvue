#!/bin/bash

#SBATCH --job-name=revvue-full-bench
#SBATCH --account=data602-class
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -e

cd ~/scratch/projects/revvue

module load python/3.10.10/gcc/11.3.0/nocuda/linux-rhel8-zen2

unset PYTHONPATH
unset PYTHONHOME

source ~/scratch/environments/revvue/bin/activate

export HF_HOME=$HOME/scratch/cache/huggingface
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=120
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

nvidia-smi

python benchmark_full.py