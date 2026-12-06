#!/usr/bin/env bash
#SBATCH --job-name=revvue-base-test
#SBATCH --account=data602-class
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the consolidated bert_base folder}"
module load python/3.10.10/gcc/11.3.0/nocuda/linux-rhel8-zen2
unset PYTHONPATH PYTHONHOME
source .venv-bert-base/bin/activate
export HF_HOME="$HOME/scratch/cache/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1

test -f data/prepared_data/test.parquet
test -f checkpoints/bert_base/E4_base_full_unweighted/best.pt
echo "Evaluating E4 best checkpoint on the held-out test set"
nvidia-smi
python evaluate_test.py
