#!/usr/bin/env bash
#SBATCH --job-name=revvue-bert-base
#SBATCH --account=data602-class
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job with bash bert_base/submit.sh}"
module load python/3.10.10/gcc/11.3.0/nocuda/linux-rhel8-zen2
unset PYTHONPATH PYTHONHOME
export HF_HOME="$HOME/scratch/cache/huggingface"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=120
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

VENV="$PWD/.venv-bert-base"
if [[ ! -x "$VENV/bin/python" ]]; then
    python -m venv "$VENV"
fi
source "$VENV/bin/activate"
python -m pip install -r bert_base/requirements.txt
nvidia-smi
python bert_base/prepare_data.py
mkdir -p results/bert_base
python -m pip freeze > "results/bert_base/environment-${SLURM_JOB_ID}.txt"

# The same settings across experiments isolate depth and class weighting.
# A conservative batch size is used until measurements on your GPU are available.
names=(E1_base_last2_weighted E2_base_last4_weighted E3_base_full_weighted E4_base_full_unweighted)
layers=(2 4 12 12)
for phase in smoke full; do
    for i in 0 1 2 3; do
        name="${names[$i]}"
        extra=()
        epochs=3
        if [[ "$i" == 3 ]]; then extra+=(--unweighted); fi
        if [[ "$phase" == smoke ]]; then
            name="smoke_${SLURM_JOB_ID}_${name}"
            epochs=1
            extra+=(--smoke-test)
        fi
        echo "Starting $phase: $name"
        python bert_base/train.py --name "$name" \
            --unfreeze-layers "${layers[$i]}" --epochs "$epochs" \
            --batch-size 32 --bert-lr 2e-5 --classifier-lr 1e-3 \
            --weight-decay 0.01 --dropout 0.1 --save-every 500 "${extra[@]}"
    done
done
python bert_base/summarize.py
