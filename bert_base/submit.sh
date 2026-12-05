#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p logs
exec sbatch --chdir="$PWD" --account="${ZARATAN_ACCOUNT:-data602-class}" bert_base/experiments.sbatch
