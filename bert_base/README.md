# RevVue — BERT-Base experiment package

Author: Arpit

This folder is the consolidated sharing package. It contains the experiment scripts, original project notebooks, downloaded validation/test results, predictions, charts, and project documentation. Paths in the Python scripts resolve relative to this folder.

## Start here

- `train.py`: model, fine-tuning, validation, and resumable checkpoints.
- `experiments.sbatch`: the four configurations and Zaratan training job.
- `evaluate_test.py`: final E4 held-out test evaluation; no retraining.
- `results/bert_base/comparison.csv`: validation comparison for E1–E4.
- `results/bert_base/E4_base_full_unweighted/test/evaluation.json`: final test metrics.
- `results/bert_base/E4_base_full_unweighted/test/test_f1_percent.csv`: test percentages.
- `charts/test_results/`: final test charts, three-model comparison, and SVG exports.
- `notebooks/experiments.ipynb`: original shared data preparation/experimentation notebook. The four BERT-Base HPC runs used train.py, not this notebook.
- `project_documentation/`: original repository documentation and contribution history.

## Experiments and results

| Experiment | Fine-tuning | Loss | Validation macro-F1 |
|---|---|---|---:|
| E1 | Last 2 blocks | Weighted | 71.42% |
| E2 | Last 4 blocks | Weighted | 72.08% |
| E3 | All 12 blocks and embeddings | Weighted | 72.84% |
| E4 | All 12 blocks and embeddings | Unweighted | 73.48% |

E4 was selected using validation macro-F1. Its best checkpoint was evaluated on 216,931 held-out test reviews: accuracy 86.25%, macro-F1 73.20%, negative F1 77.71%, neutral F1 49.35%, positive F1 92.54%.

Training used google-bert/bert-base-uncased, seed 42, maximum length 256, 3 epochs, batch size 32, backbone learning rate 2e-5, classifier learning rate 1e-3, weight decay 0.01, dropout 0.1, and BF16 on an H100. Training job 24427793 completed in 04:33:41, including setup/smoke tests. Test evaluation used job 24429455. Training code was adapted from the team's BERT-Large pipeline (commit 7d46d33).

`smoke_*` result folders contain setup checks, not full experiments. Older charts outside `charts/test_results/` may show validation results or the earlier mixed-split comparison; use `charts/test_results/` for the final test comparison. Tiny and Large chart values were transcribed from the supplied teammate slide; their raw evaluations are not included.

## Data and checkpoint availability

Included: all locally available result JSON/CSV files, test predictions (`predictions.npz`), confusion matrices, environment package lists, charts and notebooks.

Not included: raw/prepared review datasets, trained checkpoint weights, TensorBoard event files, and Slurm stdout/stderr logs. These were not present locally when this package was assembled. See `data/README.md` to download the published splits. Existing weights remain on Zaratan unless downloaded separately. Saved results and charts can be inspected without those large files.

## Recreate the charts locally

From this folder, after installing the Python dependencies:

```bash
python -m pip install -r requirements.txt
python create_results_charts.py
python create_summary_slide.py
python create_model_comparison.py
python create_test_charts.py
```

All exports go to this folder's `charts/`. The first three scripts preserve the original validation analyses; the last creates the final held-out test charts.

## Run on Zaratan from this folder

This is now a standalone layout: commands below are run inside the consolidated bert_base folder, not its parent. Existing remote copies have not been modified.

Prepare an environment on the login node, then download data and cache the model before submitting GPU work:

```bash
module load python/3.10.10/gcc/11.3.0/nocuda/linux-rhel8-zen2
python -m venv .venv-bert-base
source .venv-bert-base/bin/activate
python -m pip install -r requirements.txt
python prepare_data.py --splits train val test
export HF_HOME="$HOME/scratch/cache/huggingface"
export HF_HUB_DISABLE_XET=1
python -c "from transformers import AutoTokenizer, BertModel; n='google-bert/bert-base-uncased'; AutoTokenizer.from_pretrained(n); BertModel.from_pretrained(n, add_pooling_layer=False)"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 bash submit.sh
```

The account and module follow the original DATA602 Zaratan setup. Use your own authorized allocation if different. To evaluate an existing E4 checkpoint, place `best.pt` and `config.json` in `checkpoints/bert_base/E4_base_full_unweighted/`, create `logs/`, and submit `sbatch evaluate_test.sbatch`. The evaluator protects existing test results from overwrite; use a separate working copy without the included test output for a deliberate rerun. Do not select or tune configurations using test scores.

## Integrity

`FILE_MANIFEST.csv` lists SHA-256 hashes and byte sizes of the package files (excluding itself and Python caches). Original source result/chart folders were preserved outside this package. No datasets or weights have been claimed as included when unavailable.
