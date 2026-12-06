# Four BERT-Base experiments on Zaratan

From the repository root on Zaratan, run:

```bash
bash bert_base/submit.sh
```

This submits one H100 job with a 12-hour limit. It creates an isolated environment,
installs dependencies, downloads the existing `data-v1` train/validation splits
when missing, smoke-tests all configurations, then trains them sequentially.
The working directory must be writable and have room for data, model caches and
checkpoints (allow tens of GB). Run from your scratch project clone. Internet
access is required for the initial dependency, dataset and model downloads.

| Experiment | Unfrozen encoder blocks | Class-weighted loss |
|---|---:|---|
| E1 | Last 2 | Yes |
| E2 | Last 4 | Yes |
| E3 | All 12, plus embeddings | Yes |
| E4 | All 12, plus embeddings | No |

All use `google-bert/bert-base-uncased`, seed 42, maximum length 256,
3 epochs, batch size 32, BERT learning rate 2e-5, classifier learning rate
1e-3, weight decay 0.01, dropout 0.1, and BF16. Batch size is a conservative
starting point, different from the BERT-Large branch's 256; cross-model results
should report this difference. Runtime and memory have not yet been measured.

The training code is adapted from `bert-large-experiments` commit `7d46d33`.
It uses BERT-Base's hidden width and 12 layers, preserves the original classifier,
optimizer, class weighting, validation and resumable checkpoint behavior, and
stores outputs separately. Frozen blocks stay in evaluation mode.

Validation macro-F1 selects each best checkpoint. No test data is downloaded or
used; evaluate the selected final configuration on the test set separately.
Results include per-class metrics and confusion matrices under
`results/bert_base/<experiment>/`. The final comparison is
`results/bert_base/comparison.csv`; TensorBoard logs are in `runs/bert_base/`.

Monitor using `squeue -u "$USER"` and `tail -f logs/revvue-bert-base-JOBID.out`.
If interrupted, rerun the same launch command: full experiments resume their
latest checkpoints. Do not run two submissions concurrently in the same clone.
Changing hyperparameters requires new experiment names or a separate output
directory; mismatched checkpoint configurations are rejected.

The account (`data602-class`), H100 partition and Python module follow the
BERT-Large scripts. If your allocation differs, use
`ZARATAN_ACCOUNT=your-account bash bert_base/submit.sh`.
Cluster access, allocation, module availability and the 12-hour limit must be
confirmed on Zaratan; no cluster run has been performed locally.
