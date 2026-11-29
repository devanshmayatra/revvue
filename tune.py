import gc
import json
import time
import optuna
import numpy as np
import torch

from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from train import (
    set_seed,
    prepare_data,
    BertSentimentClassifier,
    build_optimizer,
    build_criterion,
    set_training_mode,
    evaluate,
)

SEED = 42

TRAIN_SUBSET_SIZE = 100_000
VAL_SUBSET_SIZE = 20_000

N_TRIALS = 10
EPOCHS = 3
BATCH_SIZE = 256
UNFREEZE_LAYERS = 24

DEVICE = torch.device("cuda")

STUDY_NAME = "E5_bert_large_unweighted"

RESULTS_DIR = Path("results") / STUDY_NAME
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

STORAGE = f"sqlite:///{RESULTS_DIR / 'optuna.db'}"

def stratified_subset(dataset, subset_size):
    indices = np.arange(len(dataset))
    labels = np.asarray(dataset["labels"])

    selected_indices, _ = train_test_split(
        indices,
        train_size=subset_size,
        stratify=labels,
        random_state=SEED,
    )

    return dataset.select(selected_indices.tolist())


def prepare_tuning_data():
    dataset, collator = prepare_data()

    train_subset = stratified_subset(
        dataset["train"],
        TRAIN_SUBSET_SIZE,
    )

    val_subset = stratified_subset(
        dataset["val"],
        VAL_SUBSET_SIZE,
    )

    for name, subset in [
        ("Train", train_subset),
        ("Validation", val_subset),
    ]:
        counts = np.bincount(
            np.asarray(subset["labels"]),
            minlength=3,
        )

        print(f"{name} size: {len(subset):,}")
        print(f"Class counts: {counts}")
        print(f"Class proportions: {counts / counts.sum()}")

    return train_subset, val_subset, collator

def objective(trial, train_subset, val_subset, collator):
    set_seed()

    bert_lr = trial.suggest_float(
        "bert_lr", 5e-6, 3e-5, log=True
    )

    classifier_lr = trial.suggest_float(
        "classifier_lr", 1e-4, 1e-3, log=True
    )

    dropout = trial.suggest_categorical(
        "dropout", [0.1, 0.2, 0.3]
    )

    weight_decay = trial.suggest_float(
        "weight_decay", 0.001, 0.05, log=True
    )

    print(f"\nTrial {trial.number}")
    print(f"Hyperparameters: {trial.params}")

    model = BertSentimentClassifier(
        unfreeze_layers=UNFREEZE_LAYERS,
        dropout=dropout,
    ).to(DEVICE)

    optimizer = build_optimizer(
        model,
        bert_lr=bert_lr,
        classifier_lr=classifier_lr,
        weight_decay=weight_decay,
    )

    criterion = build_criterion(
        train_subset,
        DEVICE,
        weighted=False,
    )

    train_loader = DataLoader(
        train_subset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collator,
        pin_memory=True,
        generator=torch.Generator().manual_seed(SEED),
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collator,
        pin_memory=True,
    )

    best_f1 = -1.0
    start_time = time.perf_counter()

    try:
        for epoch in range(EPOCHS):
            set_training_mode(model)

            total_loss = 0.0
            total_samples = 0

            for batch in train_loader:
                labels = batch.pop("labels").to(
                    DEVICE, non_blocking=True
                )

                inputs = {
                    k: v.to(DEVICE, non_blocking=True)
                    for k, v in batch.items()
                }

                optimizer.zero_grad(set_to_none=True)

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                ):
                    logits = model(**inputs)
                    loss = criterion(logits, labels)

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )

                optimizer.step()

                total_loss += loss.item() * labels.size(0)
                total_samples += labels.size(0)

            metrics = evaluate(
                model, val_loader, criterion, DEVICE
            )

            macro_f1 = metrics["macro_f1"]
            best_f1 = max(best_f1, macro_f1)

            print(
                f"Trial {trial.number} | "
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Train loss: {total_loss / total_samples:.4f} | "
                f"Macro F1: {macro_f1:.4f}"
            )

            trial.report(best_f1, step=epoch)

            if trial.should_prune():
                raise optuna.TrialPruned()

        trial.set_user_attr(
            "duration_seconds",
            time.perf_counter() - start_time,
        )

        return best_f1

    finally:
        del optimizer
        del model
        gc.collect()
        torch.cuda.empty_cache()
        
def create_study():
    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=STORAGE,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=SEED,
            n_startup_trials=4,
        ),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=4,
            n_warmup_steps=1,
        ),
        load_if_exists=True,
    )

    if len(study.trials) == 0:
        study.enqueue_trial({
            "bert_lr": 2e-5,
            "classifier_lr": 1e-3,
            "dropout": 0.1,
            "weight_decay": 0.01,
        })

    return study

def main():
    set_seed()

    assert torch.cuda.is_available()
    assert torch.cuda.is_bf16_supported()

    print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_subset, val_subset, collator = (
        prepare_tuning_data()
    )

    study = create_study()

    finished_trials = sum(
        t.state in (
            optuna.trial.TrialState.COMPLETE,
            optuna.trial.TrialState.PRUNED,
        )
        for t in study.trials
    )

    remaining_trials = max(
        0, N_TRIALS - finished_trials
    )

    print(f"Finished trials: {finished_trials}")
    print(f"Remaining trials: {remaining_trials}")

    if remaining_trials > 0:
        study.optimize(
            lambda trial: objective(
                trial,
                train_subset,
                val_subset,
                collator,
            ),
            n_trials=remaining_trials,
            gc_after_trial=True,
        )

    print("\nBest trial:")
    print(f"Trial number: {study.best_trial.number}")
    print(f"Macro F1: {study.best_value:.4f}")
    print(f"Parameters: {study.best_params}")

    results = {
        "study_name": STUDY_NAME,
        "train_subset_size": TRAIN_SUBSET_SIZE,
        "val_subset_size": VAL_SUBSET_SIZE,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "seed": SEED,
        "best_trial": study.best_trial.number,
        "best_macro_f1": study.best_value,
        "best_params": study.best_params,
    }

    with open(RESULTS_DIR / "best_params.json", "w") as f:
        json.dump(results, f, indent=4)

    study.trials_dataframe().to_csv(
        RESULTS_DIR / "trials.csv",
        index=False,
    )

    print(f"Results saved: {RESULTS_DIR}")


if __name__ == "__main__":
    main()