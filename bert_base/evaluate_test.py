import json
import torch
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorWithPadding
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

from train import (
    BertSentimentClassifier,
    evaluate,
    set_seed,
    MODEL_NAME,
    MAX_LENGTH,
    DATA_DIR,
)

EXPERIMENT = "E4_base_full_unweighted"

CHECKPOINT_DIR = (PROJECT_DIR / "checkpoints/bert_base") / EXPERIMENT
CHECKPOINT_PATH = CHECKPOINT_DIR / "best.pt"

RESULTS_DIR = (PROJECT_DIR / "results/bert_base") / EXPERIMENT / "test"

DEVICE = torch.device("cuda")
CLASS_NAMES = ["Negative", "Neutral", "Positive"]


def prepare_test_data():
    dataset = load_dataset(
        "parquet",
        data_files={
            "test": str(DATA_DIR / "test.parquet")
        }
    )["test"]

    print(f"Test samples: {len(dataset):,}")

    if len(dataset) != 216_931:
        raise ValueError(f"Expected shared data-v1 test split (216,931 rows), got {len(dataset):,}")
    if set(dataset["labels"]) != {0, 1, 2}:
        raise ValueError("Test labels must include exactly 0, 1, 2")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH,
        )

    dataset = dataset.map(
        tokenize,
        batched=True,
        remove_columns=[
            "review_id",
            "text",
            "star_rating",
        ],
        desc="Tokenizing test dataset",
    )

    collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        return_tensors="pt",
    )

    return dataset, collator

def load_model():
    with (CHECKPOINT_DIR / "config.json").open() as f:
        config = json.load(f)

    if (config["model_name"] != MODEL_NAME or config["unfreeze_layers"] != 12
            or not config["unweighted"] or config["smoke_test"]
            or config["max_length"] != MAX_LENGTH):
        raise ValueError("Expected the original full, unweighted BERT-Base E4 configuration")

    model = BertSentimentClassifier(
        unfreeze_layers=config["unfreeze_layers"],
        dropout=config["dropout"],
    ).to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    named_parameters = dict(model.named_parameters())

    if set(checkpoint["trainable_state"]) != set(named_parameters):
        raise ValueError("E4 checkpoint must contain every model parameter")

    with torch.no_grad():
        for name, value in checkpoint["trainable_state"].items():
            named_parameters[name].copy_(value)

    model.eval()

    print(f"Loaded checkpoint: {CHECKPOINT_PATH}")
    print(f"Checkpoint step: {checkpoint['global_step']}")
    print(f"Best validation macro F1: {checkpoint['best_f1']:.4f}")

    # Checkpoint selection was performed using validation macro-F1 only.

    return model, config, checkpoint["global_step"]

def evaluate_test(model, dataset, collator, config, checkpoint_step):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    loader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        collate_fn=collator,
        pin_memory=True,
    )

    criterion = torch.nn.CrossEntropyLoss()

    class ProgressLoader:
        def __iter__(self):
            for index, batch in enumerate(loader, 1):
                yield batch
                if index % 100 == 0 or index == len(loader):
                    print(f"Test inference: {index}/{len(loader)} batches "
                          f"({100 * index / len(loader):.1f}%)", flush=True)

    print("Starting held-out test inference (no training)", flush=True)
    metrics = evaluate(model, ProgressLoader(), criterion, DEVICE)

    targets = metrics["targets"]
    predictions = metrics["predictions"]

    assert len(targets) == len(predictions) == len(dataset)

    report = classification_report(
        targets,
        predictions,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    cm = confusion_matrix(
        targets,
        predictions,
        labels=[0, 1, 2],
    )

    results = {
        "experiment": EXPERIMENT,
        "split": "test",
        "configuration": config,
        "checkpoint_step": checkpoint_step,
        "test_samples": len(dataset),
        "test_metrics": {
            "loss": float(metrics["loss"]),
            "accuracy": float(metrics["accuracy"]),
            "macro_f1": float(metrics["macro_f1"]),
            "weighted_f1": float(metrics["weighted_f1"]),
        },
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }

    with (RESULTS_DIR / "evaluation.json").open("w") as f:
        json.dump(results, f, indent=2)

    import csv
    with (RESULTS_DIR / "test_f1_percent.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "percent"])
        for label in CLASS_NAMES:
            writer.writerow([label, report[label]["f1-score"] * 100])
        writer.writerow(["Macro-F1", metrics["macro_f1"] * 100])
        writer.writerow(["Accuracy", metrics["accuracy"] * 100])

    np.savez_compressed(
        RESULTS_DIR / "predictions.npz",
        targets=np.asarray(targets),
        predictions=np.asarray(predictions),
    )

    print("\nTest metrics:")

    for name, value in results["test_metrics"].items():
        print(f"{name}: {value:.4f}")

    print("\nClassification report:")

    print(classification_report(
        targets,
        predictions,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    ))

    print("\nConfusion matrix:")
    print(cm)

    print(f"\nResults saved to: {RESULTS_DIR}")

    return results

def plot_confusion_matrix(results):
    cm = np.asarray(results["confusion_matrix"])

    cm_normalized = cm / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(7, 6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm_normalized,
        display_labels=CLASS_NAMES,
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format=".2%",
        colorbar=False,
    )

    ax.set_title("BERT-Base — Test Confusion Matrix")
    ax.set_xlabel("Predicted sentiment")
    ax.set_ylabel("True sentiment")

    fig.tight_layout()

    for extension in ["png", "svg"]:
        fig.savefig(
            RESULTS_DIR / f"confusion_matrix.{extension}",
            dpi=300,
            bbox_inches="tight",
        )

    plt.close(fig)
    
def main():
    if (RESULTS_DIR / "evaluation.json").exists():
        raise FileExistsError(f"Test results already exist in {RESULTS_DIR}; preserving them")
    set_seed()

    assert torch.cuda.is_available()
    assert torch.cuda.is_bf16_supported()
    assert CHECKPOINT_PATH.exists()

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Experiment: {EXPERIMENT}")

    dataset, collator = prepare_test_data()

    model, config, checkpoint_step = load_model()

    results = evaluate_test(
        model,
        dataset,
        collator,
        config,
        checkpoint_step,
    )

    plot_confusion_matrix(results)

    print("\nTest evaluation completed successfully.")


if __name__ == "__main__":
    main()