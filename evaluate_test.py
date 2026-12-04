import json
import torch
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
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

EXPERIMENT = "E4_bert_large_full_unweighted"

CHECKPOINT_DIR = Path("checkpoints") / EXPERIMENT
CHECKPOINT_PATH = CHECKPOINT_DIR / "best.pt"

RESULTS_DIR = Path("results") / EXPERIMENT / "test"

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

    assert len(dataset) == 216_931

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

    with torch.no_grad():
        for name, value in checkpoint["trainable_state"].items():
            named_parameters[name].copy_(value)

    model.eval()

    print(f"Loaded checkpoint: {CHECKPOINT_PATH}")
    print(f"Checkpoint step: {checkpoint['global_step']}")
    print(f"Best validation macro F1: {checkpoint['best_f1']:.4f}")

    assert checkpoint["global_step"] == 5931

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

    metrics = evaluate(model, loader, criterion, DEVICE)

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

    ax.set_title("BERT-Large — Test Confusion Matrix")
    ax.set_xlabel("Predicted sentiment")
    ax.set_ylabel("True sentiment")

    fig.tight_layout()

    for extension in ["png", "pdf", "svg"]:
        fig.savefig(
            RESULTS_DIR / f"confusion_matrix.{extension}",
            dpi=300,
            bbox_inches="tight",
        )

    plt.close(fig)
    
def main():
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