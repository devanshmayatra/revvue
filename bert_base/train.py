import os
import argparse
import random
import json
import time
import math

import numpy as np
import torch
import torch.nn as nn

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    BertModel,
    DataCollatorWithPadding
)
from torch.utils.data import DataLoader, Sampler
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

MODEL_NAME = "google-bert/bert-base-uncased"
DATA_DIR = (PROJECT_DIR / "data/prepared_data")
SEED = 42
MAX_LENGTH = 256


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def prepare_data(smoke_test=False):
    dataset = load_dataset(
        "parquet",
        data_files={
            split: str(DATA_DIR / f"{split}.parquet")
            for split in ["train", "val"]
        }
    )
    
    if smoke_test:
        dataset["train"] = (
            dataset["train"]
            .shuffle(seed=SEED)
            .select(range(min(512, len(dataset["train"]))))
        )

        dataset["val"] = (
            dataset["val"]
            .shuffle(seed=SEED)
            .select(range(min(128, len(dataset["val"]))))
        )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH
        )

    tokenized = dataset.map(
        tokenize,
        batched=True,
        remove_columns=["review_id", "text", "star_rating"],
        desc="Tokenizing reviews"
    )

    collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        return_tensors="pt"
    )

    return tokenized, collator


class BertSentimentClassifier(nn.Module):

    def __init__(self, unfreeze_layers=4, dropout=0.1):
        super().__init__()

        self.bert = BertModel.from_pretrained(
            MODEL_NAME,
            add_pooling_layer=False
        )

        # Freeze the entire BERT backbone
        for param in self.bert.parameters():
            param.requires_grad = False

        # Unfreeze selected transformer blocks
        if unfreeze_layers > 0:
            for layer in self.bert.encoder.layer[-unfreeze_layers:]:
                for param in layer.parameters():
                    param.requires_grad = True

        # Enable true full fine-tuning
        if unfreeze_layers == len(self.bert.encoder.layer):
            for param in self.bert.embeddings.parameters():
                param.requires_grad = True

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.bert.config.hidden_size, 3)
        )

    def forward(self, **inputs):
        outputs = self.bert(**inputs)
        cls_embedding = outputs.last_hidden_state[:, 0, :]
        return self.classifier(cls_embedding)


def set_training_mode(model):
    model.train()

    if not any(
        p.requires_grad
        for p in model.bert.embeddings.parameters()
    ):
        model.bert.embeddings.eval()

    for layer in model.bert.encoder.layer:
        if not any(
            p.requires_grad
            for p in layer.parameters()
        ):
            layer.eval()

def compute_class_weights(dataset, device):
    labels = np.asarray(dataset["labels"])
    counts = np.bincount(labels, minlength=3)

    if (counts == 0).any():
        raise ValueError("Training data must include all three sentiment classes")
    weights = len(labels) / (3 * counts)

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=device
    )


def build_optimizer(
    model,
    bert_lr=2e-5,
    classifier_lr=1e-3,
    weight_decay=0.01
):
    return torch.optim.AdamW(
        [
            {
                "params": [
                    p for p in model.bert.parameters()
                    if p.requires_grad
                ],
                "lr": bert_lr
            },
            {
                "params": model.classifier.parameters(),
                "lr": classifier_lr
            }
        ],
        weight_decay=weight_decay
    )


def build_criterion(dataset, device, weighted=True):
    if weighted:
        weights = compute_class_weights(dataset, device)
        return nn.CrossEntropyLoss(weight=weights)

    return nn.CrossEntropyLoss()

class ResumableBatchSampler(Sampler):

    def __init__(
        self,
        dataset,
        batch_size,
        epoch=0,
        start_batch=0,
        seed=SEED
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.epoch = epoch
        self.start_batch = start_batch
        self.seed = seed

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)

        indices = torch.randperm(
            len(self.dataset),
            generator=generator
        ).tolist()

        start = self.start_batch * self.batch_size

        for i in range(start, len(indices), self.batch_size):
            yield indices[i:i + self.batch_size]

    def __len__(self):
        total_batches = math.ceil(
            len(self.dataset) / self.batch_size
        )

        return max(0, total_batches - self.start_batch)
    
@torch.inference_mode()
def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_weight = 0.0

    predictions = []
    targets = []

    for batch in loader:
        labels = batch["labels"].to(device)

        inputs = {
            k: v.to(device)
            for k, v in batch.items()
            if k != "labels"
        }

        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda"
        ):
            logits = model(**inputs)
            loss = criterion(logits, labels)

        if criterion.weight is not None:
            batch_weight = criterion.weight[labels].sum().item()
        else:
            batch_weight = labels.size(0)

        total_loss += loss.item() * batch_weight
        total_weight += batch_weight

        predictions.extend(
            logits.argmax(dim=1).cpu().tolist()
        )
        targets.extend(labels.cpu().tolist())

    return {
        "loss": total_loss / total_weight,
        "accuracy": accuracy_score(targets, predictions),
        "macro_f1": f1_score(
            targets, predictions,
            average="macro",
            labels=[0, 1, 2],
            zero_division=0
        ),
        "weighted_f1": f1_score(
            targets, predictions,
            average="weighted",
            labels=[0, 1, 2],
            zero_division=0
        ),
        "predictions": predictions,
        "targets": targets
    }
    
    
def save_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    next_batch,
    global_step,
    best_f1
):
    state = {
        "epoch": epoch,
        "next_batch": next_batch,
        "global_step": global_step,
        "best_f1": best_f1,

        "trainable_state": {
            name: param.detach().cpu()
            for name, param in model.named_parameters()
            if param.requires_grad
        },

        "optimizer_state": optimizer.state_dict(),
        "cpu_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all()
    }

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = path.with_suffix(".tmp")

    torch.save(state, temp_path)
    os.replace(temp_path, path)


def load_checkpoint(path, model, optimizer):
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    params = dict(model.named_parameters())

    with torch.no_grad():
        for name, value in checkpoint["trainable_state"].items():
            params[name].copy_(value)

    optimizer.load_state_dict(
        checkpoint["optimizer_state"]
    )

    torch.set_rng_state(
        checkpoint["cpu_rng_state"]
    )

    torch.cuda.set_rng_state_all(
        checkpoint["cuda_rng_state"]
    )

    return (
        checkpoint["epoch"],
        checkpoint["next_batch"],
        checkpoint["global_step"],
        checkpoint["best_f1"]
    )
    
    
def train(
    model,
    dataset,
    collator,
    optimizer,
    criterion,
    device,
    args
):
    checkpoint_dir = (PROJECT_DIR / "checkpoints/bert_base") / args.name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    latest_path = checkpoint_dir / "latest.pt"
    best_path = checkpoint_dir / "best.pt"

    start_epoch = 0
    start_batch = 0
    global_step = 0
    best_f1 = -1.0

    steps_per_epoch = math.ceil(
        len(dataset["train"]) / args.batch_size
    )

    val_every = max(1, steps_per_epoch // 4)

    # Resume interrupted training
    if latest_path.exists():
        (
            start_epoch,
            start_batch,
            global_step,
            best_f1
        ) = load_checkpoint(
            latest_path, model, optimizer
        )

        print(
            f"Resuming epoch {start_epoch + 1}, "
            f"batch {start_batch}, step {global_step}",
            flush=True
        )

    writer = SummaryWriter(
        log_dir=str(PROJECT_DIR / "runs/bert_base" / args.name),
        purge_step=global_step + 1
    )

    val_loader = DataLoader(
        dataset["val"],
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
        pin_memory=True,
        generator=torch.Generator().manual_seed(SEED)
    )

    for epoch in range(start_epoch, args.epochs):

        epoch_start = time.time()

        offset = start_batch if epoch == start_epoch else 0

        sampler = ResumableBatchSampler(
            dataset["train"],
            batch_size=args.batch_size,
            epoch=epoch,
            start_batch=offset
        )

        train_loader = DataLoader(
            dataset["train"],
            batch_sampler=sampler,
            collate_fn=collator,
            pin_memory=True,
            generator=torch.Generator().manual_seed(SEED + epoch)
        )

        set_training_mode(model)

        for batch_idx, batch in enumerate(
            train_loader, start=offset
        ):
            labels = batch["labels"].to(
                device, non_blocking=True
            )

            inputs = {
                k: v.to(device, non_blocking=True)
                for k, v in batch.items()
                if k != "labels"
            }

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16
            ):
                logits = model(**inputs)
                loss = criterion(logits, labels)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0
            )

            optimizer.step()

            global_step += 1
            next_batch = batch_idx + 1

            # Training logs
            if global_step % 100 == 0:
                writer.add_scalar(
                    "train/loss",
                    loss.item(),
                    global_step
                )

                print(
                    f"Epoch {epoch + 1} | "
                    f"Batch {next_batch}/{steps_per_epoch} | "
                    f"Step {global_step} | "
                    f"Loss {loss.item():.4f}",
                    flush=True
                )

            # Validation
            if (
                next_batch % val_every == 0
                or next_batch == steps_per_epoch
            ):
                metrics = evaluate(
                    model, val_loader, criterion, device
                )

                for key in [
                    "loss", "accuracy",
                    "macro_f1", "weighted_f1"
                ]:
                    writer.add_scalar(
                        f"val/{key}",
                        metrics[key],
                        global_step
                    )

                print(
                    f"Validation | Step {global_step} | "
                    f"Loss {metrics['loss']:.4f} | "
                    f"Accuracy {metrics['accuracy']:.4f} | "
                    f"Macro F1 {metrics['macro_f1']:.4f}",
                    flush=True
                )

                if metrics["macro_f1"] > best_f1:
                    best_f1 = metrics["macro_f1"]

                    save_checkpoint(
                        best_path, model, optimizer,
                        epoch, next_batch,
                        global_step, best_f1
                    )

                    print("New best model saved", flush=True)

                save_checkpoint(
                    latest_path, model, optimizer,
                    epoch, next_batch,
                    global_step, best_f1
                )

                writer.flush()
                set_training_mode(model)

            # Periodic checkpoint
            elif global_step % args.save_every == 0:
                save_checkpoint(
                    latest_path, model, optimizer,
                    epoch, next_batch,
                    global_step, best_f1
                )

        # End-of-epoch checkpoint
        save_checkpoint(
            latest_path, model, optimizer,
            epoch + 1, 0,
            global_step, best_f1
        )

        elapsed = time.time() - epoch_start

        print(
            f"Epoch {epoch + 1} completed | "
            f"Time: {elapsed / 60:.2f} minutes",
            flush=True
        )

    writer.close()

    print(f"Best validation macro F1: {best_f1:.4f}")

    return best_path

def evaluate_best_checkpoint(
    model, dataset, collator, criterion,
    device, args, best_path
):
    checkpoint = torch.load(
        best_path,
        map_location="cpu",
        weights_only=True
    )

    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in checkpoint["trainable_state"]:
                param.copy_(
                    checkpoint["trainable_state"][name]
                )

    val_loader = DataLoader(
        dataset["val"],
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
        pin_memory=True
    )

    metrics = evaluate(
        model, val_loader, criterion, device
    )

    targets = metrics["targets"]
    predictions = metrics["predictions"]

    report = classification_report(
        targets,
        predictions,
        labels=[0, 1, 2],
        target_names=["Negative", "Neutral", "Positive"],
        output_dict=True,
        zero_division=0
    )

    cm = confusion_matrix(
        targets,
        predictions,
        labels=[0, 1, 2]
    )

    results = {
        "experiment": args.name,
        "configuration": vars(args),
        "checkpoint_step": checkpoint["global_step"],
        "validation_metrics": {
            "loss": float(metrics["loss"]),
            "accuracy": float(metrics["accuracy"]),
            "macro_f1": float(metrics["macro_f1"]),
            "weighted_f1": float(metrics["weighted_f1"])
        },
        "classification_report": report,
        "confusion_matrix": cm.tolist()
    }

    output_dir = (PROJECT_DIR / "results/bert_base") / args.name
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "evaluation.json", "w") as f:
        json.dump(results, f, indent=2)
        
    cm_normalized = confusion_matrix(
        targets,
        predictions,
        labels=[0, 1, 2],
        normalize="true"
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm_normalized,
        display_labels=["Negative", "Neutral", "Positive"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format=".2%"
    )

    ax.set_title(f"{args.name}\nValidation Confusion Matrix")

    fig.tight_layout()

    fig.savefig(
        output_dir / "confusion_matrix.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nBest checkpoint evaluation:")

    print(classification_report(
        targets,
        predictions,
        labels=[0, 1, 2],
        target_names=["Negative", "Neutral", "Positive"],
        digits=4,
        zero_division=0
    ))

    print("Confusion matrix:")
    print(cm)

    print("Results saved:", output_dir)

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--name", type=str, required=True)
    parser.add_argument("--unfreeze-layers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)

    parser.add_argument("--bert-lr", type=float, default=2e-5)
    parser.add_argument("--classifier-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--unweighted", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    
    args = parser.parse_args()

    if not 0 <= args.unfreeze_layers <= 12:
        parser.error("--unfreeze-layers must be between 0 and 12")

    if min(args.epochs, args.batch_size, args.save_every) <= 0:
        parser.error("Epochs, batch size and save interval must be positive")

    return args

def validate_experiment_config(args):
    checkpoint_dir = (PROJECT_DIR / "checkpoints/bert_base") / args.name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    config_path = checkpoint_dir / "config.json"

    config = {
        **vars(args),
        "model_name": MODEL_NAME,
        "seed": SEED,
        "max_length": MAX_LENGTH
    }

    if config_path.exists():
        with open(config_path) as f:
            saved_config = json.load(f)

        differences = {
            key: {
                "saved": saved_config.get(key),
                "current": value
            }
            for key, value in config.items()
            if saved_config.get(key) != value
        }

        if differences:
            raise ValueError(
                "Experiment configuration mismatch:\n"
                + json.dumps(differences, indent=2)
            )

    else:
        if (checkpoint_dir / "latest.pt").exists():
            raise RuntimeError(
                "Checkpoint exists without configuration."
            )

        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)

def main():
    args = parse_args()
    validate_experiment_config(args)
    set_seed()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is not supported")

    device = torch.device("cuda")

    print("Experiment:", args.name)
    print("GPU:", torch.cuda.get_device_name(0))
    print("Configuration:", vars(args), flush=True)

    dataset, collator = prepare_data(
        smoke_test=args.smoke_test
    )

    model = BertSentimentClassifier(
        unfreeze_layers=args.unfreeze_layers,
        dropout=args.dropout
    ).to(device)

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(
        f"Trainable percentage: "
        f"{100 * trainable_params / total_params:.2f}%"
    )

    optimizer = build_optimizer(
        model,
        bert_lr=args.bert_lr,
        classifier_lr=args.classifier_lr,
        weight_decay=args.weight_decay
    )

    criterion = build_criterion(
        dataset["train"],
        device,
        weighted=not args.unweighted
    )

    print("Class weights:", criterion.weight)

    best_path = train(
        model, dataset, collator,
        optimizer, criterion, device, args
    )

    print("Best checkpoint:", best_path)

    evaluate_best_checkpoint(
        model, dataset, collator,
        criterion, device, args, best_path
    )


if __name__ == "__main__":
    main()