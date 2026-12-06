import gc
import time
import json

import torch

from pathlib import Path
from torch.utils.data import DataLoader

from train import (
    set_seed,
    prepare_data,
    BertSentimentClassifier,
    build_optimizer,
    build_criterion,
    set_training_mode
)

BATCH_SIZES = [64, 128, 256, 512]
WARMUP_STEPS = 20
BENCHMARK_STEPS = 50
DEVICE = torch.device("cuda")


def benchmark(dataset, collator, batch_size):

    set_seed()

    model = BertSentimentClassifier(
        unfreeze_layers=24
    ).to(DEVICE)
    
    total_params = sum(p.numel() for p in model.parameters())

    trainable_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    assert total_params == trainable_params

    optimizer = build_optimizer(model)

    criterion = build_criterion(
        dataset["train"], DEVICE
    )

    loader = DataLoader(
        dataset["train"],
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
        pin_memory=True,
        generator=torch.Generator().manual_seed(42)
    )

    set_training_mode(model)

    total_samples = 0
    start = None

    for step, batch in enumerate(loader):

        if step == WARMUP_STEPS:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()

        labels = batch["labels"].to(
            DEVICE, non_blocking=True
        )

        inputs = {
            k: v.to(DEVICE, non_blocking=True)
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
            model.parameters(), 1.0
        )

        optimizer.step()

        if step >= WARMUP_STEPS:
            total_samples += labels.size(0)

        if step + 1 == WARMUP_STEPS + BENCHMARK_STEPS:
            break

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start
    throughput = total_samples / elapsed

    result = {
        "batch_size": batch_size,
        "samples_per_second": throughput,
        "step_time_ms": elapsed / BENCHMARK_STEPS * 1000,
        "peak_vram_gib": (
            torch.cuda.max_memory_allocated() / 1024**3
        ),
        "estimated_epoch_hours": (
            len(dataset["train"]) / throughput / 3600
        )
    }

    return result


def main():

    print("GPU:", torch.cuda.get_device_name(0))

    dataset, collator = prepare_data()

    results = []

    for batch_size in BATCH_SIZES:

        print(f"\nBenchmarking batch size {batch_size}")

        try:
            result = benchmark(
                dataset, collator, batch_size
            )

            results.append(result)
            print(json.dumps(result, indent=2))

        except torch.cuda.OutOfMemoryError:
            print(f"OOM at batch size {batch_size}")

            results.append({
                "batch_size": batch_size,
                "status": "OOM"
            })

        gc.collect()
        torch.cuda.empty_cache()

    output = Path("results/h100_full_benchmark.json")
    output.parent.mkdir(parents=True, exist_ok=True)

    with open(output, "w") as f:
        json.dump(results, f, indent=2)

    print("\nResults saved:", output)


if __name__ == "__main__":
    main()