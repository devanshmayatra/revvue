import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import optuna

from tensorboard.backend.event_processing.event_accumulator import (
    EventAccumulator,
)

ROOT = Path(__file__).resolve().parent

LOCAL_CHECKPOINTS = ROOT / "checkpoints"
LOCAL_RUNS = ROOT / "runs"

ZARATAN = ROOT / "artifacts" / "zaratan"
HPC_RESULTS = ZARATAN / "results"
HPC_RUNS = ZARATAN / "runs"

FIGURES = ROOT / "figures"

CLASS_NAMES = ["Negative", "Neutral", "Positive"]

EXPERIMENTS = {
    "E0": "E0_bert_large_frozen_weighted",
    "E1": "E1_bert_large_last2_weighted",
    "E1-HPC": "E1_HPC_bert_large_last2_weighted",
    "E2": "E2_bert_large_last4_weighted",
    "E3": "E3_bert_large_full_weighted",
    "E4": "E4_bert_large_full_unweighted",
    "E5": "E5_bert_large_full_tuned",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.alpha": 0.2,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
})

COLORS = {
    "E0": "#94A3B8",
    "E1": "#64748B",
    "E1-HPC": "#60A5FA",
    "E2": "#3B82F6",
    "E3": "#2563EB",
    "E4": "#059669",
    "E5": "#7C3AED",
}


def save_figure(fig, category, name):
    directory = FIGURES / category
    directory.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()

    for extension in ["png", "pdf", "svg"]:
        fig.savefig(
            directory / f"{name}.{extension}",
            bbox_inches="tight",
            dpi=300,
        )

    plt.close(fig)

    print(f"Saved: {category}/{name}")
    
    
def read_json(path):
    with path.open() as f:
        return json.load(f)


def load_experiment_results():
    results = {}

    # E0: Frozen BERT baseline
    history = pd.read_csv(
        LOCAL_CHECKPOINTS
        / EXPERIMENTS["E0"]
        / "history.csv"
    )

    best = history.loc[history["macro_f1"].idxmax()]

    results["E0"] = {
        "accuracy": float(best["accuracy"]),
        "macro_f1": float(best["macro_f1"]),
        "weighted_f1": float(best["weighted_f1"]),
        "loss": float(best["val_loss"]),
        "best_epoch": int(best["epoch"]),
        "classification_report": None,
        "confusion_matrix": None,
    }

    # E1: Original laptop experiment
    e1 = read_json(
        LOCAL_CHECKPOINTS
        / EXPERIMENTS["E1"]
        / "evaluation.json"
    )

    results["E1"] = {
        "accuracy": e1["accuracy"],
        "macro_f1": e1["macro_f1"],
        "weighted_f1": e1["weighted_f1"],
        "loss": e1["validation_loss"],
        "best_step": e1["best_step"],
        "classification_report": e1["classification_report"],
        "confusion_matrix": e1["confusion_matrix"],
    }

    # HPC experiments
    for experiment in ["E1-HPC", "E2", "E3", "E4", "E5"]:

        data = read_json(
            HPC_RESULTS
            / EXPERIMENTS[experiment]
            / "evaluation.json"
        )

        results[experiment] = {
            **data["validation_metrics"],
            "best_step": data["checkpoint_step"],
            "classification_report": data["classification_report"],
            "confusion_matrix": data["confusion_matrix"],
        }

    return results

def load_test_results():
    return read_json(
        HPC_RESULTS
        / EXPERIMENTS["E4"]
        / "test"
        / "evaluation.json"
    )


def load_tuning_results():
    directory = HPC_RESULTS / "E5_bert_large_unweighted"

    trials = pd.read_csv(directory / "trials.csv")
    best_params = read_json(directory / "best_params.json")

    return trials, best_params


def load_benchmark_results():
    partial = read_json(
        HPC_RESULTS / "h100_benchmark_v2.json"
    )

    full = read_json(
        HPC_RESULTS / "h100_full_benchmark.json"
    )

    return partial, full

def plot_experiment_comparison(results):
    experiments = list(results.keys())

    metrics = {
        "Accuracy": "accuracy",
        "Macro F1": "macro_f1",
        "Weighted F1": "weighted_f1",
    }

    x = np.arange(len(experiments))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))

    colors = ["#94A3B8", "#2563EB", "#0D9488"]

    for i, (label, key) in enumerate(metrics.items()):
        values = [
            results[exp][key] * 100
            for exp in experiments
        ]

        bars = ax.bar(
            x + (i - 1) * width,
            values,
            width,
            label=label,
            color=colors[i],
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            padding=3,
            fontsize=8,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(experiments)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 100)

    ax.set_title("BERT-Large Experiment Comparison")
    ax.legend(loc="upper left", ncol=3)
    ax.grid(axis="x", visible=False)

    save_figure(
        fig,
        "performance",
        "experiment_comparison",
    )
    
def plot_macro_f1_comparison(results):
    experiments = list(results.keys())

    values = [
        results[exp]["macro_f1"] * 100
        for exp in experiments
    ]

    fig, ax = plt.subplots(figsize=(10, 5))

    bars = ax.bar(
        experiments,
        values,
        color=[COLORS[exp] for exp in experiments],
        width=0.65,
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=5,
        fontsize=10,
    )

    ax.set_ylim(0, 100)
    ax.set_ylabel("Validation Macro F1 (%)")
    ax.set_title("Macro F1 Across BERT-Large Experiments")

    ax.grid(axis="x", visible=False)

    save_figure(
        fig,
        "performance",
        "macro_f1_comparison",
    )
    
def plot_finetuning_depth(results):
    experiments = ["E1-HPC", "E2", "E3"]

    labels = [
        "Last 2 blocks",
        "Last 4 blocks",
        "Full model",
    ]

    values = [
        results[exp]["macro_f1"] * 100
        for exp in experiments
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        labels,
        values,
        color=[COLORS[exp] for exp in experiments],
        width=0.55,
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=5,
        fontsize=11,
    )

    ax.set_ylim(0, 100)
    ax.set_ylabel("Validation Macro F1 (%)")
    ax.set_title("Effect of Fine-Tuning Depth")
    ax.grid(axis="x", visible=False)

    save_figure(
        fig,
        "ablation",
        "finetuning_depth",
    )
    

def plot_class_weighting(results):
    metrics = [
        "Negative F1",
        "Neutral F1",
        "Positive F1",
        "Macro F1",
    ]

    weighted = [
        results["E3"]["classification_report"][c]["f1-score"]
        for c in CLASS_NAMES
    ] + [results["E3"]["macro_f1"]]

    unweighted = [
        results["E4"]["classification_report"][c]["f1-score"]
        for c in CLASS_NAMES
    ] + [results["E4"]["macro_f1"]]

    x = np.arange(len(metrics))
    width = 0.32

    fig, ax = plt.subplots(figsize=(10, 5))

    bars1 = ax.bar(
        x - width / 2,
        np.array(weighted) * 100,
        width,
        label="Weighted CE",
        color=COLORS["E3"],
    )

    bars2 = ax.bar(
        x + width / 2,
        np.array(unweighted) * 100,
        width,
        label="Unweighted CE",
        color=COLORS["E4"],
    )

    for bars in [bars1, bars2]:
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 110)
    ax.set_ylabel("F1 Score (%)")
    ax.set_title("Effect of Class Weighting")
    ax.legend(loc="upper left", ncol=2)
    ax.grid(axis="x", visible=False)

    save_figure(fig, "ablation", "class_weighting")
    
def plot_per_class_performance(results):
    experiments = [
        exp for exp in results
        if results[exp]["classification_report"] is not None
    ]

    x = np.arange(len(experiments))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))

    class_colors = {
        "Negative": "#DC2626",
        "Neutral": "#D97706",
        "Positive": "#059669",
    }

    for i, class_name in enumerate(CLASS_NAMES):
        values = [
            results[exp]["classification_report"]
            [class_name]["f1-score"] * 100
            for exp in experiments
        ]

        bars = ax.bar(
            x + (i - 1) * width,
            values,
            width,
            label=class_name,
            color=class_colors[class_name],
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            padding=3,
            fontsize=8,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(experiments)
    ax.set_ylim(0, 110)
    ax.set_ylabel("F1 Score (%)")
    ax.set_title("Per-Class F1 Across Experiments")
    ax.legend(loc="upper left", ncol=3)
    ax.grid(axis="x", visible=False)

    save_figure(fig, "performance", "per_class_f1")
    
def plot_tuning_effectiveness(results, trials, best_params):
    baseline_trial = trials.loc[
        trials["number"] == 0, "value"
    ].iloc[0]

    subset_scores = [
        baseline_trial * 100,
        best_params["best_macro_f1"] * 100,
    ]

    full_scores = [
        results["E4"]["macro_f1"] * 100,
        results["E5"]["macro_f1"] * 100,
    ]

    x = np.arange(2)
    width = 0.32

    fig, ax = plt.subplots(figsize=(8, 5))

    bars1 = ax.bar(
        x - width / 2,
        [subset_scores[0], full_scores[0]],
        width,
        label="Baseline hyperparameters",
        color=COLORS["E4"],
    )

    bars2 = ax.bar(
        x + width / 2,
        [subset_scores[1], full_scores[1]],
        width,
        label="Optimized hyperparameters",
        color=COLORS["E5"],
    )

    for bars in [bars1, bars2]:
        ax.bar_label(bars, fmt="%.2f%%", padding=4)

    ax.set_xticks(x)
    ax.set_xticklabels([
        "Tuning subset",
        "Full dataset",
    ])

    ax.set_ylim(0, 100)
    ax.set_ylabel("Validation Macro F1 (%)")
    ax.set_title("Hyperparameter Tuning Transfer")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)

    save_figure(fig, "ablation", "tuning_effectiveness")
    
    
STEPS_PER_EPOCH = {
    "E0": 1,
    "E1": 63272,
    "E1-HPC": 3955,
    "E2": 3955,
    "E3": 3955,
    "E4": 3955,
    "E5": 3955,
}


def load_training_histories():
    histories = {}

    for experiment, directory in EXPERIMENTS.items():

        root = (
            LOCAL_RUNS
            if experiment in ["E0", "E1"]
            else HPC_RUNS
        )

        accumulator = EventAccumulator(
            str(root / directory),
            size_guidance={"scalars": 0},
        )

        accumulator.Reload()

        history = {}

        for tag in accumulator.Tags()["scalars"]:
            events = accumulator.Scalars(tag)

            df = pd.DataFrame([
                {
                    "step": event.step,
                    "value": event.value,
                    "wall_time": event.wall_time,
                }
                for event in events
            ])

            df = (
                df.sort_values("wall_time")
                .drop_duplicates("step", keep="last")
                .sort_values("step")
                .reset_index(drop=True)
            )

            df["epoch"] = (
                df["step"] / STEPS_PER_EPOCH[experiment]
            )

            history[tag] = df

        histories[experiment] = history

    return histories

def plot_validation_curves(histories):
    fig, ax = plt.subplots(figsize=(11, 6))

    for experiment, history in histories.items():

        df = history["val/macro_f1"]

        ax.plot(
            df["epoch"],
            df["value"] * 100,
            label=experiment,
            color=COLORS[experiment],
            marker="o",
            markersize=4,
            linewidth=2,
        )

        best = df.loc[df["value"].idxmax()]

        ax.scatter(
            best["epoch"],
            best["value"] * 100,
            color=COLORS[experiment],
            edgecolor="black",
            marker="*",
            s=150,
            zorder=5,
        )

    ax.set_xlabel("Epochs completed")
    ax.set_ylabel("Validation Macro F1 (%)")
    ax.set_title("Validation Performance During Training")

    ax.set_xlim(0, 5.1)
    ax.set_ylim(25, 80)

    ax.legend(ncol=4, loc="lower right")

    save_figure(
        fig,
        "training",
        "validation_macro_f1",
    )

def plot_training_loss(histories):
    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 5),
    )

    groups = [
        (
            ["E0", "E1", "E1-HPC", "E2", "E3"],
            "Weighted Cross-Entropy",
        ),
        (
            ["E4", "E5"],
            "Unweighted Cross-Entropy",
        ),
    ]

    for ax, (experiments, title) in zip(axes, groups):

        for experiment in experiments:

            history = histories[experiment]

            tag = (
                "train/batch_loss"
                if experiment == "E1"
                else "train/loss"
            )

            df = history[tag].copy()

            if experiment != "E0":

                # Smooth over approximately 0.1 epoch.
                window = max(
                    1,
                    round(
                        STEPS_PER_EPOCH[experiment]
                        * 0.1 / 100
                    ),
                )

                df["smoothed"] = (
                    df["value"]
                    .rolling(window, min_periods=1)
                    .mean()
                )

            else:
                df["smoothed"] = df["value"]

            ax.plot(
                df["epoch"],
                df["smoothed"],
                label=experiment,
                color=COLORS[experiment],
                linewidth=2,
            )

        ax.set_title(title)
        ax.set_xlabel("Epochs completed")
        ax.set_ylabel("Training loss")
        ax.legend()

    save_figure(
        fig,
        "training",
        "training_loss",
    )
    
def plot_validation_loss(histories):
    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 5),
    )

    groups = [
        (
            ["E0", "E1", "E1-HPC", "E2", "E3"],
            "Weighted Cross-Entropy",
        ),
        (
            ["E4", "E5"],
            "Unweighted Cross-Entropy",
        ),
    ]

    for ax, (experiments, title) in zip(axes, groups):

        for experiment in experiments:

            df = histories[experiment]["val/loss"]

            ax.plot(
                df["epoch"],
                df["value"],
                label=experiment,
                color=COLORS[experiment],
                marker="o",
                markersize=4,
                linewidth=2,
            )

        ax.set_title(title)
        ax.set_xlabel("Epochs completed")
        ax.set_ylabel("Validation loss")
        ax.legend()

    save_figure(
        fig,
        "training",
        "validation_loss",
    )

def load_optuna_study():
    db_path = (
        HPC_RESULTS
        / "E5_bert_large_unweighted"
        / "optuna.db"
    )

    return optuna.load_study(
        study_name="E5_bert_large_unweighted",
        storage=f"sqlite:///{db_path.resolve()}",
    )


def plot_hyperparameter_importance(study):
    evaluator = (
        optuna.importance.FanovaImportanceEvaluator(
            seed=42
        )
    )

    importance = optuna.importance.get_param_importances(
        study,
        evaluator=evaluator,
    )

    importance = pd.Series(importance).sort_values()

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.barh(
        importance.index,
        importance.values * 100,
        color="#7C3AED",
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=5,
    )

    ax.set_xlim(0, 110)
    ax.set_xlabel("Relative importance (%)")
    ax.set_title("Hyperparameter Importance (fANOVA)")
    ax.grid(axis="y", visible=False)

    save_figure(
        fig,
        "tuning",
        "hyperparameter_importance",
    )
    
def plot_parallel_coordinates(study):
    optuna.visualization.matplotlib.plot_parallel_coordinate(
        study,
        params=[
            "bert_lr",
            "classifier_lr",
            "dropout",
            "weight_decay",
        ],
        target_name="Macro F1",
    )

    fig = plt.gcf()
    fig.set_size_inches(12, 6)

    save_figure(
        fig,
        "tuning",
        "parallel_coordinates",
    )

def plot_optuna_history(trials, best_params):
    trials = trials.sort_values("number").copy()

    completed = trials[trials["state"] == "COMPLETE"].copy()
    pruned = trials[trials["state"] == "PRUNED"]

    completed["best_so_far"] = completed["value"].cummax()

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.scatter(
        completed["number"],
        completed["value"] * 100,
        color="#2563EB",
        s=70,
        label="Completed trial",
        zorder=3,
    )

    ax.scatter(
        pruned["number"],
        pruned["value"] * 100,
        color="#94A3B8",
        marker="x",
        s=70,
        label="Pruned trial",
        zorder=3,
    )

    ax.step(
        completed["number"],
        completed["best_so_far"] * 100,
        where="post",
        color="#059669",
        linewidth=2,
        label="Best completed score",
    )

    ax.scatter(
        best_params["best_trial"],
        best_params["best_macro_f1"] * 100,
        marker="*",
        s=250,
        color="#059669",
        edgecolor="black",
        zorder=5,
    )

    ax.set_xticks(trials["number"])
    ax.set_xlabel("Trial number")
    ax.set_ylabel("Validation Macro F1 (%)")
    ax.set_title("Optuna Optimization History")
    ax.legend()

    save_figure(fig, "tuning", "optimization_history")
    
def plot_gpu_throughput(partial, full):
    fig, ax = plt.subplots(figsize=(9, 5))

    groups = [
        (partial, "Last 4 blocks", COLORS["E2"]),
        (full, "Full fine-tuning", COLORS["E3"]),
    ]

    for records, label, color in groups:
        df = pd.DataFrame(records)
        df = df.dropna(subset=["samples_per_second"])
        df = df.sort_values("batch_size")

        ax.plot(
            df["batch_size"],
            df["samples_per_second"],
            marker="o",
            linewidth=2,
            color=color,
            label=label,
        )

        for _, row in df.iterrows():
            ax.annotate(
                f'{row["samples_per_second"]:.0f}',
                (
                    row["batch_size"],
                    row["samples_per_second"],
                ),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )

    ax.set_xscale("log", base=2)
    ax.set_xticks([16, 32, 64, 128, 256, 512])
    ax.set_xticklabels([16, 32, 64, 128, 256, 512])

    ax.set_xlabel("Batch size")
    ax.set_ylabel("Samples per second")
    ax.set_title("H100 Training Throughput")
    ax.set_ylim(0, 1900)
    ax.legend()

    save_figure(fig, "benchmarks", "gpu_throughput")
    
def plot_gpu_memory(partial, full):
    fig, ax = plt.subplots(figsize=(9, 5))

    groups = [
        (partial, "Last 4 blocks", COLORS["E2"]),
        (full, "Full fine-tuning", COLORS["E3"]),
    ]

    for records, label, color in groups:
        df = pd.DataFrame(records)
        df = df.dropna(subset=["peak_vram_gib"])
        df = df.sort_values("batch_size")

        ax.plot(
            df["batch_size"],
            df["peak_vram_gib"],
            marker="o",
            linewidth=2,
            color=color,
            label=label,
        )

        for _, row in df.iterrows():
            ax.annotate(
                f'{row["peak_vram_gib"]:.1f}',
                (
                    row["batch_size"],
                    row["peak_vram_gib"],
                ),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )

    ax.axhline(
        81559 / 1024,
        linestyle="--",
        color="#DC2626",
        label="H100 reported capacity",
    )

    ax.text(
        512, 74,
        "Full: OOM",
        color="#DC2626",
        ha="center",
        fontweight="bold",
    )

    ax.set_xscale("log", base=2)
    ax.set_xticks([16, 32, 64, 128, 256, 512])
    ax.set_xticklabels([16, 32, 64, 128, 256, 512])

    ax.set_xlabel("Batch size")
    ax.set_ylabel("Peak allocated GPU memory (GiB)")
    ax.set_title("H100 GPU Memory Scaling")
    ax.set_ylim(0, 90)
    ax.legend(loc="upper left")

    save_figure(fig, "benchmarks", "gpu_memory")
    
def plot_parameter_efficiency(results):
    hidden = 1024
    intermediate = 4096

    # Parameters in one transformer block
    attention = 4 * (hidden * hidden + hidden)

    feedforward = (
        hidden * intermediate + intermediate
        + intermediate * hidden + hidden
    )

    layernorm = 4 * hidden

    block_params = attention + feedforward + layernorm

    classifier_params = hidden * 3 + 3

    total_params = 334_095_363

    trainable = {
        "E1-HPC": 2 * block_params + classifier_params,
        "E2": 4 * block_params + classifier_params,
        "E3": total_params,
    }

    fig, ax = plt.subplots(figsize=(9, 5))

    for experiment, count in trainable.items():
        x = count / 1e6
        y = results[experiment]["macro_f1"] * 100

        ax.scatter(
            x, y,
            s=150,
            color=COLORS[experiment],
            zorder=3,
        )

        ax.annotate(
            f"{experiment}\n{x:.2f}M | {y:.2f}%",
            (x, y),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
        )

    ax.set_xscale("log")
    ax.set_xlim(15, 550)
    ax.set_ylim(68, 74)

    ax.set_xlabel("Trainable parameters (millions, log scale)")
    ax.set_ylabel("Validation Macro F1 (%)")
    ax.set_title("Parameter Efficiency of Fine-Tuning")

    save_figure(
        fig,
        "ablation",
        "parameter_efficiency",
    )

def plot_final_test(results, test):
    metrics = {
        "Accuracy": "accuracy",
        "Macro F1": "macro_f1",
        "Weighted F1": "weighted_f1",
    }

    validation = [
        results["E4"][key] * 100
        for key in metrics.values()
    ]

    test_values = [
        test["test_metrics"][key] * 100
        for key in metrics.values()
    ]

    x = np.arange(len(metrics))
    width = 0.32

    fig, ax = plt.subplots(figsize=(9, 5))

    bars1 = ax.bar(
        x - width / 2,
        validation,
        width,
        label="Validation",
        color="#2563EB",
    )

    bars2 = ax.bar(
        x + width / 2,
        test_values,
        width,
        label="Held-out test",
        color="#059669",
    )

    for bars in [bars1, bars2]:
        ax.bar_label(
            bars,
            fmt="%.2f%%",
            padding=4,
            fontsize=10,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(list(metrics.keys()))
    ax.set_ylim(0, 105)

    ax.set_ylabel("Score (%)")
    ax.set_title("Final BERT-Large Model Performance")
    ax.legend(loc="upper left", ncol=2)
    ax.grid(axis="x", visible=False)

    save_figure(fig, "test", "validation_vs_test")

if __name__ == "__main__":
    results = load_experiment_results()
    trials, best_params = load_tuning_results()
    histories = load_training_histories()
    study = load_optuna_study()

    plot_experiment_comparison(results)
    plot_macro_f1_comparison(results)
    plot_finetuning_depth(results)

    plot_class_weighting(results)
    plot_per_class_performance(results)
    plot_tuning_effectiveness(
        results, trials, best_params
    )

    plot_validation_curves(histories)
    plot_training_loss(histories)
    plot_validation_loss(histories)

    plot_optuna_history(trials, best_params)
    plot_hyperparameter_importance(study)
    plot_parallel_coordinates(study)
    
    partial, full = load_benchmark_results()
    test = load_test_results()

    plot_gpu_throughput(partial, full)
    plot_gpu_memory(partial, full)
    plot_parameter_efficiency(results)
    plot_final_test(results, test)

    print("\nPlot generation completed.")