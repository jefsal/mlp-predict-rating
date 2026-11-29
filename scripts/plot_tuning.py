"""Comparison plots for the hyperparameter search and the final test evaluation,
drawn from the CSVs in results/.

Run after tune_mlp.py and final_evaluation.py (no training or evaluation happens here):

    uv run --locked python scripts/plot_tuning.py

Plots are saved to results/plots/. A plot is skipped while its results do not exist yet.
Stage plots are on the validation set, in rating points, with the best checkpoint of a
200-epoch run unless stated otherwise, and show both baselines and the original MLP's
historical result (stage 0) as dashed reference lines. The final plots show the
validation and the held-out test results side by side, clearly labelled.
"""

import re

import matplotlib

matplotlib.use("Agg")  # only save files, never open a window

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from final_evaluation import SELECTED, TEST_SUMMARY_CSV
from model_data import load_feature_names
from train_mlp import MLP
from tune_mlp import (BASELINES_CSV, EPOCHS_CSV, MAX_EPOCHS, ORIGINAL, ORIGINAL_EPOCHS,
                      RESULTS_DIR, RUNS_CSV, SEED_SUMMARY_CSV, SEEDS, StageError,
                      config_name, current_rows, is_valid, load_results)

PLOTS_DIR = RESULTS_DIR / "plots"

# Colors: the first slots of a colorblind-checked categorical palette, always in this
# order, plus gray inks for text, grid and reference lines.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e5e5e5"
REFERENCE = "#9c9c9c"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": GRID, "axes.labelcolor": INK_SECONDARY,
    "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": INK_SECONDARY, "ytick.color": INK_SECONDARY,
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 7,
})

# The four methods of the final comparison, in the order they are shown.
BASELINE_NAMES = ["Always the training mean", "Recent average (last 5)"]
MLP_NAMES = {"Original MLP": ORIGINAL, "Selected MLP": SELECTED}


def short_label(config):
    """Two-line label for a configuration name, e.g. 'h=64, lr=0.1\\nbatch 32, dropout 0.1'."""
    match = re.fullmatch(r"(\w+) lr=([\d.]+) h=([\d-]+) bs=(\d+) do=([\d.]+)", config)
    if not match:
        return config
    activation, lr, hidden, batch, dropout = match.groups()
    role = {config_name(SELECTED): "Selected: ", config_name(ORIGINAL): "Original: "}
    return (f"{role.get(config, '')}h={hidden}, lr={lr}\n"
            f"{activation}, batch {batch}, dropout {dropout}")


def footnote(ax, text):
    """Small gray note below an axis, under its x-axis label."""
    ax.annotate(text, xy=(0, 0), xycoords="axes fraction", xytext=(0, -44),
                textcoords="offset points", ha="left", va="top", fontsize=8,
                color=INK_SECONDARY, annotation_clip=False)


def reference_lines(ax):
    """Dashed horizontal lines for the two baselines and the original MLP (stage 0),
    all on the validation set."""
    references = []
    baselines = load_results(BASELINES_CSV)
    for _, row in baselines.iterrows():
        references.append((row["model"], row["val_rmse"]))
    runs = load_results(RUNS_CSV)
    if not runs.empty and (runs["stage"] == 0).any():
        references.append(("Original MLP, stage 0 historical\n(100 epochs, last epoch)",
                           runs[runs["stage"] == 0].iloc[-1]["val_rmse"]))
    # Labels sit outside the plot, to the right, so they never cover data points.
    for name, rmse in references:
        ax.axhline(rmse, color=REFERENCE, linewidth=1, linestyle="--", zorder=1)
        ax.annotate(f"{name}  {rmse:.3f}", xy=(1, rmse), xycoords=("axes fraction", "data"),
                    xytext=(6, 0), textcoords="offset points", ha="left", va="center",
                    fontsize=8, color=INK_SECONDARY, annotation_clip=False)


def save(fig, name):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved results/plots/{name}")


def stage_rows(runs, stage):
    """Valid rows of one stage at the 200-epoch best checkpoint, from the current runs only
    (the same rows tune_mlp.py selects from), plus the labels of failed runs. Returns
    (None, []) if the stage is missing, incomplete or outdated."""
    try:
        rows = current_rows(runs, stage)
    except StageError as error:
        print(f"skipped stage {stage} plot: {error}")
        return None, []
    rows = rows[rows["budget"] == MAX_EPOCHS]
    failed = rows[~is_valid(rows)]
    if len(failed):
        print(f"stage {stage}: {len(failed)} failed run(s) left out of the plot")
    return rows[is_valid(rows)], list(failed["config"])


def plot_learning_rates(runs):
    """Stage 1: validation RMSE against learning rate, one line per activation."""
    rows, _ = stage_rows(runs, 1)
    if rows is None or rows.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for color, (activation, group) in zip(SERIES, rows.groupby("activation", sort=False)):
        group = group.sort_values("lr")
        ax.plot(group["lr"], group["val_rmse"], marker="o", color=color, label=activation,
                zorder=3)
    ax.set_xscale("log")
    ax.set_xticks(sorted(rows["lr"].unique()), [f"{lr:g}" for lr in sorted(rows["lr"].unique())])
    ax.minorticks_off()
    reference_lines(ax)
    ax.set_xlabel("Learning rate (SGD, log scale)")
    ax.set_ylabel("Validation RMSE (rating points)")
    ax.set_title("Stage 1: activation function and learning rate (validation, seed 123)")
    ax.legend(title="Activation", loc="upper left")
    save(fig, "stage1_learning_rate.png")


def plot_stage_dots(runs, stage, column, title, file_name):
    """Stages 2-4: one dot per configuration (dots, since RMSE differences are small)."""
    rows, failed = stage_rows(runs, stage)
    if rows is None or rows.empty:
        return
    labels = rows[column].astype(str)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(labels, rows["val_rmse"], linestyle="none", marker="o", markersize=8,
            color=SERIES[0], zorder=3)
    best = rows["val_rmse"].idxmin()
    ax.annotate(f"{rows.loc[best, 'val_rmse']:.3f}", xy=(labels[best], rows.loc[best, "val_rmse"]),
                xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color=INK)
    reference_lines(ax)
    ax.set_xlabel(title)
    ax.set_ylabel("Validation RMSE (rating points)")
    ax.set_title(f"Stage {stage}: {title.lower()}, validation, seed 123")
    if failed:
        footnote(ax, "Not shown (training diverged, no finite result): " + "; ".join(failed))
    save(fig, file_name)


def plot_seed_comparison():
    """Stage 5: mean validation RMSE over five seeds, with one standard deviation."""
    summary = load_results(SEED_SUMMARY_CSV)
    if summary.empty:
        return
    rows = summary[summary["budget"] == MAX_EPOCHS].sort_values("val_rmse_mean")
    # Ineligible configurations (a seed failed) have no average, so they show no point.
    labels = [short_label(config) + ("" if eligible else "\n(not eligible)")
              for config, eligible in zip(rows["config"], rows["eligible"])]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.errorbar(labels, rows["val_rmse_mean"], yerr=rows["val_rmse_std"], linestyle="none",
                marker="o", markersize=8, capsize=4, color=SERIES[0], zorder=3)
    reference_lines(ax)
    ax.set_ylabel("Validation RMSE (rating points)")
    ax.set_title(f"Stage 5: mean ± std over {int(rows['seeds'].max())} seeds "
                 f"(validation, best checkpoint within {MAX_EPOCHS} epochs)")
    ax.tick_params(axis="x", labelsize=8)
    footnote(ax, "Error bars: one sample standard deviation over seeds 123, 0, 1, 2, 3.")
    save(fig, "stage5_seed_comparison.png")


def plot_epoch_budgets():
    """Stage 5: best result reachable within 50, 100 and 200 epochs (mean ± std)."""
    summary = load_results(SEED_SUMMARY_CSV)
    if summary.empty:
        return
    order = summary[summary["budget"] == MAX_EPOCHS].sort_values("val_rmse_mean")["config"]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for i, (color, config) in enumerate(zip(SERIES, order)):
        rows = summary[summary["config"] == config].sort_values("budget")
        label = short_label(config).replace("\n", ", ")
        if not rows["eligible"].all():
            label += " (not eligible at every budget)"
        offset = (i - 1.5) * 3  # small horizontal shift so the error bars do not overlap
        ax.errorbar(rows["budget"] + offset, rows["val_rmse_mean"], yerr=rows["val_rmse_std"],
                    marker="o", capsize=4, color=color, zorder=3, label=label)
    ax.set_xticks(sorted(summary["budget"].unique()))
    reference_lines(ax)
    ax.set_xlabel("Epoch budget (best checkpoint within this many epochs)")
    ax.set_ylabel("Validation RMSE (rating points)")
    ax.set_title("Stage 5: how much do extra epochs help? (validation, mean ± std, 5 seeds)")
    ax.legend(fontsize=7.5, loc="upper right", bbox_to_anchor=(1, 0.85))
    save(fig, "stage5_epoch_budgets.png")


def plot_learning_curves(runs):
    """Training and validation loss per epoch for the original and the selected MLP,
    using their stage-5 runs with the same seed (123) and the same 200-epoch budget."""
    epochs = load_results(EPOCHS_CSV)
    if epochs.empty or runs.empty or not (runs["stage"] == 5).any():
        return
    seed, top = 123, 1.4
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, color, (name, config) in zip(axes, SERIES, MLP_NAMES.items()):
        run_id = f"stage5 | {config_name(config)} | seed={seed}"
        run = epochs[epochs["run_id"] == run_id]
        best = runs[(runs["run_id"] == run_id) & (runs["budget"] == MAX_EPOCHS)]
        if run.empty or best.empty:
            print(f"skipped learning curves: no stage-5 run {run_id}")
            plt.close(fig)
            return
        ax.plot(run["epoch"], run["train_mse"], color=color, linestyle="--", linewidth=1.5,
                label="Training")
        ax.plot(run["epoch"], run["val_mse"], color=color, label="Validation")
        best_epoch = int(best["epoch"].iloc[0])
        ax.axvline(best_epoch, color=INK, linewidth=1, linestyle=":")
        ax.annotate(f"best validation epoch {best_epoch}", xy=(best_epoch, top),
                    xytext=(4, -12), textcoords="offset points", fontsize=8, color=INK)
        clipped = run[run["train_mse"] > top]
        for _, row in clipped.iterrows():
            ax.annotate(f"epoch {int(row['epoch'])} training MSE {row['train_mse']:.1f} (off scale)",
                        xy=(row["epoch"], top), xytext=(10, -28), textcoords="offset points",
                        fontsize=8, color=INK_SECONDARY)
        if config == ORIGINAL:
            ax.axvline(ORIGINAL_EPOCHS, color=REFERENCE, linewidth=1, linestyle="--")
            ax.annotate("stage 0 historical run\nended here (last epoch)",
                        xy=(ORIGINAL_EPOCHS, 0.8), xytext=(4, 6), textcoords="offset points",
                        fontsize=8, color=INK_SECONDARY)
        ax.set_ylim(0.8, top)
        ax.set_xlabel("Epoch")
        ax.set_title(f"{name}: {config_name(config)}", fontsize=10)
        ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1, 0.92))
    axes[0].set_ylabel("MSE (standardized units)")
    fig.suptitle(f"Training vs. validation loss (stage 5, seed {seed}, {MAX_EPOCHS} epochs)",
                 x=0.01, ha="left", fontsize=12, color=INK)

    notes = ["Training MSE is the average over each epoch's batches, with dropout active "
             "for the selected MLP; validation MSE uses evaluation mode (no dropout)."]
    stage0 = epochs[epochs["run_id"].str.startswith("stage0")]
    original = epochs[epochs["run_id"] == f"stage5 | {config_name(ORIGINAL)} | seed={seed}"]
    if len(stage0) and np.allclose(stage0["val_mse"].to_numpy(),
                                   original["val_mse"].to_numpy()[:len(stage0)]):
        notes.append("The historical stage 0 run (same settings, seed 123) is identical to the "
                     f"first {len(stage0)} epochs of the original MLP's curve.")
    footnote(ax, "\n".join(notes))
    save(fig, "learning_curves.png")


def final_results():
    """Validation and test MAE/RMSE (mean and std) for the four methods, or None."""
    test = load_results(TEST_SUMMARY_CSV)
    summary = load_results(SEED_SUMMARY_CSV)
    baselines = load_results(BASELINES_CSV)
    if test.empty or summary.empty or baselines.empty:
        print("skipped final plots: run final_evaluation.py first")
        return None
    test = test.set_index("model")
    validation = summary[summary["budget"] == MAX_EPOCHS].set_index("config")
    baselines = baselines.set_index("model")
    rows = []
    for name in BASELINE_NAMES:
        rows.append({"method": name,
                     "val_mae": baselines.loc[name, "val_mae"], "val_mae_std": 0.0,
                     "val_rmse": baselines.loc[name, "val_rmse"], "val_rmse_std": 0.0,
                     "test_mae": test.loc[name, "test_mae_mean"], "test_mae_std": 0.0,
                     "test_rmse": test.loc[name, "test_rmse_mean"], "test_rmse_std": 0.0})
    for name, config in MLP_NAMES.items():
        val = validation.loc[config_name(config)]
        rows.append({"method": f"{name}\n{config_name(config)}",
                     "val_mae": val["val_mae_mean"], "val_mae_std": val["val_mae_std"],
                     "val_rmse": val["val_rmse_mean"], "val_rmse_std": val["val_rmse_std"],
                     "test_mae": test.loc[name, "test_mae_mean"],
                     "test_mae_std": test.loc[name, "test_mae_std"],
                     "test_rmse": test.loc[name, "test_rmse_mean"],
                     "test_rmse_std": test.loc[name, "test_rmse_std"]})
    return pd.DataFrame(rows)


def plot_final_metric(results, metric, file_name):
    """Validation and test values of one metric for all four methods (bars from zero)."""
    fig, ax = plt.subplots(figsize=(8, 4.8))
    y = np.arange(len(results))
    for shift, color, split, name in [(-0.19, SERIES[0], "val", "Validation (1,380 rows)"),
                                      (0.19, SERIES[1], "test", "Held-out test (1,346 rows)")]:
        values, stds = results[f"{split}_{metric}"], results[f"{split}_{metric}_std"]
        ax.barh(y + shift, values, height=0.36, color=color, label=name, zorder=3)
        has_std = stds > 0
        ax.errorbar(values[has_std], (y + shift)[has_std], xerr=stds[has_std], linestyle="none",
                    color=INK, capsize=3, linewidth=1, zorder=4)
        for yi, value, std in zip(y + shift, values, stds):
            text = f"{value:.3f}" + (f" ± {std:.3f}" if std > 0 else "")
            ax.annotate(text, xy=(value + std, yi), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK)
    ax.set_yticks(y, results["method"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, results[[f"val_{metric}", f"test_{metric}"]].to_numpy().max() * 1.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"{metric.upper()} (rating points, lower is better)")
    ax.set_title(f"Final comparison: {metric.upper()} on validation and held-out test sets",
                 pad=26)
    ax.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    footnote(ax, "MLPs: mean ± sample std over seeds 123, 0, 1, 2, 3 (best checkpoint within "
                  "200 epochs). Baselines have no seed. The model was selected on validation only.")
    save(fig, file_name)


def plot_parameters(results):
    """Trainable parameters of the original and the selected MLP, with their test RMSE."""
    num_features = len(load_feature_names())
    counts = {name: sum(p.numel() for p in MLP(num_features, hidden_sizes=config["hidden_sizes"],
                                               activation=config["activation"],
                                               dropout=config["dropout"]).parameters()
                        if p.requires_grad)
              for name, config in MLP_NAMES.items()}
    test = load_results(TEST_SUMMARY_CSV).set_index("model")
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    labels = [f"{name}\n{config_name(config)}" for name, config in MLP_NAMES.items()]
    ax.barh(labels, list(counts.values()), height=0.5, color=SERIES[0], zorder=3)
    for label, (name, count) in zip(labels, counts.items()):
        ax.annotate(f"{count:,} parameters  |  test RMSE {test.loc[name, 'test_rmse_mean']:.3f}"
                    f" ± {test.loc[name, 'test_rmse_std']:.3f}",
                    xy=(count, label), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, max(counts.values()) * 1.9)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_xlabel("Trainable parameters (weights and biases)")
    ax.set_title("Model size: original vs. selected MLP")
    footnote(ax, f"{num_features} input features, 1 output. Test RMSE: mean ± sample std over "
                  "5 seeds, held-out test set (1,346 rows).")
    save(fig, "parameter_comparison.png")


def main():
    runs = load_results(RUNS_CSV)
    if runs.empty:
        print("No results yet: run scripts/tune_mlp.py first.")
        return
    plot_learning_rates(runs)
    plot_stage_dots(runs, 2, "hidden_sizes", "Hidden layer sizes (units per layer)",
                    "stage2_hidden_layers.png")
    plot_stage_dots(runs, 3, "batch_size", "Batch size", "stage3_batch_size.png")
    plot_stage_dots(runs, 4, "dropout", "Dropout rate", "stage4_dropout.png")
    plot_seed_comparison()
    plot_epoch_budgets()
    plot_learning_curves(runs)
    results = final_results()
    if results is not None:
        plot_final_metric(results, "mae", "final_test_mae.png")
        plot_final_metric(results, "rmse", "final_test_rmse.png")
        plot_parameters(results)


if __name__ == "__main__":
    main()
