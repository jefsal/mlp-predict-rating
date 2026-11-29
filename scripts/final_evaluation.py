"""Final, one-time evaluation of the selected MLP on the held-out test set.

Run only after the hyperparameter search is finished (nothing is trained here):

    uv run --locked python scripts/final_evaluation.py

The configuration was fixed beforehand using the validation set only: the lowest
mean validation RMSE over five seeds in stage 5 of tune_mlp.py. This script loads
the ten saved stage-5 checkpoints (the selected configuration and the original MLP,
seeds 123, 0, 1, 2, 3), checks that each one is the model it claims to be, and then
scores them on the test split next to the two simple baselines. It does not train,
tune or choose between models.

Results, in rating points:
    results/test_runs.csv     one row per checkpoint (model and seed)
    results/test_summary.csv  the baselines, and the mean and std over five seeds per MLP
Both files are rewritten from scratch each time, so running again never duplicates rows.
"""

import sys

import numpy as np
import pandas as pd
import torch

from evaluate_mlp import evaluate_split
from model_data import load_feature_names, make_loaders, prepare_data
from train_mlp import MLP
from tune_mlp import (MAX_EPOCHS, MODELS_DIR, ORIGINAL, RESULTS_DIR, RUNS_CSV, SEEDS,
                      SEED_SUMMARY_CSV, config_name, load_results)

# Chosen on validation in stage 5; fixed before any test result exists.
SELECTED = {"activation": "sigmoid", "lr": 0.1, "hidden_sizes": (64,), "batch_size": 32,
            "dropout": 0.1}
MODELS = {"Original MLP": ORIGINAL, "Selected MLP": SELECTED}
BASELINES = ("Always the training mean", "Recent average (last 5)")
TEST_ROWS = 1346  # size of the chronological test split

TEST_RUNS_CSV = RESULTS_DIR / "test_runs.csv"
TEST_SUMMARY_CSV = RESULTS_DIR / "test_summary.csv"


class CheckpointError(Exception):
    """A checkpoint or input does not match what the final evaluation expects."""


def run_id(config, seed):
    return f"stage5 | {config_name(config)} | seed={seed}"


def checkpoint_path(config, seed, models_dir=MODELS_DIR):
    """The file name tune_mlp.run_experiment() gave this run's checkpoint."""
    name = run_id(config, seed).replace(" | ", "__").replace(" ", "_").replace("=", "")
    return models_dir / f"{name}.pt"


def check_selection(seed_summary):
    """Stop unless SELECTED is the stage-5 winner on validation (lowest mean RMSE at
    200 epochs among eligible configurations), so the test set never picks the model."""
    if seed_summary.empty:
        raise CheckpointError("no stage-5 seed summary; run tune_mlp.py --stage 5 first")
    rows = seed_summary[(seed_summary["budget"] == MAX_EPOCHS) & seed_summary["eligible"]]
    if rows.empty:
        raise CheckpointError("no eligible stage-5 result; run tune_mlp.py --stage 5 first")
    winner = rows.sort_values("val_rmse_mean")["config"].iloc[0]
    if winner != config_name(SELECTED):
        raise CheckpointError(f"stage-5 validation winner is {winner}, "
                              f"not the selected {config_name(SELECTED)}")


def saved_epoch(runs, config, seed):
    """The best epoch within 200 epochs that tuning_runs.csv recorded for this run."""
    rows = runs[(runs["run_id"] == run_id(config, seed)) & (runs["budget"] == MAX_EPOCHS)] \
        if not runs.empty else runs
    if len(rows) != 1:
        raise CheckpointError(f"{run_id(config, seed)}: expected one 200-epoch result "
                              f"in tuning_runs.csv, found {len(rows)}")
    return int(rows["epoch"].iloc[0])


def load_checkpoint(path, config, seed, epoch, features, stats):
    """Load one checkpoint after checking that it is the expected model.

    Checks the configuration, seed, saved epoch, feature order and the training
    normalization statistics. Returns the model in evaluation mode (dropout off).
    """
    if not path.exists():
        raise CheckpointError(f"missing checkpoint {path.name}")
    checkpoint = torch.load(path, weights_only=True)

    saved_config = dict(checkpoint["config"],
                        hidden_sizes=tuple(checkpoint["config"]["hidden_sizes"]))
    problems = []
    if saved_config != config:
        problems.append(f"configuration {config_name(saved_config)}")
    if checkpoint["seed"] != seed:
        problems.append(f"seed {checkpoint['seed']}")
    if checkpoint["epoch"] != epoch:
        problems.append(f"epoch {checkpoint['epoch']} (expected {epoch})")
    if checkpoint["features"] != list(features):
        problems.append("feature order")
    for name in ("x_mean", "x_std", "y_mean", "y_std"):
        if not np.allclose(checkpoint[name], np.asarray(stats[name], dtype=float)):
            problems.append(f"normalization {name}")
    if problems:
        raise CheckpointError(f"{path.name}: does not match ({', '.join(problems)})")

    model = MLP(len(features), hidden_sizes=config["hidden_sizes"],
                activation=config["activation"], dropout=config["dropout"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def summarize(test_runs, baselines):
    """The baselines, then the mean and standard deviation over seeds for each MLP."""
    rows = [{"model": name, "config": "", "seeds": None, "test_mae_mean": mae,
             "test_mae_std": np.nan, "test_rmse_mean": rmse, "test_rmse_std": np.nan}
            for name, (mae, rmse) in baselines.items()]
    for model, group in test_runs.groupby("model", sort=False):
        rows.append({"model": model, "config": group["config"].iloc[0], "seeds": len(group),
                     "test_mae_mean": group["test_mae"].mean(),
                     "test_mae_std": group["test_mae"].std(),    # sample std, as in stage 5
                     "test_rmse_mean": group["test_rmse"].mean(),
                     "test_rmse_std": group["test_rmse"].std()})
    return pd.DataFrame(rows)


def save_results(test_runs, summary, runs_csv=TEST_RUNS_CSV, summary_csv=TEST_SUMMARY_CSV):
    """Write both tables from scratch (never append), so a rerun replaces the old rows."""
    if test_runs.duplicated(["model", "seed"]).any():
        raise CheckpointError("a model and seed appear twice in the test results")
    runs_csv.parent.mkdir(parents=True, exist_ok=True)
    test_runs.to_csv(runs_csv, index=False)
    summary.to_csv(summary_csv, index=False)
    print(f"\nSaved {runs_csv.name} ({len(test_runs)} rows) and "
          f"{summary_csv.name} ({len(summary)} rows) in {runs_csv.parent.name}/")


def main():
    try:
        check_selection(load_results(SEED_SUMMARY_CSV))
        runs = load_results(RUNS_CSV)

        # Normalization statistics are fitted on the training rows only.
        features = load_feature_names()
        splits, stats = prepare_data()
        if len(splits["test"][1]) != TEST_ROWS:
            raise CheckpointError(f"test split has {len(splits['test'][1])} rows, "
                                  f"expected {TEST_ROWS}")
        loaders = make_loaders({"test": splits["test"]})  # not shuffled

        # Load and check all ten checkpoints before scoring any of them.
        checked = []
        for name, config in MODELS.items():
            for seed in SEEDS:
                path = checkpoint_path(config, seed)
                epoch = saved_epoch(runs, config, seed)
                model = load_checkpoint(path, config, seed, epoch, features, stats)
                checked.append((name, config, seed, path, epoch, model))
        print(f"All {len(checked)} checkpoints match their configuration, seed, epoch, "
              f"features and training statistics.\n")

        records = []
        for name, config, seed, path, epoch, model in checked:
            scores = evaluate_split(model, loaders, stats, split="test", show=False)
            mae, rmse = scores["MLP"]
            records.append({"model": name, "config": config_name(config), "seed": seed,
                            "checkpoint": path.name, "epoch": epoch, "test_rows": TEST_ROWS,
                            "test_mae": mae, "test_rmse": rmse})
        baselines = {name: scores[name] for name in BASELINES}  # same for every model
    except CheckpointError as error:
        sys.exit(f"Stopped: {error}")

    test_runs = pd.DataFrame(records)
    summary = summarize(test_runs, baselines)

    print(f"Test set ({TEST_ROWS} rows), rating points:")
    print(test_runs[["model", "seed", "epoch", "test_mae", "test_rmse"]]
          .to_string(index=False, float_format="%.4f"))
    print()
    print(summary.drop(columns="config").to_string(index=False, float_format="%.4f"))
    save_results(test_runs, summary)


if __name__ == "__main__":
    main()
