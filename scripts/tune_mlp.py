"""Staged hyperparameter search for the MLP, using SGD and the validation set only.

Run the stages in order from the project root, one at a time:

    uv run --locked python scripts/tune_mlp.py --stage 0
    uv run --locked python scripts/tune_mlp.py --stage 1
    ...
    uv run --locked python scripts/tune_mlp.py --stage 5

Stage 0  Reproduce the original MLP exactly (100 epochs, last-epoch weights, seed 123).
         This is the historical reference.
Stage 1  Activation (sigmoid, relu, tanh) x learning rate (0.001, 0.005, 0.01, 0.1),
         with the original hidden layers, batch size and dropout.
Stage 2  Eight hidden-layer configurations, using the best stage-1 settings.
Stage 3  Batch sizes 16, 32, 64, 128, using the best stage-2 settings.
Stage 4  Dropout 0, 0.1, 0.2, 0.3, using the best stage-3 settings.
Stage 5  The top three configurations from stages 1-4 plus the original
         configuration, each trained with seeds 123, 0, 1, 2 and 3.

Stages 1-5 all use the same policy: train for 200 epochs and keep the weights from
the epoch with the lowest validation loss (the best checkpoint). From the same run
we also read the best checkpoint reached within the first 50 and 100 epochs, so the
three epoch budgets are compared without extra training. Stages 1-4 use seed 123.
Configurations are ranked by validation RMSE at the 200-epoch budget; MAE is
reported alongside.

Safety rules for selection:
- A run only counts if its validation MAE and RMSE are finite numbers. If training
  diverges (the loss becomes NaN or infinite), this is reported; an earlier finite
  checkpoint is still used, otherwise the run is excluded.
- Each stage records which configuration it started from. Rows from an older version
  of a stage (one that started from a different configuration) are ignored, and an
  incomplete or outdated stage stops the search with a clear message. Nothing is deleted.
- In stage 5 a configuration is only eligible if all five seeds finished with finite
  results; its averages are left empty otherwise.

The loss is MSE and the optimizer is plain SGD, exactly as in train_mlp.py. The
data, features, target, date splits and training-only normalization come unchanged
from model_data.py. The test split is removed right after loading and is never used.

Results are written to results/. Rerunning an experiment replaces its earlier rows
instead of adding duplicates. Stage-5 model weights go to models/, which Git ignores.
"""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluate_mlp import evaluate_validation
from model_data import make_loaders, prepare_data
from train_mlp import MLP, train

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
RUNS_CSV = RESULTS_DIR / "tuning_runs.csv"
EPOCHS_CSV = RESULTS_DIR / "epoch_losses.csv"
BASELINES_CSV = RESULTS_DIR / "validation_baselines.csv"
SEED_SUMMARY_CSV = RESULTS_DIR / "seed_summary.csv"
MODELS_DIR = ROOT / "models"

# The original model's settings and its historical result (validation set).
ORIGINAL = {"activation": "sigmoid", "lr": 0.01, "hidden_sizes": (64, 32),
            "batch_size": 32, "dropout": 0.0}
ORIGINAL_SEED = 123
ORIGINAL_EPOCHS = 100
ORIGINAL_RESULT = {"val_mse": 0.8807, "val_mae": 0.431, "val_rmse": 0.585}

MAX_EPOCHS = 200
BUDGETS = (50, 100, 200)
SEEDS = (123, 0, 1, 2, 3)

ACTIVATIONS = ("sigmoid", "relu", "tanh")
LEARNING_RATES = (0.001, 0.005, 0.01, 0.1)
HIDDEN_SIZES = ((32,), (64,), (128,),
                (32, 16), (64, 32), (128, 64),
                (64, 32, 16), (128, 64, 32))
BATCH_SIZES = (16, 32, 64, 128)
DROPOUTS = (0.0, 0.1, 0.2, 0.3)


class StageError(Exception):
    """A stage's results cannot be used: missing, incomplete, outdated or all invalid."""


def config_name(config):
    """A short readable label, e.g. 'sigmoid lr=0.01 h=64-32 bs=32 do=0'."""
    hidden = "-".join(str(width) for width in config["hidden_sizes"])
    return (f"{config['activation']} lr={config['lr']:g} h={hidden} "
            f"bs={config['batch_size']} do={config['dropout']:g}")


def config_from_row(row):
    """Rebuild a configuration dict from one row of tuning_runs.csv."""
    return {
        "activation": row["activation"],
        "lr": float(row["lr"]),
        "hidden_sizes": tuple(int(width) for width in str(row["hidden_sizes"]).split("-")),
        "batch_size": int(row["batch_size"]),
        "dropout": float(row["dropout"]),
    }


def is_valid(rows):
    """True for rows whose validation MAE and RMSE are both finite numbers."""
    return np.isfinite(rows["val_mae"].astype(float)) & np.isfinite(rows["val_rmse"].astype(float))


def load_results(path):
    """Read a results CSV, or return an empty table if it does not exist yet."""
    if not path.exists():
        return pd.DataFrame()
    # keep hidden sizes such as "64" as text, not as numbers
    return pd.read_csv(path, dtype={"hidden_sizes": str})


def save_results(path, rows):
    """Add rows to a CSV. Earlier rows with the same run_id are replaced, never duplicated."""
    new = pd.DataFrame(rows)
    old = load_results(path)
    if not old.empty:
        repeated = old["run_id"].isin(new["run_id"])
        if repeated.any():
            print(f"  replacing {repeated.sum()} earlier row(s) in {path.name}")
        new = pd.concat([old[~repeated], new], ignore_index=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    new.to_csv(path, index=False)


def run_experiment(stage, config, seed, splits, stats, base=None,
                   num_epochs=MAX_EPOCHS, keep_best=True, save_model=False):
    """Train one configuration with one seed, evaluate it on validation, save the results.

    `base` is the configuration this stage started from (used to detect outdated rows).
    Returns the evaluation table {name: (mae, rmse)}, which also holds the baselines.
    """
    run_id = f"stage{stage} | {config_name(config)} | seed={seed}"
    print(run_id, flush=True)

    # Same order as the original scripts: seed, loaders, model, train.
    torch.manual_seed(seed)
    loaders = make_loaders(splits, batch_size=config["batch_size"])
    model = MLP(num_features=splits["train"][0].shape[1],
                hidden_sizes=config["hidden_sizes"],
                activation=config["activation"],
                dropout=config["dropout"])

    best_states = {}
    start = time.perf_counter()
    train_losses, validation_losses = train(model, loaders, num_epochs=num_epochs,
                                            lr=config["lr"], best_states=best_states,
                                            verbose=False)
    seconds = time.perf_counter() - start

    # Divergence: the first epoch whose training or validation loss is not a finite number.
    diverged_epoch = next((i + 1 for i, (t, v) in enumerate(zip(train_losses, validation_losses))
                           if not (math.isfinite(t) and math.isfinite(v))), None)
    if diverged_epoch is not None:
        print(f"  WARNING: training diverged at epoch {diverged_epoch} (non-finite loss)")

    if keep_best:
        # For each budget, the best checkpoint is the last new low within that many epochs.
        checkpoints = [("best", budget, max((e for e in best_states if e <= budget), default=None))
                       for budget in BUDGETS]
    else:
        checkpoints = [("last", num_epochs, num_epochs)]

    rows = []
    for checkpoint, budget, epoch in checkpoints:
        if checkpoint == "best" and epoch is not None:
            model.load_state_dict(best_states[epoch])
        results = evaluate_validation(model, loaders, stats, show=False)
        # epoch is None only if the validation loss was never finite (no usable checkpoint)
        mae, rmse = results["MLP"] if epoch is not None else (float("nan"), float("nan"))
        rows.append({
            "run_id": run_id,
            "stage": stage,
            "config": config_name(config),
            "base_config": config_name(base) if base else "",
            "seed": seed,
            "activation": config["activation"],
            "lr": config["lr"],
            "hidden_sizes": "-".join(str(width) for width in config["hidden_sizes"]),
            "hidden_layers": len(config["hidden_sizes"]),
            "batch_size": config["batch_size"],
            "dropout": config["dropout"],
            "max_epochs": num_epochs,
            "checkpoint": checkpoint,
            "budget": budget,
            "epoch": epoch,
            "train_mse": train_losses[epoch - 1] if epoch is not None else float("nan"),
            "val_mse": validation_losses[epoch - 1] if epoch is not None else float("nan"),
            "val_mae": float(mae),
            "val_rmse": float(rmse),
            "diverged_epoch": diverged_epoch,
            "train_seconds": round(seconds, 1),
        })

        if not (math.isfinite(mae) and math.isfinite(rmse)):
            print(f"  {checkpoint} within {budget} epochs: no finite result, run excluded")
        else:
            note = ""
            if diverged_epoch is not None and diverged_epoch <= budget:
                note = f" (earlier checkpoint, before divergence at epoch {diverged_epoch})"
            print(f"  {checkpoint} within {budget} epochs: epoch {epoch} | "
                  f"val MAE {mae:.4f} | val RMSE {rmse:.4f}{note}")
    print(f"  trained in {seconds:.1f} s")

    save_results(RUNS_CSV, rows)
    save_results(EPOCHS_CSV, [
        {"run_id": run_id, "epoch": i + 1, "train_mse": t, "val_mse": v}
        for i, (t, v) in enumerate(zip(train_losses, validation_losses))
    ])

    if save_model and best_states:
        # The latest new low is the best checkpoint of the whole run. Weights are not committed.
        epoch = max(best_states)
        MODELS_DIR.mkdir(exist_ok=True)
        file_name = run_id.replace(" | ", "__").replace(" ", "_").replace("=", "") + ".pt"
        torch.save({
            "config": config, "seed": seed, "epoch": epoch, "state_dict": best_states[epoch],
            "features": list(stats["x_mean"].index),
            "x_mean": stats["x_mean"].tolist(), "x_std": stats["x_std"].tolist(),
            "y_mean": float(stats["y_mean"]), "y_std": float(stats["y_std"]),
        }, MODELS_DIR / file_name)

    return results


def stage_configs(stage, base):
    """The configurations tried in stages 1-4. Each stage changes one setting of `base`."""
    if stage == 1:
        return [dict(base, activation=activation, lr=lr)
                for activation in ACTIVATIONS for lr in LEARNING_RATES]
    if stage == 2:
        return [dict(base, hidden_sizes=sizes) for sizes in HIDDEN_SIZES]
    if stage == 3:
        return [dict(base, batch_size=size) for size in BATCH_SIZES]
    return [dict(base, dropout=rate) for rate in DROPOUTS]


def current_rows(runs, stage):
    """A stage's results (seed 123, best checkpoint, every budget) that belong to the
    current chain of winners.

    Rows from an older version of the stage, which started from a different
    configuration, are ignored. Raises StageError if the stage has not been run, or
    if any expected configuration does not have exactly one current result for each
    epoch budget (incomplete or outdated). Failed runs stay in the returned rows;
    stage_winner() and finalists() leave them out.
    """
    base = ORIGINAL if stage == 1 else stage_winner(runs, stage - 1)
    expected = {config_name(config) for config in stage_configs(stage, base)}
    if runs.empty or not (runs["stage"] == stage).any():
        raise StageError(f"stage {stage} has no results yet. Run stage {stage} first.")

    rows = runs[(runs["stage"] == stage) & (runs["checkpoint"] == "best")
                & (runs["seed"] == ORIGINAL_SEED)
                & (runs["base_config"] == config_name(base))
                & runs["config"].isin(expected)]
    # Every configuration needs exactly one result at each epoch budget.
    counts = rows.groupby(["config", "budget"]).size()
    missing = sorted({(name, budget) for name in expected for budget in BUDGETS} - set(counts.index))
    repeated = sorted(counts[counts > 1].index)
    if missing or repeated:
        problems = [f"{name} @ {budget} epochs: missing" for name, budget in missing]
        problems += [f"{name} @ {budget} epochs: repeated" for name, budget in repeated]
        raise StageError(
            f"stage {stage} is incomplete or outdated ({len(problems)} problem(s) among its "
            f"{len(expected)} configurations x {len(BUDGETS)} budgets, starting from "
            f"{config_name(base)}): " + "; ".join(problems[:5])
            + (" ..." if len(problems) > 5 else "") + f". Rerun stage {stage}.")
    return rows


def stage_winner(runs, stage):
    """The valid configuration with the lowest validation RMSE (200-epoch budget) in a stage."""
    rows = current_rows(runs, stage)
    rows = rows[rows["budget"] == MAX_EPOCHS]
    valid = rows[is_valid(rows)]
    if valid.empty:
        raise StageError(
            f"stage {stage} has no valid configuration: no run produced a finite validation "
            f"MAE and RMSE. Investigate before continuing to the next stage.")
    return config_from_row(valid.loc[valid["val_rmse"].idxmin()])


def finalists(runs):
    """The top three valid, unique configurations from stages 1-4, plus the original."""
    rows = pd.concat([current_rows(runs, stage) for stage in range(1, 5)])
    rows = rows[(rows["budget"] == MAX_EPOCHS)]
    rows = rows[is_valid(rows)]
    # A configuration can appear in more than one stage; keep its first (best) row.
    ranked = rows.sort_values("val_rmse").drop_duplicates("config")
    ranked = ranked[ranked["config"] != config_name(ORIGINAL)]
    if ranked.empty:
        raise StageError("stages 1-4 produced no valid configuration other than the original.")
    return [config_from_row(row) for _, row in ranked.head(3).iterrows()] + [ORIGINAL]


def seed_summary(runs, configs):
    """Mean and standard deviation over the seeds, for every configuration and budget.

    A configuration is eligible only if every seed in SEEDS finished with a finite
    validation MAE and RMSE. Averages are left empty (NaN) for ineligible
    configurations so that failed seeds cannot make a configuration look better.
    """
    if runs.empty:
        runs = pd.DataFrame(columns=["stage", "checkpoint", "seed", "config", "budget", "epoch",
                                     "val_mae", "val_rmse", "diverged_epoch"])
    rows = runs[(runs["stage"] == 5) & (runs["checkpoint"] == "best") & runs["seed"].isin(SEEDS)]

    records = []
    for config in configs:
        name = config_name(config)
        for budget in BUDGETS:
            group = rows[(rows["config"] == name) & (rows["budget"] == budget)]
            finished = group[is_valid(group)]
            n_finished = finished["seed"].nunique()
            eligible = n_finished == len(SEEDS)
            record = {
                "config": name, "budget": budget, "is_original": name == config_name(ORIGINAL),
                "seeds": len(SEEDS), "seeds_finished": n_finished,
                "seeds_failed": len(SEEDS) - n_finished,  # failed or not run
                # diverged, but may still have a valid earlier checkpoint
                "seeds_diverged": int((group["diverged_epoch"].astype(float) <= budget).sum()),
                "eligible": eligible,
            }
            for column in ("val_rmse", "val_mae", "epoch"):
                record[f"{column}_mean"] = finished[column].astype(float).mean() if eligible else float("nan")
                record[f"{column}_std"] = finished[column].astype(float).std() if eligible else float("nan")
            records.append(record)
    summary = pd.DataFrame(records)
    return summary.sort_values(["budget", "eligible", "val_rmse_mean"],
                               ascending=[True, False, True], ignore_index=True)


def report_seeds(runs, configs):
    """Save and print the stage-5 summary. Stops if no configuration is eligible."""
    summary = seed_summary(runs, configs)
    RESULTS_DIR.mkdir(exist_ok=True)
    summary.to_csv(SEED_SUMMARY_CSV, index=False)  # rebuilt from scratch every time

    at_max = summary[summary["budget"] == MAX_EPOCHS]
    print(f"\nStage 5 over {len(SEEDS)} seeds, {MAX_EPOCHS}-epoch budget (ranked by mean RMSE):")
    columns = ["config", "eligible", "seeds_finished", "seeds_diverged", "val_rmse_mean",
               "val_rmse_std", "val_mae_mean", "val_mae_std", "epoch_mean"]
    print(at_max[columns].round(4).to_string(index=False))
    for _, row in at_max[~at_max["eligible"]].iterrows():
        print(f"NOT ELIGIBLE: {row['config']} ({row['seeds_failed']} of {len(SEEDS)} seeds "
              f"failed or missing)")
    for _, row in at_max[at_max["seeds_diverged"] > 0].iterrows():
        print(f"Note: {row['config']} diverged in {row['seeds_diverged']} seed(s); "
              f"finite earlier checkpoints were used where they existed.")

    if not at_max["eligible"].any():
        raise StageError("no stage-5 configuration finished all five seeds with finite results.")
    best = at_max[at_max["eligible"]].iloc[0]
    print(f"\nBest configuration on validation: {best['config']} "
          f"(mean RMSE {best['val_rmse_mean']:.4f} ± {best['val_rmse_std']:.4f})")


def status(row):
    """A short note on whether a run produced a usable result."""
    if not (math.isfinite(row["val_mae"]) and math.isfinite(row["val_rmse"])):
        return "failed (excluded)"
    if not pd.isna(row["diverged_epoch"]):
        return f"diverged at {int(row['diverged_epoch'])}, used epoch {int(row['epoch'])}"
    return "ok"


def print_stage(runs, stage):
    """Validation RMSE per configuration at each epoch budget, best first, then the winner."""
    rows = current_rows(runs, stage)
    at_max = rows[rows["budget"] == MAX_EPOCHS].set_index("config")
    table = rows.pivot(index="config", columns="budget", values="val_rmse")
    table.columns = [f"RMSE@{budget}" for budget in table.columns]
    table[f"MAE@{MAX_EPOCHS}"] = at_max["val_mae"]
    table["best epoch"] = at_max["epoch"]
    table["status"] = [status(at_max.loc[name]) for name in table.index]
    print(f"\nStage {stage} on validation (ranked by RMSE@{MAX_EPOCHS}):")
    print(table.sort_values(f"RMSE@{MAX_EPOCHS}").round(4).to_string())
    print(f"\nStage {stage} winner: {config_name(stage_winner(runs, stage))}")


def check_reproduction():
    """Compare the stage-0 run with the numbers from the original evaluate_mlp.py run."""
    runs = load_results(RUNS_CSV)
    row = runs[runs["stage"] == 0].iloc[-1]
    matches = (round(row["val_mse"], 4) == ORIGINAL_RESULT["val_mse"]
               and round(row["val_mae"], 3) == ORIGINAL_RESULT["val_mae"]
               and round(row["val_rmse"], 3) == ORIGINAL_RESULT["val_rmse"])
    print(f"\nOriginal result:   val MSE {ORIGINAL_RESULT['val_mse']:.4f} | "
          f"MAE {ORIGINAL_RESULT['val_mae']:.3f} | RMSE {ORIGINAL_RESULT['val_rmse']:.3f}")
    print(f"Stage 0 result:    val MSE {row['val_mse']:.4f} | "
          f"MAE {row['val_mae']:.3f} | RMSE {row['val_rmse']:.3f}")
    print("Reproduced exactly." if matches else "WARNING: the original result was NOT reproduced.")


def save_baselines(results):
    """The two simple baselines on validation (they do not depend on the model)."""
    rows = [{"model": name, "val_mae": float(mae), "val_rmse": float(rmse)}
            for name, (mae, rmse) in results.items() if name != "MLP"]
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(BASELINES_CSV, index=False)


def main():
    parser = argparse.ArgumentParser(description="Staged hyperparameter search for the MLP.")
    parser.add_argument("--stage", type=int, choices=range(6), required=True,
                        help="0 = reproduce original, 1-4 = search stages, 5 = multiple seeds")
    stage = parser.parse_args().stage

    try:
        # Check the earlier stages before any training starts.
        runs = load_results(RUNS_CSV)
        if stage == 5:
            configs = finalists(runs)
            for config in configs[:-1]:
                print(f"Finalist: {config_name(config)}")
            print(f"Control:  {config_name(ORIGINAL)} (original)\n")
        elif stage >= 1:
            base = ORIGINAL if stage == 1 else stage_winner(runs, stage - 1)
            print(f"Stage {stage} starts from: {config_name(base)}\n")

        splits, stats = prepare_data()
        del splits["test"]  # the test set plays no part in tuning

        if stage == 0:
            results = run_experiment(0, ORIGINAL, ORIGINAL_SEED, splits, stats,
                                     num_epochs=ORIGINAL_EPOCHS, keep_best=False)
            save_baselines(results)
            check_reproduction()
        elif stage == 5:
            for config in configs:
                for seed in SEEDS:
                    results = run_experiment(5, config, seed, splits, stats, save_model=True)
            save_baselines(results)
            report_seeds(load_results(RUNS_CSV), configs)
        else:
            for config in stage_configs(stage, base):
                results = run_experiment(stage, config, ORIGINAL_SEED, splits, stats, base=base)
            save_baselines(results)
            print_stage(load_results(RUNS_CSV), stage)
    except StageError as error:
        sys.exit(f"Stopped: {error}")


if __name__ == "__main__":
    main()
