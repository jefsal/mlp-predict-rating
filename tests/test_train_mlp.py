"""Checks for the configurable MLP, checkpointing and the tuning selection rules."""

from pathlib import Path
import math
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_mlp  # noqa: E402
import final_evaluation as final  # noqa: E402
import train_mlp  # noqa: E402
import tune_mlp as tune  # noqa: E402


def original_network(num_features=12):
    """The network exactly as train_mlp.py originally built it."""
    return torch.nn.Sequential(
        torch.nn.Linear(num_features, 64), torch.nn.Sigmoid(),
        torch.nn.Linear(64, 32), torch.nn.Sigmoid(),
        torch.nn.Linear(32, 1),
    )


def tiny_loaders():
    """Small random data, enough to train for a few epochs in a test."""
    generator = torch.Generator().manual_seed(0)
    X = torch.randn(96, 12, generator=generator)
    y = X[:, :1] * 0.5 + torch.randn(96, 1, generator=generator)
    return {
        "train": DataLoader(TensorDataset(X[:64], y[:64]), batch_size=16, shuffle=True),
        "validation": DataLoader(TensorDataset(X[64:], y[64:]), batch_size=16),
    }


def drifting_loaders():
    """Training targets are 5 and validation targets are 2.5. The predictions start
    near 0 and move towards 5, so the validation loss falls, reaches its lowest point
    around 2.5, then rises again: the best epoch is in the middle, not the last one."""
    generator = torch.Generator().manual_seed(0)
    X = torch.randn(96, 12, generator=generator)
    return {
        "train": DataLoader(TensorDataset(X[:64], torch.full((64, 1), 5.0)),
                            batch_size=16, shuffle=True),
        "validation": DataLoader(TensorDataset(X[64:], torch.full((32, 1), 2.5)), batch_size=16),
    }


class DefaultModelTests(unittest.TestCase):
    def test_default_mlp_has_the_original_layers(self):
        layers = [type(layer) for layer in train_mlp.MLP(num_features=12).all_layers]
        expected = [type(layer) for layer in original_network()]
        self.assertEqual(layers, expected)

    def test_default_mlp_starts_with_the_original_weights(self):
        torch.manual_seed(123)
        model = train_mlp.MLP(num_features=12)
        torch.manual_seed(123)
        original = original_network()
        self.assertEqual(model.all_layers.state_dict().keys(), original.state_dict().keys())
        for name, weights in original.state_dict().items():
            self.assertTrue(torch.equal(model.all_layers.state_dict()[name], weights), name)


class OptionTests(unittest.TestCase):
    def test_every_activation_with_and_without_dropout(self):
        for activation, layer_type in train_mlp.ACTIVATIONS.items():
            for dropout in (0.0, 0.2):
                model = train_mlp.MLP(num_features=12, hidden_sizes=(8, 4, 2),
                                      activation=activation, dropout=dropout)
                layers = list(model.all_layers)
                self.assertEqual(sum(isinstance(l, torch.nn.Linear) for l in layers), 4)
                self.assertEqual(sum(isinstance(l, layer_type) for l in layers), 3)
                self.assertEqual(sum(isinstance(l, torch.nn.Dropout) for l in layers),
                                 3 if dropout > 0 else 0)
                self.assertEqual(model(torch.randn(5, 12)).shape, (5, 1))


class CheckpointTests(unittest.TestCase):
    def train_drifting(self, **options):
        torch.manual_seed(0)
        loaders = drifting_loaders()
        model = train_mlp.MLP(num_features=12, hidden_sizes=(16,), activation="relu")
        losses = train_mlp.train(model, loaders, num_epochs=30, lr=0.01, verbose=False, **options)
        return model, loaders, losses

    def test_default_keeps_the_last_epoch_weights(self):
        torch.manual_seed(0)
        loaders = tiny_loaders()
        model = train_mlp.MLP(num_features=12, hidden_sizes=(16,), activation="relu")
        _, validation_losses = train_mlp.train(model, loaders, num_epochs=15, lr=0.2,
                                               verbose=False)
        final = train_mlp.compute_loss(model, loaders["validation"])
        self.assertAlmostEqual(final, validation_losses[-1], places=6)

    def test_restore_best_keeps_the_best_epoch_weights_not_the_last(self):
        last_model, _, (_, last_run_losses) = self.train_drifting()
        best_states = {}
        model, loaders, (_, validation_losses) = self.train_drifting(
            restore_best=True, best_states=best_states)

        # Both runs are identical apart from what is kept at the end.
        self.assertEqual(validation_losses, last_run_losses)

        # The best epoch is clearly not the last one.
        best_epoch = validation_losses.index(min(validation_losses)) + 1
        self.assertLess(best_epoch, len(validation_losses))
        self.assertGreater(validation_losses[-1], min(validation_losses) + 0.1)

        # The restored model holds exactly the best epoch's weights ...
        self.assertEqual(max(best_states), best_epoch)
        for name, weights in best_states[best_epoch].items():
            self.assertTrue(torch.equal(model.state_dict()[name], weights), name)
        # ... which differ from the last epoch's weights, and give the lowest loss.
        self.assertFalse(all(torch.equal(model.state_dict()[name], weights)
                             for name, weights in last_model.state_dict().items()))
        self.assertAlmostEqual(train_mlp.compute_loss(model, loaders["validation"]),
                               min(validation_losses), places=6)

        # best_states holds one entry per new low, each lower than the one before.
        lows = [validation_losses[epoch - 1] for epoch in sorted(best_states)]
        self.assertEqual(lows, sorted(lows, reverse=True))


def result_row(stage, config, base, mae, rmse, seed=tune.ORIGINAL_SEED,
               diverged_epoch=None, budget=tune.MAX_EPOCHS):
    """One row shaped like tuning_runs.csv, for selection tests without training."""
    return {
        "run_id": f"stage{stage} | {tune.config_name(config)} | seed={seed}",
        "stage": stage, "config": tune.config_name(config),
        "base_config": tune.config_name(base) if base else "", "seed": seed,
        "activation": config["activation"], "lr": config["lr"],
        "hidden_sizes": "-".join(str(width) for width in config["hidden_sizes"]),
        "batch_size": config["batch_size"], "dropout": config["dropout"],
        "checkpoint": "best", "budget": budget, "epoch": 40,
        "val_mae": mae, "val_rmse": rmse, "diverged_epoch": diverged_epoch,
    }


def stage_rows(stage, base, rmses, maes=None):
    """Rows for every configuration of a stage at every epoch budget, with the given
    RMSEs (and MAEs), as run_experiment() records them."""
    configs = tune.stage_configs(stage, base)
    maes = maes or [0.4] * len(configs)
    return [result_row(stage, config, base, mae, rmse, budget=budget)
            for config, mae, rmse in zip(configs, maes, rmses)
            for budget in tune.BUDGETS]


class StageSelectionTests(unittest.TestCase):
    def test_winner_ignores_non_finite_results(self):
        configs = tune.stage_configs(1, tune.ORIGINAL)
        rmses = [0.60] * len(configs)
        maes = [0.40] * len(configs)
        rmses[5], maes[5] = 0.50, math.nan       # lowest RMSE, but MAE is missing
        rmses[7] = math.inf                       # infinite RMSE
        rmses[3] = 0.55                           # best valid result
        runs = pd.DataFrame(stage_rows(1, tune.ORIGINAL, rmses, maes))
        self.assertEqual(tune.stage_winner(runs, 1), configs[3])

    def test_stage_without_valid_configuration_stops(self):
        configs = tune.stage_configs(1, tune.ORIGINAL)
        runs = pd.DataFrame(stage_rows(1, tune.ORIGINAL, [math.nan] * len(configs)))
        with self.assertRaisesRegex(tune.StageError, "no valid configuration"):
            tune.stage_winner(runs, 1)

    def test_missing_stage_stops(self):
        with self.assertRaisesRegex(tune.StageError, "no results yet"):
            tune.stage_winner(pd.DataFrame(), 1)

    def test_incomplete_stage_stops(self):
        last = tune.config_name(tune.stage_configs(1, tune.ORIGINAL)[-1])
        rows = [row for row in stage_rows(1, tune.ORIGINAL, [0.6] * 12)
                if row["config"] != last]  # one configuration missing entirely
        with self.assertRaisesRegex(tune.StageError, "incomplete or outdated"):
            tune.stage_winner(pd.DataFrame(rows), 1)

    def test_missing_or_repeated_budget_result_stops(self):
        rows = stage_rows(1, tune.ORIGINAL, [0.6] * 12)
        first = rows[0]["config"]

        # One configuration lacks its 200-epoch result: it must not silently drop out.
        without_200 = [row for row in rows
                       if not (row["config"] == first and row["budget"] == tune.MAX_EPOCHS)]
        with self.assertRaisesRegex(tune.StageError, f"{first} @ 200 epochs: missing"):
            tune.stage_winner(pd.DataFrame(without_200), 1)

        # A configuration with two results for the same budget is also rejected.
        with self.assertRaisesRegex(tune.StageError, f"{first} @ 50 epochs: repeated"):
            tune.stage_winner(pd.DataFrame(rows + [rows[0]]), 1)

    def test_failed_runs_are_kept_but_not_selected(self):
        rmses = [0.60] * 12
        rmses[0] = math.nan  # failed run
        runs = pd.DataFrame(stage_rows(1, tune.ORIGINAL, rmses))
        current = tune.current_rows(runs, 1)
        self.assertEqual(len(current), 12 * len(tune.BUDGETS))  # still recorded
        self.assertNotEqual(tune.stage_winner(runs, 1), tune.stage_configs(1, tune.ORIGINAL)[0])

    def test_outdated_downstream_results_are_not_used(self):
        stage1_configs = tune.stage_configs(1, tune.ORIGINAL)
        rmses = [0.60] * 12
        rmses[0] = 0.55                                  # stage-1 winner
        stage1 = stage_rows(1, tune.ORIGINAL, rmses)
        winner, old_winner = stage1_configs[0], stage1_configs[-1]
        self.assertNotEqual(winner["activation"], old_winner["activation"])

        # Stage 2 was run earlier from a different stage-1 winner: it is outdated.
        stale = stage_rows(2, old_winner, [0.40] * 8)
        with self.assertRaisesRegex(tune.StageError, "incomplete or outdated"):
            tune.stage_winner(pd.DataFrame(stage1 + stale), 2)

        # After rerunning stage 2, only the current rows count, even though the
        # outdated rows have better (lower) RMSEs.
        current = stage_rows(2, winner, [0.58, 0.57, 0.59, 0.56, 0.58, 0.58, 0.58, 0.58])
        runs = pd.DataFrame(stage1 + stale + current)
        self.assertEqual(tune.stage_winner(runs, 2), tune.stage_configs(2, winner)[3])

    def test_finalists_skip_failed_runs_and_the_original(self):
        rows, base = [], tune.ORIGINAL
        for stage in range(1, 5):
            count = len(tune.stage_configs(stage, base))
            # Within a stage, later configurations are better; later stages are better too.
            rmses = [0.60 - 0.01 * stage - 0.001 * i for i in range(count)]
            maes = [0.4] * count
            if stage == 4:
                maes[-1] = math.nan  # the best stage-4 run failed
            rows += stage_rows(stage, base, rmses, maes)
            base = tune.stage_winner(pd.DataFrame(rows), stage)

        stage4 = tune.stage_configs(4, tune.stage_winner(pd.DataFrame(rows), 3))
        finalists = tune.finalists(pd.DataFrame(rows))
        self.assertEqual(finalists, [stage4[2], stage4[1], stage4[0], tune.ORIGINAL])
        self.assertNotIn(stage4[3], finalists)


class SeedSummaryTests(unittest.TestCase):
    def setUp(self):
        stage1 = tune.stage_configs(1, tune.ORIGINAL)
        self.good, self.flaky, self.stale = stage1[1], stage1[2], stage1[3]

    def summary_at_max(self, rows):
        summary = tune.seed_summary(pd.DataFrame(rows), [self.good, self.flaky])
        return summary[summary["budget"] == tune.MAX_EPOCHS].set_index("config")

    def test_configuration_needs_every_seed_to_finish(self):
        rows = [result_row(5, self.good, None, 0.40, 0.58 + 0.01 * i, seed=seed)
                for i, seed in enumerate(tune.SEEDS)]
        rows += [result_row(5, self.flaky, None, 0.30 if seed != 3 else math.nan, 0.50, seed=seed)
                 for seed in tune.SEEDS]
        rows.append(result_row(5, self.stale, None, 0.1, 0.1, seed=0))  # not a current finalist

        summary = self.summary_at_max(rows)
        good, flaky = summary.loc[tune.config_name(self.good)], summary.loc[tune.config_name(self.flaky)]

        self.assertTrue(good["eligible"])
        self.assertEqual(good["seeds_finished"], 5)
        self.assertAlmostEqual(good["val_rmse_mean"], 0.60)

        # One failed seed: not eligible and no average, despite its lower RMSE elsewhere.
        self.assertFalse(flaky["eligible"])
        self.assertEqual(flaky["seeds_finished"], 4)
        self.assertEqual(flaky["seeds_failed"], 1)
        self.assertTrue(math.isnan(flaky["val_rmse_mean"]))

        # The eligible configuration ranks first; the outdated one is not included.
        self.assertEqual(summary.index[0], tune.config_name(self.good))
        self.assertNotIn(tune.config_name(self.stale), summary.index)

    def test_missing_seed_counts_as_failed(self):
        rows = [result_row(5, self.good, None, 0.40, 0.58, seed=seed) for seed in tune.SEEDS[:4]]
        summary = self.summary_at_max(rows)
        self.assertFalse(summary.loc[tune.config_name(self.good), "eligible"])
        self.assertEqual(summary.loc[tune.config_name(self.good), "seeds_failed"], 1)

    def test_divergence_with_a_valid_checkpoint_is_reported_but_allowed(self):
        rows = [result_row(5, self.good, None, 0.40, 0.58, seed=seed,
                           diverged_epoch=150 if seed == 0 else None) for seed in tune.SEEDS]
        good = self.summary_at_max(rows).loc[tune.config_name(self.good)]
        self.assertTrue(good["eligible"])
        self.assertEqual(good["seeds_diverged"], 1)


# ---- Final evaluation (artificial data only; the real test split is never loaded) ----

class FirstColumn(torch.nn.Module):
    """Stand-in model whose standardized prediction is simply the first input column."""
    def forward(self, x):
        return x[:, :1]


FEATURES = ["f0", "f1", "f2"]
STATS = {"x_mean": pd.Series([1.0, 2.0, 3.0], index=FEATURES),
         "x_std": pd.Series([0.5, 1.0, 2.0], index=FEATURES),
         "y_mean": 7.0, "y_std": 0.5}


def save_fake_checkpoint(folder, config, seed, epoch=40, changes=None):
    """A checkpoint in the same format as tune_mlp.run_experiment() saves, with
    artificial statistics; the `changes` dict overrides any stored field."""
    torch.manual_seed(seed)
    model = train_mlp.MLP(len(FEATURES), hidden_sizes=config["hidden_sizes"],
                          activation=config["activation"], dropout=config["dropout"])
    checkpoint = {"config": config, "seed": seed, "epoch": epoch,
                  "state_dict": model.state_dict(), "features": FEATURES,
                  "x_mean": STATS["x_mean"].tolist(), "x_std": STATS["x_std"].tolist(),
                  "y_mean": STATS["y_mean"], "y_std": STATS["y_std"]}
    checkpoint.update(changes or {})
    path = final.checkpoint_path(config, seed, models_dir=Path(folder))
    torch.save(checkpoint, path)
    return path, model


class EvaluationScalingTests(unittest.TestCase):
    def test_predictions_are_converted_back_to_rating_points(self):
        # Standardized predictions -1, 1, 2, 0 with y_mean 7 and y_std 0.5 become
        # ratings 6.5, 7.5, 8.0, 7.0. Batches of 3 also check that row order is kept.
        rows = pd.DataFrame({"target_rating": [6.0, 7.0, 8.0, 6.5],
                             "past_5_rating_mean": [6.0, 6.0, 6.0, 6.0]})
        X = torch.tensor([[-1.0], [1.0], [2.0], [0.0]])
        loader = DataLoader(TensorDataset(X, torch.zeros(4, 1)), batch_size=3)

        results = evaluate_mlp.evaluate_rows(FirstColumn(), loader, rows, STATS)

        # errors 0.5, 0.5, 0, 0.5
        self.assertAlmostEqual(results["MLP"][0], 0.375)
        self.assertAlmostEqual(results["MLP"][1], math.sqrt(0.75 / 4))
        # training mean 7.0 for every row: errors 1, 0, 1, 0.5
        self.assertAlmostEqual(results["Always the training mean"][0], 0.625)
        self.assertAlmostEqual(results["Always the training mean"][1], 0.75)
        # recent average 6.0: errors 0, 1, 2, 0.5
        self.assertAlmostEqual(results["Recent average (last 5)"][0], 0.875)
        self.assertAlmostEqual(results["Recent average (last 5)"][1], math.sqrt(5.25 / 4))

    def test_validation_wrapper_keeps_its_original_default(self):
        self.assertEqual(evaluate_mlp.SPLITS.index("validation"), 1)
        self.assertEqual(evaluate_mlp.SPLITS.index("test"), 2)


class FinalCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def load(self, path, config=final.SELECTED, seed=123, epoch=40):
        return final.load_checkpoint(path, config, seed, epoch, FEATURES, STATS)

    def test_file_name_matches_the_stage5_naming(self):
        self.assertEqual(final.checkpoint_path(final.SELECTED, 123).name,
                         "stage5__sigmoid_lr0.1_h64_bs32_do0.1__seed123.pt")
        self.assertEqual(final.checkpoint_path(final.ORIGINAL, 0).name,
                         "stage5__sigmoid_lr0.01_h64-32_bs32_do0__seed0.pt")

    def test_matching_checkpoint_gives_the_saved_model_in_eval_mode(self):
        path, original = save_fake_checkpoint(self.folder.name, final.SELECTED, 123)
        model = self.load(path)
        self.assertFalse(model.training)
        x = torch.randn(10, len(FEATURES))
        original.eval()
        with torch.inference_mode():
            self.assertTrue(torch.equal(model(x), original(x)))
            self.assertTrue(torch.equal(model(x), model(x)))  # dropout 0.1 is off

    def test_mismatched_checkpoint_is_rejected(self):
        mismatches = {
            "seed": {"seed": 0},
            "epoch": {"epoch": 41},
            "configuration": {"config": dict(final.SELECTED, dropout=0.0)},
            "feature order": {"features": list(reversed(FEATURES))},
            "x_mean": {"x_mean": [1.0, 2.0, 3.5]},
            "x_std": {"x_std": [0.5, 1.0, 1.0]},
            "y_mean": {"y_mean": 6.9},
            "y_std": {"y_std": 0.6},
        }
        for problem, changes in mismatches.items():
            with self.subTest(problem):
                path, _ = save_fake_checkpoint(self.folder.name, final.SELECTED, 123, changes=changes)
                with self.assertRaisesRegex(final.CheckpointError, "does not match"):
                    self.load(path)

    def test_missing_checkpoint_is_rejected(self):
        path = final.checkpoint_path(final.SELECTED, 3, models_dir=Path(self.folder.name))
        with self.assertRaisesRegex(final.CheckpointError, "missing checkpoint"):
            self.load(path, seed=3)

    def test_saved_epoch_comes_from_the_200_epoch_row(self):
        rows = [result_row(5, final.SELECTED, None, 0.4, 0.58, seed=123, budget=budget)
                for budget in tune.BUDGETS]
        rows[-1]["epoch"] = 136
        runs = pd.DataFrame(rows)
        self.assertEqual(final.saved_epoch(runs, final.SELECTED, 123), 136)
        with self.assertRaisesRegex(final.CheckpointError, "found 0"):
            final.saved_epoch(runs, final.SELECTED, 0)


class FinalSummaryTests(unittest.TestCase):
    def test_selected_model_must_be_the_validation_winner(self):
        summary = pd.DataFrame([
            {"config": tune.config_name(final.SELECTED), "budget": 200, "eligible": True,
             "val_rmse_mean": 0.5845},
            {"config": tune.config_name(final.ORIGINAL), "budget": 200, "eligible": True,
             "val_rmse_mean": 0.5853},
        ])
        final.check_selection(summary)  # no error
        summary.loc[1, "val_rmse_mean"] = 0.5800
        with self.assertRaisesRegex(final.CheckpointError, "validation winner"):
            final.check_selection(summary)

    def test_mean_std_and_rerun_without_duplicates(self):
        test_runs = pd.DataFrame(
            [{"model": name, "config": tune.config_name(config), "seed": seed,
              "test_mae": 0.40 + 0.01 * i, "test_rmse": 0.60 + 0.02 * i}
             for name, config in final.MODELS.items() for i, seed in enumerate(tune.SEEDS)])
        baselines = {"Always the training mean": (0.45, 0.61), "Recent average (last 5)": (0.47, 0.63)}
        summary = final.summarize(test_runs, baselines).set_index("model")

        self.assertEqual(list(summary.index), list(baselines) + list(final.MODELS))
        selected = summary.loc["Selected MLP"]
        self.assertEqual(selected["seeds"], 5)
        self.assertAlmostEqual(selected["test_mae_mean"], 0.42)
        self.assertAlmostEqual(selected["test_rmse_mean"], 0.64)
        self.assertAlmostEqual(selected["test_rmse_std"], np.std([0.60, 0.62, 0.64, 0.66, 0.68], ddof=1))
        self.assertAlmostEqual(summary.loc["Always the training mean", "test_rmse_mean"], 0.61)

        with tempfile.TemporaryDirectory() as folder:
            runs_csv, summary_csv = Path(folder) / "runs.csv", Path(folder) / "summary.csv"
            for _ in range(2):  # running twice must not add rows
                final.save_results(test_runs, summary.reset_index(), runs_csv, summary_csv)
            self.assertEqual(len(pd.read_csv(runs_csv)), 10)
            self.assertEqual(len(pd.read_csv(summary_csv)), 4)
            with self.assertRaisesRegex(final.CheckpointError, "twice"):
                final.save_results(pd.concat([test_runs, test_runs.head(1)]),
                                   summary.reset_index(), runs_csv, summary_csv)


if __name__ == "__main__":
    unittest.main()
