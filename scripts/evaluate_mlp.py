"""Evaluate the MLP against simple baselines and plot the training curves."""

import matplotlib.pyplot as plt
import numpy as np
import torch

from model_data import TARGET, make_loaders, prepare_data
from split_data import load_forecasts, split_by_date
from train_mlp import MLP, train


def predict(model, loader):
    """Predictions for every row of a loader, in the loader's order (standardized units)."""
    model.eval()
    outputs = []
    with torch.inference_mode():
        for features, _ in loader:
            outputs.append(model(features))
    return torch.cat(outputs).squeeze(1).numpy()


def mae_rmse(y_true, y_pred):
    """Mean absolute error and root mean squared error, in rating points."""
    error = y_pred - y_true
    return np.abs(error).mean(), np.sqrt((error ** 2).mean())


SPLITS = ("train", "validation", "test")  # the order split_by_date() returns them in


def evaluate_rows(model, loader, rows, stats):
    """MAE and RMSE for the MLP and the two baselines on one split, in rating points.

    `rows` is that split's table and `loader` must give the same rows in the same
    order (the validation and test loaders do not shuffle). Returns {name: (mae, rmse)}.
    """
    y_true = rows[TARGET].to_numpy()

    # The model works in standardized units, so convert back to rating points
    # with the training statistics.
    mlp_pred = predict(model, loader) * stats["y_std"] + stats["y_mean"]
    mean_pred = np.full_like(y_true, stats["y_mean"])  # training mean for every row
    recent_pred = rows["past_5_rating_mean"].to_numpy()

    predictions = {
        "Always the training mean": mean_pred,
        "Recent average (last 5)": recent_pred,
        "MLP": mlp_pred,
    }
    return {name: mae_rmse(y_true, pred) for name, pred in predictions.items()}


def evaluate_split(model, loaders, stats, split="validation", show=True):
    """MAE and RMSE on one split ("validation" by default) for the MLP and the baselines.

    Returns {name: (mae, rmse)} in rating points and prints the table unless show=False.
    """
    rows = split_by_date(load_forecasts())[SPLITS.index(split)]
    results = evaluate_rows(model, loaders[split], rows, stats)

    if show:
        print(f"{split.capitalize():26s} {'MAE':>6s} {'RMSE':>6s}")
        for name, (mae, rmse) in results.items():
            print(f"{name:26s} {mae:6.3f} {rmse:6.3f}")
    return results


def evaluate_validation(model, loaders, stats, show=True):
    """MAE and RMSE on the validation set (unchanged behavior; see evaluate_split)."""
    return evaluate_split(model, loaders, stats, split="validation", show=show)


def plot_losses(train_losses, validation_losses, path=None):
    """Training vs. validation loss by epoch. Save to `path` if given, then show."""
    epochs = range(1, len(train_losses) + 1)
    plt.plot(epochs, train_losses, label="Training")
    plt.plot(epochs, validation_losses, label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("MSE (standardized units)")
    plt.title("Training vs. validation loss")
    plt.legend()
    if path:
        plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    torch.manual_seed(123)

    splits, stats = prepare_data()
    loaders = make_loaders(splits)

    model = MLP(num_features=splits["train"][0].shape[1])
    train_losses, validation_losses = train(model, loaders, num_epochs=100, lr=0.01)

    last10 = sum(validation_losses[-10:]) / 10
    print(f"Average validation MSE over the last 10 epochs: {last10:.4f}")

    evaluate_validation(model, loaders, stats)
    plot_losses(train_losses, validation_losses, path="loss_curves.png")