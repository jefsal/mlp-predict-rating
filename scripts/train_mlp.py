"""Define and train the MLP that forecasts a player's next match rating."""

import copy

import torch
import torch.nn.functional as F

from model_data import make_loaders, prepare_data

# Activation functions that can be chosen by name for the hidden layers.
ACTIVATIONS = {"sigmoid": torch.nn.Sigmoid, "relu": torch.nn.ReLU, "tanh": torch.nn.Tanh}


class MLP(torch.nn.Module):
    def __init__(self, num_features, num_outputs=1, hidden1=64, hidden2=32,
                 hidden_sizes=None, activation="sigmoid", dropout=0.0):
        """`hidden_sizes` lists the width of every hidden layer, e.g. (128, 64, 32).
        Without it, the original two hidden layers (hidden1, hidden2) are used.

        A Dropout layer follows each activation only when dropout > 0, so the
        default model is exactly the original Linear-Sigmoid-Linear-Sigmoid-Linear
        network, with its layers created in the same order (same initial weights
        for the same seed).
        """
        super().__init__()
        if hidden_sizes is None:
            hidden_sizes = (hidden1, hidden2)

        layers = []
        inputs = num_features
        for width in hidden_sizes:
            # hidden layer
            layers.append(torch.nn.Linear(inputs, width))
            layers.append(ACTIVATIONS[activation]())
            if dropout > 0:
                layers.append(torch.nn.Dropout(dropout))
            inputs = width

        # output layer (no activation: the output is the predicted rating)
        layers.append(torch.nn.Linear(inputs, num_outputs))

        self.all_layers = torch.nn.Sequential(*layers)

    def forward(self, x):
        pred = self.all_layers(x)
        return pred


def compute_loss(model, loader):
    """Mean squared error over every row of a loader (no gradients, no learning)."""
    model.eval()
    total_error = 0.0
    total_rows = 0
    with torch.inference_mode():
        for features, labels in loader:
            pred = model(features)
            total_error += F.mse_loss(pred, labels, reduction="sum").item()
            total_rows += labels.shape[0]
    return total_error / total_rows


def train(model, loaders, num_epochs=100, lr=0.01, restore_best=False,
          best_states=None, verbose=True):
    """Train with SGD and return the training and validation loss for every epoch.

    By default the model keeps its weights from the last epoch, as originally.
    Checkpointing: with restore_best=True the model ends with the weights from the
    epoch with the lowest validation loss instead. If a dict is passed as
    `best_states`, a copy of the weights is stored in it, keyed by epoch number
    (from 1), every time the validation loss reaches a new low.
    """
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    train_losses = []
    validation_losses = []
    best_loss = float("inf")
    best_state = None

    for epoch in range(num_epochs):
        model.train()
        epoch_error = 0.0
        epoch_rows = 0

        for features, labels in loaders["train"]:
            pred = model(features)
            loss = F.mse_loss(pred, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # weight by batch size so the smaller last batch counts fairly
            epoch_error += loss.item() * labels.shape[0]
            epoch_rows += labels.shape[0]

        train_losses.append(epoch_error / epoch_rows)
        validation_losses.append(compute_loss(model, loaders["validation"]))

        # checkpoint: remember the weights whenever the validation loss hits a new low
        if validation_losses[-1] < best_loss:
            best_loss = validation_losses[-1]
            best_state = copy.deepcopy(model.state_dict())
            if best_states is not None:
                best_states[epoch + 1] = best_state

        if verbose:
            print(f"Epoch {epoch + 1:03d}/{num_epochs:03d} | "
                  f"Train MSE {train_losses[-1]:.4f} | Val MSE {validation_losses[-1]:.4f}")

    # best_state stays None only if the validation loss was never a finite number
    if restore_best and best_state is not None:
        model.load_state_dict(best_state)

    return train_losses, validation_losses


if __name__ == "__main__":
    torch.manual_seed(123)

    splits, stats = prepare_data()
    loaders = make_loaders(splits)

    num_features = splits["train"][0].shape[1]  # 12
    model = MLP(num_features=num_features)

    train_losses, validation_losses = train(model, loaders, num_epochs=100, lr=0.01)

    # The losses above are in standardized units. Multiplying the root of the MSE
    # by y_std converts it back to rating points, comparable to the baselines.
    val_rmse = (validation_losses[-1] ** 0.5) * stats["y_std"]
    print(f"Final validation RMSE: {val_rmse:.3f} rating points")
