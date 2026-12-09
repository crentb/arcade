"""
classifier.py - a small convolutional network that labels a compact radar picture.

Author: Cameron Renteria

Purpose
-------
Classify the block-averaged picture of an image (133 x 300 values in decibels, from
`arcade_isar.features.pooled_db`) as one of a few classes: which vehicle, or which
maneuver. Includes the training loop and prediction in batches.

Why this exists
---------------
The published study classified these images with large networks that had first been
trained on photographs. A network of about 61,000 weights trained from scratch is
enough for pictures this simple, trains in minutes on an ordinary processor, and has
no hidden dependence on what the photographs looked like.

Inputs
------
Arrays (images, 133, 300) of block-mean power in decibels, clipped to a fixed range
(the image table stores 18 to 50 decibels relative to -90 dBm, that is -72 to
-40 dBm), and whole-number labels.

Outputs
-------
A trained `SmallConvolutionalNetwork`, class probabilities, and a record per epoch.

The settings of the training (its hyperparameters) and why
-----------------------------------------------------------
epochs = 6        passes through the training pictures; the loss is flat by then
batch = 64        pictures per step; small enough to give many steps per epoch
learning rate     rises to 0.003 during the first third of training, then falls to
                  near zero ("one-cycle" schedule): fast progress early, fine
                  adjustment late
weight decay      0.0001: a gentle pull of all weights toward zero, against
                  memorizing single pictures
dropout = 0.2     one fifth of the final features are switched off at random in each
                  training step, for the same purpose
width = 16        feature maps of the first layer; later layers have 32, 64 and 64
optimizer         Adam: adapts the step of each weight to how its slope has behaved
seed = 0          fixes the starting weights and the order of the pictures

Side effects / non-obvious behaviour
------------------------------------
* Inputs are rescaled as (decibels - 34) / 16 inside `to_tensor`, which maps the stored
  range to -1 ... 1; pass other `center` and `scale` values for pictures on another scale.
* Training shifts each picture by a few pixels at random (the vehicle is not always at
  the same place); it never mirrors the Doppler axis, because a mirrored left turn is a
  right turn.
"""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn


def to_tensor(pictures: np.ndarray, center: float = 34.0, scale: float = 16.0) -> torch.Tensor:
    """(images, height, width) pictures in decibels -> (images, 1, height, width) values in about -1 ... 1."""
    return ((torch.from_numpy(np.asarray(pictures, dtype=np.float32)) - center) / scale)[:, None]


class SmallConvolutionalNetwork(nn.Module):
    """Four convolutions that each halve the picture, an average over what is left, one linear layer."""

    def __init__(self, n_classes: int, width: int = 16):
        super().__init__()
        layers, channels_in = [], 1
        # The loop adds one stage per pass. With width 16 and a 133 x 300 input:
        #   pass 1: 1 -> 16 feature maps, picture shrinks to 67 x 150
        #   pass 2: 16 -> 32 feature maps, 34 x 75
        #   pass 3: 32 -> 64 feature maps, 17 x 38
        #   pass 4: 64 -> 64 feature maps, 9 x 19
        for channels_out in (width, 2 * width, 4 * width, 4 * width):
            layers += [
                nn.Conv2d(channels_in, channels_out, 3, stride=2, padding=1),  # stride 2 halves the size
                nn.BatchNorm2d(channels_out),  # keeps the activations on a steady scale
                nn.ReLU(inplace=True),  # rectified linear unit: max(0, x)
            ]
            channels_in = channels_out
        self.body = nn.Sequential(*layers)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(channels_in, n_classes)
        self.n_classes, self.width = n_classes, width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, 1, height, width) -> one score per class, shape (batch, classes).

        The mean over the last two axes averages each of the 64 final feature maps
        over the whole picture, so the answer does not depend on where the vehicle is.
        """
        return self.head(self.drop(self.body(x).mean(dim=(-2, -1))))


def _shift(x: torch.Tensor, rng: np.random.Generator, max_rows: int = 4, max_cols: int = 8) -> torch.Tensor:
    """Roll the whole batch by a random offset of a few pixels (what leaves one edge enters the other; both are background)."""
    return torch.roll(
        x,
        shifts=(int(rng.integers(-max_rows, max_rows + 1)), int(rng.integers(-max_cols, max_cols + 1))),
        dims=(-2, -1),
    )


def train(
    pictures: np.ndarray,
    labels: np.ndarray,
    n_classes: int,
    epochs: int = 6,
    batch: int = 64,
    learning_rate: float = 3e-3,
    weight_decay: float = 1e-4,
    seed: int = 0,
    threads: int = 4,
    width: int = 16,
    log=print,
) -> tuple[SmallConvolutionalNetwork, list[dict]]:
    """Train on (pictures, labels); returns the model and a record per epoch.

    The module docstring explains each setting. The two loops:
      outer loop, one pass per epoch (a full run through the training pictures);
      inner loop, one pass per batch.
    With 9,000 pictures and batches of 64 there are 141 batches per epoch:
      epoch 1, batch 1: pictures number order[0] to order[63] (a random 64 of the
                9,000) are shifted, scored by the network, compared with their labels;
                the slopes of the loss are computed and every weight takes one step.
      epoch 1, batch 2: the same with pictures order[64] to order[127]; the learning
                rate has moved one notch along its schedule.
      ... after batch 141 the epoch's mean loss and accuracy are logged, the pictures
      are put in a new random order, and epoch 2 starts.
    """
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, y = to_tensor(pictures), torch.from_numpy(np.asarray(labels, dtype=np.int64))
    model = SmallConvolutionalNetwork(n_classes, width)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    steps = epochs * int(np.ceil(len(x) / batch))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=learning_rate, total_steps=steps)
    loss_function = nn.CrossEntropyLoss()
    history, started = [], time.time()
    log(
        f"    settings: {epochs} epochs, batch {batch}, learning rate up to {learning_rate}, weight decay {weight_decay},"
        f" dropout 0.2, width {width}, seed {seed}; {sum(p.numel() for p in model.parameters())} weights, {steps} steps"
    )
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(x))
        loss_sum, correct, seen = 0.0, 0, 0
        for start in range(0, len(x), batch):
            chosen = torch.from_numpy(order[start : start + batch])
            pictures_now, labels_now = _shift(x[chosen], rng), y[chosen]
            optimizer.zero_grad()  # forget the slopes of the previous step
            scores = model(pictures_now)
            loss = loss_function(scores, labels_now)
            loss.backward()  # slopes of the loss with respect to every weight
            optimizer.step()  # one step downhill
            schedule.step()  # move the learning rate along its schedule
            loss_sum += loss.item() * len(chosen)
            correct += int((scores.argmax(1) == labels_now).sum())
            seen += len(chosen)
        history.append(
            dict(
                epoch=epoch,
                loss=loss_sum / seen,
                train_accuracy=correct / seen,
                seconds=round(time.time() - started),
            )
        )
        log(
            f"    epoch {epoch}: loss {loss_sum / seen:.4f}, training accuracy {correct / seen:.4f} ({time.time() - started:.0f} s)"
        )
    return model, history


@torch.no_grad()
def predict(model: SmallConvolutionalNetwork, pictures: np.ndarray, batch: int = 256) -> np.ndarray:
    """Class probabilities (images, classes) for a set of pictures."""
    model.eval()
    parts = []
    for start in range(0, len(pictures), batch):
        parts.append(torch.softmax(model(to_tensor(pictures[start : start + batch])), dim=1).numpy())
    return np.concatenate(parts)
