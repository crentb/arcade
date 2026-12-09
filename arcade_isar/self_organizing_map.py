"""
self_organizing_map.py - a self-organizing map in NumPy.

Author: Cameron Renteria

Purpose
-------
Arrange measurements with many entries on a flat grid of nodes so that similar inputs
land on the same or neighbouring nodes. The trained map is then read like a picture:
where each class falls (class maps), where the data change abruptly (the map of
distances between neighbours), and how each measurement varies across the map
(component planes).

Why this exists
---------------
A self-organizing map needs no labels, so it shows how the radar images organize
themselves: whether vehicle type, maneuver or noise level is the dominant structure,
and which measurements drive the separation. It is the counterpart, without labels, of
the classifiers.

Method
------
Batch training on a rectangular grid. Each round (1) finds the best-matching node of
every sample, (2) replaces every node's weight vector by the mean of the samples,
weighted by a bell-shaped neighbourhood around each sample's best-matching node; the
neighbourhood's radius shrinks from about a third of the map to under one node.
Weights start on the plane of the data's two main directions of variation, so the
result does not depend on random starting values.

Settings (the map's hyperparameters)
------------------------------------
rows, cols     size of the grid; more nodes give a finer picture but fewer samples per node
epochs         number of rounds through the data (40 is ample for the batch method)
sigma_start    neighbourhood radius in the first round, in nodes (default: a third of
               the larger side); large values make the whole map move together
sigma_end      radius in the last round (0.6 node); small values let each node settle
               on its own samples

Inputs
------
An array (samples, measurements) of floating-point numbers. Put the columns on a common
scale first with `standardize`; otherwise the measurement with the largest numbers
dominates every distance.

Outputs
-------
A fitted `SelfOrganizingMap` with `weights` of shape (rows, cols, measurements), and
the readings described above.

Side effects / non-obvious behaviour
------------------------------------
The same input always gives the same map. Nodes that win no sample still receive a
weight vector, interpolated from their neighbours through the neighbourhood sum.
"""

from __future__ import annotations

import numpy as np


def standardize(x: np.ndarray, mean: np.ndarray | None = None, std: np.ndarray | None = None):
    """Shift each column to a mean of 0 and scale it to a standard deviation of 1.

    Returns (standardized values, mean, standard deviation). Pass the mean and standard
    deviation of the training data to transform new data the same way.
    """
    x = np.asarray(x, dtype=np.float64)
    mean = x.mean(axis=0) if mean is None else mean
    std = x.std(axis=0) if std is None else std
    std = np.where(std > 0, std, 1.0)  # a column that never varies stays at zero
    return (x - mean) / std, mean, std


class SelfOrganizingMap:
    """A grid of rows x cols nodes trained with the batch algorithm."""

    def __init__(self, rows: int = 12, cols: int = 18):
        self.rows, self.cols = rows, cols
        # Grid position (row, column) of every node, and the squared grid distance
        # between every pair of nodes; the neighbourhood is computed from the latter.
        row_of, col_of = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
        self._grid = np.stack([row_of.ravel(), col_of.ravel()], axis=1).astype(np.float64)  # (nodes, 2)
        self._grid_distance_squared = ((self._grid[:, None, :] - self._grid[None, :, :]) ** 2).sum(-1)
        self.weights: np.ndarray | None = None
        self.history: list[float] = []  # mean distance from a sample to its node, before each round

    # --- 1. Training ----------------------------------------------------------------------------
    def _initialize(self, x: np.ndarray) -> np.ndarray:
        """Starting weights: an evenly spaced sheet through the data.

        The sheet lies in the plane of the two directions along which the data vary
        most (their first two principal components), and spans 1.5 standard deviations
        to either side of the mean along each.
        """
        mean = x.mean(axis=0)
        _, strengths, directions = np.linalg.svd(x - mean, full_matrices=False)
        scale = strengths[:2] / np.sqrt(len(x))  # standard deviation along each direction
        along_rows = np.linspace(-1.5, 1.5, self.rows)[:, None, None] * scale[0] * directions[0]
        along_cols = np.linspace(-1.5, 1.5, self.cols)[None, :, None] * scale[1] * directions[1]
        return (mean + along_rows + along_cols).reshape(self.rows * self.cols, -1)

    def _winners(self, x: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For every sample: the index of the nearest node, and the squared distance to it.

        The squared distance between a sample x and a weight vector w is
        |x|^2 - 2 x.w + |w|^2, which gives all sample-to-node distances in one
        matrix product instead of a loop over samples.
        """
        distance_squared = (x**2).sum(1)[:, None] - 2.0 * x @ weights.T + (weights**2).sum(1)[None, :]
        best = distance_squared.argmin(axis=1)
        return best, np.maximum(distance_squared[np.arange(len(x)), best], 0.0)

    def fit(
        self, x: np.ndarray, epochs: int = 40, sigma_start: float | None = None, sigma_end: float = 0.6
    ) -> "SelfOrganizingMap":
        """Train on `x` (samples, measurements).

        Each pass of the loop is one round through all samples. For a 14 x 20 map and
        40 rounds (sigma_start = 20 / 3 = 6.67 nodes, sigma_end = 0.6):
          pass 1 (epoch 0): radius 6.67 nodes. Every sample pulls its best node and
                  a wide area around it, so the map takes on the broad shape of the data.
          pass 2 (epoch 1): radius 6.67 x (0.6 / 6.67)^(1/39) = 6.27 nodes, slightly
                  narrower; the best nodes are found again with the updated weights.
          ...
          pass 40 (epoch 39): radius 0.6 node. A sample now moves little more than its
                  own node, which settles on the mean of the samples it wins.
        Inside one pass:
          `best[i]` is the node that sample i lands on;
          `hits[k]` counts the samples that landed on node k;
          `sums[k]` is the sum of those samples;
          `pull @ sums` adds up, for every node, the sums of all nodes weighted by how
          close they are on the grid, and dividing by `pull @ hits` turns that weighted
          sum into a weighted mean: the node's new weight vector.
        """
        x = np.asarray(x, dtype=np.float64)
        weights = self._initialize(x)
        sigma_start = max(self.rows, self.cols) / 3.0 if sigma_start is None else sigma_start
        self.history = []
        for epoch in range(epochs):
            # The radius shrinks by the same factor every round, from sigma_start to sigma_end.
            sigma = sigma_start * (sigma_end / sigma_start) ** (epoch / max(epochs - 1, 1))
            best, distance_squared = self._winners(x, weights)
            self.history.append(float(np.sqrt(distance_squared).mean()))
            pull = np.exp(-self._grid_distance_squared / (2.0 * sigma**2))  # (nodes, nodes)
            hits = np.bincount(best, minlength=len(weights)).astype(np.float64)
            sums = np.zeros_like(weights)
            np.add.at(sums, best, x)  # add each sample to the running sum of the node it landed on
            weights = (pull @ sums) / np.maximum(pull @ hits, 1e-12)[:, None]
        self.weights = weights.reshape(self.rows, self.cols, -1)
        return self

    # --- 2. Using the map -------------------------------------------------------------------------
    def _flat(self) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("fit the map first")
        return self.weights.reshape(self.rows * self.cols, -1)

    def winners(self, x: np.ndarray) -> np.ndarray:
        """(row, column) of the best-matching node of every sample: an array (samples, 2)."""
        best, _ = self._winners(np.asarray(x, dtype=np.float64), self._flat())
        return np.stack([best // self.cols, best % self.cols], axis=1)

    def hits(self, x: np.ndarray) -> np.ndarray:
        """How many samples each node wins: an array (rows, cols)."""
        best, _ = self._winners(np.asarray(x, dtype=np.float64), self._flat())
        return np.bincount(best, minlength=self.rows * self.cols).reshape(self.rows, self.cols)

    def quantization_error(self, x: np.ndarray) -> float:
        """Mean distance from a sample to its best-matching node: how closely the map fits."""
        _, distance_squared = self._winners(np.asarray(x, dtype=np.float64), self._flat())
        return float(np.sqrt(distance_squared).mean())

    def topographic_error(self, x: np.ndarray) -> float:
        """Share of samples whose two nearest nodes are not neighbours on the grid.

        Low values mean the map keeps neighbourhoods: nearby inputs go to nearby nodes.
        """
        x = np.asarray(x, dtype=np.float64)
        weights = self._flat()
        distance_squared = (x**2).sum(1)[:, None] - 2.0 * x @ weights.T + (weights**2).sum(1)[None, :]
        nearest_two = np.argpartition(distance_squared, 2, axis=1)[:, :2]
        which_first = distance_squared[np.arange(len(x))[:, None], nearest_two].argmin(axis=1)
        first = nearest_two[np.arange(len(x)), which_first]
        second = nearest_two[np.arange(len(x)), 1 - which_first]
        # Neighbours, diagonals included, are at most a squared grid distance of 2 apart.
        return float((self._grid_distance_squared[first, second] > 2.0).mean())

    def neighbour_distance(self) -> np.ndarray:
        """Mean distance, in measurement space, from each node to its grid neighbours: (rows, cols).

        Ridges of high values are borders between groups of similar data. (This picture
        is commonly called the unified distance matrix.)

        The loop runs twice, once per direction of neighbour:
          pass 1 (0, 1): the distance between each node and the node to its right is
                         added to both of them
          pass 2 (1, 0): the distance between each node and the node below it is added
                         to both of them
        Dividing by the number of neighbours each node has (2 in a corner, 3 on an
        edge, 4 inside) gives the mean.
        """
        weights = self.weights
        if weights is None:
            raise RuntimeError("fit the map first")
        total = np.zeros((self.rows, self.cols))
        count = np.zeros((self.rows, self.cols))
        for down, right in ((0, 1), (1, 0)):
            distance = np.linalg.norm(
                weights[down:, right:] - weights[: self.rows - down, : self.cols - right], axis=-1
            )
            total[down:, right:] += distance
            count[down:, right:] += 1
            total[: self.rows - down, : self.cols - right] += distance
            count[: self.rows - down, : self.cols - right] += 1
        return total / count

    def class_map(self, x: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, list]:
        """Most common label on each node and how pure the node is.

        Returns (index of the majority class per node, -1 where the node is empty;
        share of the node's samples that carry that class; the list of classes).

        The loop counts one class per pass. With classes ["car", "truck"]:
          pass 1 ("car"):   counts[:, 0] = how many car samples landed on each node
          pass 2 ("truck"): counts[:, 1] = how many truck samples landed on each node
        The larger of the two counts names the node's majority class.
        """
        classes = sorted(set(labels))
        best, _ = self._winners(np.asarray(x, dtype=np.float64), self._flat())
        counts = np.zeros((self.rows * self.cols, len(classes)))
        for k, name in enumerate(classes):
            counts[:, k] = np.bincount(best[np.asarray(labels) == name], minlength=len(counts))
        total = counts.sum(axis=1)
        majority = np.where(total > 0, counts.argmax(axis=1), -1)
        purity = np.where(total > 0, counts.max(axis=1) / np.maximum(total, 1), np.nan)
        return majority.reshape(self.rows, self.cols), purity.reshape(self.rows, self.cols), classes
