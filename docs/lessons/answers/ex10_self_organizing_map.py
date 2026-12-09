"""
Lesson 10 - one training step of a self-organizing map.

Author: Cameron Renteria

Purpose: the three operations a self-organizing map repeats: find each sample's nearest
node, weight the nodes around it, and move every node toward the samples it influences.
Run:     python ex10_self_organizing_map.py
"""

import numpy as np

from arcade_isar import lessons as checks


def nearest_node(samples, weights):
    """Return, for every sample, the index of the node whose weight vector is closest.

    samples: (n_samples, n_features); weights: (n_nodes, n_features); result: (n_samples,) integers.
    """
    # Hint: for each sample, np.sum((weights - sample) ** 2, axis=1) is its squared
    # distance to every node; np.argmin picks the nearest. A loop over samples is fine.
    # >>> solution
    return np.array([int(np.argmin(np.sum((weights - s) ** 2, axis=1))) for s in samples])
    # <<< solution


def neighbourhood(grid_distance_squared, sigma):
    """Return exp(-d^2 / (2 sigma^2)): how strongly a winning node pulls a node d grid steps away."""
    # Hint: np.exp works on arrays.
    # >>> solution
    return np.exp(-grid_distance_squared / (2.0 * sigma**2))
    # <<< solution


def batch_update(samples, weights, grid_distance_squared, sigma):
    """Return the new weights after one batch epoch.

    Every node moves to the weighted mean of all samples, where a sample's weight for a
    node is the neighbourhood value between that node and the sample's nearest node.
    grid_distance_squared: (n_nodes, n_nodes).
    """
    # Hint: h = neighbourhood(...)[:, winners] has shape (n_nodes, n_samples);
    # new weights = (h @ samples) / h.sum(axis=1, keepdims=True).
    # >>> solution
    winners = nearest_node(samples, weights)
    h = neighbourhood(grid_distance_squared, sigma)[:, winners]
    return (h @ samples) / h.sum(axis=1, keepdims=True)
    # <<< solution


if __name__ == "__main__":
    checks.run(checks.lesson10, __name__)
