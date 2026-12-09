"""
Lesson 9 - measurements, accuracy and voting.

Author: Cameron Renteria

Purpose: one measurement of a target's size, the two standard ways to score a
classifier, and the vote that turns many per-image answers into one answer per drive.
Run:     python ex09_recognition.py
"""

import numpy as np

from arcade_isar import lessons as checks


def extent(profile, fraction=0.98):
    """Return how many bins hold the central `fraction` of a profile's total.

    Example: for fraction 0.98, find the bin where the running total passes 1 % and
    the bin where it passes 99 %, and count the bins from one to the other inclusive.
    """
    # Hint: np.cumsum(profile) / profile.sum() runs from 0 to 1; np.searchsorted finds
    # where it passes a value.
    # >>> solution
    running = np.cumsum(profile) / np.sum(profile)
    low = np.searchsorted(running, (1.0 - fraction) / 2.0)
    high = np.searchsorted(running, 1.0 - (1.0 - fraction) / 2.0)
    return int(high - low + 1)
    # <<< solution


def accuracy(truth, predicted):
    """Return the fraction of predictions that equal the truth."""
    # Hint: comparing two arrays gives True/False; the mean of that is the fraction of True.
    # >>> solution
    return float(np.mean(np.asarray(truth) == np.asarray(predicted)))
    # <<< solution


def confusion_table(truth, predicted, n_classes):
    """Return an (n_classes x n_classes) array: entry [t, p] counts items of true class t predicted as p.

    Often called a confusion matrix. Rows are the truth, columns the prediction, so the
    diagonal holds the right answers and everything off it is a mistake.
    """
    # Hint: start from np.zeros((n, n), dtype=int) and add 1 per item in a loop.
    # >>> solution
    table = np.zeros((n_classes, n_classes), dtype=int)
    # One pass per item. With truth [0, 0, 1] and predicted [0, 1, 1]:
    #   pass 1: true 0, predicted 0 -> table[0, 0] becomes 1 (right)
    #   pass 2: true 0, predicted 1 -> table[0, 1] becomes 1 (a class-0 item called class 1)
    for t, p in zip(truth, predicted):
        table[t, p] += 1
    return table
    # <<< solution


def majority_vote(labels):
    """Return the label that occurs most often in a list (the smallest label wins a tie)."""
    # Hint: np.unique(labels, return_counts=True) gives sorted labels and their counts.
    # >>> solution
    values, counts = np.unique(labels, return_counts=True)
    return values[np.argmax(counts)].item()
    # <<< solution


if __name__ == "__main__":
    checks.run(checks.lesson09, __name__)
