"""
Tests of the self-organizing map, the image measurements and the splits.

Author: Cameron Renteria

Purpose: the map must separate well-separated groups and keep neighbourhoods; the
measurements must respond to the target the way their names say; the splits must keep
whole drives together.
"""

import numpy as np
import pandas as pd

from arcade_isar import features, simulate, splits
from arcade_isar.self_organizing_map import SelfOrganizingMap, standardize


# --- 1. Self-organizing map ------------------------------------------------------------------------
def three_groups(rng, per_group=200, measurements=6):
    """Three clouds of points, each far out along its own axis, with their group names."""
    centres = np.zeros((3, measurements))
    centres[0, 0], centres[1, 1], centres[2, 2] = 8.0, 8.0, 8.0
    points = np.vstack([centre + rng.normal(size=(per_group, measurements)) for centre in centres])
    return points, np.repeat(["a", "b", "c"], per_group)


def test_map_separates_three_groups():
    rng = np.random.default_rng(0)
    points, labels = three_groups(rng)
    values, _, _ = standardize(points)
    trained = SelfOrganizingMap(8, 10).fit(values, epochs=30)
    majority, purity, classes = trained.class_map(values, labels)
    assert classes == ["a", "b", "c"]
    assert np.nanmean(purity) > 0.97  # a node is almost never shared between groups
    assert set(np.unique(majority[majority >= 0])) == {0, 1, 2}
    assert trained.hits(values).sum() == len(values)
    assert trained.winners(values).shape == (len(values), 2)


def test_map_fit_improves_and_keeps_neighbourhoods():
    rng = np.random.default_rng(1)
    points, _ = three_groups(rng)
    values, _, _ = standardize(points)
    trained = SelfOrganizingMap(8, 10).fit(values, epochs=30)
    assert trained.history[-1] < 0.6 * trained.history[0]  # the fit error falls during training
    assert np.isclose(trained.quantization_error(values), trained.history[-1], rtol=0.2)
    assert trained.topographic_error(values) < 0.2
    distances = trained.neighbour_distance()
    assert distances.shape == (8, 10) and (distances > 0).all()
    again = SelfOrganizingMap(8, 10).fit(values, epochs=30)
    assert np.array_equal(again.weights, trained.weights)  # the same input always gives the same map


def test_standardize_handles_constant_columns():
    points = np.array([[1.0, 5.0], [3.0, 5.0]])
    values, mean, std = standardize(points)
    assert np.allclose(values[:, 0], [-1, 1]) and np.allclose(values[:, 1], 0)
    assert np.allclose(standardize(points, mean, std)[0], values)


# --- 2. Image measurements --------------------------------------------------------------------------
def test_measurements_follow_the_target_size():
    rng = np.random.default_rng(2)
    small = simulate.vehicle_scene(
        rng, shape=(128, 256), peak_signal_to_noise_db=35, length_rows=20, width_cols=30, wheels=False
    )
    large = simulate.vehicle_scene(
        rng, shape=(128, 256), peak_signal_to_noise_db=35, length_rows=70, width_cols=120, wheels=False
    )
    of_small = features.describe(small.noisy, small.noise_power)
    of_large = features.describe(large.noisy, large.noise_power)
    assert list(of_small) == list(features.FEATURE_NAMES)
    assert of_large["range_extent"] > 2 * of_small["range_extent"]
    assert of_large["doppler_extent"] > 2 * of_small["doppler_extent"]
    assert abs(of_small["range_centroid"] - 64) < 8 and abs(of_small["doppler_centroid"]) < 8
    assert np.isclose(sum(of_small[f"range_profile_{i:02d}"] for i in range(12)), 1.0)


def test_fixed_cut_makes_measurements_independent_of_the_noise_level():
    # The same target at two noise levels. With each image's own cut the measured area
    # changes; with one fixed cut and one fixed reference it stays (almost) the same.
    rng = np.random.default_rng(4)
    clean = simulate.vehicle_scene(
        rng, shape=(128, 256), peak_signal_to_noise_db=60, length_rows=60, width_cols=90
    ).clean
    peak = float(np.max(np.abs(clean) ** 2))
    quiet, loud = peak / 10**4.0, peak / 10**2.0  # noise 40 dB and 20 dB below the peak
    quiet_image, loud_image = simulate.add_noise(clean, quiet, rng), simulate.add_noise(clean, loud, rng)
    pairs = ((quiet_image, quiet), (loud_image, loud))
    own_cut = [features.describe(image, noise)["area_px"] for image, noise in pairs]
    fixed_cut = [
        features.describe(image, noise, cut_power=8 * loud, reference_power=loud) for image, noise in pairs
    ]
    assert own_cut[0] > 1.5 * own_cut[1]  # the cleaner image shows much more target above its own cut
    assert abs(fixed_cut[0]["area_px"] - fixed_cut[1]["area_px"]) < 0.35 * fixed_cut[0]["area_px"]
    assert abs(fixed_cut[0]["peak_db"] - fixed_cut[1]["peak_db"]) < 1.0


def test_measurements_of_pure_noise_are_safe():
    rng = np.random.default_rng(3)
    noise = rng.normal(size=(64, 128)) + 1j * rng.normal(size=(64, 128))
    measured = features.describe(noise, 2.0)
    assert all(np.isfinite(value) for value in measured.values())
    assert measured["area_px"] < 0.01 * noise.size  # almost nothing rises above the cut
    assert features.pooled_db(np.zeros((266, 1200), dtype=complex) + 1.0, 1.0).shape == (133, 300)


# --- 3. Splits ---------------------------------------------------------------------------------------
def small_table():
    """A table of 8 drives (4 directions x 2 maneuvers) with 5 images each."""
    rows = [
        dict(direction=direction, trajectory=f"truck/{maneuver}/{direction}", image_number=number)
        for direction in ("east", "north", "south", "west")
        for maneuver in ("straight", "u_turn")
        for number in range(5)
    ]
    return pd.DataFrame(rows)


def test_direction_split_keeps_drives_together():
    table = small_table()
    masks = splits.direction_masks(table)
    assert masks["train"].sum() == 20 and masks["val"].sum() == 10 and masks["test"].sum() == 10
    train, test = np.flatnonzero(masks["train"]), np.flatnonzero(masks["test"])
    assert splits.shared_groups(table, train, test) == 0


def test_leave_one_direction_out_and_the_random_split():
    table = small_table()
    rounds = list(splits.leave_one_direction_out(table))
    assert [held_out for held_out, _, _ in rounds] == ["east", "north", "south", "west"]
    for _, train, test in rounds:
        assert len(train) == 30 and len(test) == 10 and splits.shared_groups(table, train, test) == 0
    assert [held_out for held_out, _, _ in splits.leave_one_out(table, "image_number")] == [0, 1, 2, 3, 4]
    train, test = splits.random_image_split(len(table), 0.3, seed=0)
    assert len(test) == 12 and splits.shared_groups(table, train, test) > 0  # a random split shares drives
