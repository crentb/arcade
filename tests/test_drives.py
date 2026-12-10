"""
Tests of the measurement that follows a weak vehicle, and of the time course of a drive.

Author: Cameron Renteria

Purpose: the smoothed measurement must reject pure noise, keep a vehicle that a high
fixed cut loses, and give the same size at two noise levels; the time course must put
every image in the right slice and cope with missing images; the shuffling and the
resampling must treat a drive as one unit; and a maneuver written into made-up drives
must be recognized from a direction the model never saw.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from arcade_isar import drives, enhance, features, metrics, simulate, splits

MANEUVERS = ("left_turn", "right_turn", "straight", "u_turn")
DIRECTIONS = ("east", "north", "south", "west")


# --- 1. The measurement on smoothed power ---------------------------------------------------------
def test_cut_factor_follows_the_noise_statistics():
    # One pixel: the exponential tail gives the factor in closed form, -ln(chance).
    assert np.isclose(features.cut_factor(1, 1e-5), -np.log(1e-5))
    # More pixels averaged: the cut moves toward the mean noise power (factor 1).
    factors = [features.cut_factor(n) for n in (1, 15, 45, 105)]
    assert factors == sorted(factors, reverse=True)
    assert np.allclose(factors, [11.51, 2.50, 1.77, 1.47], atol=0.01)


def test_pure_noise_leaves_nothing():
    rng = np.random.default_rng(0)
    kept = 0
    for _ in range(4):
        # Complex noise with a mean power of 1, the size of an image of the data set.
        noise = (rng.normal(size=(266, 1200)) + 1j * rng.normal(size=(266, 1200))) / np.sqrt(2.0)
        kept += int((features.target_excess(noise, 1.0) > 0).sum())
    assert kept == 0  # about three pixels per image pass the cut, and no group of 105 forms


def test_smoothed_measurement_keeps_a_vehicle_that_a_high_cut_loses():
    # A vehicle 60 rows long and 200 columns wide whose strongest pixel is 31 dB above the
    # noise: the situation of the car in the data set.
    rng = np.random.default_rng(1)
    scene = simulate.vehicle_scene(
        rng, shape=(266, 1200), peak_signal_to_noise_db=31, length_rows=60, width_cols=200, wheels=False
    )
    noise = scene.noise_power
    high_cut = features.describe(scene.noisy, noise, cut_power=noise * 10**2.4, reference_power=noise)
    smoothed = features.describe_target(scene.noisy, noise)
    assert list(smoothed) == list(features.FEATURE_NAMES)
    assert high_cut["area_px"] < 100 < 1000 < smoothed["area_px"]
    assert abs(smoothed["range_extent"] - 60) <= 10  # the window adds up to 3 rows on each side
    assert 200 <= smoothed["doppler_extent"] <= 260  # 200 columns, slanted by 0.6 x 60 rows
    # The same vehicle under ten times the noise: its measured size stays.
    louder = features.describe_target(simulate.add_noise(scene.clean, 10.0 * noise, rng), 10.0 * noise)
    assert abs(louder["range_extent"] - smoothed["range_extent"]) <= 4
    assert abs(louder["doppler_extent"] - smoothed["doppler_extent"]) <= 0.15 * smoothed["doppler_extent"]


def test_floor_power_limits_the_depth_in_a_file_without_noise():
    rng = np.random.default_rng(2)
    clean = simulate.vehicle_scene(
        rng, shape=(128, 256), peak_signal_to_noise_db=40, length_rows=40, width_cols=60, wheels=False
    ).clean
    peak = float(np.max(np.abs(clean) ** 2))
    # With (almost) no noise of its own, the image is measured down to the floor given:
    # a floor 30 dB below the strongest pixel keeps fewer pixels than one 50 dB below it.
    shallow = features.describe_target(clean, 1e-12 * peak, floor_power=peak / 1e3)
    deep = features.describe_target(clean, 1e-12 * peak, floor_power=peak / 1e5)
    assert 1000 < shallow["area_px"] < deep["area_px"]


# --- 2. The time course of a drive ----------------------------------------------------------------
def made_up_drive(range_extent, area=50.0, numbers=range(2, 50)) -> pd.DataFrame:
    """The rows of one drive whose range extent is `range_extent(image number)`; the rest is constant."""
    numbers = list(numbers)
    return pd.DataFrame(
        dict(
            image_number=numbers,
            area_px=area,
            range_extent=[float(range_extent(n)) for n in numbers],
            doppler_extent=100.0,
            doppler_spread=20.0,
            energy_db=40.0,
        )
    )


def test_time_course_takes_the_median_of_each_slice():
    # Range extent 10 in the first half of the drive (image numbers 2 to 25), 30 afterwards.
    course = drives.time_course(made_up_drive(lambda n: 10 if n < 26 else 30))
    assert course.shape == (4, drives.N_SLICES)
    assert np.allclose(course[0, :4], np.log1p(10)) and np.allclose(course[0, 4:], np.log1p(30))
    assert np.allclose(course[1], np.log1p(100)) and np.allclose(course[3], 4.0)  # 40 dB = 4 bel


def test_time_course_survives_missing_and_empty_images():
    # Image numbers 8 to 13 (slice 1) are missing from the drive altogether.
    kept = [n for n in range(2, 50) if not 8 <= n <= 13]
    course = drives.time_course(made_up_drive(lambda n: n, numbers=kept))
    assert np.isnan(course[:, 1]).all() and np.isfinite(course[:, [0, 2, 3, 4, 5, 6, 7]]).all()
    assert np.isclose(course[0, 0], np.median(np.log1p(np.arange(2, 8))))  # slice 0 = image numbers 2 to 7
    # A vehicle that was never found (0 pixels kept) gives a course with no value at all.
    never = drives.time_course(made_up_drive(lambda n: n, area=0.0))
    assert np.isnan(never).all()
    assert np.array_equal(drives.descriptor(never[None], "shape and level"), np.zeros((1, 36)))


def test_descriptor_splits_a_course_into_shape_and_level():
    # The worked example of the docstring: one row, one measurement, four slices.
    courses = np.array([[[3.0, np.nan, 5.0, 4.0]]])
    assert np.allclose(drives.descriptor(courses, "shape"), [[-1.0, 0.0, 1.0, 0.0]])
    assert np.allclose(drives.descriptor(courses, "shape and level"), [[-1.0, 0.0, 1.0, 0.0, 4.0]])
    assert np.allclose(drives.descriptor(courses, "shape", first_slices=3), [[-1.0, 0.0, 1.0]])
    assert (
        len(drives.descriptor_names("shape")) == 32 and len(drives.descriptor_names("shape and level")) == 36
    )


# --- 3. Made-up drives with a maneuver written into them -------------------------------------------
def made_up_table(rng, conditions=("quiet", "loud")) -> pd.DataFrame:
    """Two vehicles x four directions x four maneuvers x two conditions, 48 images each.

    The maneuver sets how the Doppler extent changes: flat for "straight", a bump in the
    middle for a left turn, a bump late for a right turn, a tall wide bump for a U-turn.
    The vehicle sets the size and the direction sets where the range extent starts, so a
    model has to read the change, not the size.
    """
    rows = []
    for vehicle, size in (("truck", 2.0), ("car", 1.0)):
        for d, direction in enumerate(DIRECTIONS):
            for maneuver in MANEUVERS:
                for condition in conditions:
                    for number in range(2, 50):
                        t = (number - 2) / 47.0  # 0 at the start of the drive, 1 at its end
                        bump = dict(
                            straight=0.0,
                            left_turn=3.0 * np.exp(-(((t - 0.5) / 0.1) ** 2)),
                            right_turn=3.0 * np.exp(-(((t - 0.8) / 0.1) ** 2)),
                            u_turn=6.0 * np.exp(-(((t - 0.5) / 0.25) ** 2)),
                        )[maneuver]
                        doppler = 40.0 * size * (1.0 + bump) * rng.uniform(0.9, 1.1)
                        rows.append(
                            dict(
                                vehicle=vehicle,
                                maneuver=maneuver,
                                direction=direction,
                                trajectory=f"{vehicle}/{maneuver}/{direction}",
                                condition=condition,
                                image_number=number,
                                area_px=500.0 * size,
                                range_extent=(30.0 + 20.0 * (d % 2)) * size * rng.uniform(0.9, 1.1),
                                doppler_extent=doppler,
                                doppler_spread=doppler / 4.0,
                                energy_db=40.0 + 10.0 * size + rng.normal(0.0, 1.0),
                            )
                        )
    return pd.DataFrame(rows)


def test_course_table_has_one_row_per_drive_and_condition():
    table = made_up_table(np.random.default_rng(3))
    per_drive, courses = drives.course_table(table)
    assert len(per_drive) == 2 * 4 * 4 * 2 and courses.shape == (64, 4, 8)
    assert per_drive["trajectory"].nunique() == 32 and (per_drive["images_found"] == 48).all()


def test_a_maneuver_is_recognized_from_a_direction_never_seen_and_shuffling_removes_it():
    rng = np.random.default_rng(4)
    per_drive, courses = drives.course_table(made_up_table(rng))
    rows = drives.descriptor(courses, "shape")
    classes = {name: k for k, name in enumerate(MANEUVERS)}

    def held_out_direction_score(maneuvers) -> float:
        labels = np.array([classes[m] for m in maneuvers])
        answered = np.empty(len(labels), dtype=int)
        for _, train, test in splits.leave_one_out(per_drive, "direction"):
            assert splits.shared_groups(per_drive, train, test) == 0
            answered[test] = (
                LogisticRegression(max_iter=2000).fit(rows[train], labels[train]).predict(rows[test])
            )
        return float(np.mean(answered == labels))

    assert held_out_direction_score(per_drive["maneuver"]) > 0.95
    shuffled = [held_out_direction_score(drives.shuffle_maneuvers(per_drive, rng)) for _ in range(5)]
    assert np.mean(shuffled) < 0.6  # with the labels dealt at random the courses explain far less


def test_shuffling_deals_labels_to_whole_drives_and_keeps_the_balance():
    per_drive, _ = drives.course_table(made_up_table(np.random.default_rng(5)))
    dealt = drives.shuffle_maneuvers(per_drive, np.random.default_rng(6))
    labelled = per_drive.assign(dealt=dealt)
    # Every condition of a drive carries the same dealt label.
    assert (labelled.groupby("trajectory")["dealt"].nunique() == 1).all()
    # Every vehicle still arrives from every direction once per maneuver.
    per_cell = labelled.drop_duplicates("trajectory").groupby(["vehicle", "direction"])["dealt"]
    assert all(sorted(cell) == sorted(MANEUVERS) for _, cell in per_cell)
    # The deal is a real shuffle, and the same seed gives the same deal.
    assert (labelled["dealt"] != labelled["maneuver"]).any()
    assert np.array_equal(dealt, drives.shuffle_maneuvers(per_drive, np.random.default_rng(6)))


def test_resampling_draws_whole_drives():
    per_drive, _ = drives.course_table(made_up_table(np.random.default_rng(7)))
    chosen = drives.resample_drives(per_drive, np.random.default_rng(8))
    assert len(chosen) == len(per_drive)  # 32 drives drawn, two rows (conditions) each
    drawn = per_drive.iloc[chosen]
    # A drive is in the draw with all of its rows or not at all (possibly several times).
    assert (drawn.groupby("trajectory").size() % 2 == 0).all()
    assert drawn["trajectory"].nunique() < 32  # drawing with replacement repeats some drives


def test_leave_one_pair_out_shares_neither_vehicle_nor_direction():
    per_drive, _ = drives.course_table(made_up_table(np.random.default_rng(9)))
    rounds = list(splits.leave_one_pair_out(per_drive, "vehicle", "direction"))
    assert len(rounds) == 8 and rounds[0][0] == "car / east"
    for _, train, test in rounds:
        assert not set(per_drive["vehicle"].iloc[train]) & set(per_drive["vehicle"].iloc[test])
        assert not set(per_drive["direction"].iloc[train]) & set(per_drive["direction"].iloc[test])
        assert len(train) == 3 * 4 * 2 and len(test) == 4 * 2  # 12 training drives, 4 test drives
    tested = np.concatenate([test for _, _, test in rounds])
    assert sorted(tested) == list(range(len(per_drive)))  # every row is tested exactly once


# --- 4. Measuring after noise removal, and the checks of a table ------------------------------------
def test_background_power_still_measures_the_background_after_noise_removal():
    rng = np.random.default_rng(10)
    # Complex noise with a mean power of 2.
    noise = rng.normal(size=(266, 1200)) + 1j * rng.normal(size=(266, 1200))
    # As stored: the median of the averaged power is the noise power, like the median rule.
    assert abs(features.background_power(noise) / 2.0 - 1.0) < 0.02
    assert abs(metrics.noise_power(noise) / 2.0 - 1.0) < 0.02
    # After a hard threshold nearly every pixel is exactly zero: the single-pixel median
    # says 0, while the averaged power still has a (much lower) typical level.
    cleaned = enhance.hard_threshold(noise, 2.0, k=2.0)
    assert metrics.noise_power(cleaned) == 0.0
    assert 0.0 < features.background_power(cleaned) < 0.5


def checked_table() -> pd.DataFrame:
    """One vehicle, four scenes, three conditions, with extents chosen so the check is known.

    In "same" every extent equals the cleanest file's. In "off" the range extent of the
    first two scenes is e = 2.718 times larger (an error of exactly 1) and the vehicle
    is not found in the last scene.
    """
    rows = []
    for k in range(4):
        base = dict(
            vehicle="car", direction="east" if k < 2 else "west", scene=f"car/straight/x/image{k:02d}"
        )
        rows.append(
            dict(base, condition=drives.CLEANEST, area_px=100.0, range_extent=10.0, doppler_extent=20.0)
        )
        rows.append(dict(base, condition="same", area_px=90.0, range_extent=10.0, doppler_extent=20.0))
        rows.append(
            dict(
                base,
                condition="off",
                area_px=0.0 if k == 3 else 50.0,
                range_extent=10.0 * np.e if k < 2 else 10.0,
                doppler_extent=20.0,
            )
        )
    return pd.DataFrame(rows)


def test_found_summary_counts_the_images_without_a_vehicle():
    found = drives.found_summary(checked_table())
    assert found.loc[("car", "same"), "share_not_found"] == 0.0
    assert found.loc[("car", "off"), "share_not_found"] == 0.25  # one of four images
    assert found.loc[("car", "off"), "median_pixels"] == 50.0


def test_extent_agreement_compares_every_scene_with_its_cleanest_file():
    agreement = drives.extent_agreement(checked_table()).set_index("condition")
    assert list(agreement.index) == ["off", "same"]  # the cleanest condition itself is skipped
    assert agreement.loc["same", "range_extent_median_error"] == 0.0
    assert agreement.loc["same", "share_found_in_both"] == 1.0
    # "off": three scenes are found in both files, with range errors 1, 1 and 0.
    assert agreement.loc["off", "share_found_in_both"] == 0.75
    assert np.isclose(agreement.loc["off", "range_extent_median_error"], 1.0)
    assert np.isclose(agreement.loc["off", "range_extent_share_far_off"], 2 / 3)
    assert agreement.loc["off", "doppler_extent_median_error"] == 0.0
    # Per direction: the two scenes that are off are the ones from the east.
    by_direction = drives.extent_agreement(checked_table(), by=("vehicle", "condition", "direction"))
    off = by_direction[by_direction["condition"] == "off"].set_index("direction")
    assert np.isclose(off.loc["east", "range_extent_median_error"], 1.0)
    assert (
        off.loc["west", "range_extent_median_error"] == 0.0 and off.loc["west", "share_found_in_both"] == 0.5
    )


def test_the_published_size_check_is_rebuilt_from_the_published_table():
    folder = Path(__file__).resolve().parents[1] / "results" / "drive_table"
    if not (folder / "images.csv.gz").exists():
        pytest.skip("the result tables are not part of this copy (for example inside the container)")
    rebuilt = drives.extent_agreement(pd.read_csv(folder / "images.csv.gz"))
    published = pd.read_csv(folder / "agreement.csv")
    assert list(rebuilt.columns) == list(published.columns)
    assert rebuilt[["vehicle", "condition"]].equals(published[["vehicle", "condition"]])
    numbers = [column for column in published.columns if column not in ("vehicle", "condition")]
    assert np.allclose(
        rebuilt[numbers].to_numpy(dtype=float), published[numbers].to_numpy(dtype=float), atol=5e-5
    )
