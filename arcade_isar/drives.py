"""
drives.py - follow one vehicle through a whole drive: the time course of its measurements.

Author: Cameron Renteria

Purpose
-------
Turn the images of one drive (about 47 images, 0.1 s apart) into one row of numbers
that says how the vehicle's image changed during the drive, and provide what an honest
test of such rows needs: the shuffling of maneuver labels among drives, and resampling
of whole drives for an uncertainty range.

Why this exists
---------------
A maneuver is something a vehicle does over seconds, and one image is a tenth of a
second. A turning vehicle shows its long side to the radar first along range and then
across it, and its image widens in Doppler while it turns. Those changes are the
signature of the maneuver, and they exist only in the sequence of images.

Inputs
------
A table with one row per image, as written by scripts/14_build_drive_table.py: the
labels `vehicle`, `maneuver`, `direction`, `trajectory`, `condition`, `image_number`,
the column `area_px` (pixels of the image that belong to the vehicle; 0 = not found),
and the measurements named in COURSE_MEASUREMENTS.

Outputs
-------
`time_course`    one drive under one condition -> array (measurements, slices)
`course_table`   every drive and condition -> a table of drives and an array of courses
`descriptor`     courses -> the rows of numbers a classifier is given
`shuffle_maneuvers`, `resample_drives`   the two tools for honest statistics
`found_summary`, `extent_agreement`      two checks of a table of measurements: is the
                 vehicle found, and does it come out the same size under every condition

Words used here
---------------
drive       one vehicle doing one maneuver from one direction (a "trajectory" in the table)
slice       a stretch of 0.6 s of a drive: six consecutive image numbers
course      the value of one measurement in each slice, in time order
shape       a course minus its own mean: how the measurement changes, not how big it is
level       the mean of a course: how big the measurement is over the whole drive

Side effects / non-obvious behaviour
------------------------------------
* Slices are set by image number, not by counting rows, so a drive with a missing image
  still has every slice at the right time. The data set numbers images from 2 to 49.
* An image in which the vehicle was not found (`area_px` = 0) is left out of its slice.
  A slice with no usable image takes the mean of the drive's other slices, which is 0 in
  the shape: "no change seen there".
* The eight conditions of a drive show the same vehicle at the same instants. They are
  never independent samples; every statistic here treats the drive as the unit.
"""

from __future__ import annotations

import numpy as np

FIRST_IMAGE_NUMBER = 2  # the data set numbers the images of a drive from 2 to 49
SECONDS_PER_IMAGE = 0.1  # one image per coherent processing interval of 0.1 s
IMAGES_PER_SLICE = 6  # one slice = six consecutive image numbers = 0.6 s
N_SLICES = 8  # 8 slices x 6 images = 48 image numbers: the whole drive, 4.8 s
# The measurements followed through a drive, and how each is scaled:
#   "log"   natural logarithm of (1 + value): a doubling counts the same for a small and
#           a large vehicle, and a value of 0 stays 0
#   "bel"   decibels divided by 10, so that all four courses have similar spans
COURSE_MEASUREMENTS = {
    "range_extent": "log",  # bins along range that hold the vehicle: its side facing the radar
    "doppler_extent": "log",  # bins along Doppler: grows with how fast the vehicle turns
    "doppler_spread": "log",  # power-weighted width in Doppler: the same, less swayed by wheels
    "energy_db": "bel",  # total power of the vehicle: changes with distance and with the side shown
}
DESCRIPTORS = ("shape", "shape and level")
CLEANEST = "clutter_2.5mps"  # the condition without receiver noise and with the weakest clutter
FAR_OFF = 0.5  # an extent counts as far off when its error exceeds this: a factor of 1.65


# --- 1. One drive -> its time course -------------------------------------------------------------
def time_course(drive, n_slices: int = N_SLICES) -> np.ndarray:
    """The median of each measurement in each time slice of one drive: array (measurements, slices).

    `drive` holds the rows of one drive under one condition. Not-a-number marks a slice
    in which no image showed the vehicle.

    The two loops visit every measurement and, for each, every slice. For a drive whose
    image numbers run from 2 to 49:
      measurement 1 ("range_extent"), slice 0: image numbers 2 to 7  -> median of their
                                                six values of log(1 + range extent)
      measurement 1, slice 1:                  image numbers 8 to 13 -> the next median
      ... slice 7 holds image numbers 44 to 49; then the same for "doppler_extent".
    The median, not the mean, is taken so that one badly measured image in a slice
    (noise mistaken for the vehicle) does not move the slice.
    """
    numbers = drive["image_number"].to_numpy()
    slice_of = (numbers - FIRST_IMAGE_NUMBER) // IMAGES_PER_SLICE  # which slice each image belongs to
    found = drive["area_px"].to_numpy() > 0  # images in which the vehicle was found
    course = np.full((len(COURSE_MEASUREMENTS), n_slices), np.nan)
    for m, (name, scale) in enumerate(COURSE_MEASUREMENTS.items()):
        values = drive[name].to_numpy(dtype=np.float64)
        values = np.log1p(np.maximum(values, 0.0)) if scale == "log" else values / 10.0
        for k in range(n_slices):
            chosen = (slice_of == k) & found
            if chosen.any():
                course[m, k] = np.median(values[chosen])
    return course


def course_table(table, n_slices: int = N_SLICES):
    """Every drive under every condition: (table of drives, array of courses).

    The table has one row per (drive, condition) with its labels; row i of the array,
    shaped (rows, measurements, slices), is the time course of row i of the table.
    """
    import pandas as pd  # imported here so that the other functions need only NumPy

    labels, courses = [], []
    grouped = table.groupby(["trajectory", "condition"], sort=True)
    for (trajectory, condition), drive in grouped:
        first = drive.iloc[0]
        labels.append(
            dict(
                trajectory=trajectory,
                condition=condition,
                vehicle=first["vehicle"],
                maneuver=first["maneuver"],
                direction=first["direction"],
                images=len(drive),
                images_found=int((drive["area_px"] > 0).sum()),
            )
        )
        courses.append(time_course(drive, n_slices))
    return pd.DataFrame(labels), np.stack(courses)


# --- 2. Courses -> the numbers a classifier is given ---------------------------------------------
def descriptor(courses: np.ndarray, kind: str = "shape", first_slices: int | None = None) -> np.ndarray:
    """One row of numbers per drive from its courses: array (rows, numbers).

    kind = "shape"            each course minus its own mean: 4 measurements x 8 slices = 32 numbers.
                              Says only how the image changed, so a large and a small
                              vehicle doing the same maneuver get similar rows.
    kind = "shape and level"  the same 32 numbers plus the mean of each course: 36 numbers.
                              The level adds how wide in Doppler the vehicle was overall,
                              which tells how much it turned, but it also grows with the
                              size of the vehicle.
    first_slices              use only the first so-many slices (the drive seen for a
                              shorter time); None = all.

    Worked example for one course of four slices, [3.0, not found, 5.0, 4.0]:
      mean of the slices that have a value: (3 + 5 + 4) / 3 = 4.0   <- the level
      the empty slice takes that mean:      [3.0, 4.0, 5.0, 4.0]
      minus the level:                      [-1.0, 0.0, 1.0, 0.0]   <- the shape
    A course with no value at all becomes a shape of zeros and a level of 0.
    """
    if kind not in DESCRIPTORS:
        raise ValueError(f"kind must be one of {DESCRIPTORS}, not {kind!r}")
    courses = courses if first_slices is None else courses[:, :, :first_slices]
    has_value = np.isfinite(courses)
    counts = has_value.sum(axis=2, keepdims=True)  # slices with a value, per row and measurement
    level = np.where(has_value, courses, 0.0).sum(axis=2, keepdims=True) / np.maximum(counts, 1)
    shape = np.where(has_value, courses - level, 0.0)  # an empty slice sits at the level: shape 0
    rows = shape.reshape(len(courses), -1)
    if kind == "shape and level":
        rows = np.concatenate([rows, level[:, :, 0]], axis=1)
    return rows


def descriptor_names(kind: str = "shape", n_slices: int = N_SLICES) -> list[str]:
    """The name of each number of a descriptor row, in order (for tables and for reading a model)."""
    names = [f"{name}_slice{k}" for name in COURSE_MEASUREMENTS for k in range(n_slices)]
    if kind == "shape and level":
        names += [f"{name}_level" for name in COURSE_MEASUREMENTS]
    return names


# --- 3. Honest statistics: the drive is the unit -------------------------------------------------
def shuffle_maneuvers(drives, rng: np.random.Generator) -> np.ndarray:
    """Maneuver labels dealt at random among the drives: one new label per row of `drives`.

    The question a shuffle answers: "how well would this whole procedure score if the
    time courses said nothing about the maneuver?" The labels are shuffled

      * among drives, not among rows: the eight conditions of a drive keep one label,
        because they are the same drive;
      * within each vehicle and direction: every vehicle arrives from every direction
        once per maneuver, and a shuffle keeps that balance, so each round of a
        held-out test still trains on equally many drives of every maneuver.

    Worked example for the four truck drives that arrive from the east. Their true
    maneuvers, in the order left turn, right turn, straight, U-turn, might be dealt
    back as U-turn, left turn, right turn, straight: every row of the "left turn"
    drive is now labelled "U-turn", and so on. The next cell (truck, north) gets its
    own independent deal.
    """
    # One row per drive (its vehicle, direction and true maneuver), whatever the number of
    # conditions it has in `drives`.
    per_drive = drives.groupby("trajectory", sort=True)[["vehicle", "direction", "maneuver"]].first()
    dealt: dict[str, str] = {}  # drive name -> the maneuver label it is dealt
    for _, cell in per_drive.groupby(["vehicle", "direction"], sort=True):
        dealt.update(zip(cell.index, rng.permutation(cell["maneuver"].to_numpy())))
    return np.array([dealt[name] for name in drives["trajectory"]], dtype=object)


def resample_drives(drives, rng: np.random.Generator) -> np.ndarray:
    """Row numbers of a random resample of whole drives, drawn with replacement.

    Used for an uncertainty range (a "bootstrap"): draw as many drives as there are,
    allowing repeats, take every row of each drawn drive, and recompute the score; the
    spread of the score over many such draws shows how much it depends on which drives
    happened to be in the set. With drives A, B, C, one draw might be B, B, C: the rows
    of drive B appear twice and those of drive A not at all.
    """
    trajectories = drives["trajectory"].to_numpy()
    names = np.unique(trajectories)
    rows_of = {name: np.flatnonzero(trajectories == name) for name in names}
    drawn = rng.choice(names, size=len(names), replace=True)
    return np.concatenate([rows_of[name] for name in drawn])


# --- 4. Checks of a table of measurements --------------------------------------------------------
def found_summary(table):
    """Per vehicle and condition: the median number of pixels kept, and the share of images with none.

    `area_px` is the number of pixels a measurement kept as vehicle; 0 means the vehicle
    was not found in that image.
    """
    return (
        table.assign(not_found=table["area_px"] == 0)
        .groupby(["vehicle", "condition"])
        .agg(median_pixels=("area_px", "median"), share_not_found=("not_found", "mean"))
        .round(3)
    )


def extent_agreement(table, by: tuple[str, ...] = ("vehicle", "condition"), cleanest: str = CLEANEST):
    """Does a vehicle come out the same size under every condition? One row per group of `by`.

    Every scene exists under all eight conditions, with the same vehicle at the same
    instant. The extents measured in a degraded file are compared with those measured
    in the cleanest file of the same scene:
        error = | natural logarithm of (extent in the degraded file / extent in the cleanest file) |
    0 means the same size, 0.1 about 10 % off, 0.69 a factor of two. For each group the
    table gives the median and the 90th percentile of the error and the share of scenes
    that are far off (error above FAR_OFF), for the range extent and the Doppler extent.

    One pass per group; with the default `by`:
      pass 1: car, 10 m/s clutter: its 749 scenes against the same 749 scenes at 2.5 m/s
      pass 2: car, 5 m/s clutter ... and so on. The cleanest condition itself is skipped.
    Scenes in which the vehicle was not found in either file are left out of the errors;
    `share_found_in_both` says how many remain.
    """
    import pandas as pd  # imported here so that the functions above need only NumPy

    reference = table[table["condition"] == cleanest].set_index("scene")
    rows = []
    for key, part in table.groupby(list(by)):
        labels = dict(zip(by, key))
        if labels.get("condition", part["condition"].iloc[0]) == cleanest:
            continue
        part = part[part["condition"] != cleanest].set_index("scene")
        same_scenes = reference.loc[part.index]  # the same scenes, in the same order
        both = (part["area_px"].to_numpy() > 0) & (same_scenes["area_px"].to_numpy() > 0)
        row = dict(**labels, scenes=len(part), share_found_in_both=both.mean())
        for name in ("range_extent", "doppler_extent"):
            error = np.abs(np.log(part[name].to_numpy()[both] / same_scenes[name].to_numpy()[both]))
            row[f"{name}_median_error"] = np.median(error) if both.any() else np.nan
            row[f"{name}_90th_percentile_error"] = np.percentile(error, 90) if both.any() else np.nan
            row[f"{name}_share_far_off"] = np.mean(error > FAR_OFF) if both.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)
