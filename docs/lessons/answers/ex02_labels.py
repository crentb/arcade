"""
Lesson 2 - reading labels out of file names.

Author: Cameron Renteria

Purpose: the data set stores its labels in folder and file names. These functions pull
them out with plain string methods, then count images per label.
Run:     python ex02_labels.py
"""

from arcade_isar import lessons as checks


def condition_from_folder(name):
    """Return (impairment, level) from a folder name.

    "Results_with_AWGN_SNR_-5dB"                -> ("noise", -5.0)
    "Results_with_clutter_wind_velocity_2.5mps" -> ("clutter", 2.5)
    """
    # Hint: name.startswith(...) tells the two kinds apart; name.removeprefix(...) and
    # name.removesuffix(...) cut the fixed words away; float("+10") is 10.0.
    # >>> solution
    if name.startswith("Results_with_AWGN_SNR_"):
        return "noise", float(name.removeprefix("Results_with_AWGN_SNR_").removesuffix("dB"))
    if name.startswith("Results_with_clutter_wind_velocity_"):
        return "clutter", float(name.removeprefix("Results_with_clutter_wind_velocity_").removesuffix("mps"))
    raise ValueError(f"not a condition folder: {name}")
    # <<< solution


def image_number_from_filename(name):
    """Return the image number from a file name.

    "truck_left_turn_east_TD_CPI_02_FD.mat" -> 2

    The data set calls one image a coherent processing interval and writes it "CPI" in
    its file names, so the number after that label is the image number.
    """
    # Hint: name.split("_") gives a list of pieces; the number comes right after "CPI".
    # >>> solution
    pieces = name.split("_")
    return int(pieces[pieces.index("CPI") + 1])
    # <<< solution


def count_by(records, key):
    """Return a dict: how many records have each value of `key`.

    records is a list of dicts, e.g. [{"vehicle": "truck"}, {"vehicle": "truck"}, {"vehicle": "car"}]
    count_by(records, "vehicle") -> {"truck": 2, "car": 1}
    """
    # Hint: start with an empty dict; counts.get(value, 0) + 1 adds one whether or not
    # the value has been seen before.
    # >>> solution
    counts = {}
    for record in records:
        value = record[key]
        counts[value] = counts.get(value, 0) + 1
    return counts
    # <<< solution


if __name__ == "__main__":
    checks.run(checks.lesson02, __name__)
