"""
lessons.py - the checker behind the exercises in docs/lessons.

Author: Cameron Renteria

Purpose
-------
Each lesson has an exercise file of unfinished functions. Running that file calls the
matching check here, which tries every function on small known cases and prints, for
each function, whether it is done, not written yet, or not right yet (with a pointer).

Why this exists
---------------
Immediate, specific feedback is what makes practice work: write a function, run the
file, read one line. Keeping the checks in the package means an exercise file runs
anywhere the package is installed, and the same checks test the answer files every
time the code changes.

Inputs / Outputs
----------------
`run(check, module_name)` prints the report and returns the number of functions that
do not pass yet. Each `lessonNN(module)` returns a `Report`.

Side effects / non-obvious behaviour
------------------------------------
Checks never stop the program: an error inside a learner's function is caught and
reported as a line of the table. Lesson 8 is reported as skipped when PyTorch is not installed.
"""

from __future__ import annotations

import sys

import numpy as np


# --- 1. Report -------------------------------------------------------------------------------------
class Report:
    """The outcome of every check of one lesson."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str]] = []  # (function, status, note)

    def check(self, name: str, test) -> None:
        """Run one test function and record what happened."""
        try:
            test()
            self.rows.append((name, "ok", ""))
        except NotImplementedError:
            self.rows.append((name, "to do", "not written yet"))
        except AssertionError as err:
            self.rows.append((name, "not yet", str(err) or "the result is not what was expected"))
        except Exception as err:  # the learner's code failed: say how, do not crash
            self.rows.append((name, "error", f"{type(err).__name__}: {err}"))

    def skip(self, name: str, why: str) -> None:
        self.rows.append((name, "skipped", why))

    @property
    def passed(self) -> int:
        return sum(status == "ok" for _, status, _ in self.rows)

    @property
    def remaining(self) -> int:
        return sum(status not in ("ok", "skipped") for _, status, _ in self.rows)


def run(check, module_name: str) -> int:
    """Check the functions of the module named `module_name`, print the table, return what remains."""
    report = check(sys.modules[module_name])
    for name, status, note in report.rows:
        print(f"  {status:8s} {name}" + (f": {note}" if note else ""))
    print(f"{report.passed} of {len(report.rows)} pass")
    return report.remaining


def _noise(rng, shape, power=1.0):
    s = np.sqrt(power / 2.0)
    return rng.normal(0, s, shape) + 1j * rng.normal(0, s, shape)


# --- 2. Lesson 1: decibels ---------------------------------------------------------------------------
def lesson01(m) -> Report:
    r = Report()

    def power():
        got = m.power(np.array([3 + 4j, 1j, 2.0 + 0j]))
        assert np.allclose(got, [25.0, 1.0, 4.0]), "the power of 3+4j is 3*3 + 4*4 = 25"
        assert not np.iscomplexobj(got), "power is a real number"

    def to_db():
        assert np.allclose(
            m.to_db(np.array([1.0, 10.0, 100.0])), [0.0, 10.0, 20.0]
        ), "10 times more power is +10 dB"
        assert np.isclose(
            m.to_db(2.0, reference=4.0), -3.0103, atol=1e-3
        ), "half the reference is about -3 dB"

    def dbm_to_watts():
        assert np.isclose(m.dbm_to_watts(0.0), 1e-3), "0 dBm is one milliwatt"
        assert np.isclose(m.dbm_to_watts(-90.0), 1e-12), "-90 dBm is one million-millionth of a watt"

    def strongest_pixel():
        image = np.zeros((5, 7), dtype=complex)
        image[3, 2] = -6j
        image[1, 4] = 5.0
        got = m.strongest_pixel(image)
        assert tuple(got) == (
            3,
            2,
        ), "the largest power is at row 3, column 2 (a negative imaginary value still has power)"

    for name, test in (
        ("power", power),
        ("to_db", to_db),
        ("dbm_to_watts", dbm_to_watts),
        ("strongest_pixel", strongest_pixel),
    ):
        r.check(name, test)
    return r


# --- 3. Lesson 2: labels -----------------------------------------------------------------------------
def lesson02(m) -> Report:
    r = Report()

    def condition_from_folder():
        assert m.condition_from_folder("Results_with_AWGN_SNR_-5dB") == ("noise", -5.0)
        assert m.condition_from_folder("Results_with_AWGN_SNR_+10dB") == (
            "noise",
            10.0,
        ), "float('+10') is 10.0"
        assert m.condition_from_folder("Results_with_clutter_wind_velocity_2.5mps") == ("clutter", 2.5)

    def image_number_from_filename():
        assert m.image_number_from_filename("truck_left_turn_east_TD_CPI_02_FD.mat") == 2
        assert m.image_number_from_filename("fullsize_car_U_turn_west_TD_CPI_49_ISAR_with_noise.png") == 49

    def count_by():
        records = [{"vehicle": "truck"}, {"vehicle": "car"}, {"vehicle": "truck"}]
        assert m.count_by(records, "vehicle") == {"truck": 2, "car": 1}
        assert m.count_by([], "vehicle") == {}, "no records, no counts"

    for name, test in (
        ("condition_from_folder", condition_from_folder),
        ("image_number_from_filename", image_number_from_filename),
        ("count_by", count_by),
    ):
        r.check(name, test)
    return r


# --- 4. Lesson 3: noise and signal-to-noise ratio ------------------------------------------------------------------------
def lesson03(m) -> Report:
    from arcade_isar import metrics, simulate

    r = Report()
    rng = np.random.default_rng(0)
    scene = simulate.vehicle_scene(rng, shape=(64, 256), peak_signal_to_noise_db=25)

    def noise_power_from_median():
        got = m.noise_power_from_median(scene.noisy)
        assert np.isclose(got, metrics.noise_power(scene.noisy)), "median of the power divided by ln(2)"
        assert (
            abs(10 * np.log10(got / scene.noise_power)) < 0.5
        ), "the estimate should be within 0.5 dB of the true noise power"

    def peak_signal_to_noise_db():
        assert np.isclose(
            m.peak_signal_to_noise_db(scene.noisy), metrics.peak_signal_to_noise_db(scene.noisy), atol=1e-6
        )

    def signal_to_error_db():
        got = m.signal_to_error_db(scene.noisy, scene.clean)
        assert np.isclose(got, metrics.signal_to_error_db(scene.noisy, scene.clean), atol=1e-6)
        assert np.isclose(
            m.signal_to_error_db(np.zeros_like(scene.clean), scene.clean), 0.0
        ), "an all-zero estimate scores 0 dB"

    for name, test in (
        ("noise_power_from_median", noise_power_from_median),
        ("peak_signal_to_noise_db", peak_signal_to_noise_db),
        ("signal_to_error_db", signal_to_error_db),
    ):
        r.check(name, test)
    return r


# --- 5. Lesson 4: pulses -------------------------------------------------------------------------------
def lesson04(m) -> Report:
    from arcade_isar import imaging

    r = Report()
    rng = np.random.default_rng(1)
    x = _noise(rng, (8, 64))

    def doppler_axis_hz():
        f = m.doppler_axis_hz(1200, 0.1)
        assert len(f) == 1200 and f[600] == 0.0, "zero Doppler belongs at column n // 2"
        assert np.allclose(np.diff(f), 10.0), "one column is 1 / 0.1 s = 10 Hz wide"

    def image_to_pulses():
        assert np.allclose(
            m.image_to_pulses(x), imaging.image_to_pulses(x)
        ), "ifftshift first, then ifft, both along the last axis"

    def pulses_to_image():
        assert np.allclose(
            m.pulses_to_image(imaging.image_to_pulses(x)), x
        ), "going to pulses and back must return the image"

    def weight_pulses():
        w = np.hamming(64)
        assert np.allclose(
            m.weight_pulses(x, w), imaging.reweight_pulses(x, w)
        ), "scale the weights to a mean square of 1 first"
        assert np.allclose(m.weight_pulses(x, np.ones(64)), x), "weights of all ones change nothing"

    for name, test in (
        ("doppler_axis_hz", doppler_axis_hz),
        ("image_to_pulses", image_to_pulses),
        ("pulses_to_image", pulses_to_image),
        ("weight_pulses", weight_pulses),
    ):
        r.check(name, test)
    return r


# --- 6. Lesson 5: classical methods --------------------------------------------------------------------
def lesson05(m) -> Report:
    from arcade_isar import enhance

    r = Report()
    rng = np.random.default_rng(2)
    x = _noise(rng, (16, 32), power=2.0)

    def soft_threshold():
        tiny = np.array([[3 + 4j, 0.5j, -2.0 + 0j]])
        got = m.soft_threshold(tiny, 1.0, 1.0)
        assert np.allclose(np.abs(got), [[4.0, 0.0, 1.0]]), "amplitudes 5, 0.5, 2 shrink by 1 to 4, 0, 1"
        assert np.allclose(np.angle(got[0, [0, 2]]), np.angle(tiny[0, [0, 2]])), "the phase must not change"
        assert np.allclose(m.soft_threshold(x, 2.0, 2.0), enhance.soft_threshold(x, 2.0, 2.0))

    def wiener_gain():
        got = m.wiener_gain(np.array([0.5, 1.0, 3.0, 101.0]), 1.0)
        assert np.allclose(
            got, [0.0, 0.0, 2.0 / 3.0, 100.0 / 101.0]
        ), "signal = max(local - noise, 0); gain = signal / (signal + noise)"

    def best_setting():
        assert m.best_setting([1, 2, 3, 4], lambda k: -((k - 3) ** 2)) == 3, "the score is largest at 3"
        assert m.best_setting(["a"], lambda s: 0.0) == "a"

    for name, test in (
        ("soft_threshold", soft_threshold),
        ("wiener_gain", wiener_gain),
        ("best_setting", best_setting),
    ):
        r.check(name, test)
    return r


# --- 7. Lesson 6: figures --------------------------------------------------------------------------------
def lesson06(m) -> Report:
    import matplotlib.pyplot as plt

    from arcade_isar import plotting, simulate

    r = Report()
    allowed_colours = {
        c.lower()
        for c in (
            plotting.BLUE,
            plotting.ORANGE,
            plotting.GREEN,
            plotting.VERMILLION,
            plotting.SKY,
            plotting.PURPLE,
            plotting.YELLOW,
            plotting.BLACK,
        )
    }

    def texts(ax):
        return [t.get_text() for t in ax.texts]

    def envelope_figure():
        fig = m.envelope_figure(np.hamming(200), np.ones(200))
        try:
            data_axes = [ax for ax in fig.axes if ax.lines]
            assert len(data_axes) == 1, "one panel with both lines"
            ax = data_axes[0]
            assert len(ax.lines) == 2, "two lines: signal and noise"
            assert (
                ax.get_title() == "" and fig._suptitle is None
            ), "no title: the caption says what the panel shows"
            assert (
                ax.get_xlabel() == "Pulse number" and ax.get_ylabel() == "Relative amplitude"
            ), "axis labels as specified"
            assert (
                ax.get_legend() is not None and len(ax.get_legend().get_texts()) == 2
            ), "a legend with one entry per line"
            assert "a" in texts(ax), "the panel letter is missing: plotting.letter(ax, 'a')"
            assert not any(g.get_visible() for g in ax.get_xgridlines() + ax.get_ygridlines()), "no grid"
            colours = {str(line.get_color()).lower() for line in ax.lines}
            assert (
                colours <= allowed_colours
            ), "line colours come from the named colours in arcade_isar.plotting"
        finally:
            plt.close(fig)

    def image_figure():
        scene = simulate.vehicle_scene(
            np.random.default_rng(3),
            shape=(266, 1200),
            peak_signal_to_noise_db=25,
            length_rows=80,
            width_cols=200,
        )
        scale = 1e-4  # put the simulated amplitudes in the range of the real data
        fig = m.image_figure(scene.noisy * scale, scene.clean * scale)
        try:
            panels = [ax for ax in fig.axes if ax.images and ax.get_xlabel() == "Doppler (kHz)"]
            assert (
                len(panels) == 2
            ), "two image panels drawn with plotting.show_image and labelled with plotting.label_image"
            assert (
                panels[0].images[0].get_clim() == panels[1].images[0].get_clim()
            ), "both panels must share vmin and vmax"
            assert all(ax.get_title() == "" for ax in fig.axes), "no titles"
            assert "a" in texts(panels[0]) and "b" in texts(panels[1]), "panel letters a and b"
            assert (
                panels[0].get_ylabel() == "Range (m)" and panels[1].get_ylabel() == ""
            ), "the range label goes on the left panel only"
            bars = [ax for ax in fig.axes if ax not in panels]
            assert len(bars) == 1 and "dBm" in bars[0].get_ylabel(), "one colour bar labelled with its unit"
        finally:
            plt.close(fig)

    r.check("envelope_figure", envelope_figure)
    r.check("image_figure", image_figure)
    return r


# --- 8. Lesson 7: splits ----------------------------------------------------------------------------------
def lesson07(m) -> Report:
    r = Report()
    records = [
        dict(direction=d, trajectory=f"truck/{man}/{d}")
        for d in ("east", "north", "south", "west")
        for man in ("straight", "u_turn")
        for _ in range(5)
    ]

    def split_by_direction():
        train, test = m.split_by_direction(records, "west")
        assert len(train) == 30 and len(test) == 10, "40 records: 10 of them are 'west'"
        assert all(
            records[i]["direction"] == "west" for i in test
        ), "only 'west' records belong in the test list"
        assert sorted(train + test) == list(range(40)), "every record goes to exactly one side"

    def shared_drives():
        assert (
            m.shared_drives(records, list(range(0, 30)), list(range(30, 40))) == 0
        ), "a split by direction shares no drive"
        assert m.shared_drives(records, [0, 1, 2], [3, 4, 5]) == 1, "images 0-5 all belong to one drive"

    def random_split():
        train, test = m.random_split(40, 0.25, seed=0)
        assert len(test) == 10 and len(train) == 30, "a quarter of 40 images is 10"
        assert sorted(train + test) == list(range(40)), "every image goes to exactly one side"
        assert (train, test) == m.random_split(40, 0.25, seed=0), "the same seed must give the same split"

    for name, test in (
        ("split_by_direction", split_by_direction),
        ("shared_drives", shared_drives),
        ("random_split", random_split),
    ):
        r.check(name, test)
    return r


# --- 9. Lesson 8: the gain network ---------------------------------------------------------------------------
def lesson08(m) -> Report:
    r = Report()
    try:
        import torch
    except ImportError:
        for name in ("features", "gain_loss", "training_pair"):
            r.skip(name, "PyTorch is not installed")
        return r
    from arcade_isar import imaging, simulate
    from arcade_isar.learning import denoiser

    rng = np.random.default_rng(4)
    scene = simulate.vehicle_scene(rng, shape=(32, 64), peak_signal_to_noise_db=15)
    noisy = torch.from_numpy(scene.noisy).to(torch.complex64)
    clean = torch.from_numpy(scene.clean).to(torch.complex64)

    def features():
        got = m.features(noisy, scene.noise_power)
        assert torch.allclose(
            got, denoiser.features(noisy, scene.noise_power), atol=1e-5
        ), "decibels above the noise, clipped to [-30, 50], divided by 20"
        assert got.dtype == torch.float32 and got.min() >= -1.5 and got.max() <= 2.5

    def gain_loss():
        ones = torch.ones(noisy.shape)
        got = float(m.gain_loss(ones, noisy, clean, scene.noise_power))
        assert abs(got - 1.0) < 0.15, "with a gain of 1 the error is the noise itself: the loss is about 1"
        assert (
            float(m.gain_loss(ones, clean, clean, scene.noise_power)) < 1e-6
        ), "a perfect estimate has zero loss"

    def training_pair():
        full = np.zeros((16, 256), dtype=complex)
        full[:, 96:160] = simulate.vehicle_scene(rng, shape=(16, 64), peak_signal_to_noise_db=30).noisy
        a, b = m.training_pair(full)
        even, odd = imaging.split_interleaved(full, 2)
        assert a.shape == (16, 128), "each half covers the central half of the Doppler axis"
        assert np.allclose(a, even) and np.allclose(b, odd)

    for name, test in (("features", features), ("gain_loss", gain_loss), ("training_pair", training_pair)):
        r.check(name, test)
    return r


# --- 10. Lesson 9: recognition ---------------------------------------------------------------------------------
def lesson09(m) -> Report:
    r = Report()

    def extent():
        profile = np.zeros(100)
        profile[40:60] = 1.0
        assert m.extent(profile, 0.98) == 20, "a block of 20 equal bins has an extent of 20"
        assert m.extent(3.0 * profile, 0.98) == 20, "scaling a profile does not change its extent"
        narrow = np.r_[np.zeros(10), np.ones(4), np.zeros(10)]
        assert m.extent(narrow, 0.98) == 4, "a block of 4 bins has an extent of 4"

    def accuracy():
        assert m.accuracy([0, 1, 1, 0], [0, 1, 0, 0]) == 0.75, "three of four are right"

    def confusion_table():
        got = m.confusion_table([0, 0, 1, 1, 1], [0, 1, 1, 1, 0], 2)
        assert np.array_equal(got, [[1, 1], [1, 2]]), "rows are the truth, columns the prediction"

    def majority_vote():
        assert m.majority_vote([2, 0, 2, 1, 2]) == 2
        assert m.majority_vote([1, 0, 0, 1]) == 0, "on a tie the smallest label wins"

    for name, test in (
        ("extent", extent),
        ("accuracy", accuracy),
        ("confusion_table", confusion_table),
        ("majority_vote", majority_vote),
    ):
        r.check(name, test)
    return r


# --- 11. Lesson 10: self-organizing map ---------------------------------------------------------------------------
def lesson10(m) -> Report:
    r = Report()
    rng = np.random.default_rng(5)
    weights = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    samples = np.array([[1.0, 1.0], [9.0, 1.0], [0.5, 8.0], [9.5, -1.0]])
    grid_distance_squared = np.array(
        [[0.0, 1.0, 4.0], [1.0, 0.0, 1.0], [4.0, 1.0, 0.0]]
    )  # three nodes in a row

    def nearest_node():
        assert list(m.nearest_node(samples, weights)) == [
            0,
            1,
            2,
            1,
        ], "each sample goes to the closest weight vector"

    def neighbourhood():
        got = m.neighbourhood(np.array([0.0, 1.0, 4.0]), 1.0)
        assert np.allclose(got, np.exp([-0.0, -0.5, -2.0])), "exp(-d^2 / (2 sigma^2))"

    def batch_update():
        new = m.batch_update(samples, weights, grid_distance_squared, 0.05)
        # With a tiny sigma only the winning node is pulled: each node moves to the mean of its own samples.
        assert np.allclose(new[0], [1.0, 1.0]) and np.allclose(
            new[2], [0.5, 8.0]
        ), "with a tiny sigma a node moves to the mean of the samples it wins"
        assert np.allclose(new[1], [9.25, 0.0]), "node 1 wins two samples and moves to their mean"
        wide = m.batch_update(rng.normal(size=(50, 2)), weights, grid_distance_squared, 50.0)
        assert np.allclose(
            wide[0], wide[1], atol=0.05
        ), "with a huge sigma every node moves to (almost) the same overall mean"

    for name, test in (
        ("nearest_node", nearest_node),
        ("neighbourhood", neighbourhood),
        ("batch_update", batch_update),
    ):
        r.check(name, test)
    return r


CHECKS = {
    "ex01_decibels": lesson01,
    "ex02_labels": lesson02,
    "ex03_noise": lesson03,
    "ex04_pulses": lesson04,
    "ex05_classical": lesson05,
    "ex06_figures": lesson06,
    "ex07_splits": lesson07,
    "ex08_gain_network": lesson08,
    "ex09_recognition": lesson09,
    "ex10_self_organizing_map": lesson10,
}
