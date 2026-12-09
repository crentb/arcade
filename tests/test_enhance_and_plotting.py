"""
Tests of the classical noise-removal methods and of the figure style.

Author: Cameron Renteria

Purpose: every method must raise the signal-to-error ratio of a noisy simulated scene,
none that only scales pixels may beat the best gain per pixel, and a saved figure must
follow the style rules (no grid, black text, nothing above the plot, the author in the
file's metadata).
"""

import numpy as np
import pytest

from arcade_isar import enhance, metrics, simulate


@pytest.fixture(scope="module")
def scene():
    return simulate.vehicle_scene(np.random.default_rng(10), shape=(96, 256), peak_signal_to_noise_db=18)


# --- 1. Methods that keep the phase ----------------------------------------------------------------
@pytest.mark.parametrize("name", list(enhance.COHERENT_METHODS))
def test_each_method_raises_the_signal_to_error_ratio(scene, name):
    estimate = enhance.COHERENT_METHODS[name](scene.noisy, scene.noise_power)
    assert estimate.shape == scene.noisy.shape and np.iscomplexobj(estimate)
    assert metrics.gain_db(estimate, scene.noisy, scene.clean) > 1.0


def test_no_scaling_method_beats_the_ceiling(scene):
    def gain(estimate):
        return metrics.gain_db(estimate, scene.noisy, scene.clean)

    ceiling = gain(enhance.best_real_gain(scene.noisy, scene.clean))
    ideal = gain(enhance.ideal_wiener_gain(scene.noisy, scene.clean, scene.noise_power))
    assert ceiling > ideal  # knowing the noise of each pixel beats knowing only the signal's power
    # These three multiply each pixel by a number between 0 and 1, so the ceiling binds them.
    for name in ("soft threshold (2 sigma)", "hard threshold (3 sigma)", "local Wiener (3 x 5)"):
        assert gain(enhance.COHERENT_METHODS[name](scene.noisy, scene.noise_power)) < ceiling
    # A gain of exactly 0 or exactly 1 everywhere cannot beat the best gain in between either.
    assert gain(np.zeros_like(scene.noisy)) < ceiling and gain(scene.noisy) < ceiling


def test_soft_threshold_is_the_closed_form():
    image = np.array([[3 + 4j, 0.5j, -2.0]])  # amplitudes 5, 0.5 and 2
    shrunk = enhance.soft_threshold(image, noise=1.0, k=1.0)  # every amplitude is reduced by 1
    assert np.allclose(np.abs(shrunk), [[4.0, 0.0, 1.0]])
    assert np.allclose(np.angle(shrunk[0, [0, 2]]), np.angle(image[0, [0, 2]]))  # the phase is kept


def test_matched_weighting_raises_the_peak(scene):
    before = metrics.peak_signal_to_noise_db(scene.noisy, scene.noise_power)
    after = metrics.peak_signal_to_noise_db(enhance.matched_weighting(scene.noisy), scene.noise_power)
    assert after > before


# --- 2. Methods that average powers ----------------------------------------------------------------
def test_averaging_images_helps_detection():
    rng = np.random.default_rng(11)
    first = simulate.vehicle_scene(rng, shape=(64, 128), peak_signal_to_noise_db=8)
    recordings = [simulate.add_noise(first.clean, first.noise_power, rng) for _ in range(5)]
    target = np.abs(first.clean) ** 2 > first.noise_power
    one = metrics.detection_score(enhance.single_power(recordings[0], first.noise_power), target)
    five = metrics.detection_score(enhance.temporal_power(recordings, first.noise_power), target)
    assert five > one
    looks = enhance.looks_power(recordings[0], first.noise_power, parts=4)
    assert looks.shape == first.clean.shape and (looks >= 0).all()


# --- 3. Figure style -------------------------------------------------------------------------------
def test_figure_follows_the_style_rules(tmp_path, scene):
    import matplotlib.pyplot as plt

    from arcade_isar import plotting

    assert plt.rcParams["axes.grid"] is False and plt.rcParams["text.color"] == "black"
    fig, ax = plt.subplots(figsize=(3, 2))
    full = np.zeros((266, 1200), dtype=complex)
    full[100:196, 400:656] = scene.noisy
    drawn = plotting.show_image(ax, full, vmin=-40, vmax=10)
    plotting.label_image(ax)
    plotting.letter(ax, "a", image=True)
    plotting.colorbar(fig, drawn, ax, "Power (dBm)")
    assert ax.get_title() == ""  # nothing above a plot
    assert ax.get_ylim() == (0.0, 20.0)  # range in metres, increasing upward
    assert ax.get_xlabel() == "Doppler (kHz)" and ax.get_ylabel() == "Range (m)"
    path = tmp_path / "panel.png"
    plotting.save(fig, path)
    from PIL import Image

    assert Image.open(path).info.get("Author") == "Cameron Renteria"
