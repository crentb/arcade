"""
Tests of the image-to-pulse transforms and of the quality measures.

Author: Cameron Renteria

Purpose: check the properties the noise work relies on, on simulated scenes whose clean
image is known: exact round trips, the predicted gain of matched weighting, independent
noise in the two halves of a split recording, and measures that return the values they
are defined to return.
"""

import numpy as np

from arcade_isar import imaging, metrics, simulate


def white_noise(rng, shape, power=1.0):
    """Complex Gaussian noise of the given mean power per pixel."""
    spread = np.sqrt(power / 2.0)
    return rng.normal(0, spread, shape) + 1j * rng.normal(0, spread, shape)


# --- 1. Transforms -------------------------------------------------------------------------------
def test_image_pulse_round_trip_is_exact():
    rng = np.random.default_rng(1)
    image = white_noise(rng, (16, 64))
    assert np.allclose(imaging.pulses_to_image(imaging.image_to_pulses(image)), image)


def test_signal_envelope_is_hamming_and_noise_envelope_is_flat():
    rng = np.random.default_rng(2)
    # The envelope of one scene is rough (its few scatterers beat against each other),
    # so the taper is read from the mean over many scenes, as it was on the real data.
    power = np.zeros(256)
    for _ in range(40):
        scene = simulate.vehicle_scene(rng, shape=(32, 256), peak_signal_to_noise_db=60)
        power += np.mean(np.abs(imaging.image_to_pulses(scene.clean)) ** 2, axis=0)
    envelope = np.sqrt(power / power.max())
    assert np.sqrt(np.mean((envelope - np.hamming(256)) ** 2)) < 0.06  # the taper the simulator applied
    assert envelope[0] < 0.2 and envelope[-1] < 0.2 and envelope[128] > 0.9
    flat = imaging.pulse_envelope(white_noise(rng, (256, 256)))
    assert flat.min() > 0.8  # white noise carries no taper


def test_matched_weighting_gain_matches_theory():
    # One scatterer exactly on a pixel: weighting the pulses by the Hamming taper once
    # more must raise the peak-to-noise ratio by mean(w^2) / mean(w)^2 (the noise power
    # is unchanged, because the weights have a mean square of 1).
    clean = simulate.scatterer_image([8], [32], [1.0], shape=(16, 64))
    weighted = imaging.reweight_pulses(clean, np.hamming(64))
    gain = 20 * np.log10(np.abs(weighted).max() / np.abs(clean).max())
    assert np.isclose(gain, imaging.matched_weight_gain_db(np.hamming(64)), atol=1e-6)
    # For the 1200 pulses of the real data the predicted gain is 1.34 dB.
    assert np.isclose(imaging.matched_weight_gain_db(np.hamming(1200)), 1.34, atol=0.01)
    rng = np.random.default_rng(3)
    noise = white_noise(rng, (64, 512))
    assert np.isclose(np.mean(np.abs(imaging.reweight_pulses(noise, np.hamming(512))) ** 2), 1.0, rtol=0.05)


def test_interleaved_halves_share_the_signal_and_not_the_noise():
    rng = np.random.default_rng(4)
    shape = (32, 256)
    # Scatterers confined to the central half of the Doppler axis, so nothing folds over.
    rows = rng.uniform(4, 28, 12)
    cols = rng.uniform(128 - 50, 128 + 50, 12)
    clean = simulate.scatterer_image(rows, cols, np.ones(12), shape)
    even, odd = imaging.split_interleaved(clean, 2)
    assert even.shape == (32, 128)
    # The halves agree to better than 1 % of the peak (the remainder comes from
    # scatterers that fall between Doppler bins), and each holds the central band at
    # half amplitude.
    assert np.allclose(even, odd, atol=1e-2 * np.abs(even).max())
    assert np.allclose(even, clean[:, 64:192] / 2, atol=1e-2 * np.abs(even).max())
    noise_even, noise_odd = imaging.split_interleaved(white_noise(rng, (128, 256)), 2)
    match = np.abs(np.vdot(noise_even, noise_odd)) / np.sqrt(
        np.vdot(noise_even, noise_even).real * np.vdot(noise_odd, noise_odd).real
    )
    assert match < 0.05  # the noise of the two halves is independent


def test_averaging_looks_keeps_the_noise_level_and_smooths_it():
    rng = np.random.default_rng(5)
    noise = white_noise(rng, (128, 256), power=2.0)
    one_look = np.abs(noise) ** 2
    four_looks = imaging.multilook_power(noise, 4)
    assert np.isclose(four_looks.mean(), 2.0, rtol=0.05)  # the same mean noise power
    everywhere = np.ones_like(one_look, dtype=bool)
    assert 0.8 < metrics.equivalent_looks(one_look, everywhere) < 1.2
    assert metrics.equivalent_looks(four_looks, everywhere) > 3.0  # about four looks


def test_block_mean_power_shape_and_value():
    image = np.ones((266, 1200), dtype=complex) * 2.0
    pooled = imaging.block_mean_power(image, 2, 4)
    assert pooled.shape == (133, 300) and np.allclose(pooled, 4.0)


def test_decibel_helpers_agree_with_each_other():
    assert np.isclose(imaging.power_db(np.array([10.0])), 20.0)  # an amplitude of 10 is a power of 100
    assert np.isclose(imaging.power_dbm(np.array([1.0])), 30.0)  # 1 watt is 30 dBm
    assert np.isclose(imaging.dbm_to_power(-90.0), 1e-12)


# --- 2. Measures -----------------------------------------------------------------------------------
def test_noise_power_from_the_median_ignores_the_target():
    rng = np.random.default_rng(6)
    scene = simulate.vehicle_scene(rng, shape=(64, 256), peak_signal_to_noise_db=30)
    assert np.isclose(metrics.noise_power(scene.noisy), scene.noise_power, rtol=0.08)
    assert np.isclose(metrics.peak_signal_to_noise_db(scene.noisy), 30.0, atol=1.5)


def test_signal_to_error_and_gain():
    rng = np.random.default_rng(7)
    scene = simulate.vehicle_scene(rng, shape=(64, 128), peak_signal_to_noise_db=15)
    # An all-zero estimate scores exactly 0 dB: its error is the signal itself.
    assert metrics.signal_to_error_db(np.zeros_like(scene.clean), scene.clean) == 0.0
    assert metrics.signal_to_error_db(scene.clean, scene.clean) > 200.0
    assert np.isclose(metrics.gain_db(scene.noisy, scene.noisy, scene.clean), 0.0)
    mask = metrics.far_doppler_mask(scene.clean.shape, guard_bins=4)
    assert mask.sum() == 64 * (128 - 9) and not mask[:, 64].any()


def test_detection_score_limits():
    rng = np.random.default_rng(8)
    target = np.zeros(1000, dtype=bool)
    target[:100] = True
    assert metrics.detection_score(target.astype(float), target) == 1.0
    assert abs(metrics.detection_score(rng.uniform(size=1000), target) - 0.5) < 0.08
    assert np.isnan(metrics.detection_score(np.ones(10), np.zeros(10, dtype=bool)))
    # All values equal (an image thresholded to zero): every comparison is a tie -> 0.5.
    assert metrics.detection_score(np.zeros(1000), target) == 0.5
    # The worked example in the function's docstring.
    brightness = np.array([0.1, 0.9, 0.4, 0.4, 0.2])
    assert np.isclose(metrics.detection_score(brightness, np.array([0, 1, 1, 0, 0], dtype=bool)), 5.5 / 6)


def test_contrast_and_entropy_prefer_the_clean_image():
    rng = np.random.default_rng(9)
    scene = simulate.vehicle_scene(rng, shape=(64, 128), peak_signal_to_noise_db=10)
    clean, noisy = np.abs(scene.clean) ** 2, np.abs(scene.noisy) ** 2
    assert metrics.image_contrast(clean) > metrics.image_contrast(noisy)
    assert metrics.image_entropy(clean) < metrics.image_entropy(noisy)
    one_pixel = np.zeros(16)
    one_pixel[3] = 1.0
    assert metrics.image_entropy(one_pixel) == 0.0  # all the power in one pixel
    assert np.isclose(metrics.image_entropy(np.ones(16)), np.log(16))  # spread evenly over 16 pixels
