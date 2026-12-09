"""
Tests of the autofocus functions.

Author: Cameron Renteria

Purpose: check, on scenes whose phase error is known, that the entropy slope is the true
slope (compared with small finite steps), that both autofocus methods remove a known
error from isolated point targets (the case both methods are built for), that a lower
entropy is reached on a blurred vehicle scene, and that the two phase patterns autofocus
cannot see, a constant and a straight line, are not counted as error.

Why point targets: on the simulated vehicle scenes, with many scatterers in each range
bin, neither method recovers a large error reliably (see the docstring of
`autofocus.minimum_entropy`). Isolated points separate a coding error from that limit:
here both methods must succeed.
"""

import numpy as np

from arcade_isar import autofocus, imaging, simulate

N_RANGE, N_PULSES = 32, 256


def point_targets(seed: int = 0) -> np.ndarray:
    """An image with one point scatterer in each range bin, at a random Doppler position, and faint noise."""
    rng = np.random.default_rng(seed)
    m = np.arange(N_PULSES)
    pulses = np.zeros((N_RANGE, N_PULSES), complex)
    # One pass per range bin. Pass 1 might draw Doppler bin 44, strength 0.8 and a phase of
    # 2.1 rad, so row 0 becomes 0.8 * exp(i (2 pi 44 m / 256 + 2.1)): a pure tone over the
    # pulses, which is a single bright pixel in the image. Pass 2 does the same for row 1.
    for r in range(N_RANGE):
        doppler = rng.integers(-60, 60)
        strength = rng.uniform(0.5, 1.0)
        pulses[r] = strength * np.exp(2j * np.pi * doppler * m / N_PULSES + 1j * rng.uniform(0, 2 * np.pi))
    noise = 1e-3 * (rng.normal(size=pulses.shape) + 1j * rng.normal(size=pulses.shape))
    return imaging.pulses_to_image(pulses) + noise


# --- 1. The slope of the entropy -------------------------------------------------------------
def test_entropy_slope_matches_small_steps():
    rng = np.random.default_rng(3)
    scene = simulate.vehicle_scene(rng, shape=(N_RANGE, N_PULSES), peak_signal_to_noise_db=40)
    pulses = imaging.image_to_pulses(scene.noisy)
    correction = rng.normal(0.0, 0.3, N_PULSES)
    _, slope = autofocus.entropy_and_gradient(correction, pulses)
    step = 1e-6
    # Central differences at a few pulses: (E(c + h) - E(c - h)) / 2h for one pulse at a time.
    for m in (0, 17, 128, 255):
        up, down = correction.copy(), correction.copy()
        up[m] += step
        down[m] -= step
        numeric = (
            autofocus.entropy_and_gradient(up, pulses)[0] - autofocus.entropy_and_gradient(down, pulses)[0]
        ) / (2 * step)
        assert np.isclose(slope[m], numeric, rtol=1e-4, atol=1e-7 * np.abs(slope).max())


# --- 2. Both methods on the case they are built for ----------------------------------------------
def test_both_methods_remove_a_parabolic_error_from_point_targets():
    image = point_targets(0)
    truth = autofocus.quadratic_phase(N_PULSES, 6.0)  # 1.8 rad left after constant and slope are removed
    blurred = autofocus.apply_phase(image, truth)
    _, by_entropy = autofocus.minimum_entropy(blurred, iterations=200)
    _, by_gradient = autofocus.phase_gradient(blurred)
    assert autofocus.phase_error(np.zeros(N_PULSES), truth) > 1.7
    assert autofocus.phase_error(by_entropy, truth) < 0.01
    assert autofocus.phase_error(by_gradient, truth) < 0.05


def test_both_methods_remove_a_random_error_from_point_targets():
    image = point_targets(1)
    truth = autofocus.random_phase(N_PULSES, 1.0, 20.0, np.random.default_rng(4))
    blurred = autofocus.apply_phase(image, truth)
    _, by_entropy = autofocus.minimum_entropy(blurred, iterations=200)
    _, by_gradient = autofocus.phase_gradient(blurred)
    assert autofocus.phase_error(by_entropy, truth) < 0.01
    assert autofocus.phase_error(by_gradient, truth) < 0.1


# --- 3. A blurred vehicle scene ---------------------------------------------------------------
def test_minimum_entropy_lowers_the_entropy_of_a_blurred_vehicle():
    rng = np.random.default_rng(0)
    scene = simulate.vehicle_scene(rng, shape=(N_RANGE, N_PULSES), peak_signal_to_noise_db=40)
    blurred = autofocus.apply_phase(scene.noisy, autofocus.quadratic_phase(N_PULSES, 6.0))
    focused, _ = autofocus.minimum_entropy(blurred)
    zero = np.zeros(N_PULSES)
    before = autofocus.entropy_and_gradient(zero, imaging.image_to_pulses(blurred))[0]
    after = autofocus.entropy_and_gradient(zero, imaging.image_to_pulses(focused))[0]
    assert after < before - 0.3


# --- 4. What autofocus cannot see ------------------------------------------------------------
def test_constant_and_slope_are_not_counted_as_error():
    truth = autofocus.random_phase(N_PULSES, 1.0, 20.0, np.random.default_rng(5))
    m = np.arange(N_PULSES)
    shifted = truth + 2.5 + 0.03 * m  # a constant and a straight line added
    assert autofocus.phase_error(shifted, truth) < 1e-9
    # The random phase is built with its own constant and slope removed, at the asked size.
    assert np.isclose(np.sqrt(np.mean(truth**2)), 1.0)
    assert abs(np.polyfit(m, truth, 1)[0]) < 1e-9
