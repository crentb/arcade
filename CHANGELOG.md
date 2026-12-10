# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `arcade_isar.features`: `describe_target`, `target_excess` and `cut_factor`, a measurement on locally averaged power that keeps a weak vehicle measurable and gives it the same size at every noise level.
- `arcade_isar.drives`: the time course of a drive's measurements, two descriptors of it, the shuffling of maneuver labels among drives and the resampling of whole drives.
- `arcade_isar.splits.leave_one_pair_out`: rounds of testing that hold out a vehicle and a direction together.
- `scripts/14_build_drive_table.py`, `15_recognize_maneuver_from_drives.py` and `16_figure_maneuver_from_drives.py`, a `drives` part in `scripts/run_all.sh`, their result tables in `results/` and the figure `docs/figures/maneuver_from_drives.png`: the maneuver is recognized from how the image changes during a drive, where single images stay at chance.
- Twelve tests of the new measurement and of the time courses.
- Noise removal before measuring: `scripts/17_remove_noise_then_measure.py` rebuilds the drive table after the local Wiener gain or a trained gain network, `scripts/18_compare_noise_removal.py` compares the maneuver scores with those on the stored images (paired differences with ranges, and per direction), and `scripts/run_all.sh` has a fourth part, `drives_after_noise_removal`; their tables are in `results/` and the figure is `docs/figures/noise_removal_before_measuring.png`.
- `arcade_isar.features.background_power`, the level of the averaged power away from the vehicle, and `arcade_isar.drives.found_summary` and `extent_agreement`, the two checks of a table of measurements; four tests of them.

### Changed

- `scripts/07_recognize.py --skip-network` no longer needs the compact pictures, so it also runs on the drive table and gives the single-image scores on the same measurements.
- `scripts/14_build_drive_table.py` takes its two checks from `arcade_isar.drives`; its outputs are unchanged.

## [0.1.0] - 2026-12-09

### Added

- `arcade_isar.dataset`: an index of the simulated automotive inverse synthetic aperture radar (ISAR) archives parsed from their member paths, and readers that take one complex range-Doppler image straight out of a zip without unpacking it.
- `arcade_isar.radar`: the radar parameters of the data set and the axes they imply (Doppler in Hz, radial speed, range within the 20 m window).
- `arcade_isar.imaging`: decibel scaling, the image-to-pulse Fourier pair, pulse weighting, interleaved and contiguous sub-apertures, multi-look and block-mean power.
- `arcade_isar.metrics`: noise power from the median, peak signal-to-noise ratio (SNR), signal-to-error ratio and SNR gain against a clean reference, a tie-aware detection score, contrast, entropy and equivalent looks.
- `arcade_isar.enhance`: matched pulse weighting, soft and hard thresholding, a local Wiener gain, singular-value truncation, wavelet shrinkage, look and temporal averaging, and the oracle gain that marks the ceiling.
- `arcade_isar.learning.denoiser`: a U-Net that predicts a per-pixel gain, trainable with clean targets, noisy targets (Noise2Noise) or the two interleaved pulse halves of single recordings.
- `arcade_isar.features`, `arcade_isar.learning.classifier`, `arcade_isar.splits`: noise-level-independent image measurements, a compact convolutional classifier, and splits that hold out whole approach directions or vehicles.
- `arcade_isar.self_organizing_map`: a batch self-organizing map with U-matrix, class maps and quality measures.
- `arcade_isar.autofocus`: phase errors across the pulses, and minimum-entropy and phase-gradient autofocus, tested on point targets with known errors.
- `arcade_isar.simulate`: a point-scatterer simulator with known ground truth, used by the tests and the lessons.
- `arcade_isar.plotting`: the figure style shared by every figure.
- `arcade-isar` command line: `index`, `simulate`, `enhance`, `show`.
- Analysis scripts `scripts/00` to `scripts/13`, and `scripts/run_all.sh`, which runs them in order at the lowest priority and resumes where it stopped; the result tables in `results/` and the figures in `docs/figures`.
- A ten-lesson course in `docs/lessons` with generated exercise files and a checker (`arcade_isar.lessons`).
- A test that every abbreviation in a comment, docstring or document is spelled out in the same file.
- Continuous integration and release pipeline: tests on Python 3.10 to 3.14, gitleaks, bandit, pip-audit, distribution checks, container build with trivy scan and a software bill of materials (SBOM).
