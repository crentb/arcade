# ARCADE

Automotive Radar Classification And DEnoising: raising the signal-to-noise ratio of inverse synthetic aperture radar (ISAR) images of road vehicles, and recognizing the vehicle and its maneuver, in one tested Python package.

[![CI](https://github.com/crentb/arcade/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/crentb/arcade/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10--3.14-blue)](https://github.com/crentb/arcade/blob/main/pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/crentb/arcade/blob/main/LICENSE)

ARCADE works on the complex range-Doppler images of a public, simulated 77 GHz automotive radar data set (Pandey and Ram, IEEE DataPort). It is organized around two questions. How far can the signal-to-noise ratio (SNR) of a single radar image be raised, and how close do methods that never see a clean image come to one trained on clean images? And what can a single image say about the vehicle and its maneuver, and what does following the whole drive add, once the test is built so that no drive appears in both training and testing? Every number in this repository is produced by the scripts in [scripts/](https://github.com/crentb/arcade/tree/main/scripts), which read the published archives directly, and every figure is drawn by those scripts.

## Methods

| Task | Method | Clean image needed | Entry point |
|:--|:--|:--|:--|
| Raise the SNR, classical | Matched pulse weighting, soft and hard thresholding, a local Wiener gain, singular-value truncation, wavelet shrinkage, averaging of looks and of neighbouring images in time | no | `arcade_isar.enhance` |
| Raise the SNR, learned | A U-Net of 164,161 weights that predicts a gain between 0 and 1 for every pixel, trained three ways: on clean targets, on noisy targets (Noise2Noise), and on single recordings whose pulses are split into two interleaved halves with independent noise | only for clean targets | `arcade_isar.learning.denoiser`, `scripts/04_train_denoiser.py` |
| Recognize vehicle and maneuver | Logistic regression, a support vector machine and a random forest on 42 measurements that do not depend on the noise level; a compact convolutional network on pooled pictures; whole approach directions held out for testing | labels | `arcade_isar.features`, `arcade_isar.splits`, `arcade_isar.learning.classifier` |
| Recognize the maneuver from a whole drive | The time course of four measurements in eight slices of 0.6 s, taken on locally averaged power so that the weak car stays measurable; logistic regression and a random forest; a direction, a vehicle, or both held out; every score compared with the same test on shuffled labels; the same again after the noise has been removed from the images by the Wiener gain or a gain network | labels | `arcade_isar.drives`, `scripts/15_recognize_maneuver_from_drives.py`, `scripts/17_remove_noise_then_measure.py` |
| Organize without labels | A self-organizing map of 14 x 20 nodes over the same 42 measurements | none | `arcade_isar.self_organizing_map` |
| Remove motion blur | Minimum-entropy and phase-gradient autofocus (tested; not yet used for a result) | none | `arcade_isar.autofocus` |
| Test with known truth | A point-scatterer simulator | none | `arcade_isar.simulate` |

The settings of every method are in [docs/METHODS.md](https://github.com/crentb/arcade/blob/main/docs/METHODS.md). What the data files contain, measured rather than assumed (axes, scale, noise floors, the taper across the pulses), is in [docs/DATA.md](https://github.com/crentb/arcade/blob/main/docs/DATA.md), and a survey of where ISAR research is heading is in [docs/LITERATURE.md](https://github.com/crentb/arcade/blob/main/docs/LITERATURE.md). The results, each traced to a table in [results/](https://github.com/crentb/arcade/tree/main/results), are in [docs/RESULTS.md](https://github.com/crentb/arcade/blob/main/docs/RESULTS.md).

## Results

![Gain in signal-to-error ratio and detection score of every classical method and of the three networks at the four noise levels](https://raw.githubusercontent.com/crentb/arcade/main/docs/figures/noise_methods.png)

*Gain in signal-to-error ratio (a) and detection score (b) of every classical method and of the three networks at the four noise levels of the data set; means over 160 test scenes.*

- **Raising the SNR.** A gain network of 164,161 weights beats every classical method by 2.2 to 3.9 dB and comes within 1 dB of the ideal Wiener gain, which needs the clean image. Trained without any clean image, on noisy targets or on the two halves of single recordings, it gives up only 0.03 to 0.16 dB.
- **Vehicle.** With whole approach directions held out for testing, the best models tell the truck from the full-size car on 99.6 % of single images, and on at least 99 % at every noise and clutter level.
- **Maneuver.** A single image does not tell the maneuver: with held-out directions every model scores 0.22 to 0.25, no better than always answering the most common maneuver (0.255). A random split of images, which puts the same drives into training and testing, inflates this to 0.92.
- **Maneuver from a whole drive.** Given how the image changes during the 4.8 s of a drive, a random forest names the maneuver correctly 61 % of the time for drives from a direction it never saw (0.475 to 0.748 when whole drives are resampled), 68 % for a vehicle it never saw and 56 % when both are new. Single images measured the same way stay at 0.22 to 0.27, and none of 200 shuffles of the labels reached any of these scores. Turning widens the image in Doppler, and each maneuver does so at its own time and for its own length of time ([figure](https://github.com/crentb/arcade/blob/main/docs/figures/maneuver_from_drives.png)). The limits: 32 drives, and left turns often taken for U-turns.
- **Where the two halves meet.** At the noisiest level the weak car is lost: it goes unfound in a quarter of its images and its measured length is off by a factor of 3.0. Running a gain network on the images first restores the measurement (found in 95 % of the images, length within 11 %), and the network trained without any clean image does nearly as well; the classical Wiener gain does not. The car's maneuver accuracy at that level rises from 0.31 to 0.44, but with 16 car drives the range of that rise includes zero ([figure](https://github.com/crentb/arcade/blob/main/docs/figures/noise_removal_before_measuring.png)).
- **Without labels.** A self-organizing map of the 42 measurements separates the two vehicles (purity 0.98).

The final run (9 December 2026) took about two hours on one desktop computer with four processor cores and no graphics processor; the whole-drive parts were added on 10 December 2026 and take about 20 minutes as stored and about 80 minutes after noise removal on the same computer. Every number is traced to its table in [docs/RESULTS.md](https://github.com/crentb/arcade/blob/main/docs/RESULTS.md), and every figure is described in [docs/figures/](https://github.com/crentb/arcade/tree/main/docs/figures).

## Installation

ARCADE is installed from source:

```bash
git clone https://github.com/crentb/arcade.git
cd arcade
python -m pip install -e .              # signal processing, classical methods, recognition, map
python -m pip install -e ".[ml]"        # + PyTorch, for the networks
python -m pip install -e ".[dev,ml]"    # + pytest, ruff, black, mypy, pre-commit
```

On a computer without a graphics processor, PyTorch's smaller processor-only build can be installed first: `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`.

As a container, whose default command runs the test suite:

```bash
docker build -t arcade-isar .
docker run --rm arcade-isar
```

## Quick start

No radar data are needed to try the package: the simulator makes scenes whose clean image is known.

```python
import numpy as np
from arcade_isar import enhance, metrics, simulate

rng = np.random.default_rng(0)
scene = simulate.vehicle_scene(rng, shape=(64, 256), peak_signal_to_noise_db=20)

noise = metrics.noise_power(scene.noisy)                 # estimated from the image itself
estimate = enhance.local_wiener(scene.noisy, noise)
print(f"{metrics.gain_db(estimate, scene.noisy, scene.clean):+.1f} dB")   # +13.4 dB
```

Command line:

```bash
arcade-isar simulate --out scene.npz                                     # a scene and its clean image
arcade-isar enhance  --input scene.npz --method soft --out enhanced.npz   # soft, hard, wiener, singular or matched
arcade-isar show     --input enhanced.npz --key estimate --out enhanced.png
arcade-isar index    --data /path/to/archives --out images.csv            # every image of the data set, with its labels
```

## The data

The radar data are not part of this repository. They are the "Dataset of simulated inverse synthetic aperture radar (ISAR) images of automotive targets" by N. Pandey and S. S. Ram, published on IEEE DataPort under a Creative Commons Attribution license (digital object identifier [10.21227/hjw9-d428](https://doi.org/10.21227/hjw9-d428)). This project uses two of its five archives, `Truck.zip` and `Fullsize_car.zip` (about 30 GB each): 11,984 complex images of 266 range bins by 1,200 pulses, from 32 drives (2 vehicles x 4 maneuvers x 4 approach directions), each instant under four receiver-noise levels and four levels of ground clutter. The package reads the images straight from the zip archives, so nothing has to be unpacked; put both archives in one folder and name it in `ARCADE_DATA`.

## Reproducing the results

```bash
export ARCADE_DATA=/path/to/archives
WORK=work bash scripts/run_all.sh recognition   # data facts, image table, recognition, map, figures
WORK=work bash scripts/run_all.sh drives        # drive table, maneuvers from whole drives, figure
WORK=work bash scripts/run_all.sh denoising     # cache, classical methods, three networks, scores, figures
WORK=work bash scripts/run_all.sh drives_after_noise_removal   # the drives part again, after noise removal
```

The first three parts are independent: they can run side by side. The fourth needs the networks of `denoising` and the drive table of `drives`; `all` runs the four in a working order. A step whose final output already exists is skipped, so a stopped run resumes where it stopped, and no result is ever overwritten. Every setting is listed in [docs/METHODS.md](https://github.com/crentb/arcade/blob/main/docs/METHODS.md).

## Lessons

[docs/lessons/](https://github.com/crentb/arcade/tree/main/docs/lessons) teaches the code behind the package in ten lessons, from complex images and decibels to self-organizing maps. Each lesson has an exercise file whose functions are left for the reader to write, a checker that says which ones are right, and a worked answer. Everything runs on simulated scenes, so no data download is needed:

```bash
cd docs/lessons/exercises
python ex01_decibels.py      # one line per function: ok, to do, or not yet
```

## Repository layout

```text
arcade_isar/
  radar.py                 radar parameters of the data set and the axes they imply
  dataset.py               index and read the published zip archives without unpacking them
  imaging.py               image-to-pulse transforms, pulse weights, sub-apertures, looks
  metrics.py               noise floor, signal-to-noise ratio, image-quality measures
  enhance.py               classical methods that raise the signal-to-noise ratio
  autofocus.py             phase errors across the pulses and two ways to remove them
  simulate.py              point-scatterer simulator with known ground truth
  features.py              measurements and compact pictures for recognition
  drives.py                the time course of a drive's measurements, for maneuver recognition
  splits.py                training and test splits that keep whole drives together
  self_organizing_map.py   a self-organizing map in NumPy
  cache.py                 a compact copy on disk of selected images
  plotting.py              the figure style shared by every figure
  lessons.py               the checker behind the exercises
  command_line.py          the arcade-isar command
  learning/                the neural networks: gain denoiser and classifier      [ml]
scripts/                   00 to 18: every analysis and figure; run_all.sh runs them in order
results/                   the result tables of the final run and its software versions
docs/                      methods, data, results, literature survey, figures, lessons
tests/                     fast test suite on simulated scenes; no radar data needed
```

## Testing and continuous integration

```bash
pytest       # 89 tests, about 20 seconds on a laptop, no radar data needed
```

One of the tests keeps the code readable: every abbreviation used in a comment, a docstring or a document has to be spelled out in the same file.

Every push and pull request runs one gate, defined in [ci.yml](https://github.com/crentb/arcade/blob/main/.github/workflows/ci.yml):

- **Quality:** ruff, black, mypy (advisory), a syntax check of the analysis scripts and lessons, and pytest with coverage on Python 3.10 to 3.14; the citation file is validated.
- **Packaging:** the source and wheel distributions are built, their metadata are checked with twine, and the installed wheel is imported outside the source tree.
- **Security (blocking):** gitleaks secret detection over the full history, bandit static analysis at medium severity and above, and pip-audit against known vulnerabilities.
- **Container:** image build, a trivy scan that blocks on fixable critical and high findings, the test suite run inside the image, and a software bill of materials signed keylessly with cosign.

CodeQL analysis and the OpenSSF Scorecard run alongside, pull requests get a dependency review, and the whole gate re-runs weekly on `main` ([scheduled-scan.yml](https://github.com/crentb/arcade/blob/main/.github/workflows/scheduled-scan.yml)), so a newly published vulnerability in a dependency shows up without a code change. To report a vulnerability, see [SECURITY.md](https://github.com/crentb/arcade/blob/main/SECURITY.md).

## Citation

Please cite the software, and the data set and paper it builds on. GitHub's "Cite this repository" button reads [CITATION.cff](https://github.com/crentb/arcade/blob/main/CITATION.cff).

```bibtex
@software{renteria_arcade,
  author  = {Renteria, Cameron B.},
  title   = {{ARCADE}: Automotive Radar Classification And DEnoising},
  version = {0.1.0},
  year    = {2026},
  url     = {https://github.com/crentb/arcade}
}

@misc{pandey_ram_2021_dataset,
  author    = {Pandey, Neeraj and Ram, Shobha Sundar},
  title     = {Dataset of simulated inverse synthetic aperture radar ({ISAR}) images of automotive targets},
  publisher = {IEEE DataPort},
  year      = {2021},
  doi       = {10.21227/hjw9-d428}
}

@article{pandey_ram_2022,
  author  = {Pandey, Neeraj and Ram, Shobha Sundar},
  title   = {Classification of Automotive Targets Using Inverse Synthetic Aperture Radar Images},
  journal = {IEEE Transactions on Intelligent Vehicles},
  volume  = {7},
  number  = {3},
  pages   = {675--689},
  year    = {2022},
  doi     = {10.1109/TIV.2022.3146639}
}
```

## Acknowledgments

The radar images are the simulated automotive ISAR data set of N. Pandey and S. S. Ram (IEEE DataPort, Creative Commons Attribution); the figures in this repository that show those images are derived from it. Training on noisy targets follows Noise2Noise (Lehtinen *et al.*, International Conference on Machine Learning, 2018), and the pulse split follows the idea of Noise2Inverse (Hendriksen, Pelt and Batenburg, *IEEE Transactions on Computational Imaging*, 2020): two parts of one measurement that carry the same signal and independent noise can teach a network to denoise without a clean image.

## License

The code is licensed under Apache-2.0; see [LICENSE](https://github.com/crentb/arcade/blob/main/LICENSE) and [NOTICE](https://github.com/crentb/arcade/blob/main/NOTICE). The radar data are not included and remain under their own license.
