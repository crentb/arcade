# Methods

How every result in this repository was produced: the data, the reference, each method, the protocols and the settings. Numbers quoted here are settings, not results; results are in [RESULTS.md](RESULTS.md) and the tables under [results/](../results).

## 1. Data

"Dataset of simulated inverse synthetic aperture radar (ISAR) images of automotive targets" (Pandey and Ram, IEEE DataPort, DOI 10.21227/hjw9-d428), archives `Truck.zip` and `Fullsize_car.zip`: 11,984 complex range-Doppler images of 266 x 1,200 pixels, in 32 trajectories (2 vehicles x 4 maneuvers x 4 directions), 1,498 scenes, each under 4 receiver-noise levels and 4 clutter levels. What the files contain was measured, not assumed; see [DATA.md](DATA.md).

Images are read straight from the zip archives (`arcade_isar.dataset`). Amplitudes are scaled by 10^6 so that a power of 1 equals -90 dBm, the noise floor of the cleanest noisy files (`arcade_isar.cache`).

## 2. Clean reference and split

- **Reference.** For each scene, the `clutter_2.5mps` image: it holds the same target signal as the noisy images and no receiver noise (DATA.md). It is used only to train the supervised network and to score results.
- **Split by direction label.** Training: east and north (every second image of each drive, 380 scenes). Validation: south (80 scenes sampled at random, seed 0). Test: west (160 scenes sampled at random, seed 0). No trajectory appears in more than one part. The scene lists are in [results/split.json](../results/split.json).

## 3. Scores

For an estimate x^ of a noisy image x with reference s (`arcade_isar.metrics`):

- **Signal-to-error ratio** = 10 log10( sum |s|^2 / sum |x^ - s|^2 ) over the whole frame.
- **SNR gain** = signal-to-error ratio of x^ minus that of x. Also computed on the columns more than 300 Hz from zero Doppler (`gain_far_db`), where the reference holds no clutter.
- **Detection score** = area under the receiver operating characteristic of "pixel power detects target", with the target footprint defined as reference power above -90 dBm. Ties share their average rank.
- **Amplitude score** = signal-to-error ratio of the amplitude image, for methods that output power.

The noise power handed to every method is estimated from the noisy image itself as median(|x|^2) / ln 2. Results are means over the 160 test scenes at each of the four noise levels; standard deviations over scenes are in the tables.

## 4. Classical methods

Implemented in `arcade_isar.enhance`; evaluated by [scripts/03_classical_methods.py](../scripts/03_classical_methods.py).

| Method | Operation | Setting tuned on validation |
|:--|:--|:--|
| Matched pulse weighting | pulses weighted by a Hamming window (unit root-mean-square), image re-formed | none |
| Soft threshold | amplitude reduced by k sigma, floor at zero, phase kept | k |
| Hard threshold | pixels with amplitude below k sigma set to zero | k |
| Local Wiener gain | gain S/(S+N), S = local mean power minus N over a window | window (range x Doppler bins) |
| Singular-value truncation | singular components kept above m sigma (sqrt(266) + sqrt(1200)) | m |
| Wavelet shrinkage | BayesShrink, Daubechies-2, on real and imaginary parts | none |
| 4 looks | mean power of 4 consecutive pulse blocks, noise power subtracted | none |
| 3 images in time | mean power of the image and its two neighbours in the drive, noise power subtracted | none |

Each tunable setting is the one with the highest mean SNR gain over the 80 validation scenes and all four noise levels; the grids and the choices are in `classical_tuning.json`. Two yardsticks need the clean image and are not methods: the **ideal Wiener gain** |s|^2 / (|s|^2 + N), and the **best real gain per pixel**, clip(Re(conj(x) s) / |x|^2, 0, 1), which no method that multiplies each pixel by a number between 0 and 1 can exceed on the same image.

## 5. Gain network

`arcade_isar.learning.denoiser`; trained by [scripts/04_train_denoiser.py](../scripts/04_train_denoiser.py), scored by [scripts/05_score_denoisers.py](../scripts/05_score_denoisers.py).

- **Input:** 10 log10(|x|^2 / N + 10^-4), clipped to [-30, 50] dB and divided by 20; one channel.
- **Network:** U-Net with three resolutions (16, 32, 64 channels), two 3 x 3 convolutions with ReLU per level, strided convolutions down, nearest-neighbour upsampling with skip connections up, a 1 x 1 convolution and a sigmoid: 164,161 weights. Output: a gain in (0, 1) per pixel; the estimate is gain x x.
- **Loss:** mean of |gain x - target|^2 over the patch, divided by the input's noise power.
- **Targets (three trainings, otherwise identical):**
  1. *clean targets*: the reference patch;
  2. *noisy targets (Noise2Noise)*: the same patch of the same scene at the neighbouring noise level, an independent noise draw;
  3. *one recording (pulse split)*: the recording's pulses are split into even and odd (`imaging.split_interleaved`); the image of one half is the input and the image of the other the target. Each half covers the central 600 Doppler bins at half the signal amplitude and half the noise power.
- **Training:** patches of 64 x 128 pixels, batch 16, 4,000 iterations, Adam, learning rate 2 x 10^-3 with cosine decay to 10^-4, seed 0. Four of five patches of the full-image modes are drawn from the middle half of the Doppler axis. All four noise levels are drawn with equal probability and normalized by their nominal noise power.
- **Model selection:** the weights with the lowest validation loss, where the validation loss uses the same kind of target as the training. The two self-supervised networks are therefore selected without a clean image.
- **Use:** every network is applied to full 266 x 1,200 images, including the pulse-split network, which was trained on half-aperture images.

## 6. Recognition

Table of all images built by [scripts/06_build_image_table.py](../scripts/06_build_image_table.py); models by [scripts/07_recognize.py](../scripts/07_recognize.py).

- **Measurements** (`arcade_isar.features.describe`, 42 numbers): energy and peak, footprint area, extents holding 98 % of the range and Doppler profiles, centroids, spreads, tilt (range-Doppler correlation of the power), elongation, entropy, contrast, share of power within 100 Hz of zero Doppler, and 12-bin range and 16-bin Doppler profiles. All are taken on the excess power above one fixed cut, 8 times the noise floor of the noisiest files (-66 dBm), so that an image's description does not depend on its noise level.
- **Compact pictures** (`features.pooled_db`): mean power over blocks of 2 x 4 pixels (133 x 300), in dB, clipped to -72 ... -40 dBm.
- **Models:** logistic regression (C = 1), support vector machine (radial basis, C = 3), random forest (300 trees) on standardized measurements; a convolutional network on the pictures (four 3 x 3 convolutions with stride 2 and batch normalization, 16 to 64 channels, global average pooling, dropout 0.2, linear layer; about 61,000 weights; 6 epochs, batch 64, one-cycle learning rate up to 3 x 10^-3, random shifts of up to 4 x 8 pixels).
- **Protocols:** (1) *held-out direction*: four folds, each direction label tested by models trained on the other three; (2) *random images*: 70 % of all images for training, 30 % for testing, seed 0, kept to measure the leak; (3) for maneuvers, *held-out vehicle*: trained on one vehicle and tested on the other.
- **Tasks:** vehicle (truck or full-size car) and maneuver (left turn, right turn, U-turn, straight). For maneuvers the per-image answers of each drive and condition are also combined by majority vote.

## 7. The maneuver from a whole drive

Table for following a drive built by [scripts/14_build_drive_table.py](../scripts/14_build_drive_table.py); time courses by `arcade_isar.drives`; test by [scripts/15_recognize_maneuver_from_drives.py](../scripts/15_recognize_maneuver_from_drives.py).

- **Why a second table.** The fixed cut of section 6 (-66 dBm) leaves the full-size car about 10 pixels per image (its strongest pixel is typically at -59 dBm), too few to measure a size from. Following a vehicle through a drive needs its size in every image.
- **Measurement of each image** (`arcade_isar.features.describe_target`): the power is averaged over 7 range bins x 15 Doppler bins (105 pixels) and the image's own noise power (median rule) is subtracted. What is left is kept where it exceeds the larger of two cuts: 0.47 x the noise power, which the mean of 105 noise pixels exceeds its own mean by with a chance of 1 in 100,000 per pixel, and -88.3 dBm, 1.47 x the noise floor of the cleanest noisy files, so that no file is measured deeper into the vehicle than another. Connected groups of fewer than 105 pixels are dropped. The 42 measurements of section 6 are then taken on the kept power.
- **How that recipe was chosen:** by one rule, set before looking: a vehicle's range and Doppler extents should be the same in a degraded file as in the cleanest file of the same scene. Windows of 3 x 5, 5 x 9 and 7 x 15 pixels, with and without the removal of small groups, were compared on 93 scenes under all eight conditions; that comparison was preliminary and is not among the repository's results. The chosen recipe is checked by step 14 itself, on every scene: `agreement.csv` lists how far each vehicle's extents in each condition are from those in the cleanest file ([RESULTS.md](RESULTS.md), section 6).
- **Time course** (`arcade_isar.drives`): the image numbers of a drive (2 to 49) are divided into 8 slices of 6 (0.6 s each). In each slice the median is taken, over the images in which the vehicle was found, of ln(1 + range extent), ln(1 + Doppler extent), ln(1 + Doppler spread) and the energy in units of 10 dB.
- **Descriptors:** *shape*, each of the four courses minus its mean over the drive (32 numbers; it cannot use the size of the vehicle), named the main one before the test; *shape and level*, the same plus the four means (36 numbers).
- **Models:** logistic regression (C = 1, standardized inputs) and a random forest (300 trees; seeds 0 to 4, scores averaged). These are the settings of section 6; none was tuned.
- **Protocols:** every drive is tested by models trained on none of its rows. *Held-out direction* (4 rounds), *held-out vehicle* (2 rounds), and *held-out vehicle and direction* (8 rounds, in which the test drives share neither their vehicle nor their direction with a training drive). Models train and test on all eight conditions of their drives.
- **Statistics, with the drive as the unit:** (1) *shuffled labels*: each test is repeated 200 times with the maneuver labels dealt at random among the drives, within each vehicle and direction so that every round stays balanced, with the same settings; (2) *range*: the middle 95 % of the accuracy over 2,000 resamples of the 32 drives with replacement; (3) *one answer per drive*: the answer given most often over its eight conditions.
- **Single images on the same measurements:** step 07 with its three classical models, run on this table.
- **Shorter observation:** the tests repeated with only the first 2, 4 or 6 slices (1.2, 2.4 or 3.6 s) of every drive.
- **Noise removal before measuring** ([scripts/17_remove_noise_then_measure.py](../scripts/17_remove_noise_then_measure.py)): each image of the four noise conditions is first passed through a noise-removal method: the local Wiener gain with the window chosen in section 4 (11 x 31), the gain network trained on clean targets, or the gain network trained from single recordings (section 5). Each is given the noise power estimated from the stored image. The vehicle is then measured as above with one change: the level subtracted is the median of the power averaged over 7 x 15 pixels (`features.background_power`), because after noise removal most single pixels are close to zero and their median no longer says how strong the background is. The rows of the four clutter conditions, which hold no receiver noise, are copied unchanged, and the whole-drive test is run on each of the three tables exactly as on the stored images.
- **Comparison with the stored images** ([scripts/18_compare_noise_removal.py](../scripts/18_compare_noise_removal.py)): accuracy per vehicle and condition for each method, and its difference from the stored images. The difference is taken row by row, since both show the same drives, tested in the same rounds with the same seeds, and its range is the middle 95 % over 2,000 resamples of whole drives. The networks were trained on images of the drives from the east and the north, tuned on the south and never shown the west (section 2), so the size check and the accuracy are also listed per direction.

## 8. Self-organizing map

`arcade_isar.self_organizing_map`; [scripts/08_self_organizing_map.py](../scripts/08_self_organizing_map.py). Batch training on a 14 x 20 rectangular grid, 40 epochs, Gaussian neighbourhood shrinking geometrically from a third of the map to 0.6 node, weights initialized on the plane of the first two principal components, inputs standardized. All 11,984 images, the 42 measurements above, no labels.

## 9. Computing

One desktop computer with a 4-core Intel i5-6500 and 31 GB of memory and no graphics processor; Python 3.12 with the package versions in [results/environment_pip_freeze.txt](../results/environment_pip_freeze.txt) (NumPy 2.5.5, SciPy 1.18.1, PyTorch 2.15.0 built for processors only, scikit-learn 1.9.1). All jobs ran at the lowest processor and disk priority.

## 10. Reproducing

With the two archives in a folder named by `ARCADE_DATA`, one command runs every step in order, at the lowest priority, with one log per step:

```bash
export ARCADE_DATA=/path/to/archives
WORK=work bash scripts/run_all.sh recognition   # data facts, image table, recognition, map, figures
WORK=work bash scripts/run_all.sh drives        # drive table, maneuvers from whole drives, figure
WORK=work bash scripts/run_all.sh denoising     # cache, classical methods, three networks, scores, figures
WORK=work bash scripts/run_all.sh drives_after_noise_removal   # the drives part again, after noise removal
```

The first three parts are independent and can run side by side; the fourth needs the trained networks of `denoising` and the drive table of `drives` (`all` runs the four in a working order). A step whose final output already exists is skipped, so an interrupted run resumes where it stopped; `work/logs/<part>.done` or `work/logs/<part>.failed` records how a part ended. The steps:

| Part | Scripts, in order |
|:--|:--|
| recognition | `00_data_facts`, `01_first_look`, `09_figure_pulse_domain`, `06_build_image_table`, `07_recognize` (vehicle, then maneuver), `08_self_organizing_map`, `11_figure_recognition`, `12_figure_self_organizing_map`, `13_figure_overview` |
| drives | `14_build_drive_table`, `15_recognize_maneuver_from_drives`, `07_recognize` (maneuver, classical models, on the drive table), `16_figure_maneuver_from_drives` |
| denoising | `02_build_cache`, `03_classical_methods`, `04_train_denoiser` (clean targets, noisy targets, pulse split), `05_score_denoisers`, `10_figure_noise_results` |
| drives_after_noise_removal | For the local Wiener gain and for two of the networks: `17_remove_noise_then_measure`, then `15_recognize_maneuver_from_drives` on its table; last, `18_compare_noise_removal` |

Each script also runs on its own; its settings are listed by `python scripts/<script>.py --help`. Every script refuses to overwrite existing results.
