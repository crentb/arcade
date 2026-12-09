# Results

Every number on this page comes from the final run of [scripts/run_all.sh](../scripts/run_all.sh) (version 0.1.0, 9 December 2026) and can be traced to a table in [results/](../results). How each number was produced is in [METHODS.md](METHODS.md); what the data files contain is in [DATA.md](DATA.md).

Unless a table says otherwise, values are means over the 160 test scenes (the west approach direction, never used for training or tuning), at each of the four noise levels. A level is named by the label in the data set's folder names. That label is a noise floor, not a signal-to-noise ratio (SNR): measured over the whole frame against the clean reference, the input's SNR is -16.0, -11.0, -6.0 and -1.0 dB for the labels -5, 0, +5 and +10 dB, with a standard deviation over scenes of 9.8 dB.

## 1. The data

Measured on 80 sampled scenes ([results/data_facts/data_facts.txt](../results/data_facts/data_facts.txt)); the evidence for each statement is in [DATA.md](DATA.md).

- The four noise labels are noise floors of -74.98, -79.96, -84.94 and -89.90 dBm: -80 dBm minus the label, to within 0.1 dB.
- All eight versions of a scene hold one and the same target signal: a noisy image minus its reference, in columns free of clutter, has exactly the power of the noise floor (-75.00, -80.00, -85.00 and -90.00 dBm). The `clutter_2.5mps` image therefore serves as a clean reference.
- The noise is white: neighbouring pixels correlate by 0.002 along either axis, and noise of two levels by 0.002.
- The target signal carries a Hamming taper across the 1,200 pulses (envelope 0.076 at the first pulse, 0.981 in the middle, 0.083 at the last), but the noise does not (0.98 to 1.00). Weighting the pulses by the same taper should therefore raise the peak-to-noise ratio by 1.32 dB (figure [pulse_domain.png](figures/pulse_domain.png), panels a and b).
- The even-numbered and the odd-numbered pulses of one recording form two images of the same target with independent noise: their difference holds no target (panels c and d). This is what lets a network learn to denoise from single recordings.

## 2. Classical methods

Gain in signal-to-error ratio over the whole frame, in dB (higher is better). Each setting was tuned on the 80 validation scenes ([results/classical/](../results/classical)).

| Method (tuned setting) | -5 dB | 0 dB | +5 dB | +10 dB |
|:--|--:|--:|--:|--:|
| Hard threshold (3.5 times the noise amplitude) | 22.24 | 19.21 | 16.52 | 14.08 |
| Soft threshold (2.5 times the noise amplitude) | 21.64 | 18.52 | 15.64 | 12.94 |
| Local Wiener gain (window 11 x 31 pixels) | 21.00 | 19.09 | 17.17 | 15.20 |
| Singular-value truncation (1.2 times the largest singular value of noise alone) | 18.69 | 15.43 | 12.78 | 10.74 |
| Wavelet shrinkage | 14.60 | 13.01 | 11.05 | 8.93 |
| *Ideal Wiener gain (needs the clean image)* | *25.88* | *23.10* | *20.44* | *17.81* |
| *Best real gain per pixel (needs the clean image)* | *27.33* | *24.55* | *21.89* | *19.27* |

Detection score: the chance that a pixel of the target is brighter than a pixel of the background (0.5 is a coin toss, 1 is perfect):

| Method | -5 dB | 0 dB | +5 dB | +10 dB |
|:--|--:|--:|--:|--:|
| Noisy input | 0.590 | 0.659 | 0.760 | 0.874 |
| Local Wiener gain | 0.843 | 0.903 | 0.946 | 0.970 |
| Singular-value truncation | 0.690 | 0.774 | 0.871 | 0.942 |
| 4 looks (power only) | 0.656 | 0.748 | 0.850 | 0.929 |
| Matched pulse weighting | 0.626 | 0.713 | 0.820 | 0.917 |
| 3 images in time (power only) | 0.619 | 0.698 | 0.797 | 0.893 |
| Wavelet shrinkage | 0.575 | 0.663 | 0.778 | 0.903 |
| Soft threshold | 0.528 | 0.560 | 0.618 | 0.715 |
| Hard threshold | 0.515 | 0.533 | 0.571 | 0.640 |
| *Ideal Wiener gain (needs the clean image)* | *0.999* | *0.999* | *0.999* | *0.999* |

What the two tables say together:

1. **The local Wiener gain is the best classical method.** It comes within 4.9, 4.0, 3.3 and 2.6 dB of the ideal Wiener gain, and it has the best detection score of every method that does not see the clean image.
2. **The two scores can disagree, and here they do.** The thresholds lead the gain at the two noisiest levels, yet they are the worst detectors, below the noisy input itself: they set weak target pixels to zero along with the noise. That removes error energy, which the gain rewards, but weak target pixels then tie with the background, which the detection score penalizes. Ranked by gain alone, the wrong method would have been chosen.
3. **Matched pulse weighting raises the peak-to-noise ratio by 1.61, 1.64, 1.65 and 1.67 dB** (standard deviation over scenes 0.45 to 0.53 dB), more than the 1.32 dB predicted for a scatterer centred on a pixel: a scatterer that falls between two pixels loses less of its peak to the wider response ([lesson 4](lessons/04_pulses_and_fourier.md)). The gain is paid for in resolution, so it is scored by the peak only.

## 3. Gain networks

The three trainings of one network, scored on the same 160 test scenes with the same scores ([results/learned/](../results/learned)). Gain in signal-to-error ratio over the whole frame, in dB; the standard deviation over scenes is 3.5 to 4.8 dB in every row:

| Method | -5 dB | 0 dB | +5 dB | +10 dB |
|:--|--:|--:|--:|--:|
| Network, clean targets | 24.87 | 22.24 | 19.80 | 17.39 |
| Network, noisy targets (Noise2Noise) | 24.83 | 22.21 | 19.77 | 17.36 |
| Network, one recording (pulse split) | 24.74 | 22.10 | 19.65 | 17.23 |
| Local Wiener gain (the best classical method) | 21.00 | 19.09 | 17.17 | 15.20 |
| *Ideal Wiener gain (needs the clean image)* | *25.88* | *23.10* | *20.44* | *17.81* |

Detection score:

| Method | -5 dB | 0 dB | +5 dB | +10 dB |
|:--|--:|--:|--:|--:|
| Network, clean targets | 0.886 | 0.934 | 0.965 | 0.979 |
| Network, noisy targets | 0.887 | 0.935 | 0.965 | 0.979 |
| Network, one recording | 0.878 | 0.928 | 0.962 | 0.978 |
| Local Wiener gain | 0.843 | 0.903 | 0.946 | 0.970 |
| Noisy input | 0.590 | 0.659 | 0.760 | 0.874 |

4. **The networks beat every classical method by 2.2 to 3.9 dB and come within 1 dB of the ideal Wiener gain.** The network trained on clean targets is 3.87, 3.15, 2.63 and 2.19 dB above the local Wiener gain, and 1.00, 0.86, 0.64 and 0.43 dB below the ideal Wiener gain, which needs the clean image. All three networks also have a higher detection score than any method that does not see the clean image (figure [noise_methods.png](figures/noise_methods.png); one test scene in [noise_examples.png](figures/noise_examples.png)).
5. **A clean image is needed neither for training nor for choosing the weights.** The network trained on noisy targets is 0.03 to 0.04 dB below the one trained on clean targets, and the network trained on single recordings (pulse split) 0.13 to 0.16 dB below, although neither saw a clean image in training or in model selection. The gaps are small but consistent: on the same test scenes, the clean-target network is ahead of the noisy-target network on 82 to 90 % of the scenes and ahead of the one-recording network on 94 to 100 %.
6. **The networks suppress the background far more than the target.** Their mean gain is 0.002 to 0.008 on background pixels and 0.16 (noisiest level) to 0.71 (cleanest) on target pixels, the target being every pixel whose reference power exceeds -90 dBm. At high noise the weak parts of the target are attenuated along with the noise, but the target pixels stay brighter than the background, which is what the detection score measures.
7. **Each training took 16 to 18 minutes on four processor cores** (953, 962 and 1,079 s for 4,000 iterations). The weights chosen by validation loss are those of iterations 4,000, 4,000 and 3,500: two of the three networks were still improving when training stopped ([noise_training.png](figures/noise_training.png)).

## 4. Recognition

All 11,984 images ([results/recognize_vehicle/](../results/recognize_vehicle), [results/recognize_maneuver/](../results/recognize_maneuver)). With held-out directions, and with a held-out vehicle, every image is tested once, by models trained on none of the images of its drive. The random split tests 3,595 images (30 %) with models trained on images of all 32 drives.

Vehicle accuracy (truck or full-size car):

| Model | Held-out direction | Random images |
|:--|--:|--:|
| Random forest | 0.9957 | 1.0000 |
| Convolutional network | 0.9956 | 0.9992 |
| Logistic regression | 0.9871 | 0.9986 |
| Support vector machine | 0.9771 | 0.9994 |

Maneuver accuracy (left turn, right turn, U-turn or straight) per image, and in parentheses by majority vote over the images of each drive and condition (256 votes from 32 drives). Always answering the most common maneuver scores 0.255.

| Model | Held-out direction | Held-out vehicle | Random images |
|:--|--:|--:|--:|
| Random forest | 0.246 (0.328) | 0.277 (0.332) | 0.915 (0.977) |
| Support vector machine | 0.234 (0.262) | 0.268 (0.270) | 0.655 (0.891) |
| Logistic regression | 0.223 (0.207) | 0.256 (0.273) | 0.427 (0.547) |
| Convolutional network | 0.245 (0.262) | 0.262 (0.313) | 0.324 (0.422) |

8. **The vehicle is recognized from a single image at every noise and clutter level.** With whole approach directions held out, the random forest and the convolutional network are right on 99.6 % of the images, and no model falls below 0.975 at any of the eight noise and clutter conditions (figure [recognition.png](figures/recognition.png), panels a and b). With two vehicles of different length the test is an easy one: range extent alone nearly separates them ([overview.png](figures/overview.png), panel b).
9. **A random split of images inflates every accuracy.** It puts images of all 32 drives into both training and testing, against none in the other two protocols, and every vehicle model scores higher on it, by 0.4 to 2.2 points. For maneuvers the inflation is the whole result: the random forest goes from 0.246 with held-out directions to 0.915 with random images, and its vote over a drive from 0.328 to 0.977. A model can score that well on a random split by recognizing the drive rather than the maneuver ([lesson 7](lessons/07_splits_and_leakage.md)).
10. **A single image does not tell the maneuver.** With held-out directions every model scores 0.223 to 0.246, no better than always answering the most common maneuver (0.255); with a held-out vehicle, 0.256 to 0.277. The vote over a drive reaches at most 0.33 (random forest), which is not clearly better than chance: the 256 votes come from only 32 drives, and the eight conditions of a drive share one target signal (section 1). The best model takes a straight drive for a left turn 48 % of the time and a right turn for a U-turn 38 % of the time (panel d). Averaged over drives, the Doppler spread rises in the middle of turns and U-turns but not of straight drives ([overview.png](figures/overview.png), panel c), so the sequence of images may carry what a single image lacks; no model of the sequence was tested.

## 5. Self-organizing map

The 42 measurements of all 11,984 images, standardized, on a map of 14 x 20 nodes trained without labels ([results/self_organizing_map/](../results/self_organizing_map); figure [self_organizing_map.png](figures/self_organizing_map.png)). Over the 40 epochs the fit error (mean distance from an image to its closest node, in standardized units) fell from 4.40 to 1.65; the order error (share of images whose two closest nodes are not neighbours on the grid) is 0.059.

The purity of a label is the share of images that sit on a node whose majority class is their own. A map with no structure would reach the share of the largest class:

| Label | Classes | Purity | Share of the largest class |
|:--|--:|--:|--:|
| Vehicle | 2 | 0.983 | 0.500 |
| Approach direction | 4 | 0.710 | 0.254 |
| Maneuver | 4 | 0.611 | 0.255 |
| Impairment (noise or clutter) | 2 | 0.577 | 0.500 |
| Condition (one of the four noise and four clutter levels) | 8 | 0.210 | 0.125 |

11. **Without labels, the map separates the two vehicles** (purity 0.983; panel b of the figure).
12. **Its maneuver purity is not maneuver recognition.** Purity is measured on the images the map was trained on, and each drive fixes the vehicle, the maneuver and the approach direction together. The map is purer in approach direction (0.71) than in maneuver (0.61), which is what nodes that collect images of the same drives would show. The test with held-out directions (finding 10) is the one that measures the maneuver.
13. **The measurements carry little of the impairment, as intended.** Purity is 0.58 against 0.50 for noise or clutter, and 0.21 against 0.125 for the eight conditions: every measurement is taken above one fixed power cut, so that it does not depend on the noise level ([METHODS.md](METHODS.md), section 6).

## 6. What these results do not show

- **Measured data, other radars, other vehicles.** Every image is simulated, by one radar, of two vehicles. Nothing here was tested on measured radar data or on a third vehicle.
- **The spread between trainings.** Each network was trained once (seed 0). The gaps between the three networks (0.03 to 0.16 dB) are consistent across test scenes (finding 5) but could change with another seed, and two of the networks were still improving at their last iteration.
- **Other test directions for the denoisers.** The denoisers were tested on one approach direction (west, 160 scenes), with the classical settings and the network weights chosen on 80 scenes of a second direction (south) and the networks trained on the other two.
- **A reference free of clutter.** Scores are measured against the image with the weakest clutter (2.5 m/s), which holds the same target signal (section 1) but some clutter near zero Doppler. The gains far from zero Doppler, where the reference holds no clutter, are in the result tables (`gain_far_from_zero_doppler_db`).
- **Maneuvers from sequences of images.** Only single images, and votes over them, were tested.
- **Autofocus.** Two autofocus methods are implemented and tested on simulated scenes, but neither was used for a result.
