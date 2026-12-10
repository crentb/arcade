# Results

Every number on this page comes from the final run of [scripts/run_all.sh](../scripts/run_all.sh) (version 0.1.0, 9 December 2026; section 6 from its `drives` and `drives_after_noise_removal` parts, added and run on 10 December 2026) and can be traced to a table in [results/](../results). How each number was produced is in [METHODS.md](METHODS.md); what the data files contain is in [DATA.md](DATA.md).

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
10. **A single image does not tell the maneuver.** With held-out directions every model scores 0.223 to 0.246, no better than always answering the most common maneuver (0.255); with a held-out vehicle, 0.256 to 0.277. The vote over a drive reaches at most 0.33 (random forest), which is not clearly better than chance: the 256 votes come from only 32 drives, and the eight conditions of a drive share one target signal (section 1). The best model takes a straight drive for a left turn 48 % of the time and a right turn for a U-turn 38 % of the time (panel d). Averaged over drives, the Doppler spread rises in the middle of turns and U-turns but not of straight drives ([overview.png](figures/overview.png), panel c), so the sequence of images may carry what a single image lacks; section 6 tests that.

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

## 6. The maneuver from a whole drive

A maneuver takes seconds, and an image covers a tenth of one. Here a model is given a whole drive: how four measurements of the vehicle's image (range extent, Doppler extent, Doppler spread and energy) change over eight slices of 0.6 s, each course with its own mean removed so that only its shape is left (32 numbers). The 32 drives under the 8 conditions give 256 rows, and every drive is answered by models trained on none of its rows ([results/maneuver_from_drives/](../results/maneuver_from_drives); figure [maneuver_from_drives.png](figures/maneuver_from_drives.png); [METHODS.md](METHODS.md), section 7). With only 32 drives a score can be luck. Each score therefore comes with a range, the middle 95 % of the scores obtained when whole drives are resampled, and each test was repeated 200 times with the maneuver labels shuffled among the drives.

Maneuver accuracy over the 256 rows, with the range in parentheses; the forest is the mean of five seeds. The single-image rows are the classical models of section 4 on the measurements of this section ([results/maneuver_single_images/](../results/maneuver_single_images)); that script has no round that holds out both. Guessing gives 0.25.

| A model is given | Model | Held-out direction | Held-out vehicle | Vehicle and direction held out |
|:--|:--|--:|--:|--:|
| One image | Logistic regression | 0.217 | 0.262 | |
| One image | Support vector machine | 0.230 | 0.240 | |
| One image | Random forest | 0.233 | 0.271 | |
| The whole drive | Logistic regression | 0.555 (0.406 to 0.699) | 0.598 (0.441 to 0.742) | 0.453 (0.301 to 0.609) |
| The whole drive | Random forest | 0.611 (0.475 to 0.748) | 0.683 (0.562 to 0.803) | 0.564 (0.408 to 0.719) |

The same whole-drive tests on shuffled labels, 200 times each (logistic regression, then random forest):

| Shuffled labels | Held-out direction | Held-out vehicle | Vehicle and direction held out |
|:--|--:|--:|--:|
| Mean score | 0.24, 0.24 | 0.24, 0.23 | 0.24, 0.25 |
| 95 % of the tests score below | 0.363, 0.371 | 0.375, 0.352 | 0.352, 0.364 |
| Highest score | 0.449, 0.434 | 0.496, 0.449 | 0.445, 0.453 |

14. **Following the drive tells the maneuver where one image does not.** With held-out directions the random forest is right on 0.611 of the rows (0.475 to 0.748) and the logistic regression on 0.555; for a vehicle never seen, 0.683 and 0.598; with neither the vehicle nor the direction seen, 0.564 and 0.453. No shuffled-label test reached the real score in any of the 12 tests (two models, two descriptors, three protocols), so each real score has less than 1 chance in 200 of being luck. One answer per drive, the answer given most often over its eight conditions, is right for 0.64, 0.69 and 0.56 of the drives (forest). The second descriptor, which adds each measurement's mean over the drive, scores the same within the ranges (forest: 0.618, 0.663 and 0.532).
15. **It is the time course that does it, not the better measurement.** Given one image at a time, the same measurements say nothing about the maneuver: 0.217 to 0.233 with held-out directions and 0.240 to 0.271 with a held-out vehicle, and a vote over the images of a drive reaches at most 0.29.
16. **What carries it is the widening of the image in Doppler while the vehicle turns** (panel a). In the cleanest files the Doppler extent of a left turn rises to 2.4 and 2.8 times its mean over the drive between 1.8 and 3.0 s and then falls back to 0.6 to 0.7 times. A U-turn rises to 2.3 and 2.0 times in the same slices and is still at 1.3 times until 3.6 s. A right turn stays between 0.9 and 1.5 times from 1.8 s to the end of the drive, and a straight drive between 0.86 and 1.23 times throughout. Given one course alone (8 numbers), the forest scores 0.630 with the Doppler spread, 0.530 with the range extent, 0.519 with the Doppler extent and 0.316 with the energy (held-out direction; `single_measurement.csv`): the Doppler spread alone scores as high as the four together.
17. **Straight drives are recognized best; left turns and U-turns are taken for each other** (panel c). With held-out directions the forest names 83 % of the straight drives, 65 % of the right turns, 55 % of the U-turns and 41 % of the left turns. It takes 45 % of the left turns for U-turns and 25 % of the U-turns for left turns, whose images widen at the same time, and 20 % of the right turns for straight drives. Left and right turns are exchanged in 12 % and 14 % of the cases. When neither the vehicle nor the direction was seen, U-turns fall to 0.23.
18. **The truck is recognized at every noise and clutter level; the car is lost at the noisiest** (panel d). With held-out directions the truck's accuracy is 0.625 to 0.688 at all eight conditions. The car's is 0.550 to 0.675 at seven of them and 0.313 at the -5 dB level (findings 21 and 22 remove the noise first).
19. **About two and a half seconds of a drive are enough, and one second is not** (panel e). Given only the first 1.2 s of every drive, the forest scores 0.291 with held-out directions and 0.293 with a held-out vehicle; given 2.4 s, 0.636 and 0.699; given 3.6 s, 0.619 and 0.705; given all 4.8 s, 0.611 and 0.683. In these drives the images begin to widen about 1.8 s in.

**The measurement behind it.** The table of section 4 measures every image above one fixed cut of -66 dBm. The car's strongest pixel is typically at -59 dBm, so a median of 10 to 11 of its pixels clear that cut in seven of the eight conditions, against 290 or more of the truck's ([results/table/](../results/table), column `area_px`); at -5 dB the car's median is 124, in an image where about 107 pixels of noise alone are expected to clear it. For this section every image was measured again on power averaged over 7 x 15 pixels, with the noise power subtracted and small isolated groups of pixels removed ([results/drive_table/](../results/drive_table)):

| Pixels kept per image (median) | Car | Truck |
|:--|--:|--:|
| Clutter files, +10 dB and +5 dB | 1,478 to 1,771 | 9,888 to 11,362 |
| 0 dB | 618 | 6,037 |
| -5 dB | 238 | 3,475 |
| Images in which nothing is kept, at 0 dB and at -5 dB | 2.4 % and 23.2 % | none |

Every scene exists under all eight conditions, so the measurement can be checked against itself: the extents of a scene in a degraded file against those of the same scene in the cleanest file (`agreement.csv`; all 749 scenes of each vehicle). The error is the absolute natural logarithm of their ratio: 0.1 is about 10 %, and "far off" means above 0.5, a factor of 1.65.

| Files compared with the cleanest | Range extent: median error | Range extent: share far off | Doppler extent: median error | Doppler extent: share far off |
|:--|--:|--:|--:|--:|
| Truck: clutter files, +10 dB, +5 dB | 0.000 | 0.0 to 1.3 % | 0.000 | 0.3 to 1.7 % |
| Truck: 0 dB | 0.012 | 1.3 % | 0.024 | 6.9 % |
| Truck: -5 dB | 0.036 | 2.3 % | 0.054 | 10.4 % |
| Car: clutter files, +10 dB, +5 dB | 0.000 | 11.2 to 16.2 % | 0.000 to 0.011 | 1.9 to 4.9 % |
| Car: 0 dB | 0.053 | 27.8 % | 0.128 | 28.5 % |
| Car: -5 dB (found in both files in 76.8 % of the scenes) | 1.099 | 62.6 % | 0.614 | 54.1 % |

20. **The truck is measured the same at every level; the car only down to 0 dB, and with a tail.** The truck's extents agree with the cleanest file to a median of 0.054 or better everywhere. The car's agree in the median down to the 0 dB level; at -5 dB most of its body lies below the noise, its extents are off by a median factor of 3.0 in range and 1.8 in Doppler, and its maneuvers are not recognized (finding 18). In 11 to 16 % of the car's images the range extent in the cleanest file is far from that in every other file, including the +10 and +5 dB noise files, which hold no ground clutter: the cleanest file does hold clutter near zero Doppler, and where the car is weak some of it passes the cut. A background that follows the clutter would be the next refinement of the measurement.

**Removing the noise first.** The gain networks of section 3 were made for exactly the images that this measurement loses. Each image of the four noise conditions was therefore passed through a noise-removal method and measured again: the local Wiener gain with its published window, the network trained on clean targets, and the network trained from single recordings, which never saw a clean image ([results/drive_table_wiener/](../results/drive_table_wiener), [results/drive_table_network_clean_targets/](../results/drive_table_network_clean_targets), [results/drive_table_network_one_recording/](../results/drive_table_network_one_recording)). The whole-drive test was then run on each table and compared with the stored images row by row ([results/noise_removal_comparison/](../results/noise_removal_comparison); figure [noise_removal_before_measuring.png](figures/noise_removal_before_measuring.png)). A change in accuracy is given with its range, the middle 95 % when whole drives are resampled.

The full-size car at the -5 dB level (749 scenes for the measurement, 16 drives for the accuracy; random forest):

| | As stored | Local Wiener gain first | Network (clean targets) first | Network (one recording) first |
|:--|--:|--:|--:|--:|
| Images in which the car is found | 76.8 % | 87.7 % | 94.7 % | 93.2 % |
| Range extent: median error against the cleanest file | 1.099 | 0.795 | 0.105 | 0.123 |
| Doppler extent: median error | 0.614 | 0.552 | 0.261 | 0.262 |
| Maneuver accuracy, held-out direction | 0.313 | 0.213 | 0.438 | 0.425 |
| Its change against the stored images | | -0.100 (-0.350 to +0.138) | +0.125 (-0.113 to +0.363) | +0.113 (-0.113 to +0.350) |
| Maneuver accuracy, held-out vehicle | 0.375 | 0.313 | 0.563 | 0.550 |
| Its change against the stored images | | -0.063 (-0.313 to +0.175) | +0.188 (0.000 to +0.375) | +0.175 (-0.013 to +0.375) |

21. **A gain network run first gives the car its size back at the noisiest level; the local Wiener gain does not.** As stored, the car at -5 dB is found in 76.8 % of its images and its range extent is off by a median factor of 3.0 (finding 20). After the network trained on clean targets it is found in 94.7 % and the median error is 0.105, about 11 %. The network trained from single recordings, which never saw a clean image, does nearly as well: 93.2 % and 0.123. The local Wiener gain leaves the error at 0.795 and makes the cleaner levels worse (0.199 against 0.053 at 0 dB). At +5 and +10 dB, where the stored images already measure well, the networks change little: the median range error is 0.017 or less. The truck's errors at -5 dB fall from 0.036 (range) and 0.054 (Doppler) to 0.020 and 0.029 after the network trained on clean targets (panels a and b).
22. **The car's maneuvers at that level are then named more often, but the rise is within what the choice of drives could produce.** After the two networks its accuracy at -5 dB rises from 0.313 to 0.438 and 0.425 with held-out directions, from 0.375 to 0.563 and 0.550 with a held-out vehicle, and from 0.388 to 0.538 and 0.488 with both held out. All six changes are rises, but with 16 car drives every range reaches or includes zero (the firmest: +0.188, 0.000 to +0.375), and with held-out directions the car stays below the 0.550 to 0.675 it reaches at the other seven conditions (panels c and d). The Doppler extent, which carries the maneuver (finding 16), is still off by a median of 0.26 after the networks, against 0.011 for the stored images at +5 dB. After the Wiener gain the car's accuracy falls (0.213). Over all conditions and both vehicles nothing changes: 0.611 as stored, 0.605 and 0.597 after the networks and 0.575 after the Wiener gain (held-out direction). On each of the three tables, as on the stored images, no shuffled-label test reached the forest's real score.
23. **The networks help on a direction they were never shown.** They were trained on images of the drives from the east and the north, tuned on the south and never shown the west ([METHODS.md](METHODS.md), section 2). For the west drives the car's median range error at -5 dB falls from 0.091 to 0.031 with either network, and the share of images in which it is found rises from 93.0 % to 97.3 % and 96.8 %. For the east and north drives the error falls from 0.228 and 0.951 to 0.080 and 0.057 (clean targets). The south drives stay far off under every method (1.064 and 1.273 after the networks), but those are the drives whose cleanest file is itself inflated by ground clutter (finding 20): at +5 dB, where noise is not the problem, 36.0 % of the south scenes are far off as stored, against 1.1 to 7.4 % from the other directions. The maneuver accuracy per held-out direction rests on four car drives each and shows no pattern (`accuracy_by_held_out_direction.csv`).

## 7. What these results do not show

- **Measured data, other radars, other vehicles.** Every image is simulated, by one radar, of two vehicles. Nothing here was tested on measured radar data or on a third vehicle.
- **The spread between trainings.** Each network was trained once (seed 0). The gaps between the three networks (0.03 to 0.16 dB) are consistent across test scenes (finding 5) but could change with another seed, and two of the networks were still improving at their last iteration.
- **Other test directions for the denoisers.** The denoisers were tested on one approach direction (west, 160 scenes), with the classical settings and the network weights chosen on 80 scenes of a second direction (south) and the networks trained on the other two.
- **A reference free of clutter.** Scores are measured against the image with the weakest clutter (2.5 m/s), which holds the same target signal (section 1) but some clutter near zero Doppler. The gains far from zero Doppler, where the reference holds no clutter, are in the result tables (`gain_far_from_zero_doppler_db`).
- **More than 32 drives.** The whole-drive test (section 6) rests on 32 drives of two vehicles: one drive per vehicle, maneuver and direction, simulated along the data set's own paths. Its ranges are wide (0.475 to 0.748 for the main score), and what separates the maneuvers, when a turn begins and how long it lasts, is the timing of those simulated paths. The three vehicle classes of the data set that were not used would give 48 drives on which no choice made here was tried.
- **Networks on drives.** Only a logistic regression and a random forest were given the drives.
- **Whether noise removal helps recognition.** Removing the noise first restores the car's measured size at -5 dB (finding 21), but the rise in its maneuver accuracy rests on 16 drives and its range reaches zero (finding 22). More drives of weak targets would settle it, and so would networks trained without the directions they are then tested on (finding 23).
- **Autofocus.** Two autofocus methods are implemented and tested on simulated scenes, but neither was used for a result.
