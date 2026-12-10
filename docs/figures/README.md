# Figures

Every figure in this folder is drawn by a script in [scripts/](../../scripts) from the results of the final run; none is edited by hand. They share one style, set in `arcade_isar.plotting`: no titles above the plots, no grid, black text of 9 to 10.5 points, the eight colour-blind-safe colours of Okabe and Ito for lines, the magma colour map for radar images (equal steps in decibels look like equal steps in brightness), and a bold panel letter in the upper-left corner of each panel. Each file records its author in its metadata.

The radar images shown are derived from the simulated automotive inverse synthetic aperture radar data set of N. Pandey and S. S. Ram (IEEE DataPort, Creative Commons Attribution).

| Figure | Drawn by | What it shows |
|:--|:--|:--|
| `first_look.png` | `01_first_look.py` | One instant of a truck's drive (top row) and a car's (bottom row): the clean reference, the cleanest and the noisiest receiver-noise levels, and the strongest ground clutter, on one colour scale in dBm |
| `reader_check.png` | `01_first_look.py` | The picture the data set's authors published for one file (a) next to this package's drawing of the same file (b): the reader and the axes agree |
| `pulse_domain.png` | `09_figure_pulse_domain.py` | (a) Amplitude envelope across the 1,200 pulses: the target carries a Hamming taper and the noise does not. (b) A Doppler cut through the strongest scatterer before and after matched pulse weighting. (c) The image of the even-numbered pulses of one noisy recording. (d) Even-pulse image minus odd-pulse image: the target cancels and only noise remains |
| `noise_methods.png` | `10_figure_noise_results.py` | Gain in signal-to-error ratio (a) and detection score (b) of every classical method and network at the four noise levels |
| `noise_examples.png` | `10_figure_noise_results.py` | One test scene at the noisiest level, on one colour scale in dBm: (a) the noisy input, (b) the hard threshold, (c) the local Wiener gain, (d) the clean reference, (e to g) the networks trained on clean targets, on noisy targets and on one recording |
| `noise_training.png` | `10_figure_noise_results.py` | Validation loss of the three networks during training, each relative to its final value |
| `recognition.png` | `11_figure_recognition.py` | (a) Vehicle accuracy of each model with held-out directions and with a random split of images. (b) Vehicle accuracy at each noise and clutter level. (c) Maneuver accuracy per protocol, per image (bars) and by majority vote over each drive (diamonds), with guessing as a dashed line. (d) Which maneuvers the best model confuses, with held-out directions. One colour per model throughout |
| `self_organizing_map.png` | `12_figure_self_organizing_map.py` | The trained map: distances between neighbouring nodes, the majority vehicle, maneuver and impairment of each node, and four component planes |
| `overview.png` | `13_figure_overview.py` | (a) Estimated noise floor of every noisy image by noise label. (b) Range extent against Doppler spread by vehicle. (c, d) Doppler spread and tilt through a drive, by maneuver |
| `maneuver_from_drives.png` | `16_figure_maneuver_from_drives.py` | (a) Doppler extent of the vehicle through its drive, as a multiple of its mean over the drive, for each maneuver in the cleanest condition: one line per drive, and the mean of the eight drives. (b) Maneuver accuracy under three protocols for one image and for the whole drive, with the range from resampling drives (vertical bars), the score that 95 % of the shuffled-label tests stay below (short lines) and guessing (dashed). (c) Which maneuvers are confused. (d) Accuracy at each noise and clutter level, for the truck and for the car. (e) Accuracy when only the first seconds of each drive are used |

The `.json` files next to some figures hold the numbers the figure was drawn from.
