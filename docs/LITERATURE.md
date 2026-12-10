# Where ISAR research is heading, and where this project sits

A look-up of current work on inverse synthetic aperture radar (ISAR) imaging, with the methods of this repository placed against it. It is a map for choosing next steps, not a full review.

## How the look-up was done

- **arXiv, queried directly through its public API on 2026-12-08.** Searches: titles containing "inverse synthetic aperture" or "ISAR"; abstracts containing "ISAR" and "radar"; ISAR with learning terms (deep learning, neural network, self-supervised, diffusion, transformer); ISAR with image-quality terms (autofocus, motion compensation, denoising, low SNR, sparse aperture, super-resolution); automotive radar with synthetic-aperture terms; self-supervised despeckling of radar images; complex-valued networks for radar. Each list was sorted by submission date. arXiv holds only part of the field: 37 papers matched "ISAR" and "radar" in the abstract.
- **A web search for reviews and for automotive work published in journals.** Those items are marked *found by search*; only their titles and summaries were seen.
- **Depth.** For arXiv items the abstract was read; the one paper read in full is the data set's own (Pandey and Ram). Statements below say what an abstract states, in other words; they are not checked against the full papers.

## 1. The data set's own line of work: automotive ISAR at 77 GHz

| Work | What it does |
|:--|:--|
| Pandey and Ram, "Classification of Automotive Targets Using Inverse Synthetic Aperture Radar Images", IEEE Trans. Intelligent Vehicles 7(3), 2022; arXiv:2101.12535 | Simulates ISAR images of five vehicle types at a road junction with noise and clutter, and classifies them with a support vector machine (SVM), a random forest, AlexNet and GoogLeNet. The source of the data used here. Translational motion is taken from the known trajectory; there is no autofocus, windowing study or denoising. |
| Ram, "Fusion of Inverse Synthetic Aperture Radar and Camera Images for Automotive Target Tracking", arXiv:2209.13512 (2022) | Uses a camera to supply the motion compensation and turn rate that ISAR needs, instead of estimating them from the radar data. |
| Mathur, Sneh, Sarkar and Ram, "Motion Compensation for Multiple-Input-Multiple-Output Inverse Synthetic Aperture Imaging of Automotive Targets", arXiv:2602.09452 (Asia-Pacific Radio Science Conference, 2025) | Compares entropy minimization, cross-correlation and phase gradient autofocus on MIMO-ISAR, where several channels raise the signal-to-clutter-and-noise ratio. |
| Pandey, "Inverse Synthetic Aperture Radar Imaging of Automotive Targets", doctoral thesis, Indraprastha Institute of Information Technology Delhi (IIIT-Delhi), 2026 (*found by search*: repository.iiitd.edu.in/jspui/handle/123456789/1825) | The thesis behind the simulator and classifiers. |
| Yuan, Fioranelli and Yarovoy, "High-resolution imaging algorithms for automotive radar: challenges in real driving scenarios", IEEE Aerospace and Electronic Systems Magazine, 2025 (*found by search*) | A review of high-resolution automotive imaging at 77 GHz, including the use of vehicle motion to lengthen the aperture. |

**Reading.** The group that made the data set has moved from "can ISAR images classify vehicles" to the two things a real system lacks: knowing the target's motion (camera fusion, autofocus) and getting enough signal above clutter and noise (MIMO). Both are image-quality problems, which is the subject of this repository.

## 2. More signal from the same data by optimization

| Work | What it does |
|:--|:--|
| Roueinfar and Kahaei, "Noise reduction in ISAR imaging of UAVs using weighted atomic norm minimization and 2D-ADMM algorithm", arXiv:2406.10888 (2024); Roueinfar, arXiv:2607.04703 (2026), the same approach for swarms of small aircraft | Treats the image as a sum of a few scatterers at any position (not on a grid) and recovers them by convex optimization, aimed at low SNR and missing pulses. |
| Roueinfar and Kahaei, "Two-dimensional gridless super-resolution method for ISAR imaging", arXiv:2211.06958 (2022) | Gridless recovery of scatterer frequencies in range and cross-range. |
| Hashempour et al., "Fast and Robust LRSD-based SAR/ISAR Imaging and Decomposition", arXiv:2512.10740 (IEEE Transactions on Geoscience and Remote Sensing 60, 2022) | Splits the scene into sparse dominant scatterers and a low-rank background while correcting platform phase errors. |
| Larsson, "Inverse Synthetic Aperture Radar, Radar Cross Section, and Iterative Smooth Reweighting l1-minimization", arXiv:2508.10536 (2025) | Compares backprojection with reweighted l1 for radar cross-section measurements: l1 resolves closer scatterers but is less accurate in amplitude. |
| He, Liu and Wang, "Performance Boundaries and Tradeoffs in Super-Resolution Imaging Technologies for Space Targets", arXiv:2411.09155 (2024) | Derives how far super-resolution can go as a function of scatterer count and SNR. |

**Reading.** The classical route to higher image quality is a sparsity prior: the scene is a few scatterers. This repository's `soft_threshold` is the simplest member of that family (the exact l1 solution when the measurement is a full Fourier transform), and `truncate_singular_values` is the low-rank one. The gridless and reweighted methods are the natural next step for scatterers that fall between Doppler bins, which Lesson 4 shows is where the published images lose signal.

## 3. Learned imaging

| Work | What it does |
|:--|:--|
| Wang et al., "Self-Supervised-ISAR-Net Enables Fast Sparse ISAR Imaging", arXiv:2506.01038 (2025) | An unfolded network (an iterative sparse solver with learned steps) trained without paired clean images, using the fact that rotating the target rotates its image but not the artefacts of sparse sampling. |
| Bayar, Erer and Kumlu, "Deep Image Prior Assisted ISAR Imaging for Missing Data Case", arXiv:2507.09393 (2025) | Fills in missing radar samples with an untrained network fitted to the single recording, then images by Fourier transform. |
| Zhang et al., "Low-Rank Adaptation of Pre-Trained Stable Diffusion for Rigid-Body Target ISAR Imaging", arXiv:2503.21823 (2025) | Adapts a pretrained image-generation model to sharpen time-frequency representations used in ISAR. |
| Oshim et al., "NeRF-enabled Analysis-Through-Synthesis for ISAR Imaging of Small Everyday Objects with Sparse and Noisy UWB Radar Data", arXiv:2410.10085 (2024) | Fits a neural scene representation through a radar forward model to sparse, noisy measurements. |
| Zou et al., "High-resolution and reliable automatic target recognition based on photonic ISAR imaging system with explainable deep learning", arXiv:2212.01560 (2022) | Relates what a recognition network responds to with the physics of the imaging system. |
| Tao et al., review of sparse-aperture ISAR imaging, Electronics Optics & Control 32(7), 2025; Wang et al., survey of deep-unfolded SAR and ISAR imaging; Malul and Greenberg, residual CNN for ISAR super-resolution and clutter suppression at low SNR, Remote Sensing 17(21), 2025 (*all found by search*) | Reviews sort learned ISAR imaging into plain networks and unfolded solvers; the last trains on synthetic data built to imitate low SNR. |

**Reading.** Three trends stand out. (1) Networks are moving inside the physics: unfolded solvers and forward-model fitting instead of image-to-image mapping. (2) Clean training images are being designed out: self-supervision, single-recording priors. (3) Large pretrained generative models are being tried as priors. This repository's gain network is deliberately on the simple end, a learned Wiener gain, but it follows trend (2): two of its three training modes never see a clean image.

## 4. Self-supervised denoising in neighbouring coherent imaging

| Work | What it does |
|:--|:--|
| Dalsasso, Denis and Tupin, "SAR2SAR: a semi-supervised despeckling algorithm for SAR images", arXiv:2006.15037 (2020) | Applies the Noise2Noise idea to satellite radar images taken at different times. |
| Molini et al., "Speckle2Void: Deep Self-Supervised SAR Despeckling with Blind-Spot Convolutional Neural Networks", arXiv:2007.02075 (2020) | Trains on single noisy images by hiding each pixel from its own prediction. |
| Dalsasso, Denis and Tupin, "As if by magic: self-supervised training of deep despeckling networks with MERLIN", arXiv:2110.13148 (2021) | Splits each complex radar image into its real and imaginary parts, which carry independent noise, and trains one to predict the other. |
| Wang, Sahel and Pi, "Sub2Full: split spectrum to boost OCT despeckling without clean data", arXiv:2401.10128 (2024) | In optical coherence tomography, splits the spectrum of one acquisition to make the training input. |
| Hendriksen, Pelt and Batenburg, "Noise2Inverse: Self-supervised deep convolutional denoising for tomography", IEEE Trans. Computational Imaging 6, 2020 | Splits tomography projections into interleaved groups, reconstructs each, and trains across them. |

**Reading.** Every one of these finds two views of one scene with independent noise inside a single acquisition: two dates, a pixel and its neighbours, real and imaginary parts, two halves of a spectrum, two groups of projections. The `pulse_split` mode of this repository does the same with the pulses of one coherent processing interval (even pulses against odd pulses). It is the same construction as Noise2Inverse, moved from projection angle to slow time, and it suits receiver noise, which is independent from pulse to pulse.

## 5. Where the systems are going

- **Imaging with communication signals.** Hu et al., "SAR/ISAR Imaging in 6G Network", arXiv:2604.00583 (2026), and Hashempour et al., "Massive MIMO-OFDM ISAC for Sparse ISAR Imaging", arXiv:2607.17862 (2026): imaging from narrow-band base-station signals, where bandwidth is scarce and sparsity carries the resolution.
- **MIMO and near-field millimetre-wave imaging.** Smith et al., "Near-Field MIMO-ISAR Millimeter-Wave Imaging", arXiv:2305.02030 (2023).
- **Automotive synthetic aperture with self-estimated motion.** Manzoni et al., arXiv:2110.14995 and arXiv:2201.10504 (2021, 2022); Javadi et al., "A Low-Complexity PFA-Based Autofocus Algorithm for Automotive SAR", arXiv:2603.07332 (2026).
- **Recognition from image sequences.** Coe et al., arXiv:2512.15618 (2025), track features through sequences of ISAR images of satellites.

## 6. What this means for the next steps here

| Direction in the literature | In this repository now | A next step |
|:--|:--|:--|
| Sparse recovery (l1, atomic norm, low-rank plus sparse) | Soft and hard thresholding, singular-value truncation, all tuned on validation scenes | A gridless or oversampled-dictionary solver for scatterers between Doppler bins |
| Self-supervised training without clean images | Noise2Noise and pulse-split training of the gain network | A blind-spot variant; splitting along fast time as well as slow time |
| Networks inside the physics (unfolding) | A plain U-Net that outputs a real gain | Unfold the thresholding iteration and learn its thresholds; predict complex corrections, not only a gain |
| Autofocus and motion compensation | None: the data arrive motion-compensated from known trajectories | Defocus the data with synthetic phase errors and test entropy-minimization and phase-gradient autofocus, as the data set's authors do for MIMO-ISAR |
| Using several images or channels | Three-image and four-look non-coherent averages | Register and combine neighbouring images coherently; a network that takes a short image sequence |
| Honest evaluation | Whole approach directions held out; the leak of a random split measured | The other three vehicle classes of the data set; measured data |
| Recognition from sequences | The time course of four measurements through a drive, given to a logistic regression and a random forest, with shuffled-label tests ([RESULTS.md](RESULTS.md), section 6); per-drive majority vote over single-image answers | A recurrent or temporal-convolution model over the measurements of a drive; noise removal before measuring |

## Abbreviations in the quoted titles

Paper titles are quoted as their authors wrote them. Their abbreviations, spelled out: ADMM, alternating direction method of multipliers; ISAC, integrated sensing and communication; LRSD, low-rank and sparse decomposition; MIMO, multiple-input multiple-output; OFDM, orthogonal frequency-division multiplexing; PFA, polar format algorithm; SAR, synthetic aperture radar; SNR, signal-to-noise ratio; UWB, ultra-wide band.
