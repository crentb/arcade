# Lessons: learn the code behind ARCADE

Ten lessons that walk through every module of the package, in the order the processing happens. Each one explains an idea in plain words, shows it running on a few lines of Python, points to the exact blocks of the real code, and ends with exercises you write yourself.

## How to work through a lesson

1. Read the lesson page (`01_...md` to `10_...md`).
2. Type the "Try it" lines into a Python session. Typing them, not pasting, is part of the practice.
3. Open the module the lesson names and read the numbered blocks it points to.
4. Open the lesson's file in `exercises/`, write the functions, and run the file:

```bash
cd docs/lessons/exercises
python ex01_decibels.py
```

Each run prints one line per function: `ok`, `to do` (not written yet) or `not yet` with a pointer to what is off. Work until every line says `ok`.

5. Only then compare with the same file in `answers/`. There is usually more than one right way to write a function; the checker accepts any that gives the right results.

## What you need

```bash
python -m pip install -e ".[ml]"     # from the repository root; lesson 8 needs PyTorch, the others do not
```

Everything runs on small simulated radar scenes made by `arcade_isar.simulate`, so no data download is needed. Where a lesson says "on the real data", that part needs the data set (see the repository README) and is optional.

## The lessons

| # | Lesson | Module it teaches | Exercise file |
|--:|:--|:--|:--|
| 1 | [Complex images and decibels](01_complex_images_and_decibels.md) | `imaging.py` block 1 | `ex01_decibels.py` |
| 2 | [Reading the data set](02_reading_the_data.md) | `dataset.py` | `ex02_labels.py` |
| 3 | [Noise and signal-to-noise ratio](03_noise_and_signal_to_noise.md) | `metrics.py` | `ex03_noise.py` |
| 4 | [Pulses, the Fourier transform and matched weighting](04_pulses_and_fourier.md) | `radar.py`, `imaging.py` blocks 2 to 4 | `ex04_pulses.py` |
| 5 | [Classical ways to raise the SNR](05_classical_methods.md) | `enhance.py` | `ex05_classical.py` |
| 6 | [Figures that follow the rules](06_figures.md) | `plotting.py` | `ex06_figures.py` |
| 7 | [Splitting data without leaking](07_splits_and_leakage.md) | `splits.py` | `ex07_splits.py` |
| 8 | [A network that learns a gain](08_gain_network.md) | `learning/denoiser.py` | `ex08_gain_network.py` |
| 9 | [Measurements, classifiers and votes](09_recognition.md) | `features.py`, `learning/classifier.py` | `ex09_recognition.py` |
| 10 | [Self-organizing maps](10_self_organizing_maps.md) | `self_organizing_map.py` | `ex10_self_organizing_map.py` |

Lessons 1 to 5 are the signal-processing core and build on each other. Lessons 6 and 7 are short and stand alone. Lessons 8 to 10 are the machine learning.

## For maintainers

The exercise files are generated from the answer files by `python make_exercises.py` (function bodies between the `# >>> solution` and `# <<< solution` markers are replaced by a `raise`). Edit the answers, regenerate, and run `pytest tests/test_lessons.py`: it checks that every answer passes, every exercise starts unsolved, and the two folders agree.
