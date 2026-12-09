# Lesson 9: Measurements, classifiers and votes

**You will be able to:** describe an image by a few physical measurements, score a classifier properly, and combine per-image answers into one answer per drive.

**Read first:** `arcade_isar/features.py`; `arcade_isar/learning/classifier.py`; `scripts/07_recognize.py`.

## The idea

**Two ways to hand an image to a classifier.**

1. **Measurements** (also called features): a short list of numbers with a physical meaning. How many range bins the target spans (its length along the line of sight), how many Doppler bins (its width times its turn rate), where its centre is, how spread out and how tilted it is, and coarse profiles along each axis. Classical models work on these: logistic regression, a support vector machine, a random forest.
2. **A compact picture**: the power averaged over blocks of 2 by 4 pixels, in dB. A convolutional network works on this and finds its own features.

**Measure the target, not the noise.** The measurements are taken on the *excess* power `max(P - cut, 0)`. If the cut follows each image's own noise, a cleaner image shows more weak returns and its measurements change, even though the vehicle did not. This project therefore uses one fixed cut for every image: 8 times the noise power of the noisiest files (-66 dBm). The first version used each image's own noise and the linear classifier did worse on the cleanest files than on noisier ones; the fixed cut is the fix.

**Scoring.**

- **Accuracy**: the fraction of answers that are right. Report it per condition, not only overall, or a model that fails at one noise level hides behind the others.
- **Confusion matrix**: a table of true class against predicted class. It shows *which* classes get mixed up, which accuracy cannot.
- **Protocol**: who is in the test set decides what the number means (Lesson 7).

**Voting.** A maneuver unfolds over a whole drive; one image shows only an instant of it. Classify every image, then let the images of a drive vote. The majority answer is far more reliable than any single one.

## Try it

```python
import numpy as np
from arcade_isar import simulate, features

rng = np.random.default_rng(3)
small = simulate.vehicle_scene(rng, shape=(128, 256), peak_signal_to_noise_db=35, length_rows=20, width_cols=30, wheels=False)
large = simulate.vehicle_scene(rng, shape=(128, 256), peak_signal_to_noise_db=35, length_rows=70, width_cols=120, wheels=False)

for scene in (small, large):
    f = features.describe(scene.noisy, scene.noise_power)
    print(f["range_extent"], f["doppler_extent"], round(f["range_spread"], 1), round(f["tilt"], 1))
# 21.0 40.0 7.3 0.1      the small target
# 71.0 148.0 27.6 0.4    the large target
```

The measurements follow the target sizes that were asked for (20 and 70 rows long). A classifier in four lines, with the scaling fitted on the training data only:

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

model = make_pipeline(StandardScaler(), SVC(C=3.0))   # scale each measurement, then classify
# model.fit(x_train, y_train); predicted = model.predict(x_test)
```

`StandardScaler` subtracts each column's mean and divides by its spread. Inside a pipeline it learns those two numbers from the training rows alone, so nothing about the test rows leaks in.

## In the code

- **`features.py`, `describe`**: every measurement is a few lines. `_extent` uses a running total (`np.cumsum`) to find where the central 98 % of a profile lies. `tilt` is the correlation between range and Doppler position: a turning vehicle draws a slanted shape, and the sign of the slant follows the direction of the turn.
- **`pooled_db`**: the compact picture. Averaging 8 pixels smooths the noise; the clip hides everything below the worst-case noise floor.
- **`classifier.py`, `SmallConvolutionalNetwork`**: four convolutions with a stride of 2 (each halves the picture), an average over what is left, one linear layer. About 60,000 weights. `_shift` moves each training picture by a few pixels at random; it never mirrors the Doppler axis, because a mirrored left turn is a right turn.
- **`scripts/07_recognize.py`**: block 3 defines the protocols, block 4 trains every model under each, block 5 writes accuracy per condition, block 6 takes the vote per drive.

## Exercises

`exercises/ex09_recognition.py`: write `extent`, `accuracy`, `confusion_table`, `majority_vote`.

## Check yourself

1. A model scores 99 % overall but 80 % on the noisiest files. Which number goes in the summary? *(Both. The overall figure alone hides where the model fails.)*
2. Why fit the scaler on the training rows only? *(Using the test rows' mean and spread lets information about the test set into training.)*
3. A drive has 48 images and the model is right on 60 % of them, with its errors spread evenly over three wrong classes. Will the vote be right? *(Almost certainly: about 29 votes for the right class against about 6 for each wrong one.)*
