# Lesson 7: Splitting data without leaking

**You will be able to:** explain why a random split of radar images overstates accuracy, write a split by drive, and count what a split shares.

**Read first:** `arcade_isar/splits.py`.

## The idea

A model is tested on data it has not seen in order to learn how it will do on new data. That only works if the test data are as new to the model as real new data would be.

In this data set two things break a random split of images.

1. **Consecutive images of one drive are 0.1 s apart.** The vehicle has barely moved; image 25 and image 26 are near-copies.
2. **Every scene exists under eight conditions.** The same instant of the same drive appears eight times with different noise or clutter.

Pick 30 % of the images at random for testing and nearly every test image has its neighbours and its seven siblings in the training set. A model can then score well by recognizing the drive instead of the vehicle. This is called **leakage**.

The fix is to split by **group**: keep everything that belongs together on one side. Here the group is the direction label. All images whose drive is labelled "west" are held out together, so the test vehicles are seen from an approach geometry the model never trained on. Doing this four times, holding out each direction in turn, tests every image exactly once: **leave-one-group-out cross-validation**.

## Try it

```python
import pandas as pd
from arcade_isar import splits

rows = [dict(direction=d, trajectory=f"truck/{m}/{d}")
        for d in ("east", "north", "south", "west") for m in ("straight", "u_turn") for _ in range(5)]
table = pd.DataFrame(rows)                       # 8 drives of 5 images

for held, train, test in splits.leave_one_direction_out(table):
    print(held, len(train), len(test), splits.shared_groups(table, train, test))
# east 30 10 0 | north 30 10 0 | south 30 10 0 | west 30 10 0     no drive on both sides

train, test = splits.random_image_split(len(table), 0.3, seed=0)
print(len(test), splits.shared_groups(table, train, test))        # 12 6     12 test images; 6 of the 8 drives sit on both sides
```

## In the code

- `DEFAULT_SPLIT` is the fixed split used to train the denoiser: east and north to learn from, south to tune on, west to report.
- `leave_one_out(frame, column)` is a **generator**: a function with `yield` that hands back one fold at a time. `for held, train, test in ...` asks it for the next fold on each pass.
- `random_image_split` exists only to measure the leak. On the real data it raises the vehicle accuracy of every model compared with the held-out-direction protocol (`results/recognize_vehicle/accuracy.csv`).

## Exercises

`exercises/ex07_splits.py`: write `split_by_direction`, `shared_drives`, `random_split`.

## Check yourself

1. A paper reports 98 % accuracy with "70 % of images for training, 30 % for testing". What would you ask? *(Whether images of the same drive, or the same scene at another noise level, were on both sides.)*
2. Is holding out a direction the hardest fair test here? *(No. Holding out a whole vehicle model, or testing on measured instead of simulated data, would be harder. A test is fair when it matches how the model will be used.)*
3. Why does the denoiser use one fixed split while the classifiers use four folds? *(Training the denoiser is slow, so it is done once; the classifiers train in minutes, and four folds test every image.)*
