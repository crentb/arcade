#!/usr/bin/env python3
"""
15_recognize_maneuver_from_drives.py - recognize the maneuver from how the image changes during a drive.

Author: Cameron Renteria

Purpose
-------
Turn every drive under every condition into one row of numbers, the time course of
four measurements in eight slices of 0.6 s (`arcade_isar.drives`), and test whether a
model can name the maneuver (left turn, right turn, straight, U-turn) of drives it has
never seen, under three protocols:
  held-out direction               four rounds; the drives from one direction are named
                                   by models trained on the other three directions
  held-out vehicle                 two rounds; the maneuvers are learned from one
                                   vehicle and named on the other
  held-out vehicle and direction   eight rounds; the test drives share neither their
                                   vehicle nor their direction with any training drive

Why this exists
---------------
A single image does not tell the maneuver (07_recognize.py: 0.22 to 0.25 with held-out
directions, where guessing gives 0.25). A maneuver takes seconds, so the test here
gives the model the whole drive. Because there are only 32 drives, the script also
measures how much of a score could be luck: it repeats every test with the maneuver
labels shuffled among the drives, and it gives each score a range from resampling
whole drives.

The models and their settings (hyperparameters)
-----------------------------------------------
logistic regression   a straight-line boundary between the classes. C = 1: the usual
                      strength of the pull that keeps its weights small; up to 5,000
                      steps of its solver. It sees each number shifted to a mean of 0
                      and scaled to a standard deviation of 1, both computed from the
                      training rows only.
random forest         300 decision trees, each grown on a random resample of the
                      training rows; the trees vote. Its answer depends a little on the
                      random seed, so it is run with seeds 0 to 4 and the scores are
                      averaged.
Both are the settings of 07_recognize.py, so the two scripts differ only in what the
models are given: one image there, one drive here. None of these settings was tuned.

The two descriptors (what a row holds; see `arcade_isar.drives.descriptor`)
---------------------------------------------------------------------------
shape             how each measurement changes during the drive (32 numbers)
shape and level   the same, plus each measurement's mean over the drive (36 numbers)

Inputs
------
--table      folder written by 14_build_drive_table.py
--out        results folder (created; refused if it already holds results)
--seeds      how many seeds of the random forest (default 5: seeds 0 to 4)
--shuffles   how many times the labels are shuffled per test (default 200)
--resamples  how many resamples of the drives for the range of a score (default 2000)
--workers    processes for the shuffled tests (default 3)

Outputs
-------
<out>/courses.csv        the time courses: one row per (drive, condition, measurement), one column per slice
<out>/predictions.csv    one row per (protocol, descriptor, model, seed, drive, condition): truth and answer
<out>/accuracy.csv       accuracy per (protocol, descriptor, model): all rows, per condition, per vehicle,
                         with the range from resampling drives and the accuracy of one answer per drive
<out>/confusion.csv      how often each true maneuver received each answer
<out>/shuffled.csv       the accuracy of every shuffled-label test
<out>/observed_time.csv  accuracy when only the first 1.2, 2.4, 3.6 or 4.8 s of each drive are used
<out>/single_measurement.csv  accuracy when a row holds the shape of one measurement only (8 numbers)
<out>/record.json        settings, counts, and the summary of the shuffled-label tests

Side effects / non-obvious behaviour
------------------------------------
* The unit is the drive. A drive's eight conditions always sit on the same side of a
  split; the shuffles deal labels to drives; the resampling draws drives.
* Models are trained on all eight conditions of the training drives and tested on all
  eight conditions of the test drives; accuracy is then also listed per condition.
* "One answer per drive" is the answer given most often over the drive's eight
  conditions (and, for the forest, counted separately for each seed).
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from arcade_isar import drives as drive_tools
from arcade_isar import splits

# The settings of the two models (explained in the notes at the top of this file).
MODEL_SETTINGS = {
    "logistic regression": {"C": 1.0, "max_iter": 5000},
    "random forest": {"n_estimators": 300},
}
SLICES_OBSERVED = (2, 4, 6, 8)  # for the test of shorter observation: 1.2, 2.4, 3.6 and 4.8 s


def make_model(name: str, seed: int):
    """A fresh, untrained model by name (see MODEL_SETTINGS)."""
    if name == "logistic regression":
        return make_pipeline(StandardScaler(), LogisticRegression(**MODEL_SETTINGS[name]))
    # n_jobs=1: these fits are small (at most 192 rows), and one process per fit is faster
    # than sharing a fit among several.
    return RandomForestClassifier(**MODEL_SETTINGS[name], n_jobs=1, random_state=seed)


def answers(rows: np.ndarray, labels: np.ndarray, rounds: list, name: str, seed: int) -> np.ndarray:
    """The answer of the model for every row, each row answered by a model that never saw its drive.

    One pass per round. For the protocol "held-out direction":
      pass 1 (east held out): train on the rows of the drives from north, south and west
                              (24 drives x 8 conditions = 192 rows); answer the 64 rows
                              of the eight drives from the east
      pass 2 (north held out): train on east, south and west; answer the north rows
      ... after the fourth pass every row has exactly one answer.
    """
    answered = np.full(len(labels), -1)
    for _, train, test in rounds:
        model = make_model(name, seed)
        model.fit(rows[train], labels[train])
        answered[test] = model.predict(rows[test])
    return answered


# --- The shuffled-label tests run in worker processes; each worker keeps these in memory ---------
_SHARED: dict = {}


def _start_worker(shared: dict) -> None:
    """Called once in each worker process: keep the data every shuffled test needs."""
    _SHARED.update(shared)


def _shuffled_test(job: tuple[str, str, str, int]) -> tuple[str, str, str, int, float]:
    """One shuffled-label test: deal the labels at random among the drives, run the whole test, score it."""
    protocol, kind, name, shuffle = job
    # A different, reproducible deal for every shuffle number.
    rng = np.random.default_rng([20261210, shuffle])
    dealt = drive_tools.shuffle_maneuvers(_SHARED["drives"], rng)
    labels = np.array([_SHARED["class_number"][maneuver] for maneuver in dealt])
    answered = answers(_SHARED["rows"][kind], labels, _SHARED["protocols"][protocol], name, seed=0)
    return protocol, kind, name, shuffle, float(np.mean(answered == labels))


def main() -> None:
    # --- 1. Read the options ----------------------------------------------------------
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--table", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--shuffles", type=int, default=200)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out = Path(args.out)
    if (out / "accuracy.csv").exists():
        raise FileExistsError(f"{out} already holds results; choose a new folder")
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    # --- 2. One time course per drive and condition --------------------------------------------
    table = pd.read_csv(Path(args.table) / "images.csv")
    drives, courses = drive_tools.course_table(table)
    classes = sorted(drives["maneuver"].unique())
    class_number = {name: k for k, name in enumerate(classes)}
    labels = drives["maneuver"].map(class_number).to_numpy()
    rows = {kind: drive_tools.descriptor(courses, kind) for kind in drive_tools.DESCRIPTORS}
    print(
        f"{len(drives)} rows = {drives['trajectory'].nunique()} drives x {drives['condition'].nunique()} conditions;"
        f" classes {classes}; numbers per row: { {kind: r.shape[1] for kind, r in rows.items()} }",
        flush=True,
    )
    print(f"settings of the models: {MODEL_SETTINGS}; forest seeds 0 to {args.seeds - 1}", flush=True)
    # The courses themselves, for the figure: one row per (drive, condition, measurement).
    course_rows = []
    for i, drive in enumerate(drives.itertuples()):
        for m, measurement in enumerate(drive_tools.COURSE_MEASUREMENTS):
            row = dict(trajectory=drive.trajectory, condition=drive.condition, measurement=measurement)
            row.update({f"slice{k}": courses[i, m, k] for k in range(courses.shape[2])})
            course_rows.append(row)
    pd.DataFrame(course_rows).to_csv(out / "courses.csv", index=False, float_format="%.5g")

    # --- 3. The protocols: each is a list of rounds (held out, training rows, test rows) ---------
    protocols = {
        "held-out direction": list(splits.leave_one_out(drives, "direction")),
        "held-out vehicle": list(splits.leave_one_out(drives, "vehicle")),
        "held-out vehicle and direction": list(splits.leave_one_pair_out(drives, "vehicle", "direction")),
    }
    shared_drives = {
        name: [splits.shared_groups(drives, train, test) for _, train, test in rounds]
        for name, rounds in protocols.items()
    }
    print(f"drives on both sides of a split (must all be 0): {shared_drives}", flush=True)
    for name, rounds in protocols.items():
        tested = np.concatenate([test for _, _, test in rounds])
        assert sorted(tested) == list(range(len(drives))), f"{name}: every row must be tested exactly once"

    # --- 4. Train and answer ------------------------------------------------------------------------
    # Four nested loops: protocol, descriptor, model, seed. The first passes:
    #   pass 1: "held-out direction", "shape", logistic regression (it has no randomness: one run)
    #   pass 2: "held-out direction", "shape", random forest, seed 0
    #   pass 3: the same with seed 1 ... pass 6: seed 4
    #   pass 7: "held-out direction", "shape and level", logistic regression ... and so on.
    predictions = []
    for protocol, rounds in protocols.items():
        for kind in drive_tools.DESCRIPTORS:
            for name in MODEL_SETTINGS:
                seeds = range(args.seeds) if name == "random forest" else range(1)
                for seed in seeds:
                    answered = answers(rows[kind], labels, rounds, name, seed)
                    kept = drives[["trajectory", "condition", "vehicle", "maneuver", "direction"]].copy()
                    kept.insert(0, "seed", seed)
                    kept.insert(0, "model", name)
                    kept.insert(0, "descriptor", kind)
                    kept.insert(0, "protocol", protocol)
                    kept["truth"], kept["answer"] = labels, answered
                    predictions.append(kept)
                    print(
                        f"  {protocol} / {kind} / {name} / seed {seed}: {np.mean(answered == labels):.4f}"
                        f" ({time.time() - started:.0f} s)",
                        flush=True,
                    )
    predictions = pd.concat(predictions, ignore_index=True)
    predictions["correct"] = predictions["truth"] == predictions["answer"]
    predictions.to_csv(out / "predictions.csv", index=False)
    setup = ["protocol", "descriptor", "model"]

    # --- 5. Accuracy: all rows, per condition, per vehicle; the range from resampling drives -----
    rng = np.random.default_rng(0)
    resamples = [drive_tools.resample_drives(drives, rng) for _ in range(args.resamples)]
    drive_row = {(t, c): i for i, (t, c) in enumerate(zip(drives["trajectory"], drives["condition"]))}
    accuracy_rows = []
    for (protocol, kind, name), group in predictions.groupby(setup, sort=False):
        per_seed = group.groupby("seed")["correct"].mean()
        # Share of the seeds that were right, for each of the 256 rows, in the order of `drives`.
        row_share = group.groupby(["trajectory", "condition"])["correct"].mean()
        score = np.empty(len(drives))
        for key, value in row_share.items():
            score[drive_row[key]] = value
        resampled = np.array([score[chosen].mean() for chosen in resamples])
        # One answer per drive and seed: the answer given most often over the eight conditions.
        vote = group.groupby(["seed", "trajectory"]).agg(
            truth=("truth", "first"), answer=("answer", lambda a: a.value_counts().idxmax())
        )
        base = dict(protocol=protocol, descriptor=kind, model=name)
        accuracy_rows.append(
            dict(
                **base,
                subset="all",
                accuracy=group["correct"].mean(),
                lowest_seed=per_seed.min(),
                highest_seed=per_seed.max(),
                range_low=np.percentile(resampled, 2.5),
                range_high=np.percentile(resampled, 97.5),
                drive_accuracy=(vote["truth"] == vote["answer"]).mean(),
                n_rows=len(score),
            )
        )
        for column in ("condition", "vehicle", "maneuver"):
            for value, part in group.groupby(column):
                accuracy_rows.append(
                    dict(
                        **base,
                        subset=f"{column}: {value}",
                        accuracy=part["correct"].mean(),
                        n_rows=len(part) // per_seed.size,
                    )
                )
    accuracy = pd.DataFrame(accuracy_rows)
    accuracy.to_csv(out / "accuracy.csv", index=False, float_format="%.4f")
    overall = accuracy[accuracy["subset"] == "all"].drop(columns=["subset"])
    print(overall.round(3).to_string(index=False), flush=True)

    # --- 6. Which maneuvers are confused -------------------------------------------------------------
    confusion = predictions.groupby(setup + ["truth", "answer"]).size().rename("count").reset_index()
    confusion["truth"] = confusion["truth"].map(dict(enumerate(classes)))
    confusion["answer"] = confusion["answer"].map(dict(enumerate(classes)))
    confusion.to_csv(out / "confusion.csv", index=False)

    # --- 7. The same tests with shuffled labels: what luck alone scores ------------------------------
    # Every job is one complete test (all rounds of one protocol) on labels dealt at random
    # among the drives, with the real settings and forest seed 0. The jobs are handed to
    # worker processes, which return in any order.
    jobs = [
        (protocol, kind, name, shuffle)
        for protocol in protocols
        for kind in drive_tools.DESCRIPTORS
        for name in MODEL_SETTINGS
        for shuffle in range(args.shuffles)
    ]
    shared = dict(drives=drives, rows=rows, protocols=protocols, class_number=class_number)
    shuffled_rows = []
    with Pool(args.workers, initializer=_start_worker, initargs=(shared,)) as pool:
        for done, result in enumerate(pool.imap_unordered(_shuffled_test, jobs, chunksize=4)):
            shuffled_rows.append(result)
            if (done + 1) % 300 == 0:
                print(
                    f"  shuffled tests: {done + 1} of {len(jobs)} ({time.time() - started:.0f} s)", flush=True
                )
    shuffled = pd.DataFrame(shuffled_rows, columns=setup + ["shuffle", "accuracy"]).sort_values(
        setup + ["shuffle"]
    )
    shuffled.to_csv(out / "shuffled.csv", index=False, float_format="%.4f")
    # Compare each real score (forest: seed 0, the seed the shuffles use) with its shuffles.
    # chance_of_luck = (1 + shuffles that score at least as high) / (1 + shuffles): the
    # "1 +" counts the real labels as one of the possible deals, so it can never be 0.
    summary = []
    seed0 = predictions[predictions["seed"] == 0].groupby(setup)["correct"].mean()
    for key, group in shuffled.groupby(setup, sort=False):
        null, real = group["accuracy"].to_numpy(), float(seed0[key])
        summary.append(
            dict(
                zip(setup, key),
                real=real,
                shuffled_mean=null.mean(),
                shuffled_95th=np.percentile(null, 95),
                shuffled_highest=null.max(),
                chance_of_luck=(1 + int((null >= real).sum())) / (1 + len(null)),
            )
        )
    summary = pd.DataFrame(summary)
    print(summary.round(4).to_string(index=False), flush=True)

    # --- 8. Shorter observation: only the first slices of every drive -------------------------------
    # One pass per number of slices: 2 slices = the first 1.2 s of each drive, 4 = 2.4 s,
    # 6 = 3.6 s, 8 = the whole 4.8 s. Training and test rows are both cut the same way.
    time_rows = []
    for n_slices in SLICES_OBSERVED:
        for kind in drive_tools.DESCRIPTORS:
            cut_rows = drive_tools.descriptor(courses, kind, first_slices=n_slices)
            for protocol in ("held-out direction", "held-out vehicle"):
                for name in MODEL_SETTINGS:
                    seeds = range(args.seeds) if name == "random forest" else range(1)
                    scores = [
                        float(np.mean(answers(cut_rows, labels, protocols[protocol], name, seed) == labels))
                        for seed in seeds
                    ]
                    time_rows.append(
                        dict(
                            protocol=protocol,
                            descriptor=kind,
                            model=name,
                            seconds=n_slices * drive_tools.IMAGES_PER_SLICE * drive_tools.SECONDS_PER_IMAGE,
                            accuracy=float(np.mean(scores)),
                            lowest_seed=min(scores),
                            highest_seed=max(scores),
                        )
                    )
    observed = pd.DataFrame(time_rows)
    observed.to_csv(out / "observed_time.csv", index=False, float_format="%.4f")
    print(
        observed.pivot_table(index=setup, columns="seconds", values="accuracy").round(3).to_string(),
        flush=True,
    )

    # --- 9. Which measurement carries the maneuver: one course at a time ----------------------------
    # The rows are rebuilt from the shape of a single measurement (8 numbers instead of 32)
    # and the test is repeated. One pass per measurement:
    #   pass 1: only the course of the range extent
    #   pass 2: only the course of the Doppler extent ... then Doppler spread, then energy.
    single_rows = []
    for m, measurement in enumerate(drive_tools.COURSE_MEASUREMENTS):
        one_course = drive_tools.descriptor(courses[:, [m], :], "shape")
        for protocol in ("held-out direction", "held-out vehicle"):
            for name in MODEL_SETTINGS:
                seeds = range(args.seeds) if name == "random forest" else range(1)
                scores = [
                    float(np.mean(answers(one_course, labels, protocols[protocol], name, seed) == labels))
                    for seed in seeds
                ]
                single_rows.append(
                    dict(
                        protocol=protocol,
                        measurement=measurement,
                        model=name,
                        accuracy=float(np.mean(scores)),
                        lowest_seed=min(scores),
                        highest_seed=max(scores),
                    )
                )
    single = pd.DataFrame(single_rows)
    single.to_csv(out / "single_measurement.csv", index=False, float_format="%.4f")
    print(
        single.pivot_table(index=["protocol", "model"], columns="measurement", values="accuracy")
        .round(3)
        .to_string(),
        flush=True,
    )

    # --- 10. The record -----------------------------------------------------------------------------
    record = dict(
        classes=classes,
        n_rows=len(drives),
        n_drives=int(drives["trajectory"].nunique()),
        conditions=sorted(drives["condition"].unique()),
        measurements=dict(drive_tools.COURSE_MEASUREMENTS),
        slices=drive_tools.N_SLICES,
        images_per_slice=drive_tools.IMAGES_PER_SLICE,
        descriptors={kind: drive_tools.descriptor_names(kind) for kind in drive_tools.DESCRIPTORS},
        model_settings=MODEL_SETTINGS,
        forest_seeds=list(range(args.seeds)),
        drives_shared_between_train_and_test=shared_drives,
        shuffles=args.shuffles,
        resamples=args.resamples,
        share_of_images_in_which_the_vehicle_was_found={
            f"{vehicle} / {condition}": round(float(part["images_found"].sum() / part["images"].sum()), 4)
            for (vehicle, condition), part in drives.groupby(["vehicle", "condition"])
        },
        shuffled_label_tests=summary.round(4).to_dict(orient="records"),
        seconds=round(time.time() - started),
    )
    (out / "record.json").write_text(json.dumps(record, indent=1))
    print(f"wrote {out} in {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
