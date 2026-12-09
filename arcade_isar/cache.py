"""
cache.py - a compact copy on disk of selected images, for fast repeated access.

Author: Cameron Renteria

Purpose
-------
Store chosen scenes under chosen conditions in one large array on disk that is read
piece by piece on demand, so a training loop can fetch any image in well under a
millisecond instead of parsing a 4.9 megabyte data file from a zip file each time.

Why this exists
---------------
Training a network revisits each image many times. Reading through the zip file costs
about 40 milliseconds per image; the cache removes that cost, at a quarter of the
stored size.

Format
------
<folder>/images.f16   an array of 16-bit floating-point numbers with shape
                      (scenes, conditions, 2, 266, 1200): the real part and the
                      imaginary part of each image, multiplied by AMPLITUDE_SCALE
<folder>/index.json   scene names, condition names, shape, scale

Amplitudes are stored in units of one millionth of the square root of a watt, so that a
power of 1 equals -90 dBm, the noise floor of the cleanest noisy files. In these units
the four noise levels have typical amplitudes of 1.0, 1.8, 3.2 and 5.6, and the
strongest scatterers are near 80. A 16-bit floating-point number holds that range with
a relative precision of 1 part in 2048 per value, about 66 decibels below each value's
own level: far below the noise it is stored with.

Inputs / Outputs
----------------
`build` reads from an `ImageArchive` and writes the two files; `Cache` opens them
read-only and returns complex images in the scaled units.

Side effects / non-obvious behaviour
------------------------------------
`build` refuses to overwrite an existing cache. All later processing uses the scaled
units; multiply a power by POWER_UNIT_W (one million-millionth of a watt) to return to
watts.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

AMPLITUDE_SCALE = 1.0e6  # stored value = amplitude in square-root watts, times one million
POWER_UNIT_W = 1.0 / AMPLITUDE_SCALE**2  # one unit of power, in watts: equal to -90 dBm
POWER_UNIT_DBM = -90.0
IMAGE_SHAPE = (266, 1200)


def noise_power_units(level_db: float) -> float:
    """Mean noise power of a noisy file in cache units, from its labelled level.

    Measured on the data: the noise floor is -80 dBm minus the label. In cache units
    (1 = -90 dBm) the four labels -5, 0, +5, +10 give 31.6, 10.0, 3.16 and 1.0.
    """
    return 10.0 ** ((-80.0 - level_db - POWER_UNIT_DBM) / 10.0)


def _load_scaled(job) -> tuple[int, int, np.ndarray]:
    """Worker: read one image and return it as a (2, rows, columns) block of 16-bit floats."""
    scene_index, condition_index, archive_path, member = job
    from arcade_isar.dataset import read_image

    image = read_image(archive_path, member, dtype=None) * AMPLITUDE_SCALE
    return scene_index, condition_index, np.stack([image.real, image.imag]).astype(np.float16)


def build(dataset, scenes: list[str], conditions: list[str], folder, workers: int = 3) -> Path:
    """Write the cache of `scenes` x `conditions`; returns the folder.

    The first pair of loops only makes a list of jobs, one per image. With scenes
    ["truck/left_turn/east/image02", "truck/left_turn/east/image04", ...] and conditions
    ["noise_-5dB", "noise_+0dB", ...]:
      pass 1: (0, 0, ".../Truck.zip", ".../truck_left_turn_east_TD_CPI_02_FD.mat" of the -5 dB folder)
      pass 2: (0, 1, ".../Truck.zip", the same image number in the 0 dB folder)
      ... then scene 1 with every condition, and so on.
    The worker processes then read those images in whatever order they finish, and each
    result is written to its own place [scene, condition] of the big array.
    """
    from multiprocessing import Pool

    folder = Path(folder)
    if (folder / "index.json").exists():
        raise FileExistsError(f"{folder} already holds a cache")
    folder.mkdir(parents=True, exist_ok=True)
    shape = (len(scenes), len(conditions), 2) + IMAGE_SHAPE
    stored = np.lib.format.open_memmap(folder / "images.f16", mode="w+", dtype=np.float16, shape=shape)
    by_scene = dataset.table.set_index(["scene", "condition"])
    jobs = []
    for scene_index, scene in enumerate(scenes):
        for condition_index, condition in enumerate(conditions):
            row = by_scene.loc[(scene, condition)]
            jobs.append((scene_index, condition_index, str(dataset.archives[row.archive]), row.member))
    with Pool(workers) as pool:
        for done, (scene_index, condition_index, block) in enumerate(
            pool.imap_unordered(_load_scaled, jobs, chunksize=4)
        ):
            stored[scene_index, condition_index] = block
            if (done + 1) % 200 == 0:
                print(f"  cached {done + 1} of {len(jobs)} images", flush=True)
    stored.flush()
    index = {
        "scenes": list(scenes),
        "conditions": list(conditions),
        "shape": list(shape),
        "amplitude_scale": AMPLITUDE_SCALE,
        "power_unit_dbm": POWER_UNIT_DBM,
    }
    (folder / "index.json").write_text(json.dumps(index, indent=1))
    return folder


class Cache:
    """Read-only view of a cache: `cache.get(scene_index, condition)` gives a complex image."""

    def __init__(self, folder):
        folder = Path(folder)
        self.index = json.loads((folder / "index.json").read_text())
        self.scenes: list[str] = self.index["scenes"]
        self.conditions: list[str] = self.index["conditions"]
        # mmap_mode="r": the array stays on disk and only the requested part is read.
        self._data = np.load(folder / "images.f16", mmap_mode="r")
        self._position = {condition: j for j, condition in enumerate(self.conditions)}

    def __len__(self) -> int:
        return len(self.scenes)

    def get(self, scene_index: int, condition: str) -> np.ndarray:
        """One image in cache units (an amplitude of 1 is -90 dBm), as a complex array."""
        block = self._data[scene_index, self._position[condition]]
        return block[0].astype(np.float32) + 1j * block[1].astype(np.float32)

    def patch(
        self, scene_index: int, condition: str, top: int, left: int, height: int, width: int
    ) -> np.ndarray:
        """A rectangular piece of one image, read without loading the whole image."""
        block = self._data[scene_index, self._position[condition], :, top : top + height, left : left + width]
        return block[0].astype(np.float32) + 1j * block[1].astype(np.float32)
