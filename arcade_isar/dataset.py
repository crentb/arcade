"""
dataset.py - index and read the simulated vehicle radar images straight from their zips.

Author: Cameron Renteria

Purpose
-------
Turn the published archives (one zip file per vehicle, for example Truck.zip) into a
table with one row per radar image, and read any image as a NumPy array without
unpacking the archive.

Why this exists
---------------
Each zip file is about 30 gigabytes and holds 5,992 data files of 4.9 megabytes.
Unpacking doubles the disk use and is not needed: the members are stored uncompressed,
so one image can be read from the middle of the archive as fast as from a loose file.
The folder names also carry all the labels (vehicle, maneuver, direction, noise or
clutter level, image number), and parsing them once gives every later step a clean
table to filter.

Inputs
------
The zip archives of "Dataset of simulated inverse synthetic aperture radar (ISAR)
images of automotive targets" (Pandey and Ram, IEEE DataPort, 10.21227/hjw9-d428).
A member path looks like

    Truck/Left_turn/Truck_ISAR_processing_left_turn_east/Results_with_AWGN_SNR_+10dB/
        23-Sep-2020/truck_left_turn_east/freq_domain_data/truck_left_turn_east_TD_CPI_02_FD.mat

The environment variable `ARCADE_DATA` may name the folder that holds the zip files.

The data set's own abbreviations, as they appear in those paths
----------------------------------------------------------------
"AWGN"  additive white Gaussian noise: random receiver noise, here called "noise"
"SNR"   signal-to-noise ratio: the number after it (-5 to +10) labels the noise level
"CPI"   coherent processing interval: the 0.1 s of pulses that make one image; the
        number after it is the image number within a drive (2 to 49)

Outputs
-------
`Record` objects (one per file), a pandas table of them, and complex arrays of shape
(266, 1200): rows are range bins, columns are Doppler bins.

Words used here
---------------
trajectory  one drive: one vehicle doing one maneuver from one direction
scene       one instant of one drive (one image number of one trajectory)
condition   how the scene was degraded: "noise_-5dB" ... "noise_+10dB" (receiver noise
            at the four labelled levels) or "clutter_2.5mps" ... "clutter_10mps" (ground
            clutter for four wind speeds in metres per second)

Side effects / non-obvious behaviour
------------------------------------
* Nothing is written and nothing is unpacked; archives are opened read-only.
* One open archive handle is kept per process, so worker processes never share a file
  position.
* Each data file holds a single variable named `rd` that is already the focused complex
  range-Doppler image (the two-dimensional Fourier transform of the pulse data), not
  raw pulses.
"""

from __future__ import annotations

import io
import os
import re
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.io import loadmat

# --- 1. Label vocabularies of the data set ----------------------------------------------
MANEUVERS = ("left_turn", "right_turn", "straight", "u_turn")
DIRECTIONS = ("east", "north", "south", "west")
NOISE_LEVELS_DB = (-5.0, 0.0, 5.0, 10.0)  # the four labelled receiver-noise levels (decibels)
CLUTTER_WIND_M_PER_S = (2.5, 5.0, 7.5, 10.0)  # wind speeds of the clutter model (metres per second)
IMAGE_SHAPE = (266, 1200)  # (range bins, Doppler bins) of every image

# Folder that names the impairment and its level, e.g. "Results_with_AWGN_SNR_-5dB".
# Read the pattern as: the fixed words, then either a signed number followed by "dB"
# (captured under the name "noise") OR a number followed by "mps" (captured as "wind").
_CONDITION = re.compile(
    r"^Results_with_(?:AWGN_SNR_(?P<noise>[+-]?\d+(?:\.\d+)?)dB"
    r"|clutter_wind_velocity_(?P<wind>\d+(?:\.\d+)?)mps)$"
)
# File name, e.g. "truck_left_turn_east_TD_CPI_02_FD.mat": a stem, the image number after
# "CPI_", and an ending that says whether this is the data file or the authors' picture.
_FILE = re.compile(
    r"^(?P<stem>.+)_TD_CPI_(?P<number>\d+)_" r"(?P<tail>FD\.mat|ISAR_with_noise\.png|ISAR_with_clutter\.png)$"
)
# The stem carries vehicle, maneuver and direction, e.g. "fullsize_car_U_turn_west".
_STEM = re.compile(
    r"^(?P<vehicle>.+?)_(?P<maneuver>left_turn|right_turn|u_turn|straight)_"
    r"(?P<direction>east|north|south|west)$",
    re.IGNORECASE,
)


# --- 2. One file of the data set ------------------------------------------------------------
@dataclass(frozen=True)
class Record:
    """Labels and location of one file inside an archive."""

    vehicle: str  # "truck", "fullsize_car", ...
    maneuver: str  # one of `MANEUVERS`
    direction: str  # one of `DIRECTIONS` (the label used in the folder names)
    impairment: str  # "noise" (receiver noise) or "clutter" (wind-blown ground clutter)
    level: float  # labelled noise level in decibels for "noise"; wind speed for "clutter"
    image_number: int  # position within the drive (one image per 0.1 s; 2 to 49)
    kind: str  # "image" = complex range-Doppler matrix; "picture" = the authors' drawing of it
    archive: str  # zip file name, e.g. "Truck.zip"
    member: str  # path of the file inside the zip

    @property
    def trajectory(self) -> str:
        """The drive this image belongs to: vehicle, maneuver and direction."""
        return f"{self.vehicle}/{self.maneuver}/{self.direction}"

    @property
    def scene(self) -> str:
        """One instant of one drive; the same scene exists under all eight conditions."""
        return f"{self.trajectory}/image{self.image_number:02d}"

    @property
    def condition(self) -> str:
        """Short name of the impairment and level, e.g. "noise_+10dB" or "clutter_2.5mps"."""
        if self.impairment == "noise":
            return f"noise_{self.level:+g}dB"
        return f"clutter_{self.level:g}mps"


def parse_member(member: str, archive: str = "") -> Record | None:
    """Read the labels out of one member path; None for folders and unknown files.

    A path has eight parts separated by "/". Part 4 names the condition, the last part
    is the file name, and the file name's stem repeats vehicle, maneuver and direction.
    """
    parts = member.split("/")
    if len(parts) != 8 or not parts[-1]:
        return None
    condition = _CONDITION.match(parts[3])
    name = _FILE.match(parts[-1])
    if condition is None or name is None:
        return None
    stem = _STEM.match(name["stem"])
    if stem is None:
        return None
    if condition["noise"] is not None:
        impairment, level = "noise", float(condition["noise"])
    else:
        impairment, level = "clutter", float(condition["wind"])
    return Record(
        vehicle=stem["vehicle"].lower(),
        maneuver=stem["maneuver"].lower(),
        direction=stem["direction"].lower(),
        impairment=impairment,
        level=level,
        image_number=int(name["number"]),
        kind="image" if name["tail"] == "FD.mat" else "picture",
        archive=archive,
        member=member,
    )


# --- 3. Index of one or more archives -----------------------------------------------------------
def find_archives(root: str | os.PathLike | None = None) -> list[Path]:
    """The zip archives in `root` (default: the folder named by the variable ARCADE_DATA)."""
    root = root if root is not None else os.environ.get("ARCADE_DATA")
    if root is None:
        raise FileNotFoundError("give a data folder or set the ARCADE_DATA environment variable")
    archives = sorted(Path(root).expanduser().glob("*.zip"))
    if not archives:
        raise FileNotFoundError(f"no zip archives in {root}")
    return archives


def build_index(archives: Iterable[str | os.PathLike]) -> list[Record]:
    """Parse every member name of every archive (reads only the directories of the zip files).

    The two loops visit every path of every archive. For the first archive, Truck.zip:
      pass 1: member "Truck/" is a folder -> parse_member returns None -> skipped
      pass 2: member "Truck/Left_turn/.../truck_left_turn_east_TD_CPI_02_FD.mat"
              -> a Record(vehicle="truck", maneuver="left_turn", direction="east",
                 impairment="noise", level=10.0, image_number=2, kind="image", ...)
              -> appended to the list
    and so on for all 12,645 entries, then the same for the next archive.
    """
    records: list[Record] = []
    for path in archives:
        path = Path(path)
        with zipfile.ZipFile(path) as zip_file:
            for member in zip_file.namelist():
                record = parse_member(member, archive=path.name)
                if record is not None:
                    records.append(record)
    # A fixed order, so the same data always give the same table, row for row.
    records.sort(
        key=lambda r: (r.vehicle, r.maneuver, r.direction, r.impairment, r.level, r.image_number, r.kind)
    )
    return records


def to_table(records: Iterable[Record]):
    """Records as a pandas table, with `trajectory`, `scene` and `condition` columns added."""
    import pandas as pd  # imported here so reading one image does not need pandas

    rows = []
    for record in records:
        row = asdict(record)
        row.update(trajectory=record.trajectory, scene=record.scene, condition=record.condition)
        rows.append(row)
    return pd.DataFrame(rows)


# --- 4. Reading ---------------------------------------------------------------------------------
# One open handle per (process, archive). A handle must not be shared between processes:
# they would move each other's position in the file.
_HANDLES: dict[tuple[int, str], zipfile.ZipFile] = {}


def _open(archive_path: str | os.PathLike) -> zipfile.ZipFile:
    key = (os.getpid(), str(archive_path))
    if key not in _HANDLES:
        _HANDLES[key] = zipfile.ZipFile(archive_path)
    return _HANDLES[key]


def read_bytes(archive_path: str | os.PathLike, member: str) -> bytes:
    """The raw bytes of one member."""
    return _open(archive_path).read(member)


def read_image(archive_path: str | os.PathLike, member: str, dtype=np.complex64) -> np.ndarray:
    """One complex range-Doppler image, shape (266, 1200): rows range, columns Doppler.

    The files store 16 bytes per pixel (complex128). The default here, complex64, is
    8 bytes per pixel: half the memory, and its seven significant digits are far more
    than the noise in the data. Pass dtype=None to keep the stored precision.
    """
    # The bytes of the member are wrapped so that loadmat can treat them as an open file.
    data = loadmat(io.BytesIO(read_bytes(archive_path, member)), variable_names=["rd"])
    image = data["rd"]
    if image.shape != IMAGE_SHAPE:
        raise ValueError(f"{member}: expected shape {IMAGE_SHAPE}, found {image.shape}")
    return image if dtype is None else image.astype(dtype)


def read_picture(archive_path: str | os.PathLike, member: str) -> np.ndarray:
    """The authors' drawing of an image as an array (height, width, 3 or 4) of values in [0, 1]."""
    import matplotlib.image as mpimg

    return mpimg.imread(io.BytesIO(read_bytes(archive_path, member)), format="png")


# --- 5. A convenient handle on the whole data set ---------------------------------------------
class ImageArchive:
    """The indexed data set: filter its table with pandas, read images with `read`.

    Example
    -------
    >>> data = ImageArchive("/data/simulated_vehicle_radar")
    >>> row = data.select(vehicle="truck", maneuver="straight", direction="north",
    ...                   condition="noise_+10dB", image_number=25).iloc[0]
    >>> image = data.read(row)            # complex array (266, 1200)
    """

    def __init__(self, root: str | os.PathLike | None = None):
        self.archives = {path.name: path for path in find_archives(root)}
        self.records = build_index(self.archives.values())
        everything = to_table(self.records)
        self.table = everything[everything["kind"] == "image"].reset_index(drop=True)
        self.pictures = everything[everything["kind"] == "picture"].reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.table)

    def select(self, **labels):
        """Rows whose columns equal the given values, e.g. select(vehicle="truck", image_number=10).

        `keep` starts as "every row" and each label narrows it. With
        select(vehicle="truck", maneuver="straight") on the 11,984 rows:
          pass 1 (vehicle == "truck"):     5,992 rows stay marked
          pass 2 (maneuver == "straight"): 1,520 of those stay marked
        """
        keep = np.ones(len(self.table), dtype=bool)
        for column, value in labels.items():
            keep &= (self.table[column] == value).to_numpy()
        return self.table[keep]

    def read(self, row, dtype=np.complex64) -> np.ndarray:
        """The complex image of one table row (or Record)."""
        return read_image(self.archives[row.archive], row.member, dtype=dtype)

    def read_scene(self, scene: str, condition: str, dtype=np.complex64) -> np.ndarray:
        """The image of one scene under one condition, e.g. ("truck/straight/north/image25", "noise_+0dB")."""
        rows = self.select(scene=scene, condition=condition)
        if len(rows) != 1:
            raise KeyError(f"{len(rows)} images for scene {scene!r} under {condition!r}")
        return self.read(rows.iloc[0], dtype=dtype)

    def picture(self, row) -> np.ndarray:
        """The authors' drawing that belongs to one table row."""
        match = self.pictures[
            (self.pictures["scene"] == row.scene) & (self.pictures["condition"] == row.condition)
        ]
        if len(match) != 1:
            raise KeyError(f"{len(match)} pictures for {row.scene} under {row.condition}")
        chosen = match.iloc[0]
        return read_picture(self.archives[chosen.archive], chosen.member)
