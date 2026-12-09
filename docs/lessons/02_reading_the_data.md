# Lesson 2: Reading the data set

**You will be able to:** explain how 11,984 images are organized, pull an image's labels out of its path, and select and read images with a table.

**Read first:** `arcade_isar/dataset.py`, all five blocks.

## The idea

The data set comes as one zip archive per vehicle (about 30 GB each). Inside, every image sits at a path that spells out what it is:

```
Truck/Left_turn/Truck_ISAR_processing_left_turn_east/Results_with_AWGN_SNR_+10dB/
    23-Sep-2020/truck_left_turn_east/freq_domain_data/truck_left_turn_east_TD_CPI_02_FD.mat
```

Reading from left to right: the vehicle, the maneuver, the direction, the condition (here: noise at a signal-to-noise ratio, or SNR, level of +10 dB), and at the end the image number, `CPI_02`. CPI stands for coherent processing interval: the 0.1 s of pulses that make one image. A drive of 5 s gives about 48 images.

Three words used throughout the project:

- a **trajectory** is one drive: one vehicle, one maneuver, one direction (32 in the two archives);
- a **scene** is one instant of one drive (1,498 in all);
- a **condition** is how the scene was degraded: four noise levels (`noise_-5dB` to `noise_+10dB`) and four clutter levels (`clutter_2.5mps` to `clutter_10mps`). Every scene exists under all eight.

Two design choices in `dataset.py` are worth understanding.

1. **Nothing is unpacked.** A zip archive has a directory at its end listing where each member starts. Because these members are stored without compression, one image can be read from the middle of the 30 GB file directly. Unpacking would double the disk use for no gain.
2. **Labels are parsed once into a table.** After that, choosing images is a filter on a table, not string handling.

## Try it

Parsing needs no data:

```python
from arcade_isar.dataset import parse_member

path = ("Truck/Left_turn/Truck_ISAR_processing_left_turn_east/Results_with_AWGN_SNR_+10dB/"
        "23-Sep-2020/truck_left_turn_east/freq_domain_data/truck_left_turn_east_TD_CPI_02_FD.mat")
rec = parse_member(path, "Truck.zip")
print(rec.vehicle, rec.maneuver, rec.direction)   # truck left_turn east
print(rec.condition, rec.cpi, rec.kind)           # noise_+10dB 2 rd
print(rec.scene)                                  # truck/left_turn/east/image02
```

On the real data (set `ARCADE_DATA` to the folder that holds the zips):

```python
from arcade_isar.dataset import ImageArchive

ds = ImageArchive()
print(len(ds))                                              # 11984
rows = ds.select(vehicle="truck", maneuver="straight", condition="noise_0dB")
print(len(rows), rows["direction"].unique())
image = ds.read(rows.iloc[0])                               # complex array (266, 1200)
clean = ds.read_scene(rows.iloc[0].scene, "clutter_2.5mps") # the same instant, without noise
```

## In the code

- **Block 1** lists the vocabularies and three regular expressions. A regular expression is a pattern for text; `(?P<snr>[+-]?\d+(?:\.\d+)?)` reads "an optional sign, digits, optionally a point and more digits, and call it snr".
- **Block 2**, `Record`, is a `dataclass`: a small object that only holds named values. `frozen=True` means a record cannot be changed after it is made. The three `@property` methods compute `trajectory`, `scene` and `condition` from the stored values, so they can never disagree with them.
- **Block 3** builds the index by reading only the zip directories (fast), and `to_table` turns it into a pandas table.
- **Block 4** reads one image. `io.BytesIO` wraps the bytes from the zip so that `scipy.io.loadmat` can treat them as a file. Note the shape check: a wrong file fails loudly here instead of producing a wrong result later.
- **Block 5**, `ImageArchive`, ties it together.

## Exercises

`exercises/ex02_labels.py`: write `condition_from_folder`, `image_number_from_filename`, `count_by` with plain string methods and a dictionary (no regular expressions needed).

## Check yourself

1. Why does `Record` compute `scene` instead of storing it? *(So it cannot go out of step with vehicle, maneuver, direction and cpi.)*
2. What would go wrong if two worker processes shared one open zip handle? *(They would move each other's read position; `_open` keeps one handle per process.)*
3. Which condition serves as the clean reference, and why? *(`clutter_2.5mps`: the clutter files hold no receiver noise, and this is the weakest clutter. `scripts/00_data_facts.py` measures both facts.)*
