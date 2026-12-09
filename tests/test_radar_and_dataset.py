"""
Tests of the radar axes and of the archive reader.

Author: Cameron Renteria

Purpose: check that array positions map to the right physical units, that the labels
are read correctly from the paths inside the archives, and that an image written into a
small zip file is read back unchanged. No real data are needed: the archive is built in
a temporary folder.
"""

import zipfile

import numpy as np
import pytest
from scipy.io import savemat

from arcade_isar.dataset import IMAGE_SHAPE, ImageArchive, build_index, parse_member, read_image
from arcade_isar.radar import DEFAULT

# Two paths laid out exactly like the published archives: a complex image of a truck
# with added noise, and a picture of a car with clutter.
TRUCK = (
    "Truck/Left_turn/Truck_ISAR_processing_left_turn_east/Results_with_AWGN_SNR_+10dB/"
    "23-Sep-2020/truck_left_turn_east/freq_domain_data/truck_left_turn_east_TD_CPI_02_FD.mat"
)
CAR = (
    "Fullsize_car/U_turn/fullsize_car_ISAR_processing_U_turn_west/Results_with_clutter_wind_velocity_2.5mps/"
    "04-Jun-2020/fullsize_car_U_turn_west/isar_image/fullsize_car_U_turn_west_TD_CPI_17_ISAR_with_clutter.png"
)


# --- 1. Radar axes -------------------------------------------------------------------------------
def test_doppler_axis_is_centred_with_ten_hertz_bins():
    doppler = DEFAULT.doppler_axis_hz()
    assert len(doppler) == 1200 and doppler[600] == 0.0
    assert np.allclose(np.diff(doppler), 10.0)  # 1 / 0.1 s
    assert DEFAULT.pulses_per_image == 1200  # 0.1 s / 83.33 microseconds


def test_range_axis_runs_from_far_edge_to_near_edge():
    distance = DEFAULT.range_axis_m()
    assert len(distance) == 266 and distance[0] > distance[-1]  # row 0 is the far edge
    assert np.isclose(distance[0] + distance[-1], 20.0)  # bin centres sit symmetrically in the 20 m window
    assert np.isclose(DEFAULT.range_bin_m, 20.0 / 266)


def test_velocity_follows_from_doppler_and_wavelength():
    # speed = Doppler frequency x wavelength / 2; the edge of the Doppler axis is the
    # largest speed that can be told apart from its opposite.
    assert np.isclose(DEFAULT.wavelength_m, 299_792_458.0 / 77e9)
    assert np.isclose(
        DEFAULT.unambiguous_velocity_m_per_s, DEFAULT.pulse_rate_hz / 2 * DEFAULT.wavelength_m / 2
    )
    with pytest.raises(ValueError):
        DEFAULT.cross_range_axis_m(0.0)  # a target that does not turn has no cross-range scale


# --- 2. Reading the labels from a path -------------------------------------------------------------
def test_parse_noise_file():
    record = parse_member(TRUCK, "Truck.zip")
    assert (record.vehicle, record.maneuver, record.direction) == ("truck", "left_turn", "east")
    assert (record.impairment, record.level, record.image_number, record.kind) == ("noise", 10.0, 2, "image")
    assert record.condition == "noise_+10dB" and record.scene == "truck/left_turn/east/image02"
    assert record.trajectory == "truck/left_turn/east"


def test_parse_clutter_picture():
    record = parse_member(CAR, "Fullsize_car.zip")
    assert (record.vehicle, record.maneuver, record.direction) == ("fullsize_car", "u_turn", "west")
    assert (record.impairment, record.level, record.image_number, record.kind) == (
        "clutter",
        2.5,
        17,
        "picture",
    )
    assert record.condition == "clutter_2.5mps"


def test_parse_rejects_folders_and_unknown_files():
    assert parse_member("Truck/Left_turn/") is None
    assert parse_member(TRUCK.replace("_FD.mat", "_notes.txt")) is None


# --- 3. Reading from a zip file ---------------------------------------------------------------------
@pytest.fixture()
def tiny_archive(tmp_path):
    """A zip file with two images of one scene, laid out like the published archives."""
    rng = np.random.default_rng(0)
    images = {}
    path = tmp_path / "Truck.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        for folder in ("Results_with_AWGN_SNR_+10dB", "Results_with_clutter_wind_velocity_2.5mps"):
            image = rng.normal(size=IMAGE_SHAPE) + 1j * rng.normal(size=IMAGE_SHAPE)
            member = TRUCK.replace("Results_with_AWGN_SNR_+10dB", folder)
            matrix_file = tmp_path / "one.mat"
            savemat(matrix_file, {"rd": image})  # "rd" is the name of the matrix in the published files
            archive.write(matrix_file, member)
            images[member] = image
    return tmp_path, path, images


def test_read_returns_the_stored_matrix(tiny_archive):
    _, path, images = tiny_archive
    for member, image in images.items():
        assert np.array_equal(read_image(path, member, dtype=None), image)
        assert read_image(path, member).dtype == np.complex64


def test_archive_table_and_scene_lookup(tiny_archive):
    root, path, images = tiny_archive
    assert len(build_index([path])) == 2
    data = ImageArchive(root)
    assert len(data) == 2 and set(data.table["condition"]) == {"noise_+10dB", "clutter_2.5mps"}
    image = data.read_scene("truck/left_turn/east/image02", "noise_+10dB", dtype=None)
    assert np.array_equal(image, images[TRUCK])
    assert len(data.select(vehicle="truck", condition="clutter_2.5mps")) == 1
    with pytest.raises(KeyError):
        data.read_scene("truck/left_turn/east/image03", "noise_+10dB")


def test_wrong_shape_is_refused(tmp_path):
    path = tmp_path / "Truck.zip"
    matrix_file = tmp_path / "bad.mat"
    savemat(matrix_file, {"rd": np.zeros((4, 4), dtype=complex)})
    with zipfile.ZipFile(path, "w") as archive:
        archive.write(matrix_file, TRUCK)
    with pytest.raises(ValueError):
        read_image(path, TRUCK)
