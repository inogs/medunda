from datetime import datetime
from pathlib import Path

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from netcdf_utils import DEPTH
from netcdf_utils import LATITUDE
from netcdf_utils import empty_archive
from netcdf_utils import make_dataset
from netcdf_utils import write_archive
from pydantic import TypeAdapter
from pydantic import ValidationError

from medunda.components.data_files import AnyDataSource
from medunda.components.data_files import DataSource
from medunda.components.data_files import NetcdfArchive
from medunda.components.data_files import NetcdfFile

ADAPTER = TypeAdapter(AnyDataSource)


# Models


def test_data_source_is_abstract():
    with pytest.raises(TypeError, match="abstract"):
        DataSource(data_type="something", variable="thetao", mesh_mask="x")


def test_incomplete_subclass_is_abstract():
    class Incomplete(DataSource):
        data_type: str = "incomplete"

    with pytest.raises(TypeError, match="abstract"):
        Incomplete(variable="thetao", mesh_mask="x")


def test_archive_needs_at_least_one_file():
    with pytest.raises(ValidationError, match="at least 1 item"):
        NetcdfArchive(variable="thetao", mesh_mask="x", files=())


def test_dates_do_not_depend_on_the_order_of_the_files():
    files = empty_archive(n_files=3).files
    archive = NetcdfArchive(
        variable="thetao", mesh_mask="x", files=(files[1], files[2], files[0])
    )
    assert archive.start_date == datetime(2025, 1, 1)
    assert archive.end_date == datetime(2025, 1, 3, 23, 59, 59)


def test_json_round_trip():
    archive = empty_archive()
    restored = ADAPTER.validate_json(ADAPTER.dump_json(archive))
    assert isinstance(restored, NetcdfArchive)
    assert restored == archive


def test_json_structure():
    content = empty_archive(n_files=1).model_dump(mode="json")
    assert content == {
        "data_type": "netcdf_archive",
        "variable": "thetao",
        "mesh_mask": "thetao",
        "files": [
            {
                "start_date": "2025-01-01T00:00:00",
                "end_date": "2025-01-01T23:59:59",
                "path": "thetao/daily/0.nc",
            }
        ],
    }


def test_unknown_data_type_is_rejected():
    content = empty_archive().model_dump()
    content["data_type"] = "unknown"
    with pytest.raises(ValidationError, match="unknown"):
        ADAPTER.validate_python(content)


def test_missing_data_type_is_rejected():
    content = empty_archive().model_dump()
    del content["data_type"]
    with pytest.raises(ValidationError):
        ADAPTER.validate_python(content)


def test_get_paths(tmp_path):
    date = datetime(2025, 1, 1)
    absolute = tmp_path / "elsewhere" / "b.nc"
    archive = NetcdfArchive(
        variable="thetao",
        mesh_mask="x",
        files=tuple(
            NetcdfFile(start_date=date, end_date=date, path=p)
            for p in (Path("a.nc"), absolute)
        ),
    )
    assert archive.get_paths(tmp_path) == (tmp_path / "a.nc", absolute)


# Reading


@pytest.mark.parametrize("with_depth", [True, False])
def test_read_single_file(tmp_path, with_depth):
    expected = make_dataset(with_depth=with_depth)
    archive = write_archive(tmp_path, [expected])
    xr.testing.assert_equal(archive.get_data(tmp_path), expected)


@pytest.mark.parametrize("with_depth", [True, False])
@pytest.mark.parametrize("order", [(0, 1, 2), (2, 0, 1)])
def test_files_are_concatenated_in_time_order(tmp_path, order, with_depth):
    parts = [
        make_dataset(start="2025-01-01", n_days=2, with_depth=with_depth),
        make_dataset(start="2025-01-03", n_days=1, with_depth=with_depth),
        make_dataset(start="2025-01-04", n_days=3, with_depth=with_depth),
    ]
    archive = write_archive(tmp_path, [parts[i] for i in order])
    expected = make_dataset(n_days=6, with_depth=with_depth)
    xr.testing.assert_equal(archive.get_data(tmp_path), expected)


def test_read_absolute_paths(tmp_path):
    expected = make_dataset()
    archive = write_archive(tmp_path, [expected])
    path = tmp_path / archive.files[0].path
    file = archive.files[0].model_copy(update={"path": path})
    archive = NetcdfArchive(variable="thetao", mesh_mask="x", files=(file,))
    data = archive.get_data(Path("/this/path/does/not/exist"))
    xr.testing.assert_equal(data, expected)


def test_missing_file(tmp_path):
    archive = write_archive(
        tmp_path, [make_dataset(), make_dataset(start="2025-01-03")]
    )
    (tmp_path / archive.files[1].path).unlink()
    with pytest.raises(FileNotFoundError):
        archive.get_data(tmp_path)


def test_overlapping_files_are_rejected(tmp_path):
    archive = write_archive(
        tmp_path,
        [make_dataset(n_days=3), make_dataset(start="2025-01-02", n_days=3)],
    )
    with pytest.raises(ValueError, match="monotonic"):
        archive.get_data(tmp_path)


def test_incompatible_grids_are_rejected(tmp_path):
    archive = write_archive(
        tmp_path,
        [
            make_dataset(),
            make_dataset(start="2025-01-03", latitude=LATITUDE + 0.25),
        ],
    )
    with pytest.raises(ValueError):
        archive.get_data(tmp_path)


def test_greenwich_longitude_is_cleaned_in_every_file(tmp_path):
    parts = [
        make_dataset(start=start, longitude=np.array([-1.0, zero, 1.0]))
        for start, zero in (
            ("2025-01-01", 1.4387797e-13),
            ("2025-01-03", 1.4210855e-13),
        )
    ]
    data = write_archive(tmp_path, parts).get_data(tmp_path)
    assert data["longitude"].values.tolist() == [-1.0, 0.0, 1.0]
    assert data.sizes["time"] == 4


def test_longitudes_without_greenwich_are_preserved(tmp_path):
    longitude = np.array([0.1, 0.2, 0.3])
    archive = write_archive(tmp_path, [make_dataset(longitude=longitude)])
    data = archive.get_data(tmp_path)
    np.testing.assert_array_equal(data["longitude"].values, longitude)


# Chunks

ALL_CHUNKS = [
    "auto",
    {},
    {"time": 1},
    {"depth": -1},
    {"time": -1, "latitude": 2},
    {"latitude": (1, 3)},
]


@pytest.fixture
def two_files(tmp_path):
    return write_archive(
        tmp_path,
        [make_dataset(n_days=2), make_dataset(start="2025-01-03", n_days=3)],
    )


@pytest.mark.parametrize("chunks", ALL_CHUNKS, ids=str)
def test_data_is_lazy_and_does_not_depend_on_chunks(
    tmp_path, two_files, chunks
):
    data = two_files.get_data(tmp_path, chunks=chunks)
    assert isinstance(data["thetao"].data, da.Array)
    xr.testing.assert_equal(data, make_dataset(n_days=5))


def test_default_chunks_are_auto(tmp_path, two_files):
    default = two_files.get_data(tmp_path)
    auto = two_files.get_data(tmp_path, chunks="auto")
    assert default.chunks == auto.chunks


def test_requested_chunks_are_applied(tmp_path, two_files):
    data = two_files.get_data(tmp_path, chunks={"time": 1, "latitude": 3})
    assert data.chunks["time"] == (1,) * 5
    assert data.chunks["latitude"] == (3, 1)


def test_chunks_are_applied_when_the_files_are_opened(tmp_path, two_files):
    data = two_files.get_data(tmp_path, chunks={"latitude": 2})
    layers = data["thetao"].data.dask.layers
    assert not any("rechunk" in layer for layer in layers)


def test_empty_chunks_preserve_native_chunks(tmp_path):
    archive = write_archive(
        tmp_path, [make_dataset()], encoding={"chunksizes": (1, 3, 2, 5)}
    )
    data = archive.get_data(tmp_path, chunks={})
    assert data["thetao"].chunks == ((1, 1), (len(DEPTH),), (2, 2), (5,))


def test_chunks_of_missing_dimensions_are_ignored(tmp_path):
    expected = make_dataset(with_depth=False)
    archive = write_archive(tmp_path, [expected])
    data = archive.get_data(tmp_path, chunks={"depth": -1, "latitude": 2})
    assert "depth" not in data.dims
    assert data.chunks["latitude"] == (2, 2)
    xr.testing.assert_equal(data, expected)


def test_chunks_do_not_span_over_different_files(tmp_path, two_files):
    data = two_files.get_data(tmp_path, chunks={"time": -1})
    assert data.chunks["time"] == (2, 3)
