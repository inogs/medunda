"""Utilities that write small NetCDF archives to be used in the tests."""

from datetime import datetime
from pathlib import Path

import numpy as np
import xarray as xr

from medunda.components.data_files import NetcdfArchive
from medunda.components.data_files import NetcdfFile
from medunda.components.domain import RectangularDomain
from medunda.components.frequencies import Frequency
from medunda.components.geodata import GeoDataCollection
from medunda.components.mesh_masks import DummyMeshMask

DEPTH = np.array([0.5, 2.0, 5.0], dtype=np.float32)
LATITUDE = np.array([42, 43, 44, 45], dtype=np.float64)
LONGITUDE = np.array([30, 30.5, 31, 31.5, 32], dtype=np.float64)

DOMAIN = RectangularDomain.model_validate(
    {
        "name": "test",
        "bounding_box": {
            "minimum_depth": 0,
            "maximum_depth": 10,
            "minimum_latitude": 40,
            "maximum_latitude": 50,
            "minimum_longitude": 25,
            "maximum_longitude": 35,
        },
    }
)


def make_dataset(
    variable="thetao",
    start="2025-01-01",
    n_days=2,
    *,
    with_depth=True,
    latitude=LATITUDE,
    longitude=LONGITUDE,
):
    """
    Returns a dataset whose values are different on every cell and time step.

    The values of a time step depend only on its date, not on the dataset that
    contains it. The first cell of the grid is always land.
    """
    time = np.datetime64(start, "ns") + np.arange(n_days) * np.timedelta64(
        1, "D"
    )
    coords = {"time": time, "latitude": latitude, "longitude": longitude}
    dims = ["time", "latitude", "longitude"]
    if with_depth:
        coords["depth"] = DEPTH
        dims.insert(1, "depth")

    shape = tuple(len(coords[d]) for d in dims[1:])
    days = (time - np.datetime64("2025-01-01")) // np.timedelta64(1, "D")
    frame = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    values = np.stack([frame + 1000 * day for day in days]).astype(np.float32)
    values[..., 0, 0] = np.nan

    return xr.Dataset({variable: (dims, values)}, coords=coords)


def write_archive(
    main_path: Path,
    datasets,
    variable="thetao",
    encoding=None,
    mesh_mask=None,
):
    """
    Writes each dataset in a file and returns the related archive.

    If not submitted, the name of the mesh mask is the one of the variable.
    """
    files = []
    for i, dataset in enumerate(datasets):
        path = Path(variable) / f"{i}.nc"
        (main_path / path).parent.mkdir(exist_ok=True)
        dataset.to_netcdf(
            main_path / path,
            encoding={variable: encoding} if encoding else None,
        )
        times = dataset["time"].values.astype("datetime64[s]")
        files.append(
            NetcdfFile(
                start_date=times[0].item(),
                end_date=times[-1].item(),
                path=path,
            )
        )
    return NetcdfArchive(
        variable=variable,
        mesh_mask=mesh_mask or variable,
        files=tuple(files),
    )


def empty_archive(variable="thetao", n_files=2):
    """Returns an archive of files (one per day) that do not exist yet."""
    return NetcdfArchive(
        variable=variable,
        mesh_mask=variable,
        files=tuple(
            NetcdfFile(
                start_date=datetime(2025, 1, i + 1),
                end_date=datetime(2025, 1, i + 1, 23, 59, 59),
                path=Path(variable) / "daily" / f"{i}.nc",
            )
            for i in range(n_files)
        ),
    )


def make_collection(main_path, *archives, mesh_masks=None):
    """
    Returns a collection with the given archives.

    If `mesh_masks` is not submitted, each variable has its own dummy mask.
    """
    if mesh_masks is None:
        mesh_masks = {
            a.mesh_mask: DummyMeshMask(variable=a.variable) for a in archives
        }
    return GeoDataCollection(
        domain=DOMAIN,
        start_date=datetime(2025, 1, 1),
        end_date=datetime(2025, 1, 4),
        data_sources={a.variable: a for a in archives},
        mesh_masks=mesh_masks,
        frequency=Frequency.DAILY,
        main_path=main_path,
    )
