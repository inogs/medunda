import warnings
from abc import ABC
from abc import abstractmethod
from datetime import datetime
from logging import getLogger
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Annotated
from typing import Any
from typing import Literal

from pydantic import BaseModel
from pydantic import Discriminator
from pydantic import Field
from pydantic import Tag

from medunda.tools.lazy_imports import numpy as np
from medunda.tools.lazy_imports import xr
from medunda.tools.typing import Chunks
from medunda.tools.typing import VarName

if TYPE_CHECKING:
    from xarray import Dataset

LOGGER = getLogger(__name__)


class DataSource(BaseModel, ABC):
    """
    Abstract base class for the source of all the data of a single variable.

    Each concrete subclass must define a `data_type` field with a unique
    `Literal` value; this value is used to discriminate among the different
    subclasses when a `DataSource` is deserialized (see `AnyDataSource`).

    Attributes:
        data_type: A string that identifies the concrete type of the source.
        variable: The name of the variable contained in the source.
        mesh_mask: The name of the mesh mask that describes the grid of the
            variable, among the ones of the collection that contains this
            source.
    """

    data_type: str
    variable: VarName
    mesh_mask: str

    @property
    @abstractmethod
    def start_date(self) -> datetime:
        """The first date covered by the source."""

    @property
    @abstractmethod
    def end_date(self) -> datetime:
        """The last date covered by the source."""

    @abstractmethod
    def get_data(self, main_path: Path, chunks: Chunks = "auto") -> "Dataset":
        """
        Returns all the data of this source as a single dataset.

        The data is always loaded lazily, i.e. the variables of the dataset
        are backed by dask arrays.

        Args:
            main_path: The main path of the collection that contains this
                source; the relative paths are relative to this directory.
            chunks: The dask chunks, applied when the data is opened. It can
                be a dictionary that associates the name of a dimension to its
                chunk size, or "auto" to let dask choose. An empty dictionary
                preserves the native chunks of the data. Dimensions that do
                not exist in the source are ignored. A source can return chunks
                that are smaller than the requested ones; e.g. a chunk never
                spans over more than one file.

        Returns:
            An xarray Dataset with the data of the variable.
        """


class NetcdfFile(BaseModel):
    """
    One of the files of a `NetcdfArchive`.

    Attributes:
        start_date: The first date covered by the file.
        end_date: The last date covered by the file.
        path: The path of the file; if relative, it is interpreted as relative
            to the main path of the collection that contains it.
    """

    start_date: datetime
    end_date: datetime
    path: Path


def _clean_longitude_zeros(dataset: "Dataset") -> "Dataset":
    # Fixing the 0 value of the longitude! There is a subtle bug in the
    # Copernicus files: the value of the Greenwich meridian is
    # 1.4387797e-13 for the physical files and 1.4210855e-13 in the
    # biochemical ones. We need to put the same value before merging the
    # datasets, otherwise this value will be repeated twice
    var_longitude = dataset.coords["longitude"]
    greenwich_index = np.argmin(np.abs(var_longitude.values))
    if var_longitude[greenwich_index].item() > 1e-6:
        # This dataset does not contain the Greenwich meridian.
        # We can skip this process
        return dataset
    new_longitude = var_longitude.values.copy()
    new_longitude[greenwich_index] = 0.0
    return dataset.assign_coords(
        longitude=var_longitude.copy(data=new_longitude)
    )


class NetcdfArchive(DataSource):
    """
    A `DataSource` that stores its data inside one or more NetCDF files.

    Each file covers a different time interval.

    Attributes:
        files: The files that contain the data of the variable.
    """

    data_type: Literal["netcdf_archive"] = "netcdf_archive"
    files: tuple[NetcdfFile, ...] = Field(min_length=1)

    @property
    def start_date(self) -> datetime:
        return min(f.start_date for f in self.files)

    @property
    def end_date(self) -> datetime:
        return max(f.end_date for f in self.files)

    def get_paths(self, main_path: Path) -> tuple[Path, ...]:
        """
        Returns the paths of the files of this archive.

        Args:
            main_path: The directory used to resolve the relative paths.
        """
        return tuple(main_path / f.path for f in self.files)

    def get_data(self, main_path: Path, chunks: Chunks = "auto") -> "Dataset":
        paths = self.get_paths(main_path)
        LOGGER.debug(
            'Opening %s files for variable "%s"', len(paths), self.variable
        )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="The specified chunks separate the stored chunks",
            )
            return xr.open_mfdataset(
                paths,
                chunks=chunks,
                preprocess=_clean_longitude_zeros,
                join="exact",
            )


def _get_data_type(value: Any) -> str | None:
    if isinstance(value, dict):
        return value.get("data_type")
    return getattr(value, "data_type", None)


# Use this type (instead of `DataSource`) for the fields of pydantic models
# that must be deserialized into the right `DataSource` subclass. Every new
# subclass of `DataSource` must be added here, together with its tag, e.g.
#   Annotated[NetcdfArchive, Tag("netcdf_archive")]
#   | Annotated[OtherSource, Tag("other_source")],
AnyDataSource = Annotated[
    Annotated[NetcdfArchive, Tag("netcdf_archive")],
    Discriminator(_get_data_type),
]
