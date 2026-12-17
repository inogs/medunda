"""
The mesh masks describe the grids on which the variables are defined.

A `MeshMask` does not contain the description of the grid, but only the
information needed to obtain it; the description is an xarray Dataset returned
by the method `MeshMask.get_dataset`, with the following content:

- the coordinates `latitude`, `longitude` and (if the grid is 3D) `depth`, with
  the positions of the centers of the cells;
- `tmask_2d` (latitude, longitude): where there is water on the surface;
- `tmask` (depth, latitude, longitude): where there is water. Only for 3D grids;
- `e3t` (depth, latitude, longitude): the height in meters of the part of the
  cell that is filled with water, 0 on land. Only for 3D grids.

The dimensions associated with a name are always the same. In particular,
`tmask_2d` must be used for the 2D variables; applying `tmask` would replicate
them along the depth.
"""

from abc import ABC
from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from logging import getLogger
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Annotated
from typing import Any
from typing import Literal

from pydantic import BaseModel
from pydantic import Discriminator
from pydantic import Tag

from medunda.components.data_files import DataSource
from medunda.tools.layers import estimate_layer_height
from medunda.tools.lazy_imports import numpy as np
from medunda.tools.lazy_imports import xr
from medunda.tools.typing import VarName

if TYPE_CHECKING:
    from xarray import Dataset

LOGGER = getLogger(__name__)

DIMS_2D = ("latitude", "longitude")
DIMS_3D = ("depth", "latitude", "longitude")


class InvalidMeshMask(ValueError):
    """The dataset of a mesh mask does not have the expected content."""


def validate_mesh_mask(dataset: "Dataset") -> None:
    """
    Checks that a dataset is a valid description of a grid.

    The expected content is described in the documentation of this module.

    Raises:
        InvalidMeshMask: If the dataset is not valid.
    """
    expected_dims = {"tmask_2d": DIMS_2D}
    if "tmask" in dataset or "e3t" in dataset:
        expected_dims.update({"tmask": DIMS_3D, "e3t": DIMS_3D})

    for name, dims in expected_dims.items():
        if name not in dataset:
            raise InvalidMeshMask(f'The mesh mask does not contain "{name}"')
        if dataset[name].dims != dims:
            raise InvalidMeshMask(
                f'The dimensions of "{name}" must be {dims}, but they are '
                f"{dataset[name].dims}"
            )
        if name != "e3t" and dataset[name].dtype != bool:
            raise InvalidMeshMask(f'"{name}" must be a boolean variable')

    for coord in DIMS_3D if "tmask" in dataset else DIMS_2D:
        if coord not in dataset.coords:
            raise InvalidMeshMask(
                f'The mesh mask does not contain the coordinate "{coord}"'
            )

    if "tmask" not in dataset:
        return

    if not (np.diff(dataset["depth"].values) > 0).all():
        raise InvalidMeshMask("The depths must be strictly increasing")

    tmask = dataset["tmask"].values
    e3t = dataset["e3t"].values
    if (tmask.any(axis=0) & ~dataset["tmask_2d"].values).any():
        raise InvalidMeshMask(
            'There are water cells in "tmask" that are below a point that is '
            'land for "tmask_2d"'
        )
    if not (np.isfinite(e3t) & (e3t > 0))[tmask].all():
        raise InvalidMeshMask("The height of the water cells must be positive")
    if (e3t[~tmask] != 0).any():
        raise InvalidMeshMask("The height of the land cells must be 0")


class MeshMask(BaseModel, ABC):
    """
    Abstract base class for the ways of obtaining the description of a grid.

    Each concrete subclass must define a `mask_type` field with a unique
    `Literal` value, and must be added to `AnyMeshMask`.

    Attributes:
        mask_type: A string that identifies the concrete type of the mask.
    """

    mask_type: str

    def get_dataset(
        self, main_path: Path, data_sources: Mapping[VarName, DataSource]
    ) -> "Dataset":
        """
        Returns the description of the grid.

        Args:
            main_path: The main path of the collection that contains this mask.
            data_sources: The data sources of the same collection.

        Returns:
            A dataset with the content described in the documentation of this
            module. Its coordinates are the same of the variables that use
            this mask.

        Raises:
            InvalidMeshMask: If the result is not a valid description.
        """
        dataset = self._build_dataset(main_path, data_sources)
        validate_mesh_mask(dataset)
        return dataset

    @abstractmethod
    def _build_dataset(
        self, main_path: Path, data_sources: Mapping[VarName, DataSource]
    ) -> "Dataset":
        """Builds the dataset that `get_dataset` validates and returns."""

    def get_reference_variables(self) -> tuple[VarName, ...]:
        """Returns the variables whose data is needed to build the mask."""
        return ()


class DummyMeshMask(MeshMask):
    """
    A `MeshMask` reconstructed from the data of a variable.

    It does not need any external information: the land is where the first
    time step of the variable is not defined, and the heights of the cells are
    estimated from the depths of their centers. Therefore, the cells on the
    bottom are always considered completely filled with water.

    If the reference variable is 2D, the grid is 2D. If it is 3D, the points of
    the surface mask are the ones that have water at any of the available
    depths.

    Attributes:
        variable: The variable used to reconstruct the mask.
    """

    mask_type: Literal["dummy"] = "dummy"
    variable: VarName

    def get_reference_variables(self) -> tuple[VarName, ...]:
        return (self.variable,)

    def _build_dataset(
        self, main_path: Path, data_sources: Mapping[VarName, DataSource]
    ) -> "Dataset":
        LOGGER.debug('Building a mask from variable "%s"', self.variable)
        source = data_sources[self.variable]
        data = source.get_data(main_path, chunks={"time": 1})[self.variable]
        if "time" in data.dims:
            data = data.isel(time=0)

        if set(data.dims) not in (set(DIMS_2D), set(DIMS_3D)):
            raise InvalidMeshMask(
                f'Can not build a mask from variable "{self.variable}" because '
                f"of its dimensions: {data.dims}"
            )
        is_3d = "depth" in data.dims
        dims = DIMS_3D if is_3d else DIMS_2D
        tmask = data.transpose(*dims).notnull().values
        coords = {dim: data[dim].variable for dim in dims}

        if not is_3d:
            return xr.Dataset({"tmask_2d": (DIMS_2D, tmask)}, coords=coords)

        heights = estimate_layer_height(data["depth"].values)
        return xr.Dataset(
            {
                "tmask_2d": (DIMS_2D, tmask.any(axis=0)),
                "tmask": (DIMS_3D, tmask),
                "e3t": (DIMS_3D, np.where(tmask, heights[:, None, None], 0.0)),
            },
            coords=coords,
        )


def _get_mask_type(value: Any) -> str | None:
    if isinstance(value, dict):
        return value.get("mask_type")
    return getattr(value, "mask_type", None)


# Use this type (instead of `MeshMask`) for the fields of pydantic models. Every
# new subclass of `MeshMask` must be added here, as done for `AnyDataSource`.
AnyMeshMask = Annotated[
    Annotated[DummyMeshMask, Tag("dummy")],
    Discriminator(_get_mask_type),
]


@dataclass(frozen=True)
class MeshMaskAssignment:
    """
    The mesh masks that a provider associates with some variables.

    Attributes:
        mesh_masks: The mesh masks, identified by an arbitrary name.
        variables: For each variable, the name of its mesh mask.
    """

    mesh_masks: Mapping[str, AnyMeshMask]
    variables: Mapping[VarName, str]
