from collections.abc import Iterable
from datetime import datetime
from logging import getLogger
from os import PathLike
from pathlib import Path
from typing import Any
from typing import Self

import yaml
from pydantic import BaseModel
from pydantic import Field
from pydantic import field_validator
from pydantic import model_validator

from medunda.components.data_files import AnyDataSource
from medunda.components.domain import ConcreteDomain
from medunda.components.frequencies import Frequency
from medunda.components.mesh_masks import AnyMeshMask
from medunda.components.mesh_masks import InvalidMeshMask
from medunda.providers import get_provider
from medunda.tools.lazy_imports import numpy as np
from medunda.tools.lazy_imports import xr
from medunda.tools.time_tables import split_by_month
from medunda.tools.typing import Chunks
from medunda.tools.typing import VarName

LOGGER = getLogger(__name__)


class GeoDataCollection(BaseModel):
    """
    A class to represent a dataset for a specific domain.

    Attributes:
        domain: The domain associated with the dataset.
        start_date: The start date of the dataset.
        end_date: The end date of the dataset.
        data_sources: A dictionary mapping each variable name to the source
            that contains all the data of that variable.
        mesh_masks: The mesh masks that describe the grids of the variables,
            identified by name. Each data source contains the name of its mask.
        frequency: The frequency of the dataset.
        provider: The provider from which the data will be downloaded.
        main_path: The "working dir" of the dataset, where the data files will
            be stored.
    """

    domain: ConcreteDomain
    start_date: datetime
    end_date: datetime
    data_sources: dict[VarName, AnyDataSource] = {}
    mesh_masks: dict[str, AnyMeshMask] = {}
    frequency: Frequency = Frequency.MONTHLY
    provider: str = "cmems"
    provider_config: Path | None = None
    main_path: Path = Field(default_factory=Path, exclude=True)

    @model_validator(mode="before")
    @classmethod
    def _reject_old_format(cls, data: Any) -> Any:
        # Without this check, pydantic would silently ignore the old field and
        # the collection would be empty
        if isinstance(data, dict) and "data_files" in data:
            raise ValueError(
                'The field "data_files" is not supported anymore: this '
                "geodata collection was created by an old version of Medunda "
                "and its JSON file must be generated again."
            )
        return data

    @field_validator("data_sources")
    @classmethod
    def _check_source_variables(
        cls, data_sources: dict[VarName, AnyDataSource]
    ) -> dict[VarName, AnyDataSource]:
        for var_name, source in data_sources.items():
            if source.variable != var_name:
                raise ValueError(
                    f'The data source associated with variable "{var_name}" '
                    f'contains variable "{source.variable}" instead.'
                )
        return data_sources

    @model_validator(mode="after")
    def _check_mesh_masks(self) -> Self:
        for var_name, source in self.data_sources.items():
            if source.mesh_mask not in self.mesh_masks:
                raise ValueError(
                    f'Variable "{var_name}" uses the mesh mask '
                    f'"{source.mesh_mask}", which is not defined.'
                )
        for mask_name, mask in self.mesh_masks.items():
            for var_name in mask.get_reference_variables():
                if var_name not in self.data_sources:
                    raise ValueError(
                        f'The mesh mask "{mask_name}" needs variable '
                        f'"{var_name}", which is not in the collection.'
                    )
        return self

    @field_validator("provider_config")
    def validate_file_size(cls, file_path):
        if file_path is not None and not file_path.exists():
            raise ValueError(
                f'Provider config file "{file_path}" does not exist.'
            )
        return file_path.resolve() if file_path is not None else None

    def get_n_of_time_steps(self) -> int:
        """
        Returns the number of time steps in the dataset.

        This method calculates the number of time steps based on the start and
        end dates of the dataset.

        Returns:
            The number of time steps in the dataset.
        """
        if self.frequency == Frequency.MONTHLY:
            return len(split_by_month(self.start_date, self.end_date))
        elif self.frequency == Frequency.DAILY:
            # Assuming each day is a time step
            delta = self.end_date - self.start_date
            return delta.days + 1
        else:
            raise ValueError(
                f"Unsupported frequency '{self.frequency}'. "
                "Supported frequencies are 'monthly' and 'daily'."
            )

    def download_data(self):
        provider_class = get_provider(self.provider)
        provider = provider_class.create(config_file=self.provider_config)

        return provider.download_data(
            domain=self.domain,
            frequency=self.frequency,
            main_path=self.main_path,
            data_sources=self.data_sources,
        )

    def get_variables(self) -> tuple[VarName, ...]:
        """
        Returns the variable names in the dataset.

        Returns:
            A tuple of variable names present in the dataset.
        """
        return tuple(self.data_sources.keys())

    def get_mesh_mask(self, variable: VarName) -> "xr.Dataset":
        """
        Returns the description of the grid of a variable.

        Args:
            variable: The name of one of the variables of the collection.

        Returns:
            A dataset that contains the land-sea mask and the heights of the
            cells, as described in `medunda.components.mesh_masks`.

        Raises:
            InvalidMeshMask: If the grid is not the one of the variable.
        """
        source = self.data_sources[variable]
        mask = self.mesh_masks[source.mesh_mask]
        LOGGER.debug(
            'Getting mesh mask "%s" for variable "%s"',
            source.mesh_mask,
            variable,
        )
        dataset = mask.get_dataset(self.main_path, self.data_sources)

        if variable not in mask.get_reference_variables():
            # Different variables can share a mask only if they are defined on
            # exactly the same grid
            data = source.get_data(self.main_path, chunks={})[variable]
            for dim in data.dims:
                if dim == "time":
                    continue
                if dim not in dataset.coords or not np.array_equal(
                    data[dim].values, dataset[dim].values
                ):
                    raise InvalidMeshMask(
                        f'The mesh mask "{source.mesh_mask}" is not defined '
                        f'on the grid of variable "{variable}": the '
                        f'coordinate "{dim}" is different.'
                    )

        return dataset

    def get_data_files(self) -> dict[VarName, tuple[Path, ...]]:
        """
        Returns the data files associated with the dataset.

        Returns:
            A dictionary mapping variable names to a tuple of file paths
        """
        return {
            var_name: source.get_paths(self.main_path)
            for var_name, source in self.data_sources.items()
        }

    def get_data(
        self,
        variables: Iterable[VarName] | None = None,
        chunks: Chunks = "auto",
    ) -> "xr.Dataset":
        """
        Returns an xarray Dataset for the specified variable.

        Args:
            variables: An iterable of variable names (VarName) to include in the
                dataset. If None, all variables in the dataset will be included.
            chunks: The dask chunks of the dataset, as described in
                `DataSource.get_data`. The same chunks are requested for every
                variable, but the result is not unified: different variables
                may have different chunks.

        Raises:
            ValueError: If no variables are specified.

        Returns:
            An xarray Dataset containing the data for the specified variables.
        """
        if variables is None:
            LOGGER.debug(
                "No specific variables requested, using all variables"
            )
            variables = self.get_variables()
        variables = tuple(variables)

        if len(variables) == 0:
            raise ValueError("No variables specified for dataset retrieval.")

        datasets = [
            self.data_sources[variable].get_data(self.main_path, chunks=chunks)
            for variable in variables
        ]
        dataset_data = xr.merge(datasets, join="exact", compat="no_conflicts")
        LOGGER.debug(
            "All data sources have been opened and merged successfully"
        )

        return dataset_data

    @staticmethod
    def read_from_disk(data_path: PathLike | str) -> "GeoDataCollection":
        """
        Reads a GeoDataCollection from the specified path.

        Args:
            data_path: The path to the directory that stores the geodata collection.

        Returns:
            A GeoDataCollection object containing the data from the file.
        """
        LOGGER.info('Reading geodata collection from "%s"', data_path)
        data_path = Path(data_path)

        if not data_path.exists():
            raise FileNotFoundError(
                f'Geodata collection file "{data_path}" does not exist.'
            )

        if data_path.is_dir():
            LOGGER.debug(
                'Data path "%s" is a directory, reading medunda file',
                data_path,
            )
            main_dataset_dir = data_path.resolve()
            data_path = data_path / "medunda_geodata_collection.json"
        else:
            main_dataset_dir = data_path.parent.resolve()

        dataset_dict = yaml.safe_load(data_path.read_text())
        data_collection = GeoDataCollection.model_validate(dataset_dict)

        data_collection.main_path = main_dataset_dir

        LOGGER.debug(
            "GeoDataCollection read successfully: %s", main_dataset_dir.name
        )

        return data_collection
