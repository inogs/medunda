from collections.abc import Iterable
from datetime import datetime
from logging import getLogger
from os import PathLike
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel
from pydantic import Field
from pydantic import field_validator
from pydantic import model_validator

from medunda.components.data_files import AnyDataSource
from medunda.components.domain import ConcreteDomain
from medunda.components.frequencies import Frequency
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
        frequency: The frequency of the dataset.
        provider: The provider from which the data will be downloaded.
        main_path: The "working dir" of the dataset, where the data files will
            be stored.
    """

    domain: ConcreteDomain
    start_date: datetime
    end_date: datetime
    data_sources: dict[VarName, AnyDataSource] = {}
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

    def get_mask(self) -> "xr.Dataset":
        """
        Returns the mask dataset for the domain.

        The mask dataset contains the land-sea mask and other relevant
        information for the domain.

        Returns:
            An xarray Dataset containing the mask data.
        """
        LOGGER.debug("Retrieving mask for domain %s", self.domain.name)

        data = self.get_data(chunks={"time": 1})

        vars_3d = []
        vars_2d = []
        for var_name, var_data in data.variables.items():
            if not (
                "latitude" in var_data.dims and "longitude" in var_data.dims
            ):
                LOGGER.debug(
                    'Variable "%s" does not have latitude and longitude '
                    "dimensions, skipping it",
                    var_name,
                )
                continue
            LOGGER.debug(
                'Found variable "%s" with latitude and longitude', var_name
            )

            if "depth" in var_data.dims:
                LOGGER.debug(
                    'Variable "%s" has depth dimension, treating it '
                    "as a 3D var",
                    var_name,
                )
                vars_3d.append(var_name)
            else:
                LOGGER.debug(
                    'Variable "%s" does not have depth dimension, treating it '
                    "as a 2D var",
                    var_name,
                )
                vars_2d.append(var_name)

        if len(vars_2d) == 0 and len(vars_3d) == 0:
            raise ValueError(
                "No valid variables found in the dataset for mask retrieval."
            )

        if len(vars_3d) > 0:
            LOGGER.debug("Using 3D variables for mask: %s", vars_3d)
            mask_var = vars_3d[0]
        else:
            LOGGER.debug("Using 2D variables for mask: %s", vars_2d)
            mask_var = vars_2d[0]

        LOGGER.debug("Generating mask file from variable %s", mask_var)
        if "time" in data[mask_var].dims:
            LOGGER.debug(
                'Variable %s has a "time" dimension, using the first '
                "time step for the mask",
                mask_var,
            )
            var_frame = data[mask_var].isel(time=0).drop_vars("time").compute()
        else:
            LOGGER.debug(
                'Variable "%s" does not have a time dimension, using '
                "the variable directly",
                mask_var,
            )
            var_frame = data[mask_var].compute()

        # Ensure that the variable that we have read is aligned with the
        # other parts of the datasets. In other words, if we have
        # downloaded variables from different products, we must be sure
        # that we are working on the grid obtained by intersecting the
        # different products
        # var_frame, _ = xr.align(var_frame, data, join="inner")

        mask = np.ma.getmaskarray(var_frame.to_masked_array(copy=False))
        mask_dims = var_frame.dims

        # We invert (~) the mask, following the convention that True means
        # water and False means land.
        LOGGER.debug("Creating mask dataset for domain %s", self.domain.name)
        mask = xr.Dataset({"tmask": (mask_dims, ~mask)}, coords=data.coords)

        return mask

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
