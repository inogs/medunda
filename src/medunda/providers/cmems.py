import logging
import re
import shutil
from abc import ABC
from collections.abc import Iterable
from collections.abc import Mapping
from datetime import UTC
from pathlib import Path
from typing import Any
from typing import ClassVar
from warnings import warn

from medunda.components.data_files import NetcdfArchive
from medunda.components.domain import Domain
from medunda.components.frequencies import Frequency
from medunda.components.mesh_masks import DummyMeshMask
from medunda.components.mesh_masks import MeshMaskAssignment
from medunda.components.variables import Variable
from medunda.components.variables import VariableDataset
from medunda.providers.provider import Provider
from medunda.tools.lazy_imports import copernicusmarine
from medunda.tools.typing import VarName

LOGGER = logging.getLogger(__name__)

# The names of the CMEMS products contain the model that generated the data,
# e.g. "cmems_mod_med_phy-temp_my_4.2km_P1D-m"
PRODUCT_MODEL_MASK = re.compile(r"^cmems_mod_[a-z]+_(?P<model>phy|bgc)[-_]")
MODEL_NAMES = {"phy": "phys", "bgc": "bgc"}


MED_PRODUCTS = {
    # "MEDSEA_MULTIYEAR_PHY_006_004":
    ("thetao",): {
        Frequency.DAILY: "cmems_mod_med_phy-temp_my_4.2km_P1D-m",
        Frequency.MONTHLY: "cmems_mod_med_phy-temp_my_4.2km_P1M-m",
        Frequency.YEARLY: "cmems_mod_med_phy-tem_my_4.2km_P1Y-m",
    },
    ("vo", "uo"): {
        Frequency.DAILY: "cmems_mod_med_phy-cur_my_4.2km_P1D-m",
        Frequency.MONTHLY: "cmems_mod_med_phy-cur_my_4.2km_P1M-m",
        Frequency.YEARLY: "cmems_mod_med_phy-cur_my_4.2km_P1Y-m",
    },
    ("so",): {
        Frequency.DAILY: "cmems_mod_med_phy-sal_my_4.2km_P1D-m",
        Frequency.MONTHLY: "cmems_mod_med_phy-sal_my_4.2km_P1M-m",
        Frequency.YEARLY: "cmems_mod_med_phy-sal_my_4.2km_P1Y-m",
    },
    ("mlotst",): {
        Frequency.DAILY: "cmems_mod_med_phy-mld_my_4.2km_P1D-m",
        Frequency.MONTHLY: "cmems_mod_med_phy-mld_my_4.2km_P1M-m",
        Frequency.YEARLY: "cmems_mod_med_phy-mld_my_4.2km_P1Y-m",
    },
    # "MEDSEA_MULTIYEAR_BGC_006_008":
    ("ph", "dissic", "talk"): {
        Frequency.DAILY: "cmems_mod_med_bgc-car_my_4.2km_P1D-m",
        Frequency.MONTHLY: "cmems_mod_med_bgc-car_my_4.2km_P1M-m",
        Frequency.YEARLY: "cmems_mod_med_bgc-car_my_4.2km_P1Y-m",
    },
    ("no3", "po4", "nh4"): {
        Frequency.DAILY: "cmems_mod_med_bgc-nut_my_4.2km_P1D-m",
        Frequency.MONTHLY: "cmems_mod_med_bgc-nut_my_4.2km_P1M-m",
        Frequency.YEARLY: "cmems_mod_med_bgc-nut_my_4.2km_P1Y-m",
    },
    ("chl",): {
        Frequency.DAILY: "cmems_mod_med_bgc-plankton_my_4.2km_P1D-m",
        Frequency.MONTHLY: "cmems_mod_med_bgc-plankton_my_4.2km_P1M-m",
        Frequency.YEARLY: "cmems_mod_med_bgc-plankton_my_4.2km_P1Y-m",
    },
    ("o2",): {
        Frequency.DAILY: "cmems_mod_med_bgc-bio_my_4.2km_P1D-m",
        Frequency.MONTHLY: "cmems_mod_med_bgc-bio_my_4.2km_P1M-m",
        Frequency.YEARLY: "cmems_mod_med_bgc-bio_my_4.2km_P1Y-m",
    },
    ("nppv",): {
        Frequency.DAILY: "cmems_mod_med_bgc-bio_my_4.2km_P1D-m",
        Frequency.MONTHLY: "cmems_mod_med_bgc-bio_my_4.2km_P1M-m",
        Frequency.YEARLY: "cmems_mod_med_bgc-bio_my_4.2km_P1Y-m",
    },
}

GLOBAL_PRODUCTS = {
    # GLOBAL_MULTIYEAR_PHY_001_030
    ("thetao",): {
        Frequency.DAILY: "cmems_mod_glo_phy_my_0.083deg_P1D-m",
        Frequency.MONTHLY: "cmems_mod_glo_phy_my_0.083deg_P1M-m",
    },
    ("bottomT",): {
        Frequency.DAILY: "cmems_mod_glo_phy_my_0.083deg_P1D-m",
        Frequency.MONTHLY: "cmems_mod_glo_phy_my_0.083deg_P1M-m",
    },
    (
        "uo",
        "vo",
    ): {
        Frequency.DAILY: "cmems_mod_glo_phy_my_0.083deg_P1D-m",
        Frequency.MONTHLY: "cmems_mod_glo_phy_my_0.083deg_P1M-m",
    },
    ("mlotst",): {
        Frequency.DAILY: "cmems_mod_glo_phy_my_0.083deg_P1D-m",
        Frequency.MONTHLY: "cmems_mod_glo_phy_my_0.083deg_P1M-m",
    },
    ("so",): {
        Frequency.DAILY: "cmems_mod_glo_phy_my_0.083deg_P1D-m",
        Frequency.MONTHLY: "cmems_mod_glo_phy_my_0.083deg_P1M-m",
    },
}


class CMEMSProvider(Provider, ABC):
    PRODUCTS: ClassVar[
        Mapping[tuple[VarName, ...], Mapping[Frequency, str]]
    ] = {}

    def __init__(self) -> None:
        super().__init__()
        user_logged_in = copernicusmarine.login(check_credentials_valid=True)

        if not user_logged_in:
            warn(
                "You are not logged in to the Copernicus Marine "
                "Environment Monitoring Service (CMEMS). "
                "You need a valid CMEMS account to download data if you are "
                "using the CMEMS provider. Please visit "
                "https://marine.copernicus.eu/ to create an account and "
                "log in. If you have an account, create a valid credential "
                "file by executing the following function: "
                "'copernicusmarine.login()' in a Python script before "
                "attempting to download data (otherwise Medunda will ask for "
                "your credentials interactively every time it downloads a "
                "file).",
                UserWarning,
            )

    @classmethod
    def search_for_product(
        cls, var_name: VarName, frequency: Frequency
    ) -> str:
        """Given the name of a variable and a frequency, return the name of the
        CMEMS product that contains such a variable with the specified frequency.
        """
        selected_product = None
        for vars_tuple, prod_dict in cls.PRODUCTS.items():
            if var_name in vars_tuple:
                selected_product = prod_dict[frequency]
                break

        if selected_product is None:
            raise ValueError(
                f"Variable '{var_name}' is not available in the dictionary"
            )

        LOGGER.debug(
            f"var_name={var_name}, selected_product={selected_product}"
        )

        return selected_product

    def get_mesh_masks(
        self, variables: Iterable[VarName], frequency: Frequency
    ) -> MeshMaskAssignment:
        """
        Uses one mask for the physics and one for the biogeochemistry.

        The variables of the same model share the same grid. The 2D variables
        have their own masks ("phys_2d" and "bgc_2d"), so that they do not
        depend on which 3D variables are in the collection.
        """
        mesh_masks: dict[str, DummyMeshMask] = {}
        names: dict[VarName, str] = {}
        for var_name in variables:
            product = self.search_for_product(var_name, frequency)
            product_match = PRODUCT_MODEL_MASK.match(product)
            if product_match is None:
                raise ValueError(
                    f'Can not find the model that generated product "{product}"'
                )
            mask_name = MODEL_NAMES[product_match.group("model")]
            if Variable.get_by_name(var_name).is_2d:
                mask_name += "_2d"

            names[var_name] = mask_name
            if mask_name not in mesh_masks:
                mesh_masks[mask_name] = DummyMeshMask(variable=var_name)
        return MeshMaskAssignment(mesh_masks=mesh_masks, variables=names)

    @classmethod
    def create(cls, config_file: Path | None = None) -> "Provider":
        if config_file is not None:
            raise ValueError(
                "CMEMS providers do not support configuration files"
            )
        return cls()

    def available_variables(self, frequency: Frequency) -> VariableDataset:
        variables_names: list[VarName] = []
        for var_names, product_by_freq in self.PRODUCTS.items():
            if frequency in product_by_freq:
                variables_names.extend(var_names)
        return VariableDataset(variables_names)

    @classmethod
    def get_domain_boundaries(cls, domain) -> dict[str, Any]:
        """
        Get the coordinates to download the data for the domain.

        The output is compatible with the Copernicus Marine Data Store API; the
        keys can be used as arguments inside the `subset` function of the
        `copernicusmarine` library.

        Args:
            domain: a Domain

        Return:
            A dictionary that may contain the following keys:
            - minimum_longitude
            - maximum_longitude
            - minimum_latitude
            - maximum_latitude
            - minimum_depth
            - maximum_depth
        """
        return domain.bounding_box.model_dump(exclude_none=True)

    def download_data(
        self,
        domain: Domain,
        frequency: Frequency,
        main_path: Path,
        data_sources: Mapping[VarName, NetcdfArchive],
    ) -> None:
        """
        Downloads the data for the dataset.

        This method downloads all the missing data files for the dataset.
        If a file already exists, it will not be downloaded again.
        """
        for var_name, source in data_sources.items():
            LOGGER.debug(
                'Downloading data for variable "%s": %s files will be '
                "downloaded",
                var_name,
                len(source.files),
            )

            product_id = self.search_for_product(
                var_name=var_name, frequency=frequency
            )
            LOGGER.debug(
                "The product associated with variable %s is: %s",
                var_name,
                product_id,
            )

            for file in source.files:
                # Ensure the path is relative to the main dir
                if not file.path.is_absolute():
                    file_path = main_path / file.path
                else:
                    file_path = file.path

                if file_path.exists():
                    LOGGER.debug(
                        'File "%s" already exists. Skipping download.',
                        file_path,
                    )
                    continue

                LOGGER.info('Downloading file "%s"', file_path)

                # Ensure the parent directory exists
                file_path.parent.mkdir(parents=True, exist_ok=True)

                output_filename = file_path.name
                temp_filename = "tmp." + output_filename
                temp_file_path = file_path.parent / temp_filename

                if temp_file_path.is_file():
                    LOGGER.debug(
                        '"%s" already exists. I will delete it!',
                        temp_file_path,
                    )
                    temp_file_path.unlink()

                # Copernicusmarine API interprets datetimes as UTC,
                # so we need to ensure that the start and end datetimes
                # are timezone-aware and set to UTC.
                start = file.start_date.replace(tzinfo=UTC)
                end = file.end_date.replace(tzinfo=UTC)
                copernicusmarine.subset(
                    dataset_id=product_id,
                    variables=[var_name],
                    start_datetime=start,
                    end_datetime=end,
                    output_filename=str(temp_file_path),
                    netcdf_compression_level=6,
                    **self.get_domain_boundaries(domain),
                )

                LOGGER.debug(
                    'Moving file "%s" to "%s"', temp_file_path, file_path
                )
                shutil.move(temp_file_path, file_path)


class CMEMSProviderMed(CMEMSProvider):
    PRODUCTS = MED_PRODUCTS

    MIN_LONGITUDE = -5.5416666
    MAX_DEPTH = 4152.8959960

    @classmethod
    def get_name(cls) -> str:
        return "cmems_mediterranean"

    @classmethod
    def get_description(cls) -> str:
        return (
            "Provider that provides physical and biogeochemical data for "
            "the Mediterranean Sea from the Copernicus Marine Data Store. "
            "The physical data is available from the "
            "MEDSEA_MULTIYEAR_PHY_006_004 product, while the biogeochemical "
            "data is available from the MEDSEA_MULTIYEAR_BGC_006_008 product."
        )

    @classmethod
    def get_domain_boundaries(cls, domain) -> dict[str, Any]:
        """
        Get the coordinates to download the data for the domain.

        The output is compatible with the Copernicus Marine Data Store API; the
        keys can be used as arguments inside the `subset` function of the
        `copernicusmarine` library.

        This function also ensures that data downloaded from
        MEDSEA_MULTIYEAR_PHY_006_004 and from MEDSEA_MULTIYEAR_BGC_006_008
        are homogeneous, i.e., defined over the same domain. This function cuts
        the parts of the domain of MEDSEA_MULTIYEAR_PHY_006_004 that are not
        available for MEDSEA_MULTIYEAR_BGC_006_008.

        Args:
            domain: a Domain

        Return:
            A dictionary that may contain the following keys:
            - minimum_longitude
            - maximum_longitude
            - minimum_latitude
            - maximum_latitude
            - minimum_depth
            - maximum_depth
        """
        domain_box = domain.bounding_box.model_dump(exclude_none=True)
        if "minimum_longitude" in domain_box:
            current_longitude = domain_box["minimum_longitude"]
            domain_box["minimum_longitude"] = max(
                cls.MIN_LONGITUDE, current_longitude
            )
        else:
            domain_box["minimum_longitude"] = cls.MIN_LONGITUDE

        if "maximum_depth" in domain_box:
            current_depth = domain_box["maximum_depth"]
            domain_box["maximum_depth"] = min(cls.MAX_DEPTH, current_depth)
        else:
            domain_box["maximum_depth"] = cls.MAX_DEPTH

        if domain_box["minimum_longitude"] > domain_box["maximum_longitude"]:
            raise ValueError(
                "The requested domain is outside the supported longitude range"
            )
        if (
            "minimum_depth" in domain_box
            and domain_box["minimum_depth"] > domain_box["maximum_depth"]
        ):
            raise ValueError(
                "The requested domain is outside the supported depth range"
            )

        return domain_box


class CMEMSProviderGlobal(CMEMSProvider):
    PRODUCTS = GLOBAL_PRODUCTS

    @classmethod
    def get_name(cls) -> str:
        return "cmems_global"

    @classmethod
    def get_description(cls) -> str:
        return (
            "Provider that provides physical data for the overall global ocean "
            "from the Copernicus Marine Data Store. "
            "The physical data is downloaded from the "
            "GLOBAL_MULTIYEAR_PHY_001_030 product."
        )
