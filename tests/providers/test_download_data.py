"""Check how the providers fill the archives, without using the network."""

import tarfile

import pytest
import xarray as xr
from netcdf_utils import DOMAIN
from netcdf_utils import empty_archive
from netcdf_utils import make_dataset

from medunda.components.frequencies import Frequency
from medunda.providers import cmems
from medunda.providers.cmems import CMEMSProviderGlobal
from medunda.providers.cmems import CMEMSProviderMed
from medunda.providers.local_reanalysis import LocalReanalysis
from medunda.providers.tar_archive import TarArchiveProvider

DATASET_NAMES = {"thetao": "votemper", "so": "vosaline"}
DAYS = ("2025-01-01", "2025-01-02")


def prepare_model_output(path, as_tar):
    """Writes the files of a model: one for each variable and time step."""
    path.mkdir()
    for name in DATASET_NAMES.values():
        files = []
        for day in DAYS:
            compact_day = day.replace("-", "")
            file = path / f"ave.{compact_day}-12:00:00.{name}.nc"
            make_dataset(name, day, n_days=1).to_netcdf(file)
            files.append(file)
        if as_tar:
            with tarfile.open(path / f"{name}.tar", "w") as tar:
                for file in files:
                    tar.add(file, arcname=file.name)
                    file.unlink()


@pytest.fixture(params=[LocalReanalysis, TarArchiveProvider])
def archive_provider(request, tmp_path):
    """A provider that reads the files of a model from the local disk."""
    model_path = tmp_path / "model"
    prepare_model_output(model_path, request.param is TarArchiveProvider)

    config_file = tmp_path / "config.yaml"
    meshmask = tmp_path / "unused.nc"
    if request.param is TarArchiveProvider:
        meshmask = f"{{type: bitsea, path: {meshmask}}}"
    lines = ["name: test", f"meshmask: {meshmask}", "variables:"]
    for variable, name in DATASET_NAMES.items():
        lines.append(f"  - variable: {variable}")
        lines.append(f"    dataset_name: {name}")
        lines.append("    unit: null")
    lines += [
        "frequencies:",
        "  - frequency: daily",
        f"    path: {model_path}",
        "    variables: [thetao, so]",
    ]
    config_file.write_text("\n".join(lines))
    return request.param.create(config_file)


@pytest.fixture
def main_path(tmp_path):
    path = tmp_path / "collection"
    path.mkdir()
    # The providers do not read the original meshmask if this file exists
    make_dataset()[["depth", "latitude", "longitude"]].to_netcdf(
        path / "meshmask.nc"
    )
    return path


def test_archive_providers_write_all_the_files(archive_provider, main_path):
    sources = {v: empty_archive(v) for v in DATASET_NAMES}
    archive_provider.download_data(DOMAIN, Frequency.DAILY, main_path, sources)
    for variable, source in sources.items():
        data = source.get_data(main_path)
        assert data.sizes["time"] == len(DAYS)
        # The providers write the time of the name of the file (12:00)
        expected = make_dataset(variable)[variable]
        xr.testing.assert_allclose(
            data[variable].drop_vars("time"), expected.drop_vars("time")
        )


def test_archive_providers_skip_existing_files(archive_provider, main_path):
    source = empty_archive()
    existing, missing = source.get_paths(main_path)
    existing.parent.mkdir(parents=True)
    existing.write_text("do not touch")
    archive_provider.download_data(
        DOMAIN, Frequency.DAILY, main_path, {"thetao": source}
    )
    assert existing.read_text() == "do not touch"
    assert missing.exists()


def test_archive_providers_with_nothing_to_do(archive_provider, main_path):
    source = empty_archive()
    for path in source.get_paths(main_path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("do not touch")
    archive_provider.download_data(
        DOMAIN, Frequency.DAILY, main_path, {"thetao": source}
    )
    for path in source.get_paths(main_path):
        assert path.read_text() == "do not touch"


class FakeCopernicus:
    """Replaces the `copernicusmarine` library, writing synthetic data."""

    def __init__(self):
        self.calls = []

    def login(self, *args, **kwargs):
        return True

    def subset(self, **kwargs):
        self.calls.append(kwargs)
        (variable,) = kwargs["variables"]
        start = kwargs["start_datetime"].replace(tzinfo=None)
        make_dataset(variable, start, n_days=1).to_netcdf(
            kwargs["output_filename"]
        )


@pytest.fixture
def fake_copernicus(monkeypatch):
    fake = FakeCopernicus()
    monkeypatch.setattr(cmems, "copernicusmarine", fake)
    return fake


def test_cmems_downloads_only_missing_files(fake_copernicus, tmp_path):
    provider = CMEMSProviderMed.create()
    sources = {v: empty_archive(v) for v in ("thetao", "so")}
    args = (DOMAIN, Frequency.DAILY, tmp_path, sources)

    provider.download_data(*args)
    assert len(fake_copernicus.calls) == 4
    for variable, source in sources.items():
        xr.testing.assert_equal(
            source.get_data(tmp_path), make_dataset(variable)
        )

    sources["so"].get_paths(tmp_path)[1].unlink()
    provider.download_data(*args)
    assert len(fake_copernicus.calls) == 5
    assert fake_copernicus.calls[-1]["variables"] == ["so"]
    assert fake_copernicus.calls[-1]["start_datetime"].day == 2


# Mesh masks


def check_assignment(assignment, expected_masks, expected_variables):
    masks = {k: m.variable for k, m in assignment.mesh_masks.items()}
    assert masks == expected_masks
    assert dict(assignment.variables) == expected_variables


def test_default_mesh_masks(archive_provider):
    check_assignment(
        archive_provider.get_mesh_masks(["thetao", "so"], Frequency.DAILY),
        {"thetao": "thetao", "so": "so"},
        {"thetao": "thetao", "so": "so"},
    )


def test_cmems_mesh_masks(fake_copernicus):
    variables = ["mlotst", "thetao", "chl", "so", "o2"]
    check_assignment(
        CMEMSProviderMed.create().get_mesh_masks(variables, Frequency.DAILY),
        {"phys_2d": "mlotst", "phys": "thetao", "bgc": "chl"},
        {
            "mlotst": "phys_2d",
            "thetao": "phys",
            "chl": "bgc",
            "so": "phys",
            "o2": "bgc",
        },
    )


@pytest.mark.parametrize("provider", [CMEMSProviderMed, CMEMSProviderGlobal])
@pytest.mark.parametrize("frequency", [Frequency.DAILY, Frequency.MONTHLY])
def test_cmems_mesh_masks_of_all_the_products(
    fake_copernicus, provider, frequency
):
    provider = provider.create()
    variables = [v.name for v in provider.available_variables(frequency)]
    assignment = provider.get_mesh_masks(variables, frequency)
    assert list(assignment.variables) == variables
    assert set(assignment.variables.values()) == set(assignment.mesh_masks)
