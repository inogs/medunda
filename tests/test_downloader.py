from datetime import datetime
from typing import ClassVar

import pytest
from netcdf_utils import DOMAIN

from medunda import downloader
from medunda.components import geodata
from medunda.components.data_files import NetcdfArchive
from medunda.components.frequencies import Frequency
from medunda.components.geodata import GeoDataCollection
from medunda.components.mesh_masks import DummyMeshMask
from medunda.components.mesh_masks import MeshMaskAssignment


class FakeProvider:
    """A provider that records what it has been asked to download."""

    received: ClassVar[dict] = {}

    @classmethod
    def create(cls, config_file=None):
        return cls()

    def available_variables(self, frequency):
        return ("thetao", "so")

    def get_mesh_masks(self, variables, frequency):
        return MeshMaskAssignment(
            mesh_masks={"phys": DummyMeshMask(variable=variables[0])},
            variables=dict.fromkeys(variables, "phys"),
        )

    def download_data(self, domain, frequency, main_path, data_sources):
        FakeProvider.received = dict(data_sources)


@pytest.fixture
def download(monkeypatch, tmp_path):
    for module in (downloader, geodata):
        monkeypatch.setattr(module, "get_provider", lambda _: FakeProvider)
    monkeypatch.setattr(FakeProvider, "received", {})

    def _download(split_by):
        return downloader.download_data(
            variables=("thetao", "so"),
            output_dir=tmp_path,
            frequency=Frequency.DAILY,
            start=datetime(2024, 1, 1),
            end=datetime(2025, 12, 31),
            domain=DOMAIN,
            split_by=split_by,
            provider_class_name="fake",
            provider_config=None,
        )

    return _download


@pytest.mark.parametrize(
    "split_by, n_files", [("whole", 1), ("year", 2), ("month", 24)]
)
def test_one_archive_per_variable(download, tmp_path, split_by, n_files):
    paths = download(split_by)

    sources = GeoDataCollection.read_from_disk(tmp_path).data_sources
    assert list(sources) == ["thetao", "so"]
    for variable, source in sources.items():
        assert isinstance(source, NetcdfArchive)
        assert source.variable == variable
        assert len(source.files) == n_files
        assert source.start_date == datetime(2024, 1, 1)
        assert source.end_date == datetime(2025, 12, 31)
        assert not any(f.path.is_absolute() for f in source.files)
        assert paths[variable] == source.get_paths(tmp_path)

    assert FakeProvider.received == sources


def test_mesh_masks_are_saved(download, tmp_path):
    download("year")
    collection = GeoDataCollection.read_from_disk(tmp_path)
    assert collection.mesh_masks == {"phys": DummyMeshMask(variable="thetao")}
    for source in collection.data_sources.values():
        assert source.mesh_mask == "phys"


def test_existing_collection_is_not_overwritten(download):
    download("year")
    with pytest.raises(downloader.GeoDataCollectionAlreadyInitialized):
        download("year")


def test_resume_uses_the_saved_sources(download, tmp_path, monkeypatch):
    download("year")
    expected = FakeProvider.received
    monkeypatch.setattr(FakeProvider, "received", {})
    GeoDataCollection.read_from_disk(tmp_path).download_data()
    assert FakeProvider.received == expected
