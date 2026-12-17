import json
from datetime import datetime

import numpy as np
import pytest
import xarray as xr
from netcdf_utils import DOMAIN
from netcdf_utils import LATITUDE
from netcdf_utils import empty_archive
from netcdf_utils import make_collection
from netcdf_utils import make_dataset
from netcdf_utils import write_archive
from pydantic import ValidationError

from medunda.components.geodata import GeoDataCollection
from medunda.components.mesh_masks import DummyMeshMask
from medunda.components.mesh_masks import InvalidMeshMask

JSON_NAME = "medunda_geodata_collection.json"


@pytest.fixture
def collection(tmp_path):
    """A collection with two 3D variables and a 2D one, split differently."""
    return make_collection(
        tmp_path,
        write_archive(
            tmp_path,
            [make_dataset("thetao"), make_dataset("thetao", "2025-01-03")],
            "thetao",
        ),
        write_archive(tmp_path, [make_dataset("so", n_days=4)], "so"),
        write_archive(
            tmp_path,
            [make_dataset("mlotst", n_days=4, with_depth=False)],
            "mlotst",
        ),
    )


def test_get_data_merges_all_the_variables(collection):
    data = collection.get_data()
    assert set(data.data_vars) == {"thetao", "so", "mlotst"}
    for name in ("thetao", "so"):
        xr.testing.assert_equal(data[name], make_dataset(name, n_days=4)[name])
    assert "depth" not in data["mlotst"].dims


@pytest.mark.parametrize("as_generator", [True, False])
def test_get_data_of_some_variables(collection, as_generator):
    variables = ["so", "mlotst"]
    data = collection.get_data(
        (v for v in variables) if as_generator else variables
    )
    assert set(data.data_vars) == set(variables)


def test_get_data_without_variables(collection):
    with pytest.raises(ValueError, match="No variables"):
        collection.get_data([])


def test_get_data_of_unknown_variable(collection):
    with pytest.raises(KeyError, match="chl"):
        collection.get_data(["chl"])


def test_unselected_sources_are_not_opened(collection, tmp_path):
    (tmp_path / "so" / "0.nc").unlink()
    assert set(collection.get_data(["thetao"]).data_vars) == {"thetao"}


@pytest.mark.parametrize(
    "other",
    [
        make_dataset("so", latitude=LATITUDE + 0.25),
        make_dataset("so", n_days=3),
    ],
    ids=["latitude", "time"],
)
def test_incompatible_variables_are_rejected(tmp_path, other):
    collection = make_collection(
        tmp_path,
        write_archive(tmp_path, [make_dataset("thetao")], "thetao"),
        write_archive(tmp_path, [other], "so"),
    )
    with pytest.raises(ValueError, match="exact"):
        collection.get_data()


def test_greenwich_is_the_same_for_all_the_variables(tmp_path):
    archives = [
        write_archive(
            tmp_path,
            [make_dataset(name, longitude=np.array([-1.0, zero, 1.0]))],
            name,
        )
        for name, zero in (("thetao", 1.4387797e-13), ("chl", 1.4210855e-13))
    ]
    data = make_collection(tmp_path, *archives).get_data()
    assert data["longitude"].values.tolist() == [-1.0, 0.0, 1.0]


def test_chunks_are_passed_to_every_source(collection):
    data = collection.get_data(chunks={"depth": -1, "latitude": 2})
    for name in data.data_vars:
        chunks = data[name].chunksizes
        assert chunks["latitude"] == (2, 2)
        if "depth" in data[name].dims:
            assert chunks["depth"] == (3,)


def test_chunks_are_not_unified(collection):
    data = collection.get_data(chunks={"time": -1})
    assert data["thetao"].chunksizes["time"] == (2, 2)
    assert data["so"].chunksizes["time"] == (4,)
    assert data.unify_chunks().chunks["time"] == (2, 2)


# Mesh masks


def test_get_mesh_mask_of_every_variable(collection):
    assert set(collection.get_mesh_mask("thetao")) == {
        "tmask",
        "tmask_2d",
        "e3t",
    }
    assert set(collection.get_mesh_mask("mlotst")) == {"tmask_2d"}


def test_get_mesh_mask_of_unknown_variable(collection):
    with pytest.raises(KeyError, match="chl"):
        collection.get_mesh_mask("chl")


def test_mask_of_2d_variable_does_not_depend_on_3d_ones(tmp_path):
    mlotst = write_archive(
        tmp_path, [make_dataset("mlotst", with_depth=False)], "mlotst"
    )
    # This variable has a different land
    thetao_data = make_dataset("thetao")
    thetao_data["thetao"][..., 1, 1] = np.nan
    thetao = write_archive(tmp_path, [thetao_data], "thetao")

    alone = make_collection(tmp_path, mlotst).get_mesh_mask("mlotst")
    together = make_collection(tmp_path, thetao, mlotst).get_mesh_mask(
        "mlotst"
    )
    xr.testing.assert_identical(alone, together)


def test_shared_mesh_mask(tmp_path):
    archives = [
        write_archive(tmp_path, [make_dataset(v)], v, mesh_mask="phys")
        for v in ("thetao", "so")
    ]
    collection = make_collection(
        tmp_path,
        *archives,
        mesh_masks={"phys": DummyMeshMask(variable="thetao")},
    )
    xr.testing.assert_identical(
        collection.get_mesh_mask("so"), collection.get_mesh_mask("thetao")
    )


@pytest.mark.parametrize("reference_is_3d", [True, False])
def test_shared_mesh_mask_on_wrong_grid(tmp_path, reference_is_3d):
    if reference_is_3d:
        reference = make_dataset("thetao", latitude=LATITUDE + 0.25)
    else:
        reference = make_dataset("thetao", with_depth=False)
    collection = make_collection(
        tmp_path,
        write_archive(tmp_path, [reference], "thetao", mesh_mask="phys"),
        write_archive(tmp_path, [make_dataset("so")], "so", mesh_mask="phys"),
        mesh_masks={"phys": DummyMeshMask(variable="thetao")},
    )
    wrong_coord = "latitude" if reference_is_3d else "depth"
    with pytest.raises(InvalidMeshMask, match=wrong_coord):
        collection.get_mesh_mask("so")


def test_undefined_mesh_mask_is_rejected(tmp_path):
    with pytest.raises(ValidationError, match='"thetao", which is not def'):
        make_collection(tmp_path, empty_archive("thetao"), mesh_masks={})


def test_mesh_mask_with_missing_reference_is_rejected(tmp_path):
    with pytest.raises(ValidationError, match='needs variable "so"'):
        make_collection(
            tmp_path,
            empty_archive("thetao"),
            mesh_masks={"thetao": DummyMeshMask(variable="so")},
        )


# Serialization


def test_get_data_files(collection, tmp_path):
    assert collection.get_data_files() == {
        "thetao": (tmp_path / "thetao/0.nc", tmp_path / "thetao/1.nc"),
        "so": (tmp_path / "so/0.nc",),
        "mlotst": (tmp_path / "mlotst/0.nc",),
    }


@pytest.mark.parametrize("from_directory", [True, False])
def test_write_and_read_from_disk(collection, tmp_path, from_directory):
    json_file = tmp_path / JSON_NAME
    json_file.write_text(collection.model_dump_json())
    restored = GeoDataCollection.read_from_disk(
        tmp_path if from_directory else json_file
    )
    assert restored == collection
    xr.testing.assert_equal(restored.get_data(), collection.get_data())


def test_collection_can_be_moved(collection, tmp_path, tmp_path_factory):
    (tmp_path / JSON_NAME).write_text(collection.model_dump_json())
    expected = collection.get_data().load()
    new_path = tmp_path_factory.mktemp("moved") / "dataset"
    tmp_path.rename(new_path)
    restored = GeoDataCollection.read_from_disk(new_path)
    xr.testing.assert_equal(restored.get_data(), expected)


def test_old_json_is_rejected(collection, tmp_path):
    content = json.loads(collection.model_dump_json())
    del content["data_sources"]
    content["data_files"] = {
        "thetao": [
            {
                "start_date": "2025-01-01T00:00:00",
                "end_date": "2025-01-02T00:00:00",
                "variable": "thetao",
                "path": "thetao/0.nc",
            }
        ]
    }
    (tmp_path / JSON_NAME).write_text(json.dumps(content))
    with pytest.raises(ValidationError, match="must be generated again"):
        GeoDataCollection.read_from_disk(tmp_path)


def test_source_must_match_its_variable(tmp_path):
    with pytest.raises(ValidationError, match='contains variable "thetao"'):
        GeoDataCollection(
            domain=DOMAIN,
            start_date=datetime(2025, 1, 1),
            end_date=datetime(2025, 1, 2),
            data_sources={"so": empty_archive("thetao")},
        )
