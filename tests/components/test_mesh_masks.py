import numpy as np
import pytest
import xarray as xr
from netcdf_utils import make_dataset
from netcdf_utils import write_archive
from pydantic import TypeAdapter
from pydantic import ValidationError

from medunda.components.mesh_masks import AnyMeshMask
from medunda.components.mesh_masks import DummyMeshMask
from medunda.components.mesh_masks import InvalidMeshMask
from medunda.components.mesh_masks import MeshMask
from medunda.components.mesh_masks import validate_mesh_mask

ADAPTER = TypeAdapter(AnyMeshMask)


def get_dummy(main_path, dataset, variable="thetao"):
    source = write_archive(main_path, [dataset], variable)
    return DummyMeshMask(variable=variable).get_dataset(
        main_path, {variable: source}
    )


# Models


def test_mesh_mask_is_abstract():
    with pytest.raises(TypeError, match="abstract"):
        MeshMask(mask_type="something")


def test_json_round_trip():
    mask = DummyMeshMask(variable="thetao")
    assert mask.model_dump() == {"mask_type": "dummy", "variable": "thetao"}
    assert ADAPTER.validate_json(ADAPTER.dump_json(mask)) == mask


@pytest.mark.parametrize("content", [{}, {"mask_type": "unknown"}])
def test_invalid_mask_type_is_rejected(content):
    with pytest.raises(ValidationError):
        ADAPTER.validate_python({"variable": "thetao", **content})


# Dummy mask


def test_dummy_3d(tmp_path):
    data = make_dataset()
    # A point with only one water cell, and another one with two of them
    data["thetao"][:, 1:, 1, 1] = np.nan
    data["thetao"][:, 2:, 2, 2] = np.nan
    mask = get_dummy(tmp_path, data)

    expected = data["thetao"].isel(time=0).notnull().values
    assert mask["tmask"].dims == ("depth", "latitude", "longitude")
    np.testing.assert_array_equal(mask["tmask"].values, expected)
    np.testing.assert_array_equal(mask["tmask_2d"].values, expected[0])
    assert mask["tmask"].values.sum(axis=0)[[0, 1, 2], [0, 1, 2]].tolist() == [
        0,
        1,
        2,
    ]

    # The centers are 0.5, 2 and 5; therefore the faces are 0, 1, 3 and 7
    heights = np.array([1.0, 2.0, 4.0])[:, None, None]
    np.testing.assert_allclose(mask["e3t"].values, expected * heights)


def test_dummy_2d(tmp_path):
    data = make_dataset("mlotst", with_depth=False)
    mask = get_dummy(tmp_path, data, "mlotst")
    assert set(mask.variables) == {"tmask_2d", "latitude", "longitude"}
    np.testing.assert_array_equal(
        mask["tmask_2d"].values,
        data["mlotst"].isel(time=0).notnull().values,
    )


@pytest.mark.parametrize("with_depth", [True, False])
def test_dummy_preserves_the_coordinates(tmp_path, with_depth):
    data = make_dataset(with_depth=with_depth)
    mask = get_dummy(tmp_path, data)
    assert set(mask.coords) == set(data.coords) - {"time"}
    for coord in mask.coords:
        assert mask[coord].dtype == data[coord].dtype
        np.testing.assert_array_equal(mask[coord].values, data[coord].values)


def test_dummy_does_not_depend_on_the_order_of_the_dimensions(tmp_path):
    data = make_dataset()
    expected = get_dummy(tmp_path, data)
    transposed = data.transpose("longitude", "time", "latitude", "depth")
    xr.testing.assert_identical(get_dummy(tmp_path, transposed), expected)


def test_dummy_of_variable_without_time(tmp_path):
    data = make_dataset()
    source = write_archive(tmp_path, [data])
    mask = DummyMeshMask(variable="thetao")
    expected = mask.get_dataset(tmp_path, {"thetao": source})

    path = source.get_paths(tmp_path)[0]
    path.unlink()
    data.isel(time=0, drop=True).to_netcdf(path)
    static = mask.get_dataset(tmp_path, {"thetao": source})
    xr.testing.assert_identical(static, expected)


def test_dummy_of_grid_cut_from_below_the_surface(tmp_path):
    data = make_dataset().isel(depth=slice(1, None))
    data["thetao"][:, 0, 1, 1] = np.nan
    with pytest.warns(UserWarning, match="do not seem to start"):
        mask = get_dummy(tmp_path, data)
    assert (mask["e3t"].values[mask["tmask"].values] > 0).all()
    # The surface has water if there is water at any depth
    assert mask["tmask_2d"][1, 1]


def test_dummy_of_variable_with_unexpected_dimensions(tmp_path):
    data = make_dataset().rename(depth="level")
    with pytest.raises(InvalidMeshMask, match="level"):
        get_dummy(tmp_path, data)


# Validation


@pytest.fixture
def valid_mask(tmp_path):
    return get_dummy(tmp_path, make_dataset())


def test_valid_masks(valid_mask):
    validate_mesh_mask(valid_mask)
    validate_mesh_mask(valid_mask[["tmask_2d"]])


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda m: m.drop_vars("tmask_2d"), "tmask_2d"),
        (lambda m: m.drop_vars("tmask"), "tmask"),
        (lambda m: m.drop_vars("e3t"), "e3t"),
        (lambda m: m.drop_vars("depth"), "coordinate"),
        (lambda m: m.drop_vars("latitude"), "coordinate"),
        (lambda m: m.transpose("latitude", "longitude", "depth"), "dimens"),
        (lambda m: m.assign(tmask_2d=m.tmask), "dimensions"),
        (lambda m: m.assign(tmask=m.tmask.astype(int)), "boolean"),
        (lambda m: m.isel(depth=slice(None, None, -1)), "increasing"),
        (lambda m: m.assign(tmask_2d=~m.tmask_2d), "below a point"),
        (lambda m: m.assign(e3t=m.e3t * 0), "positive"),
        (lambda m: m.assign(e3t=m.e3t.where(m.tmask)), "must be 0"),
        (lambda m: m.assign(e3t=m.e3t * np.nan), "positive"),
    ],
)
def test_invalid_masks(valid_mask, change, message):
    with pytest.raises(InvalidMeshMask, match=message):
        validate_mesh_mask(change(valid_mask))
