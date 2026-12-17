import pytest
import xarray as xr
from netcdf_utils import make_collection
from netcdf_utils import make_dataset
from netcdf_utils import write_archive

from medunda.reducer import reducer

ACTION_ARGS = {
    "compute_depth_average": {"depth_min": None, "depth_max": None},
    "extract_bottom": {},
}


@pytest.mark.parametrize("action_name", ACTION_ARGS)
def test_2d_variable_does_not_depend_on_3d_ones(tmp_path, action_name):
    mlotst = write_archive(
        tmp_path, [make_dataset("mlotst", with_depth=False)], "mlotst"
    )
    thetao = write_archive(tmp_path, [make_dataset("thetao")], "thetao")

    results = []
    for archives in ([mlotst], [mlotst, thetao]):
        collection = make_collection(tmp_path, *archives)
        json_file = tmp_path / "medunda_geodata_collection.json"
        json_file.write_text(collection.model_dump_json())
        output_file = tmp_path / f"output_{len(archives)}.nc"
        reducer(
            dataset_path=tmp_path,
            output_file=output_file,
            variables=None,
            format="netcdf",
            action_name=action_name,
            args=ACTION_ARGS[action_name],
        )
        results.append(xr.load_dataset(output_file))

    alone, together = results
    assert set(together.data_vars) == {"mlotst", "thetao"}
    assert together["mlotst"].dims == ("time", "latitude", "longitude")
    # Some actions add to the dataset a coordinate with the selected depths
    xr.testing.assert_equal(
        alone["mlotst"], together["mlotst"].drop_vars("depth", errors="ignore")
    )
