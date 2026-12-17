from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from netcdf_utils import make_collection
from netcdf_utils import make_dataset
from netcdf_utils import write_archive

from medunda.interfaces.bottom_cell_map import BottomCellMap


@pytest.fixture
def archives(tmp_path):
    thetao = make_dataset("thetao")
    # In this point, only the first two cells contain water
    thetao["thetao"][:, 2:, 1, 1] = np.nan
    mlotst = make_dataset("mlotst", with_depth=False)
    return {
        "thetao": write_archive(tmp_path, [thetao], "thetao"),
        "mlotst": write_archive(tmp_path, [mlotst], "mlotst"),
    }


def extract(main_path, *archives):
    """Extracts the last value on the bottom of two points."""
    points = pd.DataFrame(
        {
            "latitude": [43.0, 44.0],
            "longitude": [30.5, 31.0],
            "time": pd.to_datetime(["2025-01-02", "2025-01-02"]),
        }
    )
    names = [a.variable for a in archives]
    bottom_map = BottomCellMap(
        make_collection(main_path, *archives), time_range=timedelta(days=1)
    )
    output = bottom_map.map(
        lambda d: {f"{n}_bottom": float(d[n].values[-1]) for n in names},
        points,
        func_meta={f"{n}_bottom": float for n in names},
    )
    return output.sort_index()


def test_bottom_of_3d_variable(archives, tmp_path):
    output = extract(tmp_path, archives["thetao"])
    data = make_dataset("thetao")["thetao"].isel(time=1).values
    expected = [data[1, 1, 1], data[2, 2, 2]]
    assert output["thetao_bottom"].tolist() == expected


def test_2d_variable_does_not_depend_on_3d_ones(archives, tmp_path):
    data = make_dataset("mlotst", with_depth=False)["mlotst"].isel(time=1)
    expected = [data.values[1, 1], data.values[2, 2]]
    for variables in (["mlotst"], ["mlotst", "thetao"]):
        output = extract(tmp_path, *(archives[v] for v in variables))
        assert output["mlotst_bottom"].tolist() == expected
