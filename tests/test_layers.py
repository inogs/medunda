import warnings

import numpy as np
import pytest

from medunda.tools.layers import compute_layer_height
from medunda.tools.layers import estimate_layer_height

# Layers whose thickness increases with the depth
BOUNDARIES = np.array([0, 2, 5, 10, 20, 40, 80, 160.0])
CENTERS = (BOUNDARIES[1:] + BOUNDARIES[:-1]) / 2


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "boundaries", [BOUNDARIES, np.arange(0, 100, 10.0)], ids=["var", "const"]
)
def test_layers_from_the_surface(boundaries, dtype):
    centers = ((boundaries[1:] + boundaries[:-1]) / 2).astype(dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        heights = estimate_layer_height(centers)
    np.testing.assert_allclose(heights, np.diff(boundaries), rtol=1e-5)
    np.testing.assert_allclose(heights, compute_layer_height(centers))


@pytest.mark.parametrize("first", [1, 2, 3, 5])
def test_layers_below_the_surface(first):
    with pytest.warns(UserWarning, match="do not seem to start"):
        heights = estimate_layer_height(CENTERS[first:])
    assert (heights > 0).all()
    # It is only an estimate, but it must have the right magnitude
    expected = np.diff(BOUNDARIES)[first:]
    np.testing.assert_allclose(heights, expected, rtol=0.6)


def test_center_on_the_surface():
    with pytest.warns(UserWarning):
        heights = estimate_layer_height([0.0, 10.0, 20.0])
    np.testing.assert_allclose(heights, [5, 10, 10])


def test_single_layer():
    with pytest.warns(UserWarning, match="only one layer"):
        np.testing.assert_allclose(estimate_layer_height([5.0]), [10])
