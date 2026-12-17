"""This module contains functions for computing layer thicknesses from cell center depths."""

import warnings
from typing import TYPE_CHECKING

import medunda.tools.lazy_imports.bitsea.geodistances as bitsea_geodistances
from medunda.tools.lazy_imports import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


def compute_layer_height(layer_centers: "ArrayLike") -> "np.ndarray":
    """Computes layer thicknesses from cell center depths.

    Calculates the thickness of each layer in a vertical column based on the
    depths of cell centers.

    Args:
        layer_centers: One-dimensional array containing the depths of layer
            centers in ascending order.

    Returns:
        Array of the same length as `layer_centers` containing the computed
        thickness of each layer.
    """
    level_boundaries = bitsea_geodistances.extend_from_average(
        layer_centers, 0, 0.0
    )
    return level_boundaries[1:] - level_boundaries[:-1]


def estimate_layer_height(layer_centers: "ArrayLike") -> "np.ndarray":
    """Estimates layer thicknesses, even if the first layers are missing.

    `compute_layer_height` assumes that the first layer starts from the
    surface. If this assumption is not plausible (e.g. because the layers have
    been selected starting from a specific depth), this function emits a
    warning and puts the boundaries between the layers halfway between their
    centers.

    Args:
        layer_centers: One-dimensional array containing the depths of layer
            centers in strictly increasing order.

    Returns:
        Array of the same length as `layer_centers` containing the thickness
        of each layer.
    """
    centers = np.asarray(layer_centers, dtype=np.float64)
    heights = compute_layer_height(centers)

    if centers.size == 1:
        warnings.warn(
            "There is only one layer; its height will be estimated assuming "
            "that it starts from the surface."
        )
        return heights

    # The thickness of the layers of an ocean model increases with the depth;
    # if the first layer started from the surface, its thickness would be
    # 2 * centers[0] and the second center would be at least at that distance.
    # The tolerance takes into account that centers may be in single precision
    first_distance = centers[1] - centers[0]
    starts_from_surface = first_distance >= 2 * centers[0] * (1 - 1e-3)
    if starts_from_surface and (heights > 0).all():
        return heights

    warnings.warn(
        "The layers do not seem to start from the surface (the first one is "
        f"centered at {centers[0]} m); their heights will be estimated from "
        "the distances among their centers."
    )
    internal = (centers[1:] + centers[:-1]) / 2
    boundaries = np.concatenate(
        [
            [max(0.0, 2 * centers[0] - internal[0])],
            internal,
            [2 * centers[-1] - internal[-1]],
        ]
    )
    return np.diff(boundaries)
