"""
pysdic - Python Stereo-Digital Image Correlation (Computer Vision
Cameras Models, Image Processing, Meshes and tools for SDIC analysis)
Copyright (C) 2026 Artezaru, artezaru.github@proton.me

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

from __future__ import annotations

import itertools
from numbers import Integral
from typing import Tuple, Union

import numpy

from .._validation import _validate_bool, _validate_integer
from .element_types import get_element_type_properties


def _sorted_points(points: numpy.ndarray) -> numpy.ndarray:
    # Points (N, K) sorted with the first coordinate varying fastest, then the second, ...
    return points[numpy.lexsort(points.T)]


def _hypercube_grid(n: int, K: int) -> numpy.ndarray:
    # Centers (n^K, K) of the n^K cubes of the regular subdivision of [-1, 1]^K
    centers = -1.0 + (2.0 * numpy.arange(n) + 1.0) / n
    grids = numpy.meshgrid(*(K * (centers,)), indexing="ij")
    return _sorted_points(numpy.stack([grid.ravel() for grid in grids], axis=1))


def _simplex_grid(n: int, K: int) -> numpy.ndarray:
    # Centroids (n^K, K) of the n^K sub-simplices of the regular (Kuhn-Freudenthal) subdivision of
    # the reference simplex {xi_k >= 0, sum_k xi_k <= 1}, all of the same measure.
    #
    # Each unit cube of [0, n]^K is split into K! simplices, one per permutation p of the axes
    # (vertices c, c + e_p1, c + e_p1 + e_p2, ..., c + 1). The ordered simplex
    # {n >= x_1 >= x_2 >= ... >= x_K >= 0} is the union of the n^K of them inside it, and the
    # volume-preserving map (x_1 - x_2, ..., x_{K-1} - x_K, x_K) / n sends it onto the
    # reference simplex.
    corners = numpy.stack(numpy.meshgrid(*(K * (numpy.arange(n),)), indexing="ij"), axis=-1).reshape(-1, K)
    centroids = []
    for permutation in itertools.permutations(range(K)):
        vertices = [corners.astype(numpy.float64)]
        for axis in permutation:
            step = vertices[-1].copy()
            step[:, axis] += 1.0
            vertices.append(step)
        vertices = numpy.stack(vertices, axis=1)  # (n^K, K + 1, K)
        ordered = numpy.all(numpy.diff(vertices, axis=2) <= 0.0, axis=(1, 2)) & numpy.all(vertices[..., 0] <= n, axis=1)
        centroids.append(vertices[ordered].mean(axis=1))
    x = numpy.concatenate(centroids)  # (n^K, K)
    points = numpy.concatenate((x[:, :-1] - x[:, 1:], x[:, -1:]), axis=1) / n
    return _sorted_points(points)


def get_grid_points(
    element_type: str, n: Integral, *, return_weights: bool = False
) -> Union[numpy.ndarray, Tuple[numpy.ndarray, numpy.ndarray]]:
    r"""
    Get the natural coordinates and weights of a regular grid of points in the reference
    element of a specified element type.

    Each edge of the reference element is divided into :math:`n` segments, which divides the
    reference element into :math:`n^K` cells of the same measure. A point is placed at the
    center of each cell, with the measure of the cell as weight (midpoint rule):

    .. math::

        \int_{\hat{\Omega}} f(\xi) \, d\xi \approx \sum_{p} w_p f(\xi_p)

    The weights are all equal to the measure of the reference element divided by :math:`n^K`
    (see ``reference_measure`` in :func:`get_element_type_properties`), so they sum to the
    measure of the reference element, as the Gauss weights (see :func:`get_gauss_points`).

    The cells depend on the reference domain of the element type (``reference_domain``):

    - **hypercube** :math:`[-1, 1]^K` (segments, quadrangles, hexahedra): the :math:`n^K`
      cubes of side :math:`2 / n`, with centers :math:`\xi_i = -1 + (2 i + 1) / n` along each
      axis.
    - **simplex** :math:`\{\xi_k \geq 0, \sum_k \xi_k \leq 1\}` (triangles, tetrahedra): the
      :math:`n^K` sub-simplices of the regular (Kuhn-Freudenthal) subdivision, all of the same
      measure, with the points at their centroids. For the triangles, these are the
      :math:`n^2` triangles of the subdivision of the edges into :math:`n` segments (pointing
      up and down).

    The points are sorted with :math:`\xi` varying fastest, then :math:`\eta`, then
    :math:`\zeta`. The same :math:`n` gives :math:`n^K` points for every element type of a given
    topological dimension :math:`K`, whatever its reference element.

    Parameters
    ----------
    element_type: str
        Type of the finite element (case insensitive), see :func:`list_element_types`.

    n: Integral
        The number of subdivisions of each edge of the reference element (:math:`n \geq 1`).

    return_weights: bool, optional (default: ``False``)
        If True, the function will also return the weights of the points.

    Returns
    -------
    grid_points: numpy.ndarray
        Natural coordinates of the points, with shape :math:`(n^K, K)`.

    weights: numpy.ndarray
        Only returned if ``return_weights`` is True. The measures of the cells, with shape
        :math:`(n^K,)`. They sum to the measure of the reference element.

    See Also
    --------
    pysdic.fem.get_gauss_points:
        Gauss quadrature points of an element type.

    pysdic.IntegrationPoints.from_grid:
        The grid points of all the elements of a mesh, as integration points.

    Examples
    --------
    .. code-block:: python
        :linenos:

        from pysdic.fem import get_grid_points

        points, weights = get_grid_points("quadrangle_4", 2, return_weights=True)
        print(points)   # [[-0.5 -0.5] [ 0.5 -0.5] [-0.5  0.5] [ 0.5  0.5]]
        print(weights)  # [1. 1. 1. 1.]

        points = get_grid_points("triangle_3", 2)
        print(points)   # 4 centroids: (1/6, 1/6), (2/3, 1/6), (1/3, 1/3), (1/6, 2/3)

    """
    properties = get_element_type_properties(element_type)
    n = _validate_integer(n, "n", min_value=1)
    return_weights = _validate_bool(return_weights, "return_weights")
    K = properties["expected_K"]

    if properties["reference_domain"] == "hypercube":
        points = _hypercube_grid(n, K)
    else:  # simplex
        points = _simplex_grid(n, K)

    if return_weights:
        return points, numpy.full(n**K, properties["reference_measure"] / n**K)
    return points