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
from itertools import product
from typing import Tuple, Union

import numpy
from .._validation import _validate_bool
from .element_types import get_element_type_properties


def _hypercube_rule(K: int, degree: int) -> Tuple[numpy.ndarray, numpy.ndarray]:
    # Tensor product of the n-point Gauss-Legendre rule, exact up to degree 2n - 1 in each
    # direction. product() varies the last coordinate fastest, reversed to vary xi fastest.
    x, w = numpy.polynomial.legendre.leggauss(degree // 2 + 1)
    points = numpy.array(list(product(x, repeat=K)))[:, ::-1]
    weights = numpy.prod(numpy.array(list(product(w, repeat=K))), axis=1)
    return points, weights


def _simplex_rule(K: int, degree: int) -> numpy.ndarray:
    # Equal-weight rules. Degree 1: centroid. Degree 2: K + 1 points, one near each vertex
    # (vertex 0 at the origin, vertex k at xi_k = 1), with barycentric coordinate 1 - K a for
    # this vertex and a for the others.
    if degree == 1:
        points = numpy.full((1, K), 1.0 / (K + 1))
    elif degree == 2:
        a = (K + 2 - numpy.sqrt(K + 2)) / ((K + 1) * (K + 2))
        points = numpy.full((K + 1, K), a)
        points[numpy.arange(1, K + 1), numpy.arange(K)] = 1.0 - K * a
    else:
        raise RuntimeError(f"[INTERNAL] No simplex Gauss rule of degree {degree} (see 'gauss_degree').")
    return points


def get_gauss_points(
    element_type: str, *, return_weights: bool = False
) -> Union[numpy.ndarray, Tuple[numpy.ndarray, numpy.ndarray]]:
    r"""
    Get the natural coordinates and weights of the Gauss quadrature points of an element type.

    The integral of a function :math:`f` over the reference element is approximated by:

    .. math::

        \int_{\hat{\Omega}} f(\xi) \, d\xi \approx \sum_{g=1}^{N_{gp}} w_g f(\xi_g)

    The rule is exact for the polynomials of degree ``gauss_degree`` (see
    :func:`get_element_type_properties`):

    - hypercube elements (segments, quadrangles, hexahedra): tensor product of the
      :math:`n`-point Gauss-Legendre rule with :math:`n = \lfloor \text{gauss\_degree} / 2 \rfloor + 1`
      (exact up to degree :math:`2n - 1` in each direction). The points are sorted with
      :math:`\xi` varying fastest, then :math:`\eta`, then :math:`\zeta`.
    - simplex elements (triangles, tetrahedra): the centroid for degree 1, or :math:`K + 1`
      points (one near each vertex, in the order of the vertices) for degree 2.

    +--------------------------------------+----------------------+-------------------------------------------+
    | ``element_type``                     | ``gauss_degree``     | Rule                                      |
    +======================================+======================+===========================================+
    | ``segment_2``                        | 1                    | 1 point                                   |
    +--------------------------------------+----------------------+-------------------------------------------+
    | ``segment_3``                        | 3                    | 2 points                                  |
    +--------------------------------------+----------------------+-------------------------------------------+
    | ``triangle_3``, ``tetrahedron_4``    | 1                    | 1 point (centroid)                        |
    +--------------------------------------+----------------------+-------------------------------------------+
    | ``triangle_6``, ``tetrahedron_10``   | 2                    | :math:`K + 1` points                      |
    +--------------------------------------+----------------------+-------------------------------------------+
    | ``quadrangle_4``, ``hexahedron_8``   | 3                    | :math:`2^K` points                        |
    +--------------------------------------+----------------------+-------------------------------------------+
    | ``quadrangle_8``, ``quadrangle_9``,  | 5                    | :math:`3^K` points                        |
    | ``hexahedron_20``                    |                      |                                           |
    +--------------------------------------+----------------------+-------------------------------------------+


    Parameters
    ----------
    element_type: str
        Type of the finite element (case insensitive), see :func:`list_element_types`.

    return_weights: bool, optional (default: ``False``)
        If True, the function also returns the weights of the Gauss points.


    Returns
    -------
    gauss_points: numpy.ndarray
        Natural coordinates of the Gauss points with shape :math:`(N_{gp}, K)`.

    weights: numpy.ndarray
        Only returned if ``return_weights`` is True. Weights of the Gauss points with
        shape :math:`(N_{gp},)`. They sum to the measure of the reference element.


    See Also
    --------
    pysdic.fem.get_element_type_properties:
        Properties of an element type (``gauss_degree``, ``reference_domain``, ...).

    pysdic.fem.get_grid_points:
        Regular grid of points in the reference element.


    Examples
    --------
    Integrate :math:`f(\xi, \eta) = \xi \eta` over the reference triangle
    (exact value :math:`\frac{1}{24}`):

    .. code-block:: python
        :linenos:

        import numpy
        from pysdic.fem import get_gauss_points

        points, weights = get_gauss_points("triangle_6", return_weights=True)
        print(numpy.sum(weights * points[:, 0] * points[:, 1]))

    .. code-block:: console

        0.041666666666666664

    """
    properties = get_element_type_properties(element_type)
    return_weights = _validate_bool(return_weights, "return_weights")

    K, degree = properties["expected_K"], properties["gauss_degree"]
    if properties["reference_domain"] == "hypercube":
        points, weights = _hypercube_rule(K, degree)
    elif properties["reference_domain"] == "simplex":
        points = _simplex_rule(K, degree)
        weights = numpy.full(len(points), properties["reference_measure"] / len(points))
    else:
        raise RuntimeError(
            f"[INTERNAL] Unknown reference domain '{properties['reference_domain']}' of '{element_type}'."
        )

    if return_weights:
        output = (points, weights)
    else:
        output = points
    return output