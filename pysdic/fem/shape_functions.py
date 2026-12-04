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
from typing import Callable, Dict, Optional, Tuple, Union
from numbers import Real, Integral
from numpy.typing import ArrayLike

import numpy
from .._validation import _validate_bool, _validate_real, _as_array
from ._reference_element import _inside_reference_element
from .element_types import get_element_type_properties, list_element_types
from ._validation import _validate_element_type


# =============================================================================
# Internal helpers: input validation
# =============================================================================
def _validate_natural_coordinates(
    natural_coordinates: ArrayLike, topological_dimension: int
) -> numpy.ndarray:
    r"""
    Convert ``natural_coordinates`` to a ``numpy.float64`` array of shape
    :math:`(N_{p}, K)` (the shape :math:`(N_{p},)` is accepted for :math:`K = 1`).

    .. important::

        Internal use only. ``topological_dimension`` is assumed to be valid.

    """
    # NaN accepted: the points with NaN coordinates are outside the reference element
    return _as_array(
        natural_coordinates,
        "natural_coordinates",
        numpy.float64,
        shape=(None, topological_dimension),
        shape_hint=f"(N_p, {topological_dimension})",
        accept_1d_as_column=(topological_dimension == 1),
        finite=False,
    )


# =============================================================================
# Internal helpers: element kernels
# =============================================================================
# Each kernel evaluates the shape functions (and optionally their derivatives) at
# ALL the given points, without any masking. The masking of the points outside the
# reference domain is handled by ``_evaluate_shape_functions``.
#
# Kernel signature:
#     kernel(natural_coordinates, return_derivatives) -> (N, dN)
#     - natural_coordinates: validated array with shape (N_p, K)
#     - N: shape functions with shape (N_p, N_vpe)
#     - dN: derivatives with shape (N_p, N_vpe, K) if return_derivatives else None
#           with the convention dN[p, j, k] = dN_j / dxi_k evaluated at point p.
#
# The node ordering is given by the registry (``nodes_natural_coordinates``) and the
# formulas are documented in the element types page of the documentation.


def _constant_derivatives(values: ArrayLike, n_points: int) -> numpy.ndarray:
    r"""
    Broadcast constant derivatives with shape :math:`(N_{vpe}, K)` to an owned
    (writable) array of shape :math:`(N_{p}, N_{vpe}, K)`.

    .. important::

        Internal use only.

    """
    values = numpy.asarray(values, dtype=numpy.float64)
    return numpy.broadcast_to(values, (n_points,) + values.shape).copy()


def _segment_2_kernel(
    natural_coordinates: numpy.ndarray, return_derivatives: bool
) -> Tuple[numpy.ndarray, Optional[numpy.ndarray]]:
    r"""
    Kernel of the 2-node segment (formulas in the element types documentation page).

    .. important::

        Internal use only. No masking is applied.

    """
    xi = natural_coordinates[:, 0]

    shape_functions = numpy.stack(
        [
            0.5 * (1.0 - xi),  # N_1
            0.5 * (1.0 + xi),  # N_2
        ],
        axis=1,
    )  # (N_p, 2)

    derivatives = None
    if return_derivatives:
        derivatives = _constant_derivatives(
            [
                [-0.5],  # dN_1/dxi
                [0.5],  # dN_2/dxi
            ],
            xi.shape[0],
        )  # (N_p, 2, 1)

    return shape_functions, derivatives


def _segment_3_kernel(
    natural_coordinates: numpy.ndarray, return_derivatives: bool
) -> Tuple[numpy.ndarray, Optional[numpy.ndarray]]:
    r"""
    Kernel of the 3-node segment (formulas in the element types documentation page).

    .. important::

        Internal use only. No masking is applied.

    """
    xi = natural_coordinates[:, 0]

    shape_functions = numpy.stack(
        [
            0.5 * xi * (xi - 1.0),  # N_1
            0.5 * xi * (xi + 1.0),  # N_2
            1.0 - xi**2,  # N_3
        ],
        axis=1,
    )  # (N_p, 3)

    derivatives = None
    if return_derivatives:
        derivatives = numpy.stack(
            [
                xi - 0.5,  # dN_1/dxi
                xi + 0.5,  # dN_2/dxi
                -2.0 * xi,  # dN_3/dxi
            ],
            axis=1,
        )[:, :, numpy.newaxis]  # (N_p, 3, 1)

    return shape_functions, derivatives


def _triangle_3_kernel(
    natural_coordinates: numpy.ndarray, return_derivatives: bool
) -> Tuple[numpy.ndarray, Optional[numpy.ndarray]]:
    r"""
    Kernel of the 3-node triangle (formulas in the element types documentation page).

    .. important::

        Internal use only. No masking is applied.

    """
    xi = natural_coordinates[:, 0]
    eta = natural_coordinates[:, 1]

    shape_functions = numpy.stack(
        [
            1.0 - xi - eta,  # N_1
            xi,  # N_2
            eta,  # N_3
        ],
        axis=1,
    )  # (N_p, 3)

    derivatives = None
    if return_derivatives:
        derivatives = _constant_derivatives(
            [
                [-1.0, -1.0],  # (dN_1/dxi, dN_1/deta)
                [1.0, 0.0],  # (dN_2/dxi, dN_2/deta)
                [0.0, 1.0],  # (dN_3/dxi, dN_3/deta)
            ],
            xi.shape[0],
        )  # (N_p, 3, 2)

    return shape_functions, derivatives


def _triangle_6_kernel(
    natural_coordinates: numpy.ndarray, return_derivatives: bool
) -> Tuple[numpy.ndarray, Optional[numpy.ndarray]]:
    r"""
    Kernel of the 6-node triangle (formulas in the element types documentation page).

    .. important::

        Internal use only. No masking is applied.

    """
    xi = natural_coordinates[:, 0]
    eta = natural_coordinates[:, 1]
    zeta = 1.0 - xi - eta  # Third barycentric coordinate

    shape_functions = numpy.stack(
        [
            zeta * (1.0 - 2.0 * xi - 2.0 * eta),  # N_1
            xi * (2.0 * xi - 1.0),  # N_2
            eta * (2.0 * eta - 1.0),  # N_3
            4.0 * xi * zeta,  # N_4
            4.0 * xi * eta,  # N_5
            4.0 * eta * zeta,  # N_6
        ],
        axis=1,
    )  # (N_p, 6)

    derivatives = None
    if return_derivatives:
        zeros = numpy.zeros_like(xi)
        d_xi = numpy.stack(
            [
                -3.0 + 4.0 * xi + 4.0 * eta,  # dN_1/dxi
                4.0 * xi - 1.0,  # dN_2/dxi
                zeros,  # dN_3/dxi
                4.0 - 8.0 * xi - 4.0 * eta,  # dN_4/dxi
                4.0 * eta,  # dN_5/dxi
                -4.0 * eta,  # dN_6/dxi
            ],
            axis=1,
        )  # (N_p, 6)
        d_eta = numpy.stack(
            [
                -3.0 + 4.0 * xi + 4.0 * eta,  # dN_1/deta
                zeros,  # dN_2/deta
                4.0 * eta - 1.0,  # dN_3/deta
                -4.0 * xi,  # dN_4/deta
                4.0 * xi,  # dN_5/deta
                4.0 - 4.0 * xi - 8.0 * eta,  # dN_6/deta
            ],
            axis=1,
        )  # (N_p, 6)
        derivatives = numpy.stack([d_xi, d_eta], axis=2)  # (N_p, 6, 2)

    return shape_functions, derivatives


def _quadrangle_4_kernel(
    natural_coordinates: numpy.ndarray, return_derivatives: bool
) -> Tuple[numpy.ndarray, Optional[numpy.ndarray]]:
    r"""
    Kernel of the 4-node quadrangle (formulas in the element types documentation page).

    .. important::

        Internal use only. No masking is applied.

    """
    xi = natural_coordinates[:, 0]
    eta = natural_coordinates[:, 1]

    shape_functions = numpy.stack(
        [
            0.25 * (1.0 - xi) * (1.0 - eta),  # N_1
            0.25 * (1.0 + xi) * (1.0 - eta),  # N_2
            0.25 * (1.0 + xi) * (1.0 + eta),  # N_3
            0.25 * (1.0 - xi) * (1.0 + eta),  # N_4
        ],
        axis=1,
    )  # (N_p, 4)

    derivatives = None
    if return_derivatives:
        d_xi = numpy.stack(
            [
                0.25 * (eta - 1.0),  # dN_1/dxi
                0.25 * (1.0 - eta),  # dN_2/dxi
                0.25 * (1.0 + eta),  # dN_3/dxi
                -0.25 * (1.0 + eta),  # dN_4/dxi
            ],
            axis=1,
        )  # (N_p, 4)
        d_eta = numpy.stack(
            [
                0.25 * (xi - 1.0),  # dN_1/deta
                -0.25 * (1.0 + xi),  # dN_2/deta
                0.25 * (1.0 + xi),  # dN_3/deta
                0.25 * (1.0 - xi),  # dN_4/deta
            ],
            axis=1,
        )  # (N_p, 4)
        derivatives = numpy.stack([d_xi, d_eta], axis=2)  # (N_p, 4, 2)

    return shape_functions, derivatives


def _quadrangle_8_kernel(
    natural_coordinates: numpy.ndarray, return_derivatives: bool
) -> Tuple[numpy.ndarray, Optional[numpy.ndarray]]:
    r"""
    Kernel of the 8-node serendipity quadrangle
    (formulas in the element types documentation page).

    .. important::

        Internal use only. No masking is applied.

    """
    xi = natural_coordinates[:, 0]
    eta = natural_coordinates[:, 1]

    shape_functions = numpy.stack(
        [
            0.25 * (1.0 - xi) * (1.0 - eta) * (-xi - eta - 1.0),  # N_1
            0.25 * (1.0 + xi) * (1.0 - eta) * (xi - eta - 1.0),  # N_2
            0.25 * (1.0 + xi) * (1.0 + eta) * (xi + eta - 1.0),  # N_3
            0.25 * (1.0 - xi) * (1.0 + eta) * (-xi + eta - 1.0),  # N_4
            0.5 * (1.0 - xi**2) * (1.0 - eta),  # N_5
            0.5 * (1.0 + xi) * (1.0 - eta**2),  # N_6
            0.5 * (1.0 - xi**2) * (1.0 + eta),  # N_7
            0.5 * (1.0 - xi) * (1.0 - eta**2),  # N_8
        ],
        axis=1,
    )  # (N_p, 8)

    derivatives = None
    if return_derivatives:
        d_xi = numpy.stack(
            [
                0.25 * (1.0 - eta) * (2.0 * xi + eta),  # dN_1/dxi
                0.25 * (1.0 - eta) * (2.0 * xi - eta),  # dN_2/dxi
                0.25 * (1.0 + eta) * (2.0 * xi + eta),  # dN_3/dxi
                0.25 * (1.0 + eta) * (2.0 * xi - eta),  # dN_4/dxi
                -xi * (1.0 - eta),  # dN_5/dxi
                0.5 * (1.0 - eta**2),  # dN_6/dxi
                -xi * (1.0 + eta),  # dN_7/dxi
                -0.5 * (1.0 - eta**2),  # dN_8/dxi
            ],
            axis=1,
        )  # (N_p, 8)
        d_eta = numpy.stack(
            [
                0.25 * (1.0 - xi) * (xi + 2.0 * eta),  # dN_1/deta
                -0.25 * (1.0 + xi) * (xi - 2.0 * eta),  # dN_2/deta
                0.25 * (1.0 + xi) * (xi + 2.0 * eta),  # dN_3/deta
                0.25 * (1.0 - xi) * (-xi + 2.0 * eta),  # dN_4/deta
                -0.5 * (1.0 - xi**2),  # dN_5/deta
                -eta * (1.0 + xi),  # dN_6/deta
                0.5 * (1.0 - xi**2),  # dN_7/deta
                -eta * (1.0 - xi),  # dN_8/deta
            ],
            axis=1,
        )  # (N_p, 8)
        derivatives = numpy.stack([d_xi, d_eta], axis=2)  # (N_p, 8, 2)

    return shape_functions, derivatives


def _quadrangle_9_kernel(
    natural_coordinates: numpy.ndarray, return_derivatives: bool
) -> Tuple[numpy.ndarray, Optional[numpy.ndarray]]:
    r"""
    Kernel of the 9-node (Lagrange, biquadratic) quadrangle: :math:`N_j(\xi, \eta) =
    L_{a_j}(\xi) L_{b_j}(\eta)` with :math:`(a_j, b_j) \in \{-1, 0, 1\}^2` the natural
    coordinates of the node and :math:`L_{-1}(t) = t (t - 1) / 2`, :math:`L_0(t) = 1 - t^2`,
    :math:`L_1(t) = t (t + 1) / 2`.

    .. important::

        Internal use only. No masking is applied.

    """
    nodes = numpy.asarray(get_element_type_properties("quadrangle_9")["nodes_natural_coordinates"])
    xi, eta = natural_coordinates[:, 0], natural_coordinates[:, 1]

    def lagrange(t):
        # Values (N_p, 3) and derivatives (N_p, 3) of L_{-1}, L_0, L_1
        values = numpy.stack((0.5 * t * (t - 1.0), 1.0 - t**2, 0.5 * t * (t + 1.0)), axis=1)
        derivatives = numpy.stack((t - 0.5, -2.0 * t, t + 0.5), axis=1)
        return values, derivatives

    (L_xi, dL_xi), (L_eta, dL_eta) = lagrange(xi), lagrange(eta)
    a, b = nodes[:, 0].astype(int) + 1, nodes[:, 1].astype(int) + 1  # Index of the 1D function
    shape_functions = L_xi[:, a] * L_eta[:, b]  # (N_p, 9)

    derivatives = None
    if return_derivatives:
        derivatives = numpy.stack((dL_xi[:, a] * L_eta[:, b], L_xi[:, a] * dL_eta[:, b]), axis=2)  # (N_p, 9, 2)
    return shape_functions, derivatives


# Gradients of the barycentric coordinates (1 - xi - eta - zeta, xi, eta, zeta) of the tetrahedra
_TETRAHEDRON_BARYCENTRIC_GRADIENTS = numpy.array(
    [[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
)


def _tetrahedron_barycentric(natural_coordinates: numpy.ndarray) -> numpy.ndarray:
    # Barycentric coordinates (N_p, 4) of the points of a tetrahedron
    xi, eta, zeta = natural_coordinates[:, 0], natural_coordinates[:, 1], natural_coordinates[:, 2]
    return numpy.stack((1.0 - xi - eta - zeta, xi, eta, zeta), axis=1)


def _tetrahedron_4_kernel(
    natural_coordinates: numpy.ndarray, return_derivatives: bool
) -> Tuple[numpy.ndarray, Optional[numpy.ndarray]]:
    r"""
    Kernel of the 4-node tetrahedron: the barycentric coordinates
    :math:`(1 - \xi - \eta - \zeta, \xi, \eta, \zeta)`.

    .. important::

        Internal use only. No masking is applied.

    """
    shape_functions = _tetrahedron_barycentric(natural_coordinates)  # (N_p, 4)
    derivatives = None
    if return_derivatives:
        derivatives = _constant_derivatives(_TETRAHEDRON_BARYCENTRIC_GRADIENTS, natural_coordinates.shape[0])
    return shape_functions, derivatives


def _tetrahedron_10_kernel(
    natural_coordinates: numpy.ndarray, return_derivatives: bool
) -> Tuple[numpy.ndarray, Optional[numpy.ndarray]]:
    r"""
    Kernel of the 10-node (quadratic) tetrahedron, with the barycentric coordinates
    :math:`L_i`: :math:`L_i (2 L_i - 1)` for the corner :math:`i` and :math:`4 L_i L_j` for the
    middle of the edge :math:`(i, j)` (edges in the order of the nodes 4 to 9).

    .. important::

        Internal use only. No masking is applied.

    """
    L = _tetrahedron_barycentric(natural_coordinates)  # (N_p, 4)
    G = _TETRAHEDRON_BARYCENTRIC_GRADIENTS  # (4, 3)
    edges = [edge[::2] for edge in get_element_type_properties("tetrahedron_10")["edges"]]  # (i, j)
    columns = [L[:, i] * (2.0 * L[:, i] - 1.0) for i in range(4)]
    columns += [4.0 * L[:, i] * L[:, j] for i, j in edges]
    shape_functions = numpy.stack(columns, axis=1)  # (N_p, 10)

    derivatives = None
    if return_derivatives:
        rows = [(4.0 * L[:, i] - 1.0)[:, numpy.newaxis] * G[i] for i in range(4)]
        rows += [4.0 * (L[:, j, numpy.newaxis] * G[i] + L[:, i, numpy.newaxis] * G[j]) for i, j in edges]
        derivatives = numpy.stack(rows, axis=1)  # (N_p, 10, 3)
    return shape_functions, derivatives


def _hexahedron_8_kernel(
    natural_coordinates: numpy.ndarray, return_derivatives: bool
) -> Tuple[numpy.ndarray, Optional[numpy.ndarray]]:
    r"""
    Kernel of the 8-node (trilinear) hexahedron: :math:`N_j = \frac{1}{8} \prod_k (1 + \xi_k
    c_{j,k})` with :math:`c_j \in \{-1, 1\}^3` the natural coordinates of the node.

    .. important::

        Internal use only. No masking is applied.

    """
    nodes = numpy.asarray(get_element_type_properties("hexahedron_8")["nodes_natural_coordinates"])
    factors = 1.0 + natural_coordinates[:, numpy.newaxis, :] * nodes[numpy.newaxis]  # (N_p, 8, 3)
    shape_functions = 0.125 * numpy.prod(factors, axis=2)  # (N_p, 8)

    derivatives = None
    if return_derivatives:
        derivatives = numpy.empty(factors.shape)
        for k in range(3):
            others = [l for l in range(3) if l != k]
            derivatives[:, :, k] = 0.125 * nodes[:, k] * factors[:, :, others[0]] * factors[:, :, others[1]]
    return shape_functions, derivatives


def _hexahedron_20_kernel(
    natural_coordinates: numpy.ndarray, return_derivatives: bool
) -> Tuple[numpy.ndarray, Optional[numpy.ndarray]]:
    r"""
    Kernel of the 20-node (serendipity) hexahedron, with :math:`c_j` the natural coordinates of
    the node:

    - corner nodes (:math:`c_j \in \{-1, 1\}^3`): :math:`\frac{1}{8} \prod_k (1 + \xi_k c_{j,k})
      (\sum_k \xi_k c_{j,k} - 2)`;
    - middle of an edge along the axis :math:`m` (:math:`c_{j,m} = 0`):
      :math:`\frac{1}{4} (1 - \xi_m^2) \prod_{k \neq m} (1 + \xi_k c_{j,k})`.

    .. important::

        Internal use only. No masking is applied.

    """
    nodes = numpy.asarray(get_element_type_properties("hexahedron_20")["nodes_natural_coordinates"])
    x = natural_coordinates  # (N_p, 3)
    N_p = x.shape[0]
    shape_functions = numpy.empty((N_p, 20))
    derivatives = numpy.empty((N_p, 20, 3)) if return_derivatives else None
    for j, c in enumerate(nodes):
        factors = 1.0 + x * c  # (N_p, 3)
        middle = numpy.flatnonzero(c == 0.0)
        if middle.size == 0:  # Corner node
            s = x @ c - 2.0
            product = numpy.prod(factors, axis=1)
            shape_functions[:, j] = 0.125 * product * s
            if return_derivatives:
                for k in range(3):
                    others = numpy.prod(numpy.delete(factors, k, axis=1), axis=1)
                    # d/dxi_k [(1 + xi_k c_k) s] = c_k s + (1 + xi_k c_k) c_k
                    derivatives[:, j, k] = 0.125 * c[k] * others * (s + factors[:, k])
        else:  # Middle of an edge along the axis m
            m = int(middle[0])
            others = [k for k in range(3) if k != m]
            bubble = 1.0 - x[:, m] ** 2
            shape_functions[:, j] = 0.25 * bubble * factors[:, others[0]] * factors[:, others[1]]
            if return_derivatives:
                derivatives[:, j, m] = 0.25 * (-2.0 * x[:, m]) * factors[:, others[0]] * factors[:, others[1]]
                derivatives[:, j, others[0]] = 0.25 * bubble * c[others[0]] * factors[:, others[1]]
                derivatives[:, j, others[1]] = 0.25 * bubble * c[others[1]] * factors[:, others[0]]
    return shape_functions, derivatives


# =============================================================================
# Internal helpers: registry and generic evaluator
# =============================================================================
_KernelType = Callable[
    [numpy.ndarray, bool], Tuple[numpy.ndarray, Optional[numpy.ndarray]]
]

# element_type -> kernel (the reference domain is handled by _reference_element)
# The topological dimension K and the number of nodes N_vpe are read from
# get_element_type_properties (single source of truth).
_SHAPE_FUNCTIONS_REGISTRY: Dict[str, _KernelType] = {
    "segment_2": _segment_2_kernel,
    "segment_3": _segment_3_kernel,
    "triangle_3": _triangle_3_kernel,
    "triangle_6": _triangle_6_kernel,
    "quadrangle_4": _quadrangle_4_kernel,
    "quadrangle_8": _quadrangle_8_kernel,
    "quadrangle_9": _quadrangle_9_kernel,
    "tetrahedron_4": _tetrahedron_4_kernel,
    "tetrahedron_10": _tetrahedron_10_kernel,
    "hexahedron_8": _hexahedron_8_kernel,
    "hexahedron_20": _hexahedron_20_kernel,
}

# Consistency checks at import time (not stripped by ``python -O`` unlike an assert)
if set(_SHAPE_FUNCTIONS_REGISTRY) != set(list_element_types()):
    raise RuntimeError(
        "[INTERNAL] The keys of _SHAPE_FUNCTIONS_REGISTRY must match the supported "
        "element types (list_element_types). "
        f"Got {sorted(_SHAPE_FUNCTIONS_REGISTRY)} and {sorted(list_element_types())}."
    )
for _element_type, _kernel in _SHAPE_FUNCTIONS_REGISTRY.items():
    _properties = get_element_type_properties(_element_type)
    _K, _N_vpe = _properties["expected_K"], _properties["expected_N_vpe"]
    _N, _dN = _kernel(numpy.zeros((1, _K), dtype=numpy.float64), True)
    if _N.shape != (1, _N_vpe) or _dN.shape != (1, _N_vpe, _K):
        raise RuntimeError(
            f"[INTERNAL] Inconsistent shape functions kernel for '{_element_type}': "
            f"got N shape {_N.shape} and dN shape {_dN.shape}, "
            f"expected (1, {_N_vpe}) and (1, {_N_vpe}, {_K})."
        )
del _element_type, _kernel, _properties, _K, _N_vpe, _N, _dN


def _evaluate_shape_functions(
    natural_coordinates: ArrayLike,
    element_type: str,
    return_derivatives: bool,
    default: Optional[Real],
    tolerance: Real,
) -> Union[numpy.ndarray, Tuple[numpy.ndarray, numpy.ndarray]]:
    r"""
    Generic evaluation of the shape functions of a registered element type.

    .. important::

        Internal use only. ``element_type`` is assumed to be a valid key of
        ``_SHAPE_FUNCTIONS_REGISTRY``.

    The evaluation is performed in three steps:

    1. Validation of the inputs.
    2. Evaluation of the element kernel at all the points (vectorized).
    3. If ``default`` is not None, the shape functions (and derivatives) of the
       points outside the reference domain (enlarged by ``tolerance``) are
       overwritten by ``default``.

    Parameters
    ----------
    natural_coordinates: ArrayLike
        Natural coordinates with shape :math:`(N_{p}, K)` (or :math:`(N_{p},)` for
        :math:`K=1`).

    element_type: str
        Registered element type.

    return_derivatives: bool
        If True, the derivatives with respect to the natural coordinates are returned.

    default: Optional[Real]
        Value assigned to the points outside the reference domain, or None to
        disable the masking.

    tolerance: Real
        Non-negative tolerance enlarging the reference domain.


    Returns
    -------
    shape_functions: numpy.ndarray
        Shape functions with shape :math:`(N_{p}, N_{vpe})`.

    shape_function_derivatives: numpy.ndarray, optional
        Derivatives with shape :math:`(N_{p}, N_{vpe}, K)`, only if
        ``return_derivatives`` is True.

    """
    kernel = _SHAPE_FUNCTIONS_REGISTRY[element_type]
    topological_dimension = get_element_type_properties(element_type)["expected_K"]

    # Input validation and conversion
    return_derivatives = _validate_bool(return_derivatives, "return_derivatives")
    default = _validate_real(default, "default", allow_none=True)
    tolerance = _validate_real(tolerance, "tolerance", non_negative=True, finite=True)
    natural_coordinates = _validate_natural_coordinates(
        natural_coordinates, topological_dimension
    )

    if default is None:
        # No masking: the polynomials are evaluated (extrapolated) everywhere
        shape_functions, derivatives = kernel(natural_coordinates, return_derivatives)
    else:
        shape_functions, derivatives, inside_mask = _shape_functions_impl(
            natural_coordinates, element_type, return_derivatives, tolerance
        )
        shape_functions[~inside_mask] = default
        if derivatives is not None:
            derivatives[~inside_mask] = default

    if return_derivatives:
        return shape_functions, derivatives
    return shape_functions


def _shape_functions_impl(
    natural_coordinates: numpy.ndarray,
    element_type: str,
    return_derivatives: bool,
    tolerance: float,
) -> Tuple[numpy.ndarray, Optional[numpy.ndarray], numpy.ndarray]:
    r"""
    Evaluate the shape functions of a registered element type without any validation
    nor masking, and return the mask of the points inside the reference element.

    .. important::

        Internal use only. All the inputs are assumed to be validated:
        ``natural_coordinates`` is a ``numpy.float64`` array of shape
        :math:`(N_{p}, K)`, ``element_type`` a registered element type and
        ``tolerance`` a finite non-negative float.

    Used by the public functions of :mod:`pysdic.fem` to avoid validating the same
    inputs several times.


    Returns
    -------
    shape_functions: numpy.ndarray
        Shape functions with shape :math:`(N_{p}, N_{vpe})` (extrapolated outside the
        reference element).

    shape_function_derivatives: Optional[numpy.ndarray]
        Derivatives with shape :math:`(N_{p}, N_{vpe}, K)` if ``return_derivatives``
        is True, None otherwise.

    inside_mask: numpy.ndarray
        Boolean mask with shape :math:`(N_{p},)`, True for the points inside the
        reference element enlarged by ``tolerance`` (False for NaN coordinates).

    """
    kernel = _SHAPE_FUNCTIONS_REGISTRY[element_type]
    # Points outside the domain (inf, overflow, ...) may raise floating point warnings,
    # their values are masked by the callers.
    with numpy.errstate(all="ignore"):
        shape_functions, derivatives = kernel(natural_coordinates, return_derivatives)
    return shape_functions, derivatives, _inside_reference_element(natural_coordinates, element_type, tolerance)


# =============================================================================
# Public functions
# =============================================================================
def compute_shape_functions(
    natural_coordinates: ArrayLike,
    element_type: str,
    *,
    return_derivatives: bool = False,
    default: Optional[Real] = 0.0,
    tolerance: Real = 0.0,
) -> Union[numpy.ndarray, Tuple[numpy.ndarray, numpy.ndarray]]:
    r"""
    Compute the shape functions for a given ``element_type`` at specified
    ``natural_coordinates``.

    .. note::

        - Input ``natural_coordinates`` will be converted to ``numpy.float64``.
        - Output arrays will be ``numpy.float64``.

    Parameters
    ----------
    natural_coordinates: ArrayLike
        Natural coordinates where to evaluate the shape functions. The array must have
        shape :math:`(N_{p}, K)`, where :math:`N_{p}` is the number of points to
        evaluate and :math:`K` is the topological dimension of the element.
        For 1D-elements (:math:`K = 1`), the shape :math:`(N_{p},)` is also accepted.

    element_type: str
        Type of the finite element (case insensitive), see :func:`list_element_types`.
        The shape functions of each type are given in :doc:`element_types`.

    return_derivatives: bool, optional (default: ``False``)
        If True, the function will also return the first derivatives of the shape
        functions with respect to the natural coordinates.

    default: Optional[Real], optional (default: ``0.0``)
        Default value to assign to shape functions (and derivatives) when the input
        natural coordinates are out of the valid range of the specified element type.
        If None, no masking is applied and the shape functions are extrapolated
        outside the element.

    tolerance: Real, optional (default: ``0.0``)
        Non-negative tolerance enlarging the valid range of the element. Useful for
        points located on the boundary of the element up to rounding errors.
        Ignored if ``default`` is None.


    Returns
    -------
    shape_functions: numpy.ndarray
        Shape functions evaluated at the given natural coordinates. The returned array
        has shape :math:`(N_{p}, N_{vpe})`, where each row corresponds to a point and
        each column to a node, and :math:`N_{vpe}` is the number of vertices per element
        for the specified element type.

    shape_function_derivatives: numpy.ndarray
        Only returned if ``return_derivatives`` is True. First derivatives of the
        shape functions with respect to the natural coordinates, with shape
        :math:`(N_{p}, N_{vpe}, K)` such that ``shape_function_derivatives[p, j, k]``
        is :math:`\frac{\partial N_j}{\partial \xi_k}` at point :math:`p`.


    See Also
    --------
    pysdic.fem.get_element_type_properties:
        Properties of an element type (nodes, edges, reference domain, ...).

    pysdic.fem.get_gauss_points:
        Gauss quadrature points of an element type.


    Examples
    --------
    Compute shape functions for a 6-node triangle element for 3 valid points and
    1 invalid point:

    .. code-block:: python
        :linenos:

        import numpy
        from pysdic.fem import compute_shape_functions

        coords = numpy.array([[0.0, 0.0], [0.5, 0.0], [0.0, 0.5], [0.7, 0.5]])
        shape_funcs = compute_shape_functions(coords, element_type='triangle_6')
        print("Shape function values for triangle_6:")
        print(shape_funcs)

    .. code-block:: console

        Shape function values for triangle_6:
        [[ 1. -0. -0.  0.  0.  0.]
         [ 0.  0. -0.  1.  0.  0.]
         [ 0. -0.  0.  0.  0.  1.]
         [ 0.  0.  0.  0.  0.  0.]]

    """
    element_type = _validate_element_type(element_type)

    return _evaluate_shape_functions(
        natural_coordinates, element_type, return_derivatives, default, tolerance
    )