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

# =============================================================================
# FEM specific input validation helpers
# =============================================================================
# Internal use only: these helpers are shared by all the modules of pysdic.fem.
# The generic checks (booleans, numbers, arrays, ...) are in pysdic._validation
# and follow the same conventions:
#     - A wrong type raises a ``TypeError``, a wrong value or shape a ``ValueError``
#       and an out-of-range index an ``IndexError``.
#
# Each public function of pysdic.fem validates its inputs exactly once, then calls
# private ``_*_impl`` functions which assume validated inputs (no re-validation along
# a chain of calls).

from __future__ import annotations
from typing import Optional, Tuple
from numbers import Integral
from numpy.typing import ArrayLike

import numpy

from .._validation import (
    _as_integer_array,
    _validate_bool,
    _validate_choice,
    _validate_integer,
    _validate_str,
)
from .element_types import get_element_type_properties, list_element_types


def _validate_element_type(element_type: str) -> str:
    r"""
    Check that ``element_type`` is a supported element type (case insensitive) and
    return it in lower case.

    .. important::

        Internal use only.

    """
    element_type = _validate_str(element_type, "element_type").lower()
    return _validate_choice(
        element_type, "element_type", list_element_types()
    )


def _check_scope(
    feature: str,
    element_type: str,
    n_dimensions: Optional[int] = None,
    *,
    K: Optional[Tuple[int, ...]] = None,
    E: Optional[Tuple[int, ...]] = None,
    same_dimension: bool = False,
) -> str:
    r"""
    Check that an operation is defined for an element type (and a space dimension), and
    return the validated element type.

    .. important::

        Internal use only. Shared by all the operations of the package, so that an operation
        out of its scope always raises the same error.

    An operation is defined for an element type and a dimension :math:`E` of the space if it is
    defined for **all the points of every element**. The checks are:

    - the element type is supported, and its topological dimension :math:`K` is in ``K`` (if
      given);
    - if ``n_dimensions`` is given: :math:`E \geq K` (an element cannot be embedded in a space
      of lower dimension), :math:`E` is in ``E`` (if given), and :math:`E = K` if
      ``same_dimension``.

    Parameters
    ----------
    feature: str
        The name of the operation, written in the errors (its public path, e.g. ``"pysdic.Mesh.cast_rays"``).

    element_type: str
        The element type (case insensitive).

    n_dimensions: Optional[int], optional
        The dimension :math:`E` of the space of the vertices. If None, only the element type is
        checked.

    K: Optional[Tuple[int, ...]], optional
        The topological dimensions for which the operation is defined. By default, all.

    E: Optional[Tuple[int, ...]], optional
        The dimensions of the space for which the operation is defined. By default, all
        (:math:`E \geq K`).

    same_dimension: bool, optional (default: ``False``)
        If True, the operation requires :math:`E = K` (e.g. locating points in the elements).

    Returns
    -------
    str
        The validated element type (lower case).

    Raises
    ------
    ValueError
        If the element type is not supported or the operation is not defined for it.

    """
    element_type = _validate_element_type(element_type)
    element_K = get_element_type_properties(element_type)["expected_K"]

    def allowed(values: Tuple[int, ...]) -> str:
        return f"= {values[0]}" if len(values) == 1 else f"in {{{', '.join(map(str, values))}}}"

    if K is not None and element_K not in K:
        raise ValueError(
            f"'{feature}' is only defined for elements of topological dimension K {allowed(K)}. "
            f"Got element type '{element_type}' with K={element_K}."
        )
    if n_dimensions is None:
        return element_type
    if n_dimensions < element_K:
        raise ValueError(
            f"'{feature}': the elements '{element_type}' (K={element_K}) need a space of dimension "
            f"E >= {element_K}. Got E={n_dimensions}."
        )
    if E is not None and n_dimensions not in E:
        raise ValueError(
            f"'{feature}' is only defined in a space of dimension E {allowed(E)}. Got E={n_dimensions}."
        )
    if same_dimension and n_dimensions != element_K:
        raise ValueError(
            f"'{feature}' is only defined for elements of the dimension of the space (K = E). Got "
            f"element type '{element_type}' with K={element_K} in a space of dimension E={n_dimensions}."
        )
    return element_type


def _validate_n_vertices(
    n_vertices: Optional[Integral], connectivity_array: numpy.ndarray
) -> int:
    r"""
    Validate (or infer if None) the number of vertices :math:`N_{v}` of the mesh.

    .. important::

        Internal use only. ``connectivity_array`` is an integer array.

    The connectivity must not contain negative vertex indices. The inferred value is
    the maximum vertex index in ``connectivity_array`` plus one. A given value must be
    a positive integer greater than the maximum vertex index.

    """
    if connectivity_array.size > 0:
        if int(connectivity_array.min()) < 0:
            raise IndexError(
                "Input 'connectivity_array' contains negative vertex indices. "
                "All the vertex indices must be non-negative."
            )
        max_index = int(connectivity_array.max())
    else:
        max_index = -1

    if n_vertices is None:
        return max_index + 1

    n_vertices = _validate_integer(n_vertices, "n_vertices", min_value=1)
    if n_vertices <= max_index:
        raise ValueError(
            f"Input 'n_vertices' ({n_vertices}) must be greater than the maximum vertex "
            f"index in 'connectivity_array' ({max_index})."
        )
    return n_vertices


def _validate_connectivity(
    connectivity_array: ArrayLike,
    n_vertices: Optional[Integral] = None,
    n_vertices_per_element: Optional[int] = None,
) -> Tuple[numpy.ndarray, int]:
    r"""
    Validate the connectivity of a mesh and the number of vertices :math:`N_{v}`.

    .. important::

        Internal use only.

    The following checks are performed:

    - ``connectivity_array`` is a 2D integer array of shape :math:`(N_{e}, N_{vpe})`,
      with :math:`N_{vpe}` equal to ``n_vertices_per_element`` if given.
    - The vertex indices are non-negative and lower than :math:`N_{v}`
      (see ``_validate_n_vertices``).
    - The vertices of each element are distinct (a repeated vertex would be summed in
      sparse matrices but overwritten in dense ones).


    Parameters
    ----------
    connectivity_array: ArrayLike
        Connectivity with shape :math:`(N_{e}, N_{vpe})`.

    n_vertices: Optional[Integral], optional (default: ``None``)
        Number of vertices :math:`N_{v}`, inferred if None.

    n_vertices_per_element: Optional[int], optional (default: ``None``)
        Expected number of vertices per element (from the element type), not checked
        if None.


    Returns
    -------
    connectivity_array: numpy.ndarray
        Validated connectivity with dtype ``numpy.int64``.

    n_vertices: int
        Validated (or inferred) number of vertices.

    """
    # Integer indices only (floats are not truncated), N_vpe fixed by the element type if given
    connectivity_array = _as_integer_array(
        connectivity_array,
        "connectivity_array",
        shape=(None, n_vertices_per_element),
        shape_hint=f"(N_e, {'N_vpe' if n_vertices_per_element is None else n_vertices_per_element})",
    )
    n_vertices = _validate_n_vertices(n_vertices, connectivity_array)

    if connectivity_array.shape[0] > 0 and connectivity_array.shape[1] > 1:
        sorted_connectivity = numpy.sort(connectivity_array, axis=1)
        repeated = numpy.any(
            sorted_connectivity[:, 1:] == sorted_connectivity[:, :-1], axis=1
        )
        if numpy.any(repeated):
            first = int(numpy.flatnonzero(repeated)[0])
            raise ValueError(
                f"Input 'connectivity_array' contains {int(numpy.count_nonzero(repeated))} "
                f"elements with repeated vertices (e.g. element {first}: "
                f"{connectivity_array[first].tolist()}). The vertices of each element must "
                f"be distinct."
            )
    return connectivity_array, n_vertices


def _valid_points_mask(
    element_indices: numpy.ndarray, allow_unlocated_points: bool
) -> numpy.ndarray:
    r"""
    Return the boolean mask of the points located in an element of the mesh.

    .. important::

        Internal use only.

    The element index ``-1`` marks a point not located in any element of the mesh.

    - If ``allow_unlocated_points`` is False, any negative index raises an
      ``IndexError`` (numpy would otherwise silently use the last elements of the
      mesh).
    - If ``allow_unlocated_points`` is True, the points with element index ``-1`` are
      marked as invalid. Any other negative index raises an ``IndexError``.


    Parameters
    ----------
    element_indices: numpy.ndarray
        Validated element indices with shape :math:`(N_{p},)`.

    allow_unlocated_points: bool
        Whether the element index ``-1`` is accepted to mark unlocated points.


    Returns
    -------
    numpy.ndarray
        Boolean mask with shape :math:`(N_{p},)`, True for the points to process.

    """
    if numpy.any(element_indices < -1):
        raise IndexError(
            "Input 'element_indices' contains negative indices other than -1. "
            "Only -1 can be used to mark points not located in any element."
        )

    unlocated = element_indices == -1
    if not allow_unlocated_points and numpy.any(unlocated):
        raise IndexError(
            f"Input 'element_indices' contains {int(numpy.count_nonzero(unlocated))} "
            "points with element index -1 (not located in any element). "
            "Set 'allow_unlocated_points=True' to treat them as invalid points."
        )
    return ~unlocated


def _validate_element_indices(
    element_indices: ArrayLike, n_elements: int, allow_unlocated_points: bool
) -> Tuple[numpy.ndarray, numpy.ndarray]:
    r"""
    Validate the element indices of the points and return the mask of the located
    points.

    .. important::

        Internal use only.

    The indices must be lower than ``n_elements``. The index ``-1`` is accepted only
    if ``allow_unlocated_points`` is True (see ``_valid_points_mask``).


    Returns
    -------
    element_indices: numpy.ndarray
        Validated element indices with shape :math:`(N_{p},)` and dtype
        ``numpy.int64``.

    located_mask: numpy.ndarray
        Boolean mask with shape :math:`(N_{p},)`, True for the points located in an
        element.

    """
    allow_unlocated_points = _validate_bool(
        allow_unlocated_points, "allow_unlocated_points"
    )
    element_indices = _as_integer_array(
        element_indices, "element_indices", shape=(None,), shape_hint="(N_p,)"
    )
    located_mask = _valid_points_mask(element_indices, allow_unlocated_points)
    if element_indices.size > 0 and int(element_indices.max()) >= n_elements:
        raise IndexError(
            f"Input 'element_indices' contains indices up to "
            f"{int(element_indices.max())}, which is not lower than the number of "
            f"elements ({n_elements})."
        )
    return element_indices, located_mask


def _check_finite_rows(
    array: numpy.ndarray, rows_mask: numpy.ndarray, name: str
) -> None:
    r"""
    Raise a ``ValueError`` if ``array`` contains non-finite values in the rows
    selected by ``rows_mask`` (the other rows are not checked).

    .. important::

        Internal use only. ``array`` has shape :math:`(N_{p}, ...)` and ``rows_mask``
        shape :math:`(N_{p},)`.

    """
    finite = numpy.all(numpy.isfinite(array.reshape(array.shape[0], -1)), axis=1)
    bad = rows_mask & ~finite
    if numpy.any(bad):
        raise ValueError(
            f"Input '{name}' contains non-finite values for "
            f"{int(numpy.count_nonzero(bad))} located points (e.g. point "
            f"{int(numpy.flatnonzero(bad)[0])})."
        )