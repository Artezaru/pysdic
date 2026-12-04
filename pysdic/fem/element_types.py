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

# Read-only access to the supported element types and their properties: the only module
# reading _MAPPING_ELEMENT_TYPE_TO_PROPERTIES, the rest of the package uses these accessors.

from __future__ import annotations

from numbers import Integral
from typing import Any, Mapping, Optional, Tuple

from .._validation import _validate_choice, _validate_integer, _validate_str
from ._implemented_element_type import _MAPPING_ELEMENT_TYPE_TO_PROPERTIES


def list_element_types(*, n_topological_dimensions: Optional[Integral] = None) -> Tuple[str, ...]:
    r"""
    List the supported element types.

    Parameters
    ----------
    n_topological_dimensions: Optional[Integral], optional (default: ``None``)
        If given (:math:`K \geq 1`), only the element types of this topological dimension
        :math:`K`: 1 for the segments, 2 for the triangles and quadrangles, 3 for the
        tetrahedra and hexahedra. An empty tuple for a dimension without element type.

    Returns
    -------
    Tuple[str, ...]
        The names of the element types, e.g. ``("segment_2", "segment_3", ...)``.

    Raises
    ------
    TypeError
        If ``n_topological_dimensions`` is not an integer.
    ValueError
        If ``n_topological_dimensions`` is lower than 1.

    Examples
    --------
    .. code-block:: python
        :linenos:

        from pysdic.fem import list_element_types

        print(list_element_types(n_topological_dimensions=2))
        # ('triangle_3', 'triangle_6', 'quadrangle_4', 'quadrangle_8', 'quadrangle_9')

    """
    K = _validate_integer(n_topological_dimensions, "n_topological_dimensions", min_value=1, allow_none=True)
    return tuple(
        name for name, properties in _MAPPING_ELEMENT_TYPE_TO_PROPERTIES.items()
        if K is None or properties["expected_K"] == K
    )


def get_element_type_properties(element_type: str) -> Mapping[str, Any]:
    r"""
    Get the properties of an element type, as a read-only mapping.

    The keys are:

    ============================= ===================================================================
    Key                           Value
    ============================= ===================================================================
    ``expected_N_vpe``            The number of nodes :math:`N_{vpe}`.
    ``expected_K``                The topological dimension :math:`K`.
    ``family``                    ``"segment"``, ``"triangle"``, ``"quadrangle"``,
                                  ``"tetrahedron"`` or ``"hexahedron"``.
    ``order``                     The polynomial order of the geometry (1 linear, 2 quadratic).
    ``reference_domain``          ``"hypercube"`` (:math:`[-1, 1]^K`) or ``"simplex"``
                                  (:math:`\xi_k \geq 0`, :math:`\sum_k \xi_k \leq 1`).
    ``reference_measure``         The length, area or volume of the reference element.
    ``reference_center``          The natural coordinates :math:`(K,)` of the center of the
                                  reference element.
    ``gauss_degree``              The polynomial degree integrated exactly by the Gauss rule of
                                  :func:`get_gauss_points` (in each direction for a hypercube,
                                  in total for a simplex).
    ``nodes_natural_coordinates`` The natural coordinates :math:`(N_{vpe}, K)` of the nodes, in
                                  the order of the connectivity.
    ``corner_nodes``              The local indices of the corner nodes.
    ``edges``                     The local nodes of each edge, ordered along the edge (the middle
                                  node in between for a quadratic edge). For :math:`K = 2`, the
                                  edges follow the boundary counterclockwise in the reference
                                  element.
    ``faces``                     The local nodes of each face (:math:`K \geq 2`): the element
                                  itself for :math:`K = 2`, the boundary faces oriented outward
                                  for :math:`K = 3`. Empty for :math:`K = 1`.
    ``face_types``                The element type of each face.
    ``meshio_cell_type``          The cell type in ``meshio``.
    ``vtk_cell_type``             The cell type in VTK.
    ============================= ===================================================================

    The sequences are tuples (e.g. ``numpy.array(properties["nodes_natural_coordinates"])``
    to get an array).

    Parameters
    ----------
    element_type: str
        The element type (case insensitive), see :func:`list_element_types`.

    Returns
    -------
    Mapping[str, Any]
        The read-only properties of the element type.

    Raises
    ------
    ValueError
        If the element type is not supported.

    Examples
    --------
    .. code-block:: python
        :linenos:

        from pysdic.fem import get_element_type_properties

        properties = get_element_type_properties("triangle_6")
        print(properties["expected_K"], properties["order"])  # 2 2
        print(properties["edges"])  # ((0, 3, 1), (1, 4, 2), (2, 5, 0))

    """
    element_type = _validate_str(element_type, "element_type").lower()
    element_type = _validate_choice(element_type, "element_type", list_element_types())
    return _MAPPING_ELEMENT_TYPE_TO_PROPERTIES[element_type]