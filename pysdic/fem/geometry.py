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

r"""
Geometric and mechanical quantities of the elements of a mesh: centers, lengths
(:math:`K = 1`), areas (:math:`K = 2`) and volumes (:math:`K = 3`) of the elements, normals of
3D surfaces, and strains.

All the quantities are computed from the Jacobian matrices
:math:`J = \frac{\partial X}{\partial \Xi}` of the elements (see
:func:`pysdic.fem.compute_jacobian_matrix`), so the same functions work for every element type
of their scope (linear or quadratic).
"""

from numbers import Real
from typing import Optional, Tuple
from numpy.typing import ArrayLike

import numpy

from .._validation import _as_array
from .element_types import get_element_type_properties
from ._validation import _check_scope, _validate_connectivity
from .gauss_points import get_gauss_points
from .operations import (
    compute_jacobian_matrix,
    compute_property_derivative,
    compute_property_interpolation,
)


# =============================================================================
# Internal helpers
# =============================================================================
def _validate_mesh_inputs(
    feature: str,
    vertices_coordinates: ArrayLike,
    connectivity_array: ArrayLike,
    element_type: str,
    *,
    K: Optional[Tuple[int, ...]] = None,
    E: Optional[Tuple[int, ...]] = None,
) -> Tuple[numpy.ndarray, numpy.ndarray, str]:
    # Validate the vertices (N_v, E), the connectivity (N_e, N_vpe) and the element type, and
    # check that 'feature' is defined for them (see _check_scope: E >= K always)
    vertices_coordinates = _as_array(
        vertices_coordinates, "vertices_coordinates", numpy.float64,
        shape=(None, None), shape_hint="(N_v, E)", finite=False,
    )
    element_type = _check_scope(feature, element_type, vertices_coordinates.shape[1], K=K, E=E)
    connectivity_array, _ = _validate_connectivity(
        connectivity_array,
        vertices_coordinates.shape[0] or None,
        get_element_type_properties(element_type)["expected_N_vpe"],
    )
    return vertices_coordinates, connectivity_array, element_type


def _normalize(vectors: numpy.ndarray) -> numpy.ndarray:
    # Normalize vectors (N, 3): a zero (or non-finite) vector gives NaN
    norms = numpy.linalg.norm(vectors, axis=1, keepdims=True)
    with numpy.errstate(invalid="ignore", divide="ignore"):
        unit = vectors / norms
    unit[~(norms[:, 0] > 0)] = numpy.nan
    return unit


def _elements_centers(element_type: str, n_elements: int) -> Tuple[numpy.ndarray, numpy.ndarray]:
    # Natural coordinates (N_e, K) of the center of the reference element, for each element
    center = numpy.asarray(get_element_type_properties(element_type)["reference_center"])
    return numpy.tile(center, (n_elements, 1)), numpy.arange(n_elements)


def _elements_measures(
    vertices_coordinates: numpy.ndarray, connectivity_array: numpy.ndarray, element_type: str
) -> numpy.ndarray:
    # Measure (length, area or volume) of each element (validated inputs, K <= E):
    # sum over the Gauss points of w_g sqrt(det(J^T J)), with J the (E, K) Jacobian
    N_e = connectivity_array.shape[0]
    gauss_points, gauss_weights = get_gauss_points(element_type, return_weights=True)
    G = gauss_points.shape[0]
    if N_e == 0:
        return numpy.empty(0)
    jacobians = compute_jacobian_matrix(
        vertices_coordinates,
        connectivity_array,
        element_type,
        numpy.tile(gauss_points, (N_e, 1)),
        numpy.repeat(numpy.arange(N_e), G),
    )  # (N_e * G, E, K)
    metric = numpy.einsum("pek,pel->pkl", jacobians, jacobians)  # J^T J, (N_e * G, K, K)
    measures = numpy.sqrt(numpy.clip(numpy.linalg.det(metric), 0.0, None))  # Rounding errors < 0
    return (measures.reshape(N_e, G) * gauss_weights).sum(axis=1)


# =============================================================================
# Centers
# =============================================================================
def compute_elements_centers(
    vertices_coordinates: ArrayLike,
    connectivity_array: ArrayLike,
    element_type: str,
) -> numpy.ndarray:
    r"""
    Compute the center of each element of a mesh.

    The center of an element is the image :math:`X(\Xi_c)` of the center :math:`\Xi_c` of
    the reference element (``reference_center``, see
    :func:`pysdic.fem.get_element_type_properties`), e.g. :math:`(\frac{1}{3}, \frac{1}{3})`
    for the triangles and :math:`(0, 0)` for the quadrangles. For the linear elements, it is
    the mean of the vertices of the element.

    Any element type, in a space of any dimension :math:`E \geq K`.

    .. note::

        - Input ``vertices_coordinates`` will be converted to ``numpy.float64``.
        - Input ``connectivity_array`` will be converted to ``numpy.int64``.

    Parameters
    ----------
    vertices_coordinates: ArrayLike
        An array of shape :math:`(N_v, E)` with the coordinates of the vertices.

    connectivity_array: ArrayLike
        An array of shape :math:`(N_e, N_{vpe})` with the vertex indices of each
        element.

    element_type: str
        The type of the elements (case insensitive).

    Returns
    -------
    centers: numpy.ndarray
        An array of shape :math:`(N_e, E)` with the center of each element.

    Examples
    --------
    .. code-block:: python
        :linenos:

        import numpy
        from pysdic.fem import compute_elements_centers

        vertices_coordinates = numpy.array([[0, 0, 0], [3, 0, 0], [0, 3, 0], [3, 3, 3]])
        connectivity_array = numpy.array([[0, 1, 2], [1, 3, 2]])

        centers = compute_elements_centers(vertices_coordinates, connectivity_array, "triangle_3")
        print(centers)

    .. code-block:: console

        [[1. 1. 0.]
         [2. 2. 1.]]

    """
    vertices_coordinates, connectivity_array, element_type = _validate_mesh_inputs(
        "pysdic.fem.compute_elements_centers", vertices_coordinates, connectivity_array, element_type
    )
    natural_coordinates, element_indices = _elements_centers(element_type, connectivity_array.shape[0])
    return compute_property_interpolation(
        vertices_coordinates, connectivity_array, element_type, natural_coordinates, element_indices
    )


# =============================================================================
# Lengths, areas and volumes
# =============================================================================
def compute_elements_lengths(
    vertices_coordinates: ArrayLike,
    connectivity_array: ArrayLike,
    element_type: str,
) -> numpy.ndarray:
    r"""
    Compute the length of each line element (:math:`K = 1`) of a mesh, in a space of any
    dimension :math:`E \geq 1`.

    The length is integrated with the Gauss points :math:`\Xi_g` and weights :math:`w_g` of the
    element type (see :func:`pysdic.fem.get_gauss_points`):

    .. math::

        L = \int_{\hat{\Omega}} \sqrt{\det(J^T J)} \, d\Xi
          \approx \sum_{g} w_g \sqrt{\det(J(\Xi_g)^T J(\Xi_g))}

    where :math:`J` is the Jacobian matrix of shape :math:`(E, 1)` of the
    element (:math:`\sqrt{\det(J^T J)} = \| \frac{\partial X}{\partial \xi} \|`).
    The length is exact for the elements with a constant Jacobian
    (``segment_2``) and approximated by the
    quadrature otherwise.

    .. note::

        - Input ``vertices_coordinates`` will be converted to ``numpy.float64``.
        - Input ``connectivity_array`` will be converted to ``numpy.int64``.

    Parameters
    ----------
    vertices_coordinates: ArrayLike
        An array of shape :math:`(N_v, E)` with the coordinates of the vertices.

    connectivity_array: ArrayLike
        An array of shape :math:`(N_e, N_{vpe})` with the vertex indices of each
        element.

    element_type: str
        The type of the elements (case insensitive), a line element type (:math:`K = 1`).

    Returns
    -------
    lengths: numpy.ndarray
        An array of shape :math:`(N_e,)` with the length of each element (NaN for the
        elements with non-finite vertices).

    Raises
    ------
    ValueError
        If the elements are not line elements, or an input has a wrong shape or value.

    Examples
    --------
    .. code-block:: python
        :linenos:

        import numpy
        from pysdic.fem import compute_elements_lengths

        vertices_coordinates = numpy.array([[0, 0, 0], [3, 4, 0], [3, 4, 12]])
        connectivity_array = numpy.array([[0, 1], [1, 2]])

        lengths = compute_elements_lengths(vertices_coordinates, connectivity_array, "segment_2")
        print(lengths)

    .. code-block:: console

        [ 5. 12.]

    """
    vertices_coordinates, connectivity_array, element_type = _validate_mesh_inputs(
        "pysdic.fem.compute_elements_lengths", vertices_coordinates, connectivity_array, element_type, K=(1,)
    )
    return _elements_measures(vertices_coordinates, connectivity_array, element_type)


def compute_elements_areas(
    vertices_coordinates: ArrayLike,
    connectivity_array: ArrayLike,
    element_type: str,
) -> numpy.ndarray:
    r"""
    Compute the area of each surface element (:math:`K = 2`) of a mesh, in a space of any
    dimension :math:`E \geq 2`.

    The area is integrated with the Gauss points :math:`\Xi_g` and weights :math:`w_g` of the
    element type (see :func:`pysdic.fem.get_gauss_points`):

    .. math::

        A = \int_{\hat{\Omega}} \sqrt{\det(J^T J)} \, d\Xi
          \approx \sum_{g} w_g \sqrt{\det(J(\Xi_g)^T J(\Xi_g))}

    where :math:`J` is the Jacobian matrix of shape :math:`(E, 2)` of the
    element (for :math:`E = 2`, :math:`\sqrt{\det(J^T J)} = |\det J|`).
    The area is exact for the elements with a constant Jacobian
    (``triangle_3``, parallelogram ``quadrangle_4``) and approximated by the
    quadrature otherwise.

    .. note::

        - Input ``vertices_coordinates`` will be converted to ``numpy.float64``.
        - Input ``connectivity_array`` will be converted to ``numpy.int64``.

    Parameters
    ----------
    vertices_coordinates: ArrayLike
        An array of shape :math:`(N_v, E)` with the coordinates of the vertices
        (:math:`E \geq 2`).

    connectivity_array: ArrayLike
        An array of shape :math:`(N_e, N_{vpe})` with the vertex indices of each
        element.

    element_type: str
        The type of the elements (case insensitive), a surface element type (:math:`K = 2`).

    Returns
    -------
    areas: numpy.ndarray
        An array of shape :math:`(N_e,)` with the area of each element (NaN for the
        elements with non-finite vertices).

    Raises
    ------
    ValueError
        If the elements are not surface elements, or an input has a wrong shape or value.

    Examples
    --------
    .. code-block:: python
        :linenos:

        import numpy
        from pysdic.fem import compute_elements_areas

        vertices_coordinates = numpy.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        connectivity_array = numpy.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])

        areas = compute_elements_areas(vertices_coordinates, connectivity_array, "triangle_3")
        print(areas)

    .. code-block:: console

        [0.5       0.5       0.5       0.8660254]

    """
    vertices_coordinates, connectivity_array, element_type = _validate_mesh_inputs(
        "pysdic.fem.compute_elements_areas", vertices_coordinates, connectivity_array, element_type, K=(2,)
    )
    return _elements_measures(vertices_coordinates, connectivity_array, element_type)


def compute_elements_volumes(
    vertices_coordinates: ArrayLike,
    connectivity_array: ArrayLike,
    element_type: str,
) -> numpy.ndarray:
    r"""
    Compute the volume of each volume element (:math:`K = 3`) of a mesh, in a space of
    dimension :math:`E \geq 3`.

    The volume is integrated with the Gauss points :math:`\Xi_g` and weights :math:`w_g` of the
    element type (see :func:`pysdic.fem.get_gauss_points`):

    .. math::

        V = \int_{\hat{\Omega}} \sqrt{\det(J^T J)} \, d\Xi
          \approx \sum_{g} w_g \sqrt{\det(J(\Xi_g)^T J(\Xi_g))}

    where :math:`J` is the Jacobian matrix of shape :math:`(E, 3)` of the
    element (for :math:`E = 3`, :math:`\sqrt{\det(J^T J)} = |\det J|`).
    The volume is exact for the elements with a constant Jacobian
    (``tetrahedron_4``, parallelepiped ``hexahedron_8``) and approximated by the
    quadrature otherwise.

    The volume is always positive (an inverted element has a positive volume too).

    .. note::

        - Input ``vertices_coordinates`` will be converted to ``numpy.float64``.
        - Input ``connectivity_array`` will be converted to ``numpy.int64``.

    Parameters
    ----------
    vertices_coordinates: ArrayLike
        An array of shape :math:`(N_v, E)` with the coordinates of the vertices
        (:math:`E \geq 3`).

    connectivity_array: ArrayLike
        An array of shape :math:`(N_e, N_{vpe})` with the vertex indices of each
        element.

    element_type: str
        The type of the elements (case insensitive), a volume element type (:math:`K = 3`).

    Returns
    -------
    volumes: numpy.ndarray
        An array of shape :math:`(N_e,)` with the volume of each element (NaN for the
        elements with non-finite vertices).

    Raises
    ------
    ValueError
        If the elements are not volume elements, or an input has a wrong shape or value.

    Examples
    --------
    .. code-block:: python
        :linenos:

        import numpy
        from pysdic.fem import compute_elements_volumes

        vertices_coordinates = numpy.array([[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 1]])
        connectivity_array = numpy.array([[0, 1, 2, 3]])

        volumes = compute_elements_volumes(vertices_coordinates, connectivity_array, "tetrahedron_4")
        print(volumes)

    .. code-block:: console

        [1.]

    """
    vertices_coordinates, connectivity_array, element_type = _validate_mesh_inputs(
        "pysdic.fem.compute_elements_volumes", vertices_coordinates, connectivity_array, element_type, K=(3,)
    )
    return _elements_measures(vertices_coordinates, connectivity_array, element_type)


# =============================================================================
# Normals
# =============================================================================
def compute_integration_points_normals(
    vertices_coordinates: ArrayLike,
    connectivity_array: ArrayLike,
    element_type: str,
    natural_coordinates: ArrayLike,
    element_indices: ArrayLike,
    *,
    allow_unlocated_points: bool = False,
    tolerance: Real = 0.0,
) -> numpy.ndarray:
    r"""
    Compute the unit normal of a 3D surface mesh (:math:`K = 2`, :math:`E = 3`) at
    integration points.

    The normal is the normalized cross product of the columns of the Jacobian matrix
    :math:`J = \frac{\partial X}{\partial \Xi}` of the element:

    .. math::

        \vec{n} = \frac{\frac{\partial X}{\partial \xi} \times \frac{\partial X}{\partial \eta}}
                       {\| \frac{\partial X}{\partial \xi} \times \frac{\partial X}{\partial \eta} \|}

    Its orientation follows the order of the vertices in the elements (right-hand rule).

    .. note::

        - Inputs ``vertices_coordinates`` and ``natural_coordinates`` will be converted
          to ``numpy.float64``.
        - Inputs ``connectivity_array`` and ``element_indices`` will be converted to
          ``numpy.int64``.

    Parameters
    ----------
    vertices_coordinates: ArrayLike
        An array of shape :math:`(N_v, 3)` with the coordinates of the vertices.

    connectivity_array: ArrayLike
        An array of shape :math:`(N_e, N_{vpe})` with the vertex indices of each
        element.

    element_type: str
        The type of the elements (case insensitive), a surface element type.

    natural_coordinates: ArrayLike
        An array of shape :math:`(N_p, 2)` with the natural coordinates of the points.

    element_indices: ArrayLike
        An array of shape :math:`(N_p,)` with the element index of each point.

    allow_unlocated_points: bool, optional (default: ``False``)
        If False (default), any negative element index raises an ``IndexError``.
        If True, the element index ``-1`` marks a point not located in any element
        of the mesh, and such a point gets a NaN normal. Other negative indices always
        raise an ``IndexError``.

    tolerance: Real, optional (default: ``0.0``)
        Non-negative tolerance enlarging the reference element when checking whether
        the natural coordinates of a point are inside its element (see
        :func:`pysdic.fem.compute_shape_functions`). A located point outside its
        element (enlarged by ``tolerance``) raises a ``ValueError``.

    Returns
    -------
    normals: numpy.ndarray
        An array of shape :math:`(N_p, 3)` with the unit normals. The normal is NaN for
        the unlocated points and where the element is degenerated
        (:math:`\frac{\partial X}{\partial \xi} \times \frac{\partial X}{\partial \eta} = 0`).

    Raises
    ------
    IndexError
        If an element index is negative (other than ``-1`` with
        ``allow_unlocated_points=True``) or not lower than the number of elements.
    ValueError
        If a located point is outside its element (enlarged by ``tolerance``), or an
        input has a wrong shape or value.

    Examples
    --------
    .. code-block:: python
        :linenos:

        import numpy
        from pysdic.fem import compute_integration_points_normals

        vertices_coordinates = numpy.array([[-1, -1, 0], [1, -1, 0], [1, 1, 1], [-1, 1, 1]])
        connectivity_array = numpy.array([[0, 1, 2, 3]])

        normals = compute_integration_points_normals(
            vertices_coordinates, connectivity_array, "quadrangle_4",
            natural_coordinates=[[0.0, 0.0]], element_indices=[0],
        )
        print(normals)

    .. code-block:: console

        [[ 0.         -0.4472136   0.89442719]]

    """
    vertices_coordinates, connectivity_array, element_type = _validate_mesh_inputs(
        "pysdic.fem.compute_integration_points_normals", vertices_coordinates, connectivity_array, element_type,
        K=(2,), E=(3,),
    )
    jacobians = compute_jacobian_matrix(
        vertices_coordinates,
        connectivity_array,
        element_type,
        natural_coordinates,
        element_indices,
        allow_unlocated_points=allow_unlocated_points,
        tolerance=tolerance,
        default=numpy.nan,
    )  # (N_p, 3, 2)
    return _normalize(numpy.cross(jacobians[:, :, 0], jacobians[:, :, 1]))


def compute_elements_normals(
    vertices_coordinates: ArrayLike,
    connectivity_array: ArrayLike,
    element_type: str,
) -> numpy.ndarray:
    r"""
    Compute the unit normal of each element of a 3D surface mesh (:math:`K = 2`,
    :math:`E = 3`), at the center of the element.

    The center is the center of the reference element (the mean of the Gauss points of
    the element type), and the normal is computed as in
    :func:`pysdic.fem.compute_integration_points_normals`. For flat elements, the normal
    is the same everywhere in the element.

    .. note::

        - Input ``vertices_coordinates`` will be converted to ``numpy.float64``.
        - Input ``connectivity_array`` will be converted to ``numpy.int64``.

    Parameters
    ----------
    vertices_coordinates: ArrayLike
        An array of shape :math:`(N_v, 3)` with the coordinates of the vertices.

    connectivity_array: ArrayLike
        An array of shape :math:`(N_e, N_{vpe})` with the vertex indices of each
        element.

    element_type: str
        The type of the elements (case insensitive), a surface element type.

    Returns
    -------
    normals: numpy.ndarray
        An array of shape :math:`(N_e, 3)` with the unit normal of each element (NaN for
        the degenerated elements).

    Examples
    --------
    .. code-block:: python
        :linenos:

        import numpy
        from pysdic.fem import compute_elements_normals

        vertices_coordinates = numpy.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        connectivity_array = numpy.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])

        normals = compute_elements_normals(vertices_coordinates, connectivity_array, "triangle_3")
        print(normals)

    .. code-block:: console

        [[ 0.          0.          1.        ]
         [ 0.         -1.          0.        ]
         [ 1.          0.          0.        ]
         [ 0.57735027  0.57735027  0.57735027]]

    """
    vertices_coordinates, connectivity_array, element_type = _validate_mesh_inputs(
        "pysdic.fem.compute_elements_normals", vertices_coordinates, connectivity_array, element_type,
        K=(2,), E=(3,),
    )
    natural_coordinates, element_indices = _elements_centers(
        element_type, connectivity_array.shape[0]
    )
    return compute_integration_points_normals(
        vertices_coordinates, connectivity_array, element_type,
        natural_coordinates, element_indices,
    )


def compute_vertices_normals(
    vertices_coordinates: ArrayLike,
    connectivity_array: ArrayLike,
    element_type: str,
) -> numpy.ndarray:
    r"""
    Compute the unit normal at each vertex of a 3D surface mesh (:math:`K = 2`,
    :math:`E = 3`).

    The normal at a vertex is the mean of the normals :math:`\vec{n}_e` of the elements
    using this vertex (see :func:`pysdic.fem.compute_elements_normals`), weighted by
    their areas :math:`A_e` (see :func:`pysdic.fem.compute_elements_areas`):

    .. math::

        \vec{n}_v = \frac{\sum_{e \ni v} A_e \vec{n}_e}{\| \sum_{e \ni v} A_e \vec{n}_e \|}

    The degenerated elements (zero area) are ignored.

    .. note::

        - Input ``vertices_coordinates`` will be converted to ``numpy.float64``.
        - Input ``connectivity_array`` will be converted to ``numpy.int64``.

    Parameters
    ----------
    vertices_coordinates: ArrayLike
        An array of shape :math:`(N_v, 3)` with the coordinates of the vertices.

    connectivity_array: ArrayLike
        An array of shape :math:`(N_e, N_{vpe})` with the vertex indices of each
        element.

    element_type: str
        The type of the elements (case insensitive), a surface element type.

    Returns
    -------
    normals: numpy.ndarray
        An array of shape :math:`(N_v, 3)` with the unit normal at each vertex. The
        normal is NaN for the vertices used by no (valid) element, and where the
        weighted sum vanishes.

    Examples
    --------
    .. code-block:: python
        :linenos:

        import numpy
        from pysdic.fem import compute_vertices_normals

        vertices_coordinates = numpy.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        connectivity_array = numpy.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])

        normals = compute_vertices_normals(vertices_coordinates, connectivity_array, "triangle_3")
        print(normals)

    .. code-block:: console

        [[ 0.57735027 -0.57735027  0.57735027]
         [ 0.4472136   0.          0.89442719]
         [ 0.66666667  0.33333333  0.66666667]
         [ 0.89442719  0.          0.4472136 ]]

    """
    vertices_coordinates, connectivity_array, element_type = _validate_mesh_inputs(
        "pysdic.fem.compute_vertices_normals", vertices_coordinates, connectivity_array, element_type,
        K=(2,), E=(3,),
    )
    N_vpe = connectivity_array.shape[1]
    areas = compute_elements_areas(vertices_coordinates, connectivity_array, element_type)
    normals = compute_elements_normals(vertices_coordinates, connectivity_array, element_type)

    valid = (areas > 0) & numpy.all(numpy.isfinite(normals), axis=1)  # (N_e,)
    weighted_normals = normals[valid] * areas[valid, numpy.newaxis]  # (N_valid, 3)

    sums = numpy.zeros_like(vertices_coordinates)  # (N_v, 3)
    numpy.add.at(
        sums,
        connectivity_array[valid].ravel(),
        numpy.repeat(weighted_normals, N_vpe, axis=0),
    )
    return _normalize(sums)


# =============================================================================
# Strains
# =============================================================================
def compute_strains(
    displacements: ArrayLike,
    vertices_coordinates: ArrayLike,
    connectivity_array: ArrayLike,
    element_type: str,
    natural_coordinates: ArrayLike,
    element_indices: ArrayLike,
    *,
    allow_unlocated_points: bool = False,
    tolerance: Real = 0.0,
    default: Real = numpy.nan,
) -> numpy.ndarray:
    r"""
    Compute the linear strain tensor of a displacement field at integration points.

    .. math::

        \boldsymbol{\varepsilon} = \frac{1}{2} \left( \nabla U + (\nabla U)^T \right)

    where :math:`\nabla U` of shape :math:`(E, E)` is the gradient of the displacements
    with respect to the global coordinates (see
    :func:`pysdic.fem.compute_property_derivative`). For a surface embedded in 3D
    (:math:`K < E`), it is the tangential gradient.

    Any element type, in a space of any dimension :math:`E \geq K`.

    .. note::

        - Inputs ``displacements``, ``vertices_coordinates`` and ``natural_coordinates``
          will be converted to ``numpy.float64``.
        - Inputs ``connectivity_array`` and ``element_indices`` will be converted to
          ``numpy.int64``.

    Parameters
    ----------
    displacements: ArrayLike
        An array of shape :math:`(N_v, E)` with the displacement of each vertex.

    vertices_coordinates: ArrayLike
        An array of shape :math:`(N_v, E)` with the coordinates of the vertices.

    connectivity_array: ArrayLike
        An array of shape :math:`(N_e, N_{vpe})` with the vertex indices of each
        element.

    element_type: str
        The type of the elements (case insensitive).

    natural_coordinates: ArrayLike
        An array of shape :math:`(N_p, K)` with the natural coordinates of the points.

    element_indices: ArrayLike
        An array of shape :math:`(N_p,)` with the element index of each point.

    allow_unlocated_points: bool, optional (default: ``False``)
        If False (default), any negative element index raises an ``IndexError``.
        If True, the element index ``-1`` marks a point not located in any element
        of the mesh, and such a point gets the value ``default``. Other negative indices always
        raise an ``IndexError``.

    tolerance: Real, optional (default: ``0.0``)
        Non-negative tolerance enlarging the reference element when checking whether
        the natural coordinates of a point are inside its element (see
        :func:`pysdic.fem.compute_shape_functions`). A located point outside its
        element (enlarged by ``tolerance``) raises a ``ValueError``.

    default: Real, optional (default: ``numpy.nan``)
        The value of the unlocated points.

    Returns
    -------
    strains: numpy.ndarray
        An array of shape :math:`(N_p, E, E)` with the strain tensor at each point.

    Raises
    ------
    IndexError
        If an element index is negative (other than ``-1`` with
        ``allow_unlocated_points=True``) or not lower than the number of elements.
    ValueError
        If a located point is outside its element (enlarged by ``tolerance``), or an
        input has a wrong shape or value.

    Examples
    --------
    Strains at the centroid of each triangle of a tetrahedron surface.

    .. code-block:: python
        :linenos:

        import numpy
        from pysdic.fem import compute_strains, get_gauss_points

        vertices_coordinates = numpy.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        connectivity_array = numpy.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
        displacements = 0.1 * vertices_coordinates

        natural_coordinates = numpy.repeat(get_gauss_points("triangle_3"), 4, axis=0)
        strains = compute_strains(
            displacements, vertices_coordinates, connectivity_array, "triangle_3",
            natural_coordinates, numpy.arange(4),
        )
        print(numpy.round(strains[0], 6))

    .. code-block:: console

        [[0.1 0.  0. ]
         [0.  0.1 0. ]
         [0.  0.  0. ]]

    """
    _validate_mesh_inputs("pysdic.fem.compute_strains", vertices_coordinates, connectivity_array, element_type)
    gradients = compute_property_derivative(
        displacements,
        vertices_coordinates,
        connectivity_array,
        element_type,
        natural_coordinates,
        element_indices,
        allow_unlocated_points=allow_unlocated_points,
        tolerance=tolerance,
        default=default,
    )  # (N_p, P, E)
    if gradients.shape[1] != gradients.shape[2]:
        raise ValueError(
            f"Input 'displacements' must have shape (N_v, E) with E={gradients.shape[2]} "
            f"the dimension of the vertices. Got {gradients.shape[1]} components."
        )
    return 0.5 * (gradients + numpy.transpose(gradients, (0, 2, 1)))