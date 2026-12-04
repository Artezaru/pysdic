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

from typing import Optional, Union
from numbers import Integral

import numpy

from .._validation import _validate_bool, _validate_choice
from ..fem.element_types import get_element_type_properties
from .mesh import Mesh
from .connectivity import Connectivity
from .point_cloud import PointCloud


# For each diagonal, the vertices (v0, v1, v2, v3) of a quadrangle used by its two triangles
_QUADRANGLE_SPLITS = {
    "first": ((0, 1, 2), (0, 2, 3)),   # diagonal v0 - v2
    "second": ((0, 1, 3), (1, 2, 3)),  # diagonal v1 - v3
}

# Vertices (v0, ..., v7) of a hexahedron used by its six tetrahedra (Kuhn subdivision along the
# diagonal v0 - v6, positive volume). The subdivision is conforming between hexahedra whose local
# numbering is a translation of each other, as in a structured grid.
_HEXAHEDRON_SPLIT = ((0, 1, 2, 6), (0, 1, 6, 5), (0, 3, 6, 2), (0, 3, 7, 6), (0, 4, 5, 6), (0, 4, 6, 7))


# =============================================================================
# Internal helpers
# =============================================================================
def _add_mid_edge_nodes(
    mesh: Mesh,
    linear_type: str,
    quadratic_type: str,
    propagate_vertex_properties: bool,
    propagate_element_properties: bool,
) -> Mesh:
    # Quadratic mesh with one new vertex at the middle of each edge (shared by the elements of the edge).
    # The edges (corner a, middle node, corner b) of the quadratic type give the corners of each edge and
    # the local index of its middle node.
    if not isinstance(mesh, Mesh):
        raise TypeError(f"Input 'mesh' must be a Mesh. Got type {type(mesh)}.")
    if mesh.element_type != linear_type:
        raise ValueError(f"Input 'mesh' must have the element type {linear_type!r}. Got {mesh.element_type!r}.")
    propagate_vertex_properties = _validate_bool(propagate_vertex_properties, "propagate_vertex_properties")
    propagate_element_properties = _validate_bool(propagate_element_properties, "propagate_element_properties")
    N_v, N_e, N_lin = mesh.n_vertices, mesh.n_elements, mesh.n_vertices_per_element
    quadratic_edges = numpy.array(get_element_type_properties(quadratic_type)["edges"])  # (N_c, 3)
    corners, middles = quadratic_edges[:, [0, 2]], quadratic_edges[:, 1]  # (N_c, 2), (N_c,)
    N_quad = get_element_type_properties(quadratic_type)["expected_N_vpe"]
    if N_lin + middles.size != N_quad or numpy.any(corners >= N_lin):
        raise RuntimeError(
            f"[INTERNAL] The nodes of '{quadratic_type}' are not the corners of '{linear_type}' and one "
            f"middle node per edge."
        )

    # Edges of the elements (N_e, N_c, 2) and unique edges (N_m, 2), sorted by their vertices
    element_edges = mesh.elements[:, corners]
    edges, edge_indices = numpy.unique(
        numpy.sort(element_edges.reshape((-1, 2)), axis=1), axis=0, return_inverse=True
    )
    elements = numpy.empty((N_e, N_quad), dtype=numpy.int64)
    elements[:, :N_lin] = mesh.elements
    elements[:, middles] = N_v + edge_indices.reshape((N_e, -1))

    # Mid-edge vertices at the middle of the straight edges, with the mean of the vertex properties
    coordinates = numpy.concatenate((mesh.coordinates, mesh.coordinates[edges].mean(axis=1)), axis=0)
    vertex_properties = {}
    if propagate_vertex_properties:
        for key, values in mesh.vertices.properties.items():
            values = numpy.asarray(values)
            if not numpy.issubdtype(values.dtype, numpy.floating):
                raise ValueError(
                    f"The vertex property {key!r} (dtype {values.dtype}) cannot be propagated: the "
                    "values at the new mid-edge vertices are interpolated (mean of the two vertices of "
                    "the edge), which requires a floating point property. Convert it to float, remove "
                    "it, or use propagate_vertex_properties=False."
                )
            vertex_properties[key] = numpy.concatenate((values, values[edges].mean(axis=1)), axis=0)

    # Element properties copied (same elements)
    element_properties = {}
    if propagate_element_properties:
        for key, values in mesh.connectivity.properties.items():
            element_properties[key] = numpy.array(values, copy=True)

    # UV map (surface meshes, always converted): interpolated at the mid-edge nodes in each element (the
    # seams are respected)
    uvmap = None
    if mesh._uvmap is not None:
        uv = mesh._uvmap.reshape((N_e, N_lin, 2))  # (u, v) of the corners
        quadratic_uv = numpy.empty((N_e, N_quad, 2), dtype=numpy.float64)
        quadratic_uv[:, :N_lin] = uv
        quadratic_uv[:, middles] = uv[:, corners].mean(axis=2)
        uvmap = quadratic_uv.reshape((N_e, -1))

    vertices = PointCloud(coordinates, n_dimensions=mesh.n_dimensions, properties=vertex_properties)
    connectivity = Connectivity(elements, properties=element_properties, element_type=quadratic_type)
    return Mesh._from_owned(vertices, connectivity, uvmap)


def quadrangle_4_to_triangle_3(
    mesh: Mesh,
    diagonal: str = "first",
    *,
    seed: Optional[Union[Integral, numpy.random.Generator]] = None,
    propagate_vertex_properties: bool = True,
    propagate_element_properties: bool = True,
) -> Mesh:
    r"""
    Convert a ``quadrangle_4`` mesh to a ``triangle_3`` mesh by splitting each
    quadrangle into two triangles.

    The quadrangle :math:`q` with vertices :math:`(v_0, v_1, v_2, v_3)` gives the
    triangles :math:`2q` and :math:`2q + 1`, along one of its diagonals:

    - ``"first"``: diagonal :math:`v_0 - v_2`, triangles :math:`(v_0, v_1, v_2)` and
      :math:`(v_0, v_2, v_3)`.
    - ``"second"``: diagonal :math:`v_1 - v_3`, triangles :math:`(v_0, v_1, v_3)` and
      :math:`(v_1, v_2, v_3)`.
    - ``"alternate"``: ``"first"`` for the even quadrangles and ``"second"`` for the odd
      ones.
    - ``"random"``: a random diagonal for each quadrangle (see ``seed``).

    The triangles keep the orientation of the quadrangles. The vertices are unchanged
    (same order). The UV map of the mesh, if set, is always split with the quadrangles.

    Parameters
    ----------
    mesh: :class:`pysdic.Mesh`
        A mesh with element type ``"quadrangle_4"``.

    diagonal: str, optional (default: ``"first"``)
        The diagonal used to split the quadrangles: ``"first"``, ``"second"``,
        ``"alternate"`` or ``"random"``.

    seed: Optional[Union[Integral, numpy.random.Generator]], optional (default: ``None``)
        The seed (or the random generator) of ``diagonal="random"``, for reproducible
        results. Ignored for the other diagonals.

    propagate_vertex_properties: bool, optional (default: ``True``)
        If True, the vertex properties are copied to the triangle mesh.

    propagate_element_properties: bool, optional (default: ``True``)
        If True, the element properties are copied to both triangles of each
        quadrangle.

    Returns
    -------
    :class:`pysdic.Mesh`
        The ``triangle_3`` mesh, with :math:`2 N_e` elements.

    Examples
    --------
    .. code-block:: python
        :linenos:

        from pysdic import Mesh, quadrangle_4_to_triangle_3

        mesh = Mesh([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]], element_type="quadrangle_4")
        triangle_mesh = quadrangle_4_to_triangle_3(mesh, "second")
        print(triangle_mesh.elements)  # [[0 1 3] [1 2 3]]

    """
    if not isinstance(mesh, Mesh):
        raise TypeError(f"Input 'mesh' must be a Mesh. Got type {type(mesh)}.")
    if mesh.element_type != "quadrangle_4":
        raise ValueError(
            f"Input 'mesh' must have the element type 'quadrangle_4'. Got {mesh.element_type!r}."
        )
    diagonal = _validate_choice(diagonal, "diagonal", ("first", "second", "alternate", "random"))
    propagate_vertex_properties = _validate_bool(propagate_vertex_properties, "propagate_vertex_properties")
    propagate_element_properties = _validate_bool(propagate_element_properties, "propagate_element_properties")
    N_e = mesh.n_elements

    # Diagonal of each quadrangle: True for "first", False for "second"
    if diagonal in ("first", "second"):
        use_first = numpy.full(N_e, diagonal == "first")
    elif diagonal == "alternate":
        use_first = numpy.arange(N_e) % 2 == 0
    elif diagonal == "random":
        if isinstance(seed, bool) or (seed is not None and not isinstance(seed, (Integral, numpy.random.Generator))):
            raise TypeError(
                f"Input 'seed' must be None, an integer or a numpy.random.Generator. Got type {type(seed)}."
            )
        use_first = numpy.random.default_rng(seed).integers(0, 2, size=N_e).astype(bool)
    else:
        raise RuntimeError(f"[INTERNAL] Unknown diagonal {diagonal!r}.")

    # Local indices (0..3) of the vertices of the two triangles of each quadrangle: (N_e, 2, 3)
    local = numpy.where(
        use_first[:, numpy.newaxis, numpy.newaxis],
        numpy.array(_QUADRANGLE_SPLITS["first"]),
        numpy.array(_QUADRANGLE_SPLITS["second"]),
    )
    quadrangles = mesh.connectivity._elements  # (N_e, 4)
    triangles = numpy.take_along_axis(
        quadrangles[:, numpy.newaxis, :], local, axis=2
    ).reshape((2 * N_e, 3))  # Triangles 2q and 2q + 1 of the quadrangle q

    element_properties = {}
    if propagate_element_properties:
        for key, values in mesh.connectivity.properties.items():
            element_properties[key] = numpy.repeat(values, 2, axis=0)

    # UV map (always converted): the (u, v) of the vertices of the two triangles of each quadrangle
    uvmap = None
    if mesh._uvmap is not None:
        uv = mesh._uvmap.reshape((N_e, 4, 2))  # (u_i, v_i) of the 4 vertices
        uv = numpy.take_along_axis(uv[:, numpy.newaxis], local[..., numpy.newaxis], axis=2)
        uvmap = uv.reshape((2 * N_e, 6))

    vertices = mesh.vertices.copy(copy_properties=propagate_vertex_properties)
    connectivity = Connectivity(triangles, properties=element_properties, element_type="triangle_3")
    return Mesh._from_owned(vertices, connectivity, uvmap)


def hexahedron_8_to_tetrahedron_4(
    mesh: Mesh,
    *,
    propagate_vertex_properties: bool = True,
    propagate_element_properties: bool = True,
) -> Mesh:
    r"""
    Convert a ``hexahedron_8`` mesh to a ``tetrahedron_4`` mesh by splitting each
    hexahedron into six tetrahedra.

    The hexahedron :math:`h` with vertices :math:`(v_0, \dots, v_7)` gives the tetrahedra
    :math:`6h` to :math:`6h + 5` around its diagonal :math:`v_0 - v_6` (Kuhn subdivision):
    :math:`(v_0, v_1, v_2, v_6)`, :math:`(v_0, v_1, v_6, v_5)`, :math:`(v_0, v_3, v_6, v_2)`,
    :math:`(v_0, v_3, v_7, v_6)`, :math:`(v_0, v_4, v_5, v_6)` and :math:`(v_0, v_4, v_6, v_7)`.
    The tetrahedra have the orientation of the hexahedra (positive volume for a hexahedron
    with a positive Jacobian). The vertices are unchanged (same order).

    .. important::

        The mesh stays conforming (the faces shared by two hexahedra are split along the
        same diagonal) if the local numbering of the neighboring hexahedra is a translation
        of each other, as in the meshes of :func:`pysdic.create_grid_hexahedron_8_mesh`.

    Parameters
    ----------
    mesh: :class:`pysdic.Mesh`
        A mesh with element type ``"hexahedron_8"``.

    propagate_vertex_properties: bool, optional (default: ``True``)
        If True, the vertex properties are copied to the tetrahedron mesh.

    propagate_element_properties: bool, optional (default: ``True``)
        If True, the element properties are copied to the six tetrahedra of each
        hexahedron.

    Returns
    -------
    :class:`pysdic.Mesh`
        The ``tetrahedron_4`` mesh, with :math:`6 N_e` elements.

    Examples
    --------
    .. code-block:: python
        :linenos:

        from pysdic import create_3d_hexahedron_8_box, hexahedron_8_to_tetrahedron_4

        mesh = create_3d_hexahedron_8_box(x_bounds=(0, 1), y_bounds=(0, 1), z_bounds=(0, 1), n_x=2, n_y=2, n_z=2)
        tetrahedron_mesh = hexahedron_8_to_tetrahedron_4(mesh)
        print(tetrahedron_mesh.n_elements, round(tetrahedron_mesh.compute_elements_volumes().sum(), 6))  # 6 1.0

    """
    if not isinstance(mesh, Mesh):
        raise TypeError(f"Input 'mesh' must be a Mesh. Got type {type(mesh)}.")
    if mesh.element_type != "hexahedron_8":
        raise ValueError(
            f"Input 'mesh' must have the element type 'hexahedron_8'. Got {mesh.element_type!r}."
        )
    propagate_vertex_properties = _validate_bool(propagate_vertex_properties, "propagate_vertex_properties")
    propagate_element_properties = _validate_bool(propagate_element_properties, "propagate_element_properties")
    N_e = mesh.n_elements

    tetrahedra = mesh.connectivity._elements[:, numpy.array(_HEXAHEDRON_SPLIT)].reshape((6 * N_e, 4))
    element_properties = {}
    if propagate_element_properties:
        for key, values in mesh.connectivity.properties.items():
            element_properties[key] = numpy.repeat(values, 6, axis=0)

    vertices = mesh.vertices.copy(copy_properties=propagate_vertex_properties)
    connectivity = Connectivity(tetrahedra, properties=element_properties, element_type="tetrahedron_4")
    return Mesh._from_owned(vertices, connectivity)


def triangle_3_to_triangle_6(
    mesh: Mesh,
    *,
    propagate_vertex_properties: bool = True,
    propagate_element_properties: bool = True,
) -> Mesh:
    r"""
    Convert a ``triangle_3`` mesh to a ``triangle_6`` mesh by adding a vertex at the middle
    of each edge.

    The triangle :math:`(v_0, v_1, v_2)` gives the element
    :math:`(v_0, v_1, v_2, m_{01}, m_{12}, m_{20})`, where :math:`m_{ab}` is the mid-edge
    vertex of the edge :math:`v_a - v_b`. A mid-edge vertex is shared by the two elements of
    its edge, so the mesh stays conforming.

    The original vertices are unchanged (same order, indices :math:`0` to :math:`N_v - 1`).
    The mid-edge vertices are added after them, one per edge, in the lexicographic order of
    the (sorted) indices of the vertices of their edge. They are at the middle of the
    straight edges: the geometry of the mesh is unchanged, curved edges can be obtained by
    moving them afterwards. The UV map of the mesh, if set, is always interpolated at the
    mid-edge vertices in each element, so the seams of the UV map are respected.

    .. warning::

        With ``propagate_vertex_properties=True``, all the vertex properties must be
        floating point properties: their values at the mid-edge vertices are interpolated.
        An integer or boolean property (labels, masks, ...) raises a ``ValueError``:
        convert it to float, remove it, or use ``propagate_vertex_properties=False``.

    Parameters
    ----------
    mesh: :class:`pysdic.Mesh`
        A mesh with element type ``"triangle_3"``.

    propagate_vertex_properties: bool, optional (default: ``True``)
        If True, the vertex properties are copied to the original vertices and interpolated
        (mean of the two vertices of the edge) at the mid-edge vertices (see the warning
        above).

    propagate_element_properties: bool, optional (default: ``True``)
        If True, the element properties are copied (same elements).

    Returns
    -------
    :class:`pysdic.Mesh`
        The ``triangle_6`` mesh, with the same :math:`N_e` elements and
        :math:`N_v + N_{edges}` vertices.

    Raises
    ------
    TypeError
        If ``mesh`` is not a :class:`pysdic.Mesh`.

    ValueError
        If the element type is not ``"triangle_3"``, or if a vertex property to propagate is
        not a floating point property.

    Examples
    --------
    .. code-block:: python
        :linenos:

        from pysdic import Mesh, triangle_3_to_triangle_6

        mesh = Mesh([[0, 0], [1, 0], [0, 1], [1, 1]], [[0, 1, 2], [1, 3, 2]], element_type="triangle_3")
        quadratic_mesh = triangle_3_to_triangle_6(mesh)
        print(quadratic_mesh.n_vertices)  # 9: 4 corners and 5 edges
        print(quadratic_mesh.elements)  # [[0 1 2 4 6 5] [1 3 2 7 8 6]]

    """
    return _add_mid_edge_nodes(
        mesh, "triangle_3", "triangle_6", propagate_vertex_properties, propagate_element_properties
    )


def quadrangle_4_to_quadrangle_8(
    mesh: Mesh,
    *,
    propagate_vertex_properties: bool = True,
    propagate_element_properties: bool = True,
) -> Mesh:
    r"""
    Convert a ``quadrangle_4`` mesh to a ``quadrangle_8`` mesh by adding a vertex at the
    middle of each edge.

    The quadrangle :math:`(v_0, v_1, v_2, v_3)` gives the element
    :math:`(v_0, v_1, v_2, v_3, m_{01}, m_{12}, m_{23}, m_{30})`, where :math:`m_{ab}` is the
    mid-edge vertex of the edge :math:`v_a - v_b`. A mid-edge vertex is shared by the two
    elements of its edge, so the mesh stays conforming.

    The original vertices are unchanged (same order, indices :math:`0` to :math:`N_v - 1`).
    The mid-edge vertices are added after them, one per edge, in the lexicographic order of
    the (sorted) indices of the vertices of their edge. They are at the middle of the
    straight edges: the geometry of the mesh is unchanged, curved edges can be obtained by
    moving them afterwards. The UV map of the mesh, if set, is always interpolated at the
    mid-edge vertices in each element, so the seams of the UV map are respected.

    .. warning::

        With ``propagate_vertex_properties=True``, all the vertex properties must be
        floating point properties: their values at the mid-edge vertices are interpolated.
        An integer or boolean property (labels, masks, ...) raises a ``ValueError``:
        convert it to float, remove it, or use ``propagate_vertex_properties=False``.

    Parameters
    ----------
    mesh: :class:`pysdic.Mesh`
        A mesh with element type ``"quadrangle_4"``.

    propagate_vertex_properties: bool, optional (default: ``True``)
        If True, the vertex properties are copied to the original vertices and interpolated
        (mean of the two vertices of the edge) at the mid-edge vertices (see the warning
        above).

    propagate_element_properties: bool, optional (default: ``True``)
        If True, the element properties are copied (same elements).

    Returns
    -------
    :class:`pysdic.Mesh`
        The ``quadrangle_8`` mesh, with the same :math:`N_e` elements and
        :math:`N_v + N_{edges}` vertices.

    Raises
    ------
    TypeError
        If ``mesh`` is not a :class:`pysdic.Mesh`.

    ValueError
        If the element type is not ``"quadrangle_4"``, or if a vertex property to propagate
        is not a floating point property.

    Examples
    --------
    .. code-block:: python
        :linenos:

        from pysdic import Mesh, quadrangle_4_to_quadrangle_8

        mesh = Mesh([[0, 0], [1, 0], [1, 1], [0, 1]], [[0, 1, 2, 3]], element_type="quadrangle_4")
        quadratic_mesh = quadrangle_4_to_quadrangle_8(mesh)
        print(quadratic_mesh.elements)  # [[0 1 2 3 4 6 7 5]]

    """
    return _add_mid_edge_nodes(
        mesh, "quadrangle_4", "quadrangle_8", propagate_vertex_properties, propagate_element_properties
    )


def tetrahedron_4_to_tetrahedron_10(
    mesh: Mesh,
    *,
    propagate_vertex_properties: bool = True,
    propagate_element_properties: bool = True,
) -> Mesh:
    r"""
    Convert a ``tetrahedron_4`` mesh to a ``tetrahedron_10`` mesh by adding a vertex at the
    middle of each edge.

    The tetrahedron :math:`(v_0, v_1, v_2, v_3)` gives the element
    :math:`(v_0, v_1, v_2, v_3, m_{01}, m_{12}, m_{20}, m_{03}, m_{13}, m_{23})`, where
    :math:`m_{ab}` is the mid-edge vertex of the edge :math:`v_a - v_b` (VTK order). The
    mid-edge vertices are added as in :func:`pysdic.triangle_3_to_triangle_6` (shared by the
    elements of their edge, at the middle of the straight edges, after the original
    vertices).

    .. warning::

        With ``propagate_vertex_properties=True``, all the vertex properties must be
        floating point properties (see :func:`pysdic.triangle_3_to_triangle_6`).

    Parameters
    ----------
    mesh: :class:`pysdic.Mesh`
        A mesh with element type ``"tetrahedron_4"``.

    propagate_vertex_properties: bool, optional (default: ``True``)
        If True, the vertex properties are copied to the original vertices and interpolated
        (mean of the two vertices of the edge) at the mid-edge vertices.

    propagate_element_properties: bool, optional (default: ``True``)
        If True, the element properties are copied (same elements).

    Returns
    -------
    :class:`pysdic.Mesh`
        The ``tetrahedron_10`` mesh, with the same :math:`N_e` elements and
        :math:`N_v + N_{edges}` vertices.

    Examples
    --------
    .. code-block:: python
        :linenos:

        from pysdic import Mesh, tetrahedron_4_to_tetrahedron_10

        mesh = Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 1, 2, 3]], element_type="tetrahedron_4")
        quadratic_mesh = tetrahedron_4_to_tetrahedron_10(mesh)
        print(quadratic_mesh.n_vertices)  # 10: 4 corners and 6 edges

    """
    return _add_mid_edge_nodes(
        mesh, "tetrahedron_4", "tetrahedron_10", propagate_vertex_properties, propagate_element_properties
    )


def hexahedron_8_to_hexahedron_20(
    mesh: Mesh,
    *,
    propagate_vertex_properties: bool = True,
    propagate_element_properties: bool = True,
) -> Mesh:
    r"""
    Convert a ``hexahedron_8`` mesh to a serendipity ``hexahedron_20`` mesh by adding a
    vertex at the middle of each edge.

    The hexahedron :math:`(v_0, \dots, v_7)` gives the element with the 8 corners followed by
    the 12 mid-edge vertices of the edges :math:`v_0 - v_1`, :math:`v_1 - v_2`,
    :math:`v_2 - v_3`, :math:`v_3 - v_0` (bottom face), :math:`v_4 - v_5`, :math:`v_5 - v_6`,
    :math:`v_6 - v_7`, :math:`v_7 - v_4` (top face), :math:`v_0 - v_4`, :math:`v_1 - v_5`,
    :math:`v_2 - v_6` and :math:`v_3 - v_7` (VTK order). The mid-edge vertices are added as in
    :func:`pysdic.quadrangle_4_to_quadrangle_8` (shared by the elements of their edge, at the
    middle of the straight edges, after the original vertices).

    .. warning::

        With ``propagate_vertex_properties=True``, all the vertex properties must be
        floating point properties (see :func:`pysdic.quadrangle_4_to_quadrangle_8`).

    Parameters
    ----------
    mesh: :class:`pysdic.Mesh`
        A mesh with element type ``"hexahedron_8"``.

    propagate_vertex_properties: bool, optional (default: ``True``)
        If True, the vertex properties are copied to the original vertices and interpolated
        (mean of the two vertices of the edge) at the mid-edge vertices.

    propagate_element_properties: bool, optional (default: ``True``)
        If True, the element properties are copied (same elements).

    Returns
    -------
    :class:`pysdic.Mesh`
        The ``hexahedron_20`` mesh, with the same :math:`N_e` elements and
        :math:`N_v + N_{edges}` vertices.

    Examples
    --------
    .. code-block:: python
        :linenos:

        from pysdic import create_3d_hexahedron_8_box, hexahedron_8_to_hexahedron_20

        mesh = create_3d_hexahedron_8_box(x_bounds=(0, 1), y_bounds=(0, 1), z_bounds=(0, 1), n_x=2, n_y=2, n_z=2)
        quadratic_mesh = hexahedron_8_to_hexahedron_20(mesh)
        print(quadratic_mesh.n_vertices)  # 20: 8 corners and 12 edges

    """
    return _add_mid_edge_nodes(
        mesh, "hexahedron_8", "hexahedron_20", propagate_vertex_properties, propagate_element_properties
    )