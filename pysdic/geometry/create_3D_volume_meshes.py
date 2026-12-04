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

from typing import TYPE_CHECKING, Optional, Tuple
from numpy.typing import ArrayLike
from numbers import Integral, Real

import numpy

from .._validation import _as_array, _validate_bool
from .mesh import Mesh
from .mesh_conversion import hexahedron_8_to_tetrahedron_4
from .grid_meshes import _check_angle_span, _grid_axis
from .create_3D_surface_meshes import _local_frame_mesh

if TYPE_CHECKING:
    import py3dframe


# =============================================================================
# Internal helpers
# =============================================================================
def _box_mesh(x_bounds, y_bounds, z_bounds, x_array, y_array, z_array, n_x, n_y, n_z) -> Mesh:
    # hexahedron_8 mesh of a box (grid (n_x, n_y, n_z)), in the local frame
    x = _grid_axis(x_bounds, x_array, n_x, ("x_bounds", "x_array", "n_x"))
    y = _grid_axis(y_bounds, y_array, n_y, ("y_bounds", "y_array", "n_y"))
    z = _grid_axis(z_bounds, z_array, n_z, ("z_bounds", "z_array", "n_z"))
    return create_grid_hexahedron_8_mesh(numpy.stack(numpy.meshgrid(x, y, z, indexing="ij"), axis=3))


def _cylindrical_mesh(r_bounds, t_bounds, h_bounds, r_array, t_array, h_array, n_r, n_t, n_h, close) -> Mesh:
    # hexahedron_8 mesh of a thick cylinder (grid (n_r, n_t, n_h)), in the local frame. The axes (r, theta, h)
    # are direct, so that the elements have a positive Jacobian for increasing coordinates
    close = _validate_bool(close, "close")
    r = _grid_axis(r_bounds, r_array, n_r, ("r_bounds", "r_array", "n_r"))
    t = _grid_axis(t_bounds, t_array, n_t, ("t_bounds", "t_array", "n_t"))
    h = _grid_axis(h_bounds, h_array, n_h, ("h_bounds", "h_array", "n_h"))
    if numpy.any(r <= 0):
        raise ValueError(
            f"The radii (r_bounds or r_array) must be strictly positive (the elements on the axis would be "
            f"degenerate). Got a minimum of {r.min()}."
        )
    _check_angle_span(t, close, "theta (t_bounds or t_array)")
    r_grid, t_grid, h_grid = numpy.meshgrid(r, t, h, indexing="ij")  # (n_r, n_t, n_h)
    vertices = numpy.stack((r_grid * numpy.cos(t_grid), r_grid * numpy.sin(t_grid), h_grid), axis=3)
    return create_grid_hexahedron_8_mesh(vertices, y_connect=close)


# =============================================================================
# Grid of vertices
# =============================================================================
def create_grid_hexahedron_8_mesh(
    vertices: ArrayLike,
    *,
    x_connect: bool = False,
    y_connect: bool = False,
    z_connect: bool = False,
) -> Mesh:
    r"""
    Create a ``hexahedron_8`` mesh from a 3D grid of vertices.

    The vertices are given as a grid of shape :math:`(n_x, n_y, n_z, 3)`: each vertex
    ``vertices[i_x, i_y, i_z]`` is connected to its neighbors along the three axes of the
    grid by hexahedra. The coordinates of the vertices are free, only the topology of the
    grid is used. The volume mesh generators of the package are built on this function.

    .. note::

        The UV map is not defined for volume elements: :attr:`pysdic.Mesh.uvmap` raises a
        ``ValueError`` (it does not return ``None``, which means a surface mesh without UV map).

    .. important::

        :math:`n_x`, :math:`n_y` and :math:`n_z` are numbers of **vertices**, not elements.

    **Indexing.** The vertex ``vertices[i_x, i_y, i_z]`` is
    ``mesh.coordinates[(i_z * n_y + i_y) * n_x + i_x]``. The element whose first vertex is
    :math:`(i_x, i_y, i_z)` is ``mesh.elements[(i_z * n_{qy} + i_y) * n_{qx} + i_x]``, with
    :math:`n_{qx} = n_x - 1` elements along :math:`x` (:math:`n_x` if ``x_connect`` is True)
    and :math:`n_{qy}` the same along :math:`y`.

    **Connection.** If ``x_connect`` is True, the last layer of vertices
    (:math:`i_x = n_x - 1`) is connected to the first one (:math:`i_x = 0`) by one more layer
    of elements, the last one along :math:`x`. The same applies along :math:`y` and
    :math:`z`.

    **Orientation.** The vertices of the element :math:`(i_x, i_y, i_z)` are
    :math:`(i_x, i_y, i_z), (i_x + 1, i_y, i_z), (i_x + 1, i_y + 1, i_z), (i_x, i_y + 1, i_z)`,
    then the same at :math:`i_z + 1` (VTK order). The elements have a positive Jacobian if the
    axes of the grid are direct, e.g. for a grid of increasing coordinates :math:`(x, y, z)`.

    Parameters
    ----------
    vertices: ArrayLike
        An array of shape :math:`(n_x, n_y, n_z, 3)` with the coordinates of the vertices
        (:math:`n_x, n_y, n_z \geq 2`).

    x_connect, y_connect, z_connect: bool, optional (default: ``False``)
        If True, the last layer of vertices along :math:`x` (:math:`y`, :math:`z`) is
        connected to the first one.

    Returns
    -------
    :class:`pysdic.Mesh`
        The ``hexahedron_8`` mesh with :math:`n_x n_y n_z` vertices.

    Examples
    --------
    .. code-block:: python
        :linenos:

        import numpy
        from pysdic import create_grid_hexahedron_8_mesh

        x, y, z = numpy.meshgrid(numpy.linspace(0, 2, 3), numpy.linspace(0, 1, 2), numpy.linspace(0, 1, 2), indexing="ij")
        mesh = create_grid_hexahedron_8_mesh(numpy.stack((x, y, z), axis=3))
        print(mesh.n_vertices, mesh.n_elements)  # 12 2
        print(mesh.elements[0])                  # [0 1 4 3 6 7 10 9]

    """
    vertices = _as_array(
        vertices, "vertices", numpy.float64, shape=(None, None, None, 3), shape_hint="(n_x, n_y, n_z, 3)", finite=False
    )
    if min(vertices.shape[:3]) < 2:
        raise ValueError(
            f"Input 'vertices' must have a shape (n_x, n_y, n_z, 3) with n_x, n_y, n_z >= 2. Got shape {vertices.shape}."
        )
    connect = (
        _validate_bool(x_connect, "x_connect"),
        _validate_bool(y_connect, "y_connect"),
        _validate_bool(z_connect, "z_connect"),
    )
    n = vertices.shape[:3]
    n_cells = tuple(n_a - 1 + int(c) for n_a, c in zip(n, connect))

    # First vertex (i, j, k) of each element, with i varying fastest
    i, j, k = (axis.ravel(order="F") for axis in numpy.meshgrid(*(numpy.arange(m) for m in n_cells), indexing="ij"))

    def vertex(a, b, c):
        # Index of the vertex (a, b, c) of the grid (a connected axis wraps around)
        return ((c % n[2]) * n[1] + (b % n[1])) * n[0] + (a % n[0])

    elements = numpy.stack(
        (
            vertex(i, j, k), vertex(i + 1, j, k), vertex(i + 1, j + 1, k), vertex(i, j + 1, k),
            vertex(i, j, k + 1), vertex(i + 1, j, k + 1), vertex(i + 1, j + 1, k + 1), vertex(i, j + 1, k + 1),
        ),
        axis=1,
    )
    return Mesh(vertices.reshape((-1, 3), order="F"), elements, element_type="hexahedron_8")


# =============================================================================
# Boxes
# =============================================================================
def create_3d_hexahedron_8_box(
    *,
    frame: Optional[py3dframe.Frame] = None,
    x_bounds: Optional[Tuple[Real, Real]] = None,
    y_bounds: Optional[Tuple[Real, Real]] = None,
    z_bounds: Optional[Tuple[Real, Real]] = None,
    x_array: Optional[ArrayLike] = None,
    y_array: Optional[ArrayLike] = None,
    z_array: Optional[ArrayLike] = None,
    n_x: Optional[Integral] = None,
    n_y: Optional[Integral] = None,
    n_z: Optional[Integral] = None,
) -> Mesh:
    r"""
    Create a 3D ``hexahedron_8`` mesh of a box.

    **Local frame.** The box is defined in the local frame ``frame`` (the canonical frame by
    default): the vertex at :math:`(x, y, z)` has these coordinates in this frame, then the
    vertices are expressed in the canonical frame.

    **Grid.** The grid of vertices is given, for each axis, either by bounds and a number of
    vertices (uniform grid), or by an array of coordinates.

    .. important::

        ``n_x``, ``n_y`` and ``n_z`` are numbers of **vertices**, not elements.

    **Indexing.** The vertex at :math:`(x_{i_x}, y_{i_y}, z_{i_z})` is
    ``mesh.coordinates[(i_z * n_y + i_y) * n_x + i_x]`` and the element between the vertices
    :math:`(i_x, i_y, i_z)` and :math:`(i_x + 1, i_y + 1, i_z + 1)` is
    ``mesh.elements[(i_z * (n_y - 1) + i_y) * (n_x - 1) + i_x]``.

    **Orientation.** For increasing coordinates, the elements have a positive Jacobian.

    .. seealso::

        - :func:`pysdic.create_3d_tetrahedron_4_box` for a ``tetrahedron_4`` mesh.
        - :func:`pysdic.create_grid_hexahedron_8_mesh` for the details of the grid.

    Parameters
    ----------
    frame: Optional[:class:`py3dframe.Frame`], optional (default: ``None``)
        The local frame of the box (see above). By default, the canonical frame. Requires the
        optional package ``py3dframe``.

    x_bounds, y_bounds, z_bounds: Optional[Tuple[Real, Real]], optional
        The bounds of the uniform grid along :math:`x`, :math:`y` and :math:`z` (with
        ``n_x``, ``n_y`` and ``n_z``).

    x_array, y_array, z_array: Optional[ArrayLike], optional
        The coordinates of the grid along :math:`x`, :math:`y` and :math:`z` (instead of the
        bounds), with at least 2 values.

    n_x, n_y, n_z: Optional[Integral], optional
        The numbers of vertices along :math:`x`, :math:`y` and :math:`z` (:math:`\geq 2`).
        Required with the bounds, checked against the arrays if given.

    Returns
    -------
    :class:`pysdic.Mesh`
        The ``hexahedron_8`` mesh, with :math:`n_x n_y n_z` vertices and
        :math:`(n_x - 1)(n_y - 1)(n_z - 1)` elements.

    Examples
    --------
    .. code-block:: python
        :linenos:

        from pysdic import create_3d_hexahedron_8_box

        mesh = create_3d_hexahedron_8_box(x_bounds=(0, 2), y_bounds=(0, 1), z_bounds=(0, 1), n_x=5, n_y=3, n_z=2)
        print(mesh.n_vertices, mesh.n_elements)       # 30 8
        print(mesh.compute_elements_volumes().sum())  # 2.0

    """
    mesh = _box_mesh(x_bounds, y_bounds, z_bounds, x_array, y_array, z_array, n_x, n_y, n_z)
    return _local_frame_mesh(mesh, frame, "create_3d_hexahedron_8_box")


def create_3d_tetrahedron_4_box(
    *,
    frame: Optional[py3dframe.Frame] = None,
    x_bounds: Optional[Tuple[Real, Real]] = None,
    y_bounds: Optional[Tuple[Real, Real]] = None,
    z_bounds: Optional[Tuple[Real, Real]] = None,
    x_array: Optional[ArrayLike] = None,
    y_array: Optional[ArrayLike] = None,
    z_array: Optional[ArrayLike] = None,
    n_x: Optional[Integral] = None,
    n_y: Optional[Integral] = None,
    n_z: Optional[Integral] = None,
) -> Mesh:
    r"""
    Create a 3D ``tetrahedron_4`` mesh of a box.

    The hexahedra of :func:`pysdic.create_3d_hexahedron_8_box` are split into six tetrahedra
    each (see :func:`pysdic.hexahedron_8_to_tetrahedron_4`): the hexahedron :math:`h` gives
    the tetrahedra :math:`6h` to :math:`6h + 5`. The vertices are the same.

    .. important::

        ``n_x``, ``n_y`` and ``n_z`` are numbers of **vertices**, not elements.

    .. seealso::

        - :func:`pysdic.create_3d_hexahedron_8_box` for the ``hexahedron_8`` mesh and the
          details of the parameters.

    Parameters
    ----------
    frame, x_bounds, y_bounds, z_bounds, x_array, y_array, z_array, n_x, n_y, n_z: optional
        The local frame and the grid (see :func:`pysdic.create_3d_hexahedron_8_box`).

    Returns
    -------
    :class:`pysdic.Mesh`
        The ``tetrahedron_4`` mesh, with :math:`n_x n_y n_z` vertices and
        :math:`6 (n_x - 1)(n_y - 1)(n_z - 1)` elements.

    """
    mesh = _box_mesh(x_bounds, y_bounds, z_bounds, x_array, y_array, z_array, n_x, n_y, n_z)
    return _local_frame_mesh(hexahedron_8_to_tetrahedron_4(mesh), frame, "create_3d_tetrahedron_4_box")


# =============================================================================
# Thick cylinders
# =============================================================================
def create_3d_hexahedron_8_cylindrical(
    *,
    frame: Optional[py3dframe.Frame] = None,
    r_bounds: Optional[Tuple[Real, Real]] = None,
    t_bounds: Optional[Tuple[Real, Real]] = None,
    h_bounds: Optional[Tuple[Real, Real]] = None,
    r_array: Optional[ArrayLike] = None,
    t_array: Optional[ArrayLike] = None,
    h_array: Optional[ArrayLike] = None,
    n_r: Optional[Integral] = None,
    n_t: Optional[Integral] = None,
    n_h: Optional[Integral] = None,
    close: bool = False,
) -> Mesh:
    r"""
    Create a 3D ``hexahedron_8`` mesh of a thick cylinder (tube) or of a sector of it.

    **Local frame.** The cylinder is defined in the local frame ``frame`` (the canonical
    frame by default): its axis is the :math:`z`-axis, the height :math:`h` is measured along
    it and the angle :math:`\theta` is measured from the :math:`x`-axis (towards the
    :math:`y`-axis). The vertex at :math:`(r, \theta, h)` is
    :math:`(r \cos\theta, r \sin\theta, h)` in this frame, then the vertices are expressed in
    the canonical frame.

    **Grid.** The radius :math:`r`, the angle :math:`\theta` and the height :math:`h` play the
    roles of :math:`x`, :math:`y` and :math:`z` in :func:`pysdic.create_grid_hexahedron_8_mesh`.
    The grid of vertices is given, for each axis, either by bounds and a number of vertices
    (uniform grid), or by an array of coordinates. The radii must be strictly positive (the
    elements on the axis would be degenerate). The angles can take any values, as long as
    they span at most :math:`2\pi`. If ``close`` is True, the last and first angles are
    connected by one more layer of elements, and the angles must span less than
    :math:`2\pi`. For a uniform closed grid, use ``t_bounds=(-pi, pi - 2 * pi / n_t)``.

    .. important::

        ``n_r``, ``n_t`` and ``n_h`` are numbers of **vertices**, not elements.

    **Indexing.** The vertex at :math:`(r_{i_r}, \theta_{i_t}, h_{i_h})` is
    ``mesh.coordinates[(i_h * n_t + i_t) * n_r + i_r]`` and the element between the vertices
    :math:`(i_r, i_t, i_h)` and :math:`(i_r + 1, i_t + 1, i_h + 1)` is
    ``mesh.elements[(i_h * n_{qt} + i_t) * (n_r - 1) + i_r]``, with :math:`n_{qt} = n_t - 1`
    (:math:`n_t` if ``close`` is True: the closing layer is :math:`i_t = n_t - 1`).

    **Orientation.** For increasing radii, angles and heights, the elements have a positive
    Jacobian.

    .. seealso::

        - :func:`pysdic.create_3d_tetrahedron_4_cylindrical` for a ``tetrahedron_4`` mesh.
        - :func:`pysdic.create_grid_hexahedron_8_mesh` for the details of the grid.

    Parameters
    ----------
    frame: Optional[:class:`py3dframe.Frame`], optional (default: ``None``)
        The local frame of the cylinder (see above). By default, the canonical frame.
        Requires the optional package ``py3dframe``.

    r_bounds, t_bounds, h_bounds: Optional[Tuple[Real, Real]], optional
        The bounds of the uniform grid along :math:`r`, :math:`\theta` and :math:`h` (with
        ``n_r``, ``n_t`` and ``n_h``).

    r_array, t_array, h_array: Optional[ArrayLike], optional
        The coordinates of the grid along :math:`r`, :math:`\theta` and :math:`h` (instead of
        the bounds), with at least 2 values.

    n_r, n_t, n_h: Optional[Integral], optional
        The numbers of vertices along :math:`r`, :math:`\theta` and :math:`h`
        (:math:`\geq 2`). Required with the bounds, checked against the arrays if given.

    close: bool, optional (default: ``False``)
        If True, the mesh is closed along :math:`\theta`.

    Returns
    -------
    :class:`pysdic.Mesh`
        The ``hexahedron_8`` mesh, with :math:`n_r n_t n_h` vertices.

    Raises
    ------
    ValueError
        If a radius is not strictly positive, or if an input has a wrong value.

    Examples
    --------
    A closed tube of radii 1 and 2 and height 1.

    .. code-block:: python
        :linenos:

        import numpy
        from pysdic import create_3d_hexahedron_8_cylindrical

        n_t = 36
        mesh = create_3d_hexahedron_8_cylindrical(
            r_bounds=(1, 2), n_r=3, t_bounds=(-numpy.pi, numpy.pi - 2 * numpy.pi / n_t), n_t=n_t,
            h_bounds=(0, 1), n_h=2, close=True,
        )
        print(mesh.n_vertices, mesh.n_elements)  # 216 72

    """
    mesh = _cylindrical_mesh(r_bounds, t_bounds, h_bounds, r_array, t_array, h_array, n_r, n_t, n_h, close)
    return _local_frame_mesh(mesh, frame, "create_3d_hexahedron_8_cylindrical")


def create_3d_tetrahedron_4_cylindrical(
    *,
    frame: Optional[py3dframe.Frame] = None,
    r_bounds: Optional[Tuple[Real, Real]] = None,
    t_bounds: Optional[Tuple[Real, Real]] = None,
    h_bounds: Optional[Tuple[Real, Real]] = None,
    r_array: Optional[ArrayLike] = None,
    t_array: Optional[ArrayLike] = None,
    h_array: Optional[ArrayLike] = None,
    n_r: Optional[Integral] = None,
    n_t: Optional[Integral] = None,
    n_h: Optional[Integral] = None,
    close: bool = False,
) -> Mesh:
    r"""
    Create a 3D ``tetrahedron_4`` mesh of a thick cylinder (tube) or of a sector of it.

    The hexahedra of :func:`pysdic.create_3d_hexahedron_8_cylindrical` are split into six
    tetrahedra each (see :func:`pysdic.hexahedron_8_to_tetrahedron_4`): the hexahedron
    :math:`h` gives the tetrahedra :math:`6h` to :math:`6h + 5`. The vertices are the same.

    .. important::

        ``n_r``, ``n_t`` and ``n_h`` are numbers of **vertices**, not elements.

    .. seealso::

        - :func:`pysdic.create_3d_hexahedron_8_cylindrical` for the ``hexahedron_8`` mesh and
          the details of the parameters.

    Parameters
    ----------
    frame, r_bounds, t_bounds, h_bounds, r_array, t_array, h_array, n_r, n_t, n_h, close: optional
        The local frame, the grid and the closure (see
        :func:`pysdic.create_3d_hexahedron_8_cylindrical`).

    Returns
    -------
    :class:`pysdic.Mesh`
        The ``tetrahedron_4`` mesh, with :math:`n_r n_t n_h` vertices.

    """
    mesh = _cylindrical_mesh(r_bounds, t_bounds, h_bounds, r_array, t_array, h_array, n_r, n_t, n_h, close)
    return _local_frame_mesh(hexahedron_8_to_tetrahedron_4(mesh), frame, "create_3d_tetrahedron_4_cylindrical")