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

from typing import Optional, Tuple, Union
from numpy.typing import ArrayLike
from numbers import Integral, Real

import numpy

from .._validation import _validate_bool, _validate_choice, _validate_real
from .mesh import Mesh
from .mesh_conversion import quadrangle_4_to_triangle_3
from .grid_meshes import (
    _UV_MODES,
    _UV_MODES_ANGLE,
    _create_grid_quadrangle_4_mesh,
    _check_angle_span,
    _grid_axis,
    _uv_fractions,
)


# =============================================================================
# Internal helpers
# =============================================================================
def _log_radius(r: numpy.ndarray) -> numpy.ndarray:
    # Logarithm rho = ln(r) of the radii (strictly positive): (rho, theta) is a conformal parametrization of
    # the plane (log-polar coordinates), its metric is r**2 * (drho**2 + dtheta**2)
    if numpy.any(r <= 0):
        raise ValueError(
            "The radii (r_bounds or r_array) must be strictly positive for uv_mode='parametric-angle' "
            "(the log-polar projection is infinite at the center)."
        )
    return numpy.log(r)


def _rectangle_mesh(x_bounds, y_bounds, x_array, y_array, n_x, n_y, direct, uv_layout, uv_mode) -> Mesh:
    # quadrangle_4 mesh of a rectangular grid (n_x, n_y)
    uv_mode = _validate_choice(uv_mode, "uv_mode", _UV_MODES)
    x = _grid_axis(x_bounds, x_array, n_x, ("x_bounds", "x_array", "n_x"))
    y = _grid_axis(y_bounds, y_array, n_y, ("y_bounds", "y_array", "n_y"))
    x_grid, y_grid = numpy.meshgrid(x, y, indexing="ij")  # (n_x, n_y)
    uv_fx = _uv_fractions(uv_mode, x, False, "x (x_bounds or x_array)")
    uv_fy = _uv_fractions(uv_mode, y, False, "y (y_bounds or y_array)")
    return _create_grid_quadrangle_4_mesh(
        numpy.stack((x_grid, y_grid), axis=2), direct=direct, uv_layout=uv_layout, uv_fx=uv_fx, uv_fy=uv_fy,
    )


def _polar_mesh(
    r_bounds, t_bounds, r_array, t_array, n_r, n_t, direct, close, uv_layout, uv_mode,
) -> Tuple[Mesh, numpy.ndarray]:
    # quadrangle_4 mesh of a polar grid (n_r, n_t) and its radii (n_r,). The radius is the first axis of the
    # grid, so that the elements are counterclockwise in the plane (positive Jacobian)
    close = _validate_bool(close, "close")
    uv_mode = _validate_choice(uv_mode, "uv_mode", _UV_MODES_ANGLE)
    r = _grid_axis(r_bounds, r_array, n_r, ("r_bounds", "r_array", "n_r"))
    t = _grid_axis(t_bounds, t_array, n_t, ("t_bounds", "t_array", "n_t"))
    _check_angle_span(t, close, "theta (t_bounds or t_array)")
    if numpy.any(r < 0):
        raise ValueError(f"The radii (r_bounds or r_array) must be non-negative. Got a minimum of {r.min()}.")
    r_grid, t_grid = numpy.meshgrid(r, t, indexing="ij")  # (n_r, n_t)
    vertices = numpy.stack((r_grid * numpy.cos(t_grid), r_grid * numpy.sin(t_grid)), axis=2)
    # parametric-angle: (rho, theta) with rho = ln(r), conformal in the plane
    uv_fx = _uv_fractions(uv_mode, r, False, "r (r_bounds or r_array)", conformal=_log_radius)
    uv_fy = _uv_fractions(uv_mode, t, close, "theta (t_bounds or t_array)", period=2 * numpy.pi)
    mesh = _create_grid_quadrangle_4_mesh(
        vertices, y_connect=close, direct=direct, uv_layout=uv_layout, uv_fx=uv_fx, uv_fy=uv_fy,
    )
    return mesh, r


# =============================================================================
# Rectangles
# =============================================================================
def create_2d_quadrangle_4_rectangle(
    *,
    x_bounds: Optional[Tuple[Real, Real]] = None,
    y_bounds: Optional[Tuple[Real, Real]] = None,
    x_array: Optional[ArrayLike] = None,
    y_array: Optional[ArrayLike] = None,
    n_x: Optional[Integral] = None,
    n_y: Optional[Integral] = None,
    direct: bool = True,
    uv_layout: Integral = 0,
    uv_mode: str = "parametric",
) -> Mesh:
    r"""
    Create a 2D ``quadrangle_4`` mesh (:math:`E = 2`) of a rectangular grid.

    **Frame.** The vertices are in the plane :math:`(x, y)`: the vertex at
    :math:`(x, y)` has the coordinates :math:`(x, y)`.

    **Grid.** The grid of vertices is given, for each axis, either by bounds and a number
    of vertices (uniform grid), or by an array of coordinates.

    .. important::

        ``n_x`` and ``n_y`` are numbers of **vertices**, not elements.

    **Indexing.** The vertex at :math:`(x_{i_x}, y_{i_y})` is
    ``mesh.coordinates[i_y * n_x + i_x]``. The element between the vertices
    :math:`(i_x, i_y)` and :math:`(i_x + 1, i_y + 1)` is
    ``mesh.elements[i_y * (n_x - 1) + i_x]``.

    **Orientation.** If ``direct`` is True, the elements are counterclockwise in the plane
    (for increasing coordinates :math:`x` and :math:`y`), otherwise clockwise.

    The mesh has a UV map (see ``uv_layout`` and ``uv_mode``).

    .. seealso::

        - :func:`pysdic.create_2d_triangle_3_rectangle` for a ``triangle_3`` mesh.
        - :func:`pysdic.create_3d_quadrangle_4_heightmap` for a 3D surface
          :math:`z = f(x, y)`.
        - :func:`pysdic.create_grid_quadrangle_4_mesh` for the details of the grid and
          of the UV layouts.

    Parameters
    ----------
    x_bounds, y_bounds: Optional[Tuple[Real, Real]], optional
        The bounds of the uniform grid along :math:`x` and :math:`y` (with ``n_x`` and
        ``n_y``).

    x_array, y_array: Optional[ArrayLike], optional
        The coordinates of the grid along :math:`x` and :math:`y` (instead of the
        bounds), with at least 2 values.

    n_x, n_y: Optional[Integral], optional
        The numbers of vertices along :math:`x` and :math:`y` (:math:`\geq 2`).
        Required with the bounds, checked against the arrays if given.

    direct: bool, optional (default: ``True``)
        If True, the elements are counterclockwise in the plane, otherwise clockwise.

    uv_layout: Integral, optional (default: ``0``)
        The UV mapping strategy, between 0 and 7 (see
        :func:`pysdic.create_grid_quadrangle_4_mesh`).

    uv_mode: str, optional (default: ``"parametric"``)
        How the UV coordinates are distributed between the corners of the grid:

        - ``"parametric"``: proportional to the coordinates :math:`x` and :math:`y` of the
          vertices. The texture does not depend on the discretization of the grid. The
          coordinates of the grid must be strictly monotonic.
        - ``"index"``: proportional to the indices of the vertices (uniform in the grid,
          whatever its coordinates).

        Both modes give the same UV map for a uniform grid.

    Returns
    -------
    :class:`pysdic.Mesh`
        The 2D ``quadrangle_4`` mesh, with :math:`n_x n_y` vertices,
        :math:`(n_x - 1)(n_y - 1)` elements and a UV map.

    Examples
    --------
    .. code-block:: python
        :linenos:

        from pysdic import create_2d_quadrangle_4_rectangle

        mesh = create_2d_quadrangle_4_rectangle(x_bounds=(0, 2), y_bounds=(0, 1), n_x=5, n_y=3)
        print(mesh.n_dimensions, mesh.n_vertices, mesh.n_elements)  # 2 15 8

    """
    return _rectangle_mesh(x_bounds, y_bounds, x_array, y_array, n_x, n_y, direct, uv_layout, uv_mode)


def create_2d_triangle_3_rectangle(
    *,
    x_bounds: Optional[Tuple[Real, Real]] = None,
    y_bounds: Optional[Tuple[Real, Real]] = None,
    x_array: Optional[ArrayLike] = None,
    y_array: Optional[ArrayLike] = None,
    n_x: Optional[Integral] = None,
    n_y: Optional[Integral] = None,
    direct: bool = True,
    diagonal: str = "first",
    seed: Optional[Union[Integral, numpy.random.Generator]] = None,
    uv_layout: Integral = 0,
    uv_mode: str = "parametric",
) -> Mesh:
    r"""
    Create a 2D ``triangle_3`` mesh (:math:`E = 2`) of a rectangular grid.

    **Frame.** The vertices are in the plane :math:`(x, y)`: the vertex at
    :math:`(x, y)` has the coordinates :math:`(x, y)`.

    .. important::

        ``n_x`` and ``n_y`` are numbers of **vertices**, not elements.

    **Indexing.** The vertex at :math:`(x_{i_x}, y_{i_y})` is
    ``mesh.coordinates[i_y * n_x + i_x]``. The quadrangle of the grid between the
    vertices :math:`(i_x, i_y)` and :math:`(i_x + 1, i_y + 1)`, of index
    :math:`q = i_y (n_x - 1) + i_x`, is split into the triangles ``mesh.elements[2 * q]``
    and ``mesh.elements[2 * q + 1]`` (see :func:`pysdic.quadrangle_4_to_triangle_3`).

    **Orientation.** If ``direct`` is True, the elements are counterclockwise in the plane
    (for increasing coordinates :math:`x` and :math:`y`), otherwise clockwise.

    The mesh has a UV map (see ``uv_layout`` and ``uv_mode``).

    .. seealso::

        - :func:`pysdic.create_2d_quadrangle_4_rectangle` for the ``quadrangle_4`` mesh
          and the details of the parameters.
        - :func:`pysdic.create_grid_quadrangle_4_mesh` for the details of the grid and
          of the UV layouts.

    Parameters
    ----------
    x_bounds, y_bounds, x_array, y_array, n_x, n_y: optional
        The grid along :math:`x` and :math:`y`: bounds with numbers of vertices, or
        arrays of coordinates (see :func:`pysdic.create_2d_quadrangle_4_rectangle`).

    direct: bool, optional (default: ``True``)
        If True, the elements are counterclockwise in the plane, otherwise clockwise.

    diagonal: str, optional (default: ``"first"``)
        The diagonal used to split the quadrangles: ``"first"``, ``"second"``,
        ``"alternate"`` or ``"random"`` (see :func:`pysdic.quadrangle_4_to_triangle_3`).

    seed: Optional[Union[Integral, numpy.random.Generator]], optional (default: ``None``)
        The seed of ``diagonal="random"``.

    uv_layout, uv_mode: optional
        The UV map (see :func:`pysdic.create_2d_quadrangle_4_rectangle`).

    Returns
    -------
    :class:`pysdic.Mesh`
        The 2D ``triangle_3`` mesh, with :math:`n_x n_y` vertices,
        :math:`2 (n_x - 1)(n_y - 1)` elements and a UV map.

    """
    mesh = create_2d_quadrangle_4_rectangle(
        x_bounds=x_bounds, y_bounds=y_bounds, x_array=x_array, y_array=y_array,
        n_x=n_x, n_y=n_y, direct=direct, uv_layout=uv_layout, uv_mode=uv_mode,
    )
    return quadrangle_4_to_triangle_3(mesh, diagonal, seed=seed)


# =============================================================================
# Polar grids (annuli, disks and sectors)
# =============================================================================
def create_2d_quadrangle_4_polar(
    *,
    r_bounds: Optional[Tuple[Real, Real]] = None,
    t_bounds: Optional[Tuple[Real, Real]] = None,
    r_array: Optional[ArrayLike] = None,
    t_array: Optional[ArrayLike] = None,
    n_r: Optional[Integral] = None,
    n_t: Optional[Integral] = None,
    direct: bool = True,
    close: bool = False,
    uv_layout: Integral = 0,
    uv_mode: str = "parametric",
) -> Mesh:
    r"""
    Create a 2D ``quadrangle_4`` mesh (:math:`E = 2`) of a polar grid: an annulus or a
    sector of an annulus.

    **Frame.** The vertices are in the plane :math:`(x, y)`, centered on the origin, with
    the angle :math:`\theta` measured from the :math:`x`-axis towards the :math:`y`-axis:
    the vertex at :math:`(r, \theta)` is :math:`(r \cos\theta, r \sin\theta)`.

    **Grid.** The grid of vertices is given, for each axis, either by bounds and a number
    of vertices (uniform grid), or by an array of coordinates. The angles can take any
    values, as long as they span at most :math:`2\pi`, for example in :math:`[-\pi, \pi]`
    (convention of the examples) or :math:`[0, 2\pi]`. If ``close`` is True, the last and
    first angles are connected by one more ring of elements, and the angles must span less
    than :math:`2\pi`. For a uniform closed grid, use ``t_bounds=(-pi, pi - 2 * pi / n_t)``.
    The radii must be strictly
    positive (at :math:`r = 0` the quadrangles would be degenerate): use
    :func:`pysdic.create_2d_triangle_3_polar` with ``stick=True`` for a disk.

    .. important::

        ``n_r`` and ``n_t`` are numbers of **vertices**, not elements.

    **Indexing.** The vertex at :math:`(r_{i_r}, \theta_{i_t})` is
    ``mesh.coordinates[i_t * n_r + i_r]``. The element between the vertices
    :math:`(i_r, i_t)` and :math:`(i_r + 1, i_t + 1)` is
    ``mesh.elements[i_t * (n_r - 1) + i_r]`` (with ``close``, the closing ring of
    elements is the last one, :math:`i_t = n_t - 1`).

    **Orientation.** If ``direct`` is True, the elements are counterclockwise in the plane
    (for increasing radii and angles), otherwise clockwise.

    **UV map.** The mesh has a UV map, which depends on ``uv_mode``:

    - ``"parametric"`` (default): proportional to :math:`r` and :math:`\theta` (the
      annulus is unrolled into a rectangle). The texture does not depend on the
      discretization of the grid, but it is stretched along :math:`\theta` proportionally
      to :math:`r`.
    - ``"parametric-angle"``: proportional to :math:`\rho = \ln r` and :math:`\theta`
      (log-polar projection), which preserves the angles in the plane: the texture is not
      stretched in one direction, only scaled (smaller near the center). The angles are
      exactly preserved only if the image has the aspect ratio of the projected grid,
      :math:`\text{width} / \text{height} = L_\rho / L_\theta` with
      :math:`L_\rho = |\ln r_{n_r - 1} - \ln r_0|` and :math:`L_\theta = 2\pi` if
      ``close`` else :math:`|\theta_{n_t - 1} - \theta_0|` (inverse ratio with
      ``uv_layout`` in 1, 2, 4, 6).
    - ``"index"``: proportional to the indices of the vertices (uniform in the grid,
      whatever its coordinates).

    With ``"parametric"`` and ``"parametric-angle"``, the coordinates of the grid must be
    strictly monotonic (with ``close``, the closing ring of elements goes up to the UV
    coordinate 1).

    .. seealso::

        - :func:`pysdic.create_2d_triangle_3_polar` for a ``triangle_3`` mesh, which can
          be a disk.
        - :func:`pysdic.create_3d_quadrangle_4_cylindrical` for a 3D cylindrical surface.
        - :func:`pysdic.create_grid_quadrangle_4_mesh` for the details of the grid and
          of the UV layouts.

    Parameters
    ----------
    r_bounds, t_bounds: Optional[Tuple[Real, Real]], optional
        The bounds of the uniform grid along :math:`r` and :math:`\theta` (with ``n_r``
        and ``n_t``).

    r_array, t_array: Optional[ArrayLike], optional
        The coordinates of the grid along :math:`r` and :math:`\theta` (instead of the
        bounds), with at least 2 values.

    n_r, n_t: Optional[Integral], optional
        The numbers of vertices along :math:`r` and :math:`\theta` (:math:`\geq 2`).
        Required with the bounds, checked against the arrays if given.

    direct: bool, optional (default: ``True``)
        If True, the elements are counterclockwise in the plane, otherwise clockwise.

    close: bool, optional (default: ``False``)
        If True, the mesh is closed along :math:`\theta`.

    uv_layout: Integral, optional (default: ``0``)
        The UV mapping strategy, between 0 and 7 (see
        :func:`pysdic.create_grid_quadrangle_4_mesh`), with :math:`r` as the first
        axis of the grid and :math:`\theta` as the second one.

    uv_mode: str, optional (default: ``"parametric"``)
        How the UV coordinates are distributed between the corners of the grid:
        ``"parametric"``, ``"parametric-angle"`` or ``"index"`` (see above).

    Returns
    -------
    :class:`pysdic.Mesh`
        The 2D ``quadrangle_4`` mesh, with :math:`n_r n_t` vertices and a UV map.

    Raises
    ------
    ValueError
        If a radius is not strictly positive, or if an input has a wrong value.

    Examples
    --------
    A closed annulus of radii 1 and 2.

    .. code-block:: python
        :linenos:

        import numpy
        from pysdic import create_2d_quadrangle_4_polar

        n_t = 24
        mesh = create_2d_quadrangle_4_polar(
            r_bounds=(1, 2), n_r=4, t_bounds=(-numpy.pi, numpy.pi - 2 * numpy.pi / n_t), n_t=n_t, close=True,
        )
        print(mesh.n_vertices, mesh.n_elements)  # 96 72

    """
    mesh, r = _polar_mesh(r_bounds, t_bounds, r_array, t_array, n_r, n_t, direct, close, uv_layout, uv_mode)
    if numpy.any(r == 0.0):
        raise ValueError(
            "The radii must be strictly positive for a quadrangle_4 polar mesh. Use "
            "'create_2d_triangle_3_polar' with stick=True for a disk."
        )
    return mesh


def create_2d_triangle_3_polar(
    *,
    r_bounds: Optional[Tuple[Real, Real]] = None,
    t_bounds: Optional[Tuple[Real, Real]] = None,
    r_array: Optional[ArrayLike] = None,
    t_array: Optional[ArrayLike] = None,
    n_r: Optional[Integral] = None,
    n_t: Optional[Integral] = None,
    direct: bool = True,
    close: bool = False,
    stick: bool = False,
    stick_eps: Real = 1e-6,
    diagonal: str = "first",
    seed: Optional[Union[Integral, numpy.random.Generator]] = None,
    uv_layout: Integral = 0,
    uv_mode: str = "parametric",
) -> Mesh:
    r"""
    Create a 2D ``triangle_3`` mesh (:math:`E = 2`) of a polar grid: an annulus, a disk or
    a sector.

    **Frame.** The vertices are in the plane :math:`(x, y)`, centered on the origin, with
    the angle :math:`\theta` measured from the :math:`x`-axis towards the :math:`y`-axis:
    the vertex at :math:`(r, \theta)` is :math:`(r \cos\theta, r \sin\theta)`. If
    ``close`` is True, the mesh is closed along :math:`\theta`. The angles can take any
    values, as long as they span at most :math:`2\pi` (less than :math:`2\pi` with
    ``close``), for example in :math:`[-\pi, \pi]`.

    .. important::

        ``n_r`` and ``n_t`` are numbers of **vertices**, not elements.

    **Indexing.** Without ``stick``, the vertex at :math:`(r_{i_r}, \theta_{i_t})` is
    ``mesh.coordinates[i_t * n_r + i_r]``, and the quadrangle of the grid between the
    vertices :math:`(i_r, i_t)` and :math:`(i_r + 1, i_t + 1)`, of index
    :math:`q = i_t (n_r - 1) + i_r`, is split into the triangles ``mesh.elements[2 * q]``
    and ``mesh.elements[2 * q + 1]`` (see :func:`pysdic.quadrangle_4_to_triangle_3`).

    **Stick.** If ``stick`` is True, the vertices at the center (radius lower than
    ``stick_eps``) are merged into a single vertex at the origin. The triangles that
    become degenerate are removed, and the unused vertices too, so the indexing above is
    no longer valid. Use it for a disk (``r_bounds=(0, R)``) or a sector of a disk.

    **Orientation.** If ``direct`` is True, the elements are counterclockwise in the plane
    (for increasing radii and angles), otherwise clockwise.

    The mesh has a UV map (see ``uv_layout`` and ``uv_mode``).

    .. seealso::

        - :func:`pysdic.create_2d_quadrangle_4_polar` for the ``quadrangle_4`` mesh and
          the details of the parameters.
        - :func:`pysdic.create_3d_triangle_3_cylindrical` for a 3D cylindrical surface.
        - :func:`pysdic.create_grid_quadrangle_4_mesh` for the details of the grid and
          of the UV layouts.

    Parameters
    ----------
    r_bounds, t_bounds, r_array, t_array, n_r, n_t: optional
        The grid along :math:`r` and :math:`\theta`: bounds with numbers of vertices, or
        arrays of coordinates (see :func:`pysdic.create_2d_quadrangle_4_polar`). Here, the
        radius :math:`r = 0` is accepted, except with ``uv_mode="parametric-angle"``.

    direct: bool, optional (default: ``True``)
        If True, the elements are counterclockwise in the plane, otherwise clockwise.

    close: bool, optional (default: ``False``)
        If True, the mesh is closed along :math:`\theta`.

    stick: bool, optional (default: ``False``)
        If True, the vertices at the center are merged (see above).

    stick_eps: Real, optional (default: ``1e-6``)
        The radius below which a vertex is at the center (non-negative).

    diagonal: str, optional (default: ``"first"``)
        The diagonal used to split the quadrangles: ``"first"``, ``"second"``,
        ``"alternate"`` or ``"random"`` (see :func:`pysdic.quadrangle_4_to_triangle_3`).

    seed: Optional[Union[Integral, numpy.random.Generator]], optional (default: ``None``)
        The seed of ``diagonal="random"``.

    uv_layout, uv_mode: optional
        The UV map (see :func:`pysdic.create_2d_quadrangle_4_polar`).

    Returns
    -------
    :class:`pysdic.Mesh`
        The 2D ``triangle_3`` mesh, with a UV map.

    Examples
    --------
    A closed unit disk.

    .. code-block:: python
        :linenos:

        import numpy
        from pysdic import create_2d_triangle_3_polar

        n_t = 24
        mesh = create_2d_triangle_3_polar(
            r_bounds=(0, 1), n_r=5, t_bounds=(-numpy.pi, numpy.pi - 2 * numpy.pi / n_t), n_t=n_t,
            close=True, stick=True,
        )
        print(mesh.n_vertices, mesh.n_elements)  # 97 168

    """
    stick = _validate_bool(stick, "stick")
    stick_eps = _validate_real(stick_eps, "stick_eps", non_negative=True, finite=True)
    mesh, _ = _polar_mesh(r_bounds, t_bounds, r_array, t_array, n_r, n_t, direct, close, uv_layout, uv_mode)
    mesh = quadrangle_4_to_triangle_3(mesh, diagonal, seed=seed)

    if stick:
        # Merge all the vertices at the center into the first one, at the origin
        coordinates = numpy.array(mesh.coordinates, copy=True)
        at_center = numpy.flatnonzero(numpy.linalg.norm(coordinates, axis=1) < stick_eps)
        if at_center.size > 0:
            mapping = numpy.arange(mesh.n_vertices)
            mapping[at_center] = at_center[0]
            coordinates[at_center] = 0.0
            mesh.coordinates = coordinates
            mesh.elements = mapping[mesh.elements]
            mesh = mesh.remove_degenerate_elements()  # The methods return a new mesh
            mesh = mesh.remove_unused_vertices()
    return mesh