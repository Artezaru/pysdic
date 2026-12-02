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

from typing import TYPE_CHECKING, Callable, Optional, Tuple, Union
from numpy.typing import ArrayLike
from numbers import Integral, Real

import numpy

from .._optionals import import_optional
from .._validation import (
    _validate_bool,
    _validate_real,
)
from .mesh import Mesh
from .mesh_conversion import quadrangle_4_to_triangle_3
from .grid_meshes import (
    _UV_MODES,
    _UV_MODES_ANGLE,
    _create_grid_quadrangle_4_mesh,
    _check_angle_span,
    _create_vertices_uvmap,
    _grid_axis,
    _uv_fractions,
    _validate_uv_mode,
)

if TYPE_CHECKING:
    import py3dframe


# =============================================================================
# Internal helpers
# =============================================================================
def _isometric_latitude(lat: numpy.ndarray) -> numpy.ndarray:
    # Isometric latitude psi = ln(tan(pi / 4 + lat / 2)) of the latitudes (strictly between -pi / 2 and
    # pi / 2): (lon, psi) is a conformal parametrization of the unit sphere (Mercator projection), its
    # metric is cos(lat)**2 * (dlon**2 + dpsi**2)
    if numpy.any(lat <= -0.5 * numpy.pi) or numpy.any(lat >= 0.5 * numpy.pi):
        raise ValueError(
            "The latitudes (lat_bounds or lat_array) must be strictly between -pi/2 and pi/2 for "
            "uv_mode='parametric-angle' (the Mercator projection is infinite at the poles)."
        )
    return numpy.log(numpy.tan(0.25 * numpy.pi + 0.5 * lat))


def _evaluate(function: Optional[Callable], default: float, a: numpy.ndarray, b: numpy.ndarray, name: str) -> numpy.ndarray:
    # Evaluate a surface function f(a, b) on a grid (a scalar result is broadcast), or a constant
    if function is None:
        return numpy.full(a.shape, default, dtype=numpy.float64)
    if not callable(function):
        raise TypeError(f"Input '{name}' must be a callable or None. Got type {type(function)}.")
    values = numpy.asarray(function(a, b), dtype=numpy.float64)
    try:
        return numpy.broadcast_to(values, a.shape).copy()
    except ValueError:
        raise ValueError(
            f"Input '{name}' must return a scalar or an array of shape {a.shape} (the shape "
            f"of the grid). Got shape {values.shape}."
        ) from None


def _to_canonical(points: numpy.ndarray, frame: Optional[py3dframe.Frame], method: str) -> numpy.ndarray:
    # Express points (N, 3) given in a local frame in the canonical frame (no change if frame is None)
    if frame is None:
        return points
    py3dframe = import_optional("py3dframe", method)
    if not isinstance(frame, py3dframe.Frame):
        raise TypeError(f"Input 'frame' must be a py3dframe.Frame or None. Got type {type(frame)}.")
    transform = py3dframe.FrameTransform(input_frame=frame, output_frame=py3dframe.Frame.canonical())
    return numpy.array(transform.transform(point=points.T).T, dtype=numpy.float64)


def _local_frame_mesh(mesh: Mesh, frame: Optional[py3dframe.Frame], method: str) -> Mesh:
    # Move the vertices of a mesh built in the local frame to the canonical frame (in place)
    if frame is not None:
        mesh.coordinates = _to_canonical(mesh.vertices._coordinates, frame, method)
    return mesh


def _heightmap_mesh(
    function: Optional[Callable],
    x_bounds, y_bounds, x_array, y_array, n_x, n_y, direct, uv_layout, uv_mode,
) -> Mesh:
    # quadrangle_4 mesh of a height surface z = f(x, y) (grid (n_x, n_y)), in the local frame
    uv_mode = _validate_uv_mode(uv_mode, _UV_MODES)
    x = _grid_axis(x_bounds, x_array, n_x, ("x_bounds", "x_array", "n_x"))
    y = _grid_axis(y_bounds, y_array, n_y, ("y_bounds", "y_array", "n_y"))
    x_grid, y_grid = numpy.meshgrid(x, y, indexing="ij")  # (n_x, n_y)
    z_grid = _evaluate(function, 0.0, x_grid, y_grid, "function")
    uv_fx = _uv_fractions(uv_mode, x, False, "x (x_bounds or x_array)")
    uv_fy = _uv_fractions(uv_mode, y, False, "y (y_bounds or y_array)")
    return _create_grid_quadrangle_4_mesh(
        numpy.stack((x_grid, y_grid, z_grid), axis=2), direct=direct, uv_layout=uv_layout,
        uv_fx=uv_fx, uv_fy=uv_fy,
    )


def _cylindrical_mesh(
    function: Optional[Callable],
    t_bounds, h_bounds, t_array, h_array, n_t, n_h, direct, close, uv_layout, uv_mode,
) -> Tuple[Mesh, int, int]:
    # quadrangle_4 mesh of a cylindrical surface r = f(theta, h) (grid (n_t, n_h)) in the local frame, n_t, n_h
    close = _validate_bool(close, "close")
    uv_mode = _validate_uv_mode(uv_mode, _UV_MODES)
    t = _grid_axis(t_bounds, t_array, n_t, ("t_bounds", "t_array", "n_t"))
    _check_angle_span(t, close, "theta (t_bounds or t_array)")
    h = _grid_axis(h_bounds, h_array, n_h, ("h_bounds", "h_array", "n_h"))
    t_grid, h_grid = numpy.meshgrid(t, h, indexing="ij")  # (n_t, n_h)
    r_grid = _evaluate(function, 1.0, t_grid, h_grid, "function")
    vertices = numpy.stack((r_grid * numpy.cos(t_grid), r_grid * numpy.sin(t_grid), h_grid), axis=2)
    uv_fx = _uv_fractions(uv_mode, t, close, "theta (t_bounds or t_array)", period=2 * numpy.pi)
    uv_fy = _uv_fractions(uv_mode, h, False, "h (h_bounds or h_array)")
    mesh = _create_grid_quadrangle_4_mesh(
        vertices, x_connect=close, direct=direct, uv_layout=uv_layout, uv_fx=uv_fx, uv_fy=uv_fy,
    )
    return mesh, t.size, h.size


def _spherical_mesh(
    function: Optional[Callable],
    lon_bounds, lat_bounds, lon_array, lat_array, n_lon, n_lat, direct, close, uv_layout, uv_mode,
) -> Tuple[Mesh, numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    # quadrangle_4 mesh of a spherical surface r = f(lon, lat) (grid (n_lon, n_lat): the longitude is the
    # x axis of the grid, the latitude the y axis) in the local frame, the latitudes (n_lat,), the
    # longitudes (n_lon,) and the UV map of the grid (n_lon (+1), n_lat, 2)
    close = _validate_bool(close, "close")
    uv_mode = _validate_uv_mode(uv_mode, _UV_MODES_ANGLE)
    lat = _grid_axis(lat_bounds, lat_array, n_lat, ("lat_bounds", "lat_array", "n_lat"))
    lon = _grid_axis(lon_bounds, lon_array, n_lon, ("lon_bounds", "lon_array", "n_lon"))
    if numpy.any(numpy.abs(lat) > 0.5 * numpy.pi):
        raise ValueError("The latitudes (lat_bounds or lat_array) must be between -pi/2 and pi/2.")
    _check_angle_span(lon, close, "lon (lon_bounds or lon_array)")
    lon_grid, lat_grid = numpy.meshgrid(lon, lat, indexing="ij")  # (n_lon, n_lat)
    r_grid = _evaluate(function, 1.0, lon_grid, lat_grid, "function")
    vertices = numpy.stack(
        (
            r_grid * numpy.cos(lat_grid) * numpy.cos(lon_grid),
            r_grid * numpy.cos(lat_grid) * numpy.sin(lon_grid),
            r_grid * numpy.sin(lat_grid),
        ),
        axis=2,
    )
    # parametric-angle: (lon, psi) with the isometric latitude psi, conformal on the unit sphere (radius ignored)
    uv_fx = _uv_fractions(uv_mode, lon, close, "lon (lon_bounds or lon_array)", period=2 * numpy.pi)
    uv_fy = _uv_fractions(uv_mode, lat, False, "lat (lat_bounds or lat_array)", conformal=_isometric_latitude)
    mesh = _create_grid_quadrangle_4_mesh(
        vertices, x_connect=close, direct=direct, uv_layout=uv_layout, uv_fx=uv_fx, uv_fy=uv_fy,
    )
    return mesh, lat, lon, _create_vertices_uvmap(uv_fx, uv_fy, uv_layout)


def create_3d_quadrangle_4_heightmap(
    function: Optional[Callable[[numpy.ndarray, numpy.ndarray], ArrayLike]] = None,
    *,
    frame: Optional[py3dframe.Frame] = None,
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
    Create a 3D ``quadrangle_4`` mesh of a height surface :math:`z = f(x, y)`.

    **Local frame.** The surface is defined in the local frame ``frame`` (the canonical
    frame by default): the vertex at :math:`(x, y)` is :math:`(x, y, f(x, y))` in this
    frame, then the vertices are expressed in the canonical frame.

    **Grid.** The grid of vertices is given, for each axis, either by bounds and a number
    of vertices (uniform grid), or by an array of coordinates.

    .. important::

        ``n_x`` and ``n_y`` are numbers of **vertices**, not elements.

    **Indexing.** The vertex at :math:`(x_{i_x}, y_{i_y})` is
    ``mesh.coordinates[i_y * n_x + i_x]``. The element between the vertices
    :math:`(i_x, i_y)` and :math:`(i_x + 1, i_y + 1)` is
    ``mesh.elements[i_y * (n_x - 1) + i_x]``.

    **Orientation.** If ``direct`` is True, the elements are counterclockwise seen from
    above (:math:`+z` of the local frame) for increasing coordinates :math:`x` and
    :math:`y`: their normals point towards :math:`+z`.

    The mesh has a UV map (see ``uv_layout`` and ``uv_mode``).

    .. seealso::

        - :func:`pysdic.create_3d_triangle_3_heightmap` for a ``triangle_3`` mesh.
        - :func:`pysdic.create_grid_quadrangle_4_mesh` for the details of the grid and
          of the UV layouts.

    Parameters
    ----------
    function: Optional[Callable[[numpy.ndarray, numpy.ndarray], ArrayLike]], optional
        The height :math:`f(x, y)`, called once with the 2D grids of :math:`x` and
        :math:`y` (shape :math:`(n_x, n_y)`). It must return a scalar or an array of
        the same shape. By default, :math:`f = 0` (flat mesh).

    frame: Optional[:class:`py3dframe.Frame`], optional (default: ``None``)
        The local frame of the surface (see above). By default, the canonical frame.
        Requires the optional package ``py3dframe``.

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
        If True, the elements are counterclockwise seen from above (see above),
        otherwise clockwise.

    uv_layout: Integral, optional (default: ``0``)
        The UV mapping strategy, between 0 and 7 (see
        :func:`pysdic.create_grid_quadrangle_4_mesh`).

    uv_mode: str, optional (default: ``"parametric"``)
        How the UV coordinates are distributed between the corners of the grid:

        - ``"parametric"``: proportional to the coordinates :math:`x` and :math:`y` of the
          vertices (projection of the surface on the plane :math:`z = 0`, independent of
          :math:`f`). The texture does not depend on the discretization of the grid. The
          coordinates of the grid must be strictly monotonic.
        - ``"index"``: proportional to the indices of the vertices (uniform in the grid,
          whatever its coordinates).

        Both modes give the same UV map for a uniform grid.

    Returns
    -------
    :class:`pysdic.Mesh`
        The ``quadrangle_4`` mesh, with :math:`n_x n_y` vertices,
        :math:`(n_x - 1)(n_y - 1)` elements and a UV map.

    Examples
    --------
    .. code-block:: python
        :linenos:

        import numpy
        from pysdic import create_3d_quadrangle_4_heightmap

        mesh = create_3d_quadrangle_4_heightmap(
            lambda x, y: numpy.sin(x) * numpy.cos(y),
            x_bounds=(0, numpy.pi), y_bounds=(0, numpy.pi), n_x=10, n_y=20,
        )
        print(mesh.n_vertices, mesh.n_elements)  # 200 171

    """
    mesh = _heightmap_mesh(function, x_bounds, y_bounds, x_array, y_array, n_x, n_y, direct, uv_layout, uv_mode)
    return _local_frame_mesh(mesh, frame, "create_3d_quadrangle_4_heightmap")


def create_3d_triangle_3_heightmap(
    function: Optional[Callable[[numpy.ndarray, numpy.ndarray], ArrayLike]] = None,
    *,
    frame: Optional[py3dframe.Frame] = None,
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
    Create a 3D ``triangle_3`` mesh of a height surface :math:`z = f(x, y)`.

    **Local frame.** The surface is defined in the local frame ``frame`` (the canonical
    frame by default): the vertex at :math:`(x, y)` is :math:`(x, y, f(x, y))` in this
    frame, then the vertices are expressed in the canonical frame.

    .. important::

        ``n_x`` and ``n_y`` are numbers of **vertices**, not elements.

    **Indexing.** The vertex at :math:`(x_{i_x}, y_{i_y})` is
    ``mesh.coordinates[i_y * n_x + i_x]``. The quadrangle of the grid between the
    vertices :math:`(i_x, i_y)` and :math:`(i_x + 1, i_y + 1)`, of index
    :math:`q = i_y (n_x - 1) + i_x`, is split into the triangles ``mesh.elements[2 * q]``
    and ``mesh.elements[2 * q + 1]`` (see :func:`pysdic.quadrangle_4_to_triangle_3`).

    **Orientation.** If ``direct`` is True, the elements are counterclockwise seen from
    above (:math:`+z` of the local frame) for increasing coordinates :math:`x` and
    :math:`y`: their normals point towards :math:`+z`.

    The mesh has a UV map (see ``uv_layout`` and ``uv_mode``).

    .. seealso::

        - :func:`pysdic.create_3d_quadrangle_4_heightmap` for the ``quadrangle_4`` mesh
          and the details of the parameters.
        - :func:`pysdic.create_grid_quadrangle_4_mesh` for the details of the grid and
          of the UV layouts.

    Parameters
    ----------
    function: Optional[Callable[[numpy.ndarray, numpy.ndarray], ArrayLike]], optional
        The height :math:`f(x, y)`, called once with the 2D grids of :math:`x` and
        :math:`y` (shape :math:`(n_x, n_y)`). By default, :math:`f = 0` (flat mesh).

    frame: Optional[:class:`py3dframe.Frame`], optional (default: ``None``)
        The local frame of the surface. By default, the canonical frame. Requires the
        optional package ``py3dframe``.

    x_bounds, y_bounds, x_array, y_array, n_x, n_y: optional
        The grid along :math:`x` and :math:`y`: bounds with numbers of vertices, or
        arrays of coordinates (see :func:`pysdic.create_3d_quadrangle_4_heightmap`).

    direct: bool, optional (default: ``True``)
        If True, the elements are counterclockwise seen from above, otherwise clockwise.

    diagonal: str, optional (default: ``"first"``)
        The diagonal used to split the quadrangles: ``"first"``, ``"second"``,
        ``"alternate"`` or ``"random"`` (see :func:`pysdic.quadrangle_4_to_triangle_3`).

    seed: Optional[Union[Integral, numpy.random.Generator]], optional (default: ``None``)
        The seed of ``diagonal="random"``.

    uv_layout, uv_mode: optional
        The UV map (see :func:`pysdic.create_3d_quadrangle_4_heightmap`).

    Returns
    -------
    :class:`pysdic.Mesh`
        The ``triangle_3`` mesh, with :math:`n_x n_y` vertices,
        :math:`2 (n_x - 1)(n_y - 1)` elements and a UV map.

    """
    mesh = create_3d_quadrangle_4_heightmap(
        function, frame=frame, x_bounds=x_bounds, y_bounds=y_bounds, x_array=x_array,
        y_array=y_array, n_x=n_x, n_y=n_y, direct=direct, uv_layout=uv_layout, uv_mode=uv_mode,
    )
    return quadrangle_4_to_triangle_3(mesh, diagonal, seed=seed)


def create_3d_quadrangle_4_cylindrical(
    function: Optional[Callable[[numpy.ndarray, numpy.ndarray], ArrayLike]] = None,
    *,
    frame: Optional[py3dframe.Frame] = None,
    t_bounds: Optional[Tuple[Real, Real]] = None,
    h_bounds: Optional[Tuple[Real, Real]] = None,
    t_array: Optional[ArrayLike] = None,
    h_array: Optional[ArrayLike] = None,
    n_t: Optional[Integral] = None,
    n_h: Optional[Integral] = None,
    direct: bool = True,
    close: bool = False,
    uv_layout: Integral = 0,
    uv_mode: str = "parametric",
) -> Mesh:
    r"""
    Create a 3D ``quadrangle_4`` mesh of a cylindrical surface with radius
    :math:`r = f(\theta, h)`.

    **Local frame.** The surface is defined in the local frame ``frame`` (the canonical
    frame by default): the axis of the cylinder is the :math:`z`-axis, the height
    :math:`h` is measured along it and the angle :math:`\theta` is measured from the
    :math:`x`-axis (towards the :math:`y`-axis). The vertex at :math:`(\theta, h)` is
    :math:`(r \cos\theta, r \sin\theta, h)` in this frame, then the vertices are expressed
    in the canonical frame.

    **Grid.** The angle :math:`\theta` plays the role of :math:`x` and the height
    :math:`h` the role of :math:`y` in :func:`pysdic.create_grid_quadrangle_4_mesh`. The
    grid of vertices is given, for each axis, either by bounds and a number of vertices
    (uniform grid), or by an array of coordinates. The angles can take any values, as long
    as they span at most :math:`2\pi`, for example in :math:`[-\pi, \pi]` (convention of
    the examples) or :math:`[0, 2\pi]`. If ``close`` is True, the last and first angles
    are connected by one more column of elements, and the angles must span less than
    :math:`2\pi`. For a uniform closed grid, use ``t_bounds=(-pi, pi - 2 * pi / n_t)``.

    .. important::

        ``n_t`` and ``n_h`` are numbers of **vertices**, not elements.

    **Indexing.** The vertex at :math:`(\theta_{i_t}, h_{i_h})` is
    ``mesh.coordinates[i_h * n_t + i_t]``. The element between the vertices
    :math:`(i_t, i_h)` and :math:`(i_t + 1, i_h + 1)` is
    ``mesh.elements[i_h * n_{qt} + i_t]``, with :math:`n_{qt} = n_t - 1` elements per row
    (:math:`n_t` if ``close`` is True: the closing element is the last of each row,
    :math:`i_t = n_t - 1`).

    **Orientation.** If ``direct`` is True, the elements are counterclockwise in the
    :math:`(\theta, h)` plane: for increasing angles and heights, their normals point
    away from the axis.

    The mesh has a UV map (see ``uv_layout`` and ``uv_mode``).

    .. seealso::

        - :func:`pysdic.create_3d_triangle_3_cylindrical` for a ``triangle_3`` mesh,
          which can be closed at the ends.
        - :func:`pysdic.create_grid_quadrangle_4_mesh` for the details of the grid and
          of the UV layouts.

    Parameters
    ----------
    function: Optional[Callable[[numpy.ndarray, numpy.ndarray], ArrayLike]], optional
        The radius :math:`f(\theta, h)`, called once with the 2D grids of
        :math:`\theta` and :math:`h` (shape :math:`(n_t, n_h)`), in the order of the axes
        of the grid. It must return a scalar or an array of the same shape. For an
        axisymmetric surface, ignore the first argument (e.g.
        ``lambda t, h: 1 + h**2``). By default, :math:`f = 1`.

    frame: Optional[:class:`py3dframe.Frame`], optional (default: ``None``)
        The local frame of the surface (see above). By default, the canonical frame.
        Requires the optional package ``py3dframe``.

    t_bounds, h_bounds: Optional[Tuple[Real, Real]], optional
        The bounds of the uniform grid along :math:`\theta` and :math:`h` (with ``n_t``
        and ``n_h``).

    t_array, h_array: Optional[ArrayLike], optional
        The coordinates of the grid along :math:`\theta` and :math:`h` (instead of the
        bounds), with at least 2 values.

    n_t, n_h: Optional[Integral], optional
        The numbers of vertices along :math:`\theta` and :math:`h` (:math:`\geq 2`).
        Required with the bounds, checked against the arrays if given.

    direct: bool, optional (default: ``True``)
        If True, the elements are counterclockwise in the :math:`(\theta, h)` plane (see
        above), otherwise clockwise.

    close: bool, optional (default: ``False``)
        If True, the mesh is closed along :math:`\theta`.

    uv_layout: Integral, optional (default: ``0``)
        The UV mapping strategy, between 0 and 7 (see
        :func:`pysdic.create_grid_quadrangle_4_mesh`), with :math:`\theta` as the
        :math:`x` axis of the grid and :math:`h` as the :math:`y` axis.

    uv_mode: str, optional (default: ``"parametric"``)
        How the UV coordinates are distributed between the corners of the grid:

        - ``"parametric"``: proportional to :math:`\theta` and :math:`h` (independent of
          the radius :math:`f`). The texture does not depend on the discretization of the
          grid. The coordinates of the grid must be strictly monotonic. If ``close`` is
          True, the UV coordinate along :math:`\theta` is
          :math:`(\theta - \theta_0) / (\pm 2\pi)`: the closing column of elements goes up
          to the UV coordinate 1.
        - ``"index"``: proportional to the indices of the vertices (uniform in the grid,
          whatever its coordinates).

        Both modes give the same UV map for a uniform grid (closed with
        ``t_bounds=(-pi, pi - 2 * pi / n_t)``). For a unit radius, ``"parametric"``
        preserves the lengths up to the scale of each axis.

    Returns
    -------
    :class:`pysdic.Mesh`
        The ``quadrangle_4`` mesh, with :math:`n_t n_h` vertices and a UV map.

    """
    mesh, _, _ = _cylindrical_mesh(
        function, t_bounds, h_bounds, t_array, h_array, n_t, n_h, direct, close, uv_layout, uv_mode,
    )
    return _local_frame_mesh(mesh, frame, "create_3d_quadrangle_4_cylindrical")


def create_3d_triangle_3_cylindrical(
    function: Optional[Callable[[numpy.ndarray, numpy.ndarray], ArrayLike]] = None,
    *,
    frame: Optional[py3dframe.Frame] = None,
    t_bounds: Optional[Tuple[Real, Real]] = None,
    h_bounds: Optional[Tuple[Real, Real]] = None,
    t_array: Optional[ArrayLike] = None,
    h_array: Optional[ArrayLike] = None,
    n_t: Optional[Integral] = None,
    n_h: Optional[Integral] = None,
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
    Create a 3D ``triangle_3`` mesh of a cylindrical surface with radius
    :math:`r = f(\theta, h)`.

    **Local frame.** The surface is defined in the local frame ``frame`` (the canonical
    frame by default): the axis of the cylinder is the :math:`z`-axis, the height
    :math:`h` is measured along it and the angle :math:`\theta` is measured from the
    :math:`x`-axis (towards the :math:`y`-axis). The vertex at :math:`(\theta, h)` is
    :math:`(r \cos\theta, r \sin\theta, h)` in this frame, then the vertices are expressed
    in the canonical frame. The angle :math:`\theta` plays the role of :math:`x` and the
    height :math:`h` the role of :math:`y` in :func:`pysdic.create_grid_quadrangle_4_mesh`.
    If ``close`` is True, the mesh is closed along :math:`\theta`. The angles can take any
    values, as long as they span at most :math:`2\pi` (less than :math:`2\pi` with
    ``close``), for example in :math:`[-\pi, \pi]`.

    .. important::

        ``n_t`` and ``n_h`` are numbers of **vertices**, not elements.

    **Indexing.** Without ``stick``, the vertex at :math:`(\theta_{i_t}, h_{i_h})` is
    ``mesh.coordinates[i_h * n_t + i_t]``, and the quadrangle of the grid between the
    vertices :math:`(i_t, i_h)` and :math:`(i_t + 1, i_h + 1)`, of index
    :math:`q = i_h n_{qt} + i_t` (with :math:`n_{qt} = n_t - 1`, or :math:`n_t` if
    ``close`` is True), is split into the triangles ``mesh.elements[2 * q]`` and
    ``mesh.elements[2 * q + 1]`` (see :func:`pysdic.quadrangle_4_to_triangle_3`).

    **Stick.** If ``stick`` is True, the vertices on the axis (radius lower than
    ``stick_eps``) are merged: at each height, they are replaced by a single vertex on the
    axis. The triangles that become degenerate are removed, and the unused vertices too,
    so the indexing above is no longer valid. Use it to close the ends of a surface of
    revolution (e.g. a sphere with :math:`f(\theta, h) = \sqrt{1 - h^2}` and
    :math:`h \in [-1, 1]`).

    **Orientation.** If ``direct`` is True, the elements are counterclockwise in the
    :math:`(\theta, h)` plane: for increasing angles and heights, their normals point
    away from the axis.

    The mesh has a UV map (see ``uv_layout`` and ``uv_mode``).

    .. seealso::

        - :func:`pysdic.create_3d_quadrangle_4_cylindrical` for the ``quadrangle_4`` mesh
          and the details of the parameters.
        - :func:`pysdic.create_grid_quadrangle_4_mesh` for the details of the grid and
          of the UV layouts.

    Parameters
    ----------
    function: Optional[Callable[[numpy.ndarray, numpy.ndarray], ArrayLike]], optional
        The radius :math:`f(\theta, h)`, called once with the 2D grids of
        :math:`\theta` and :math:`h` (shape :math:`(n_t, n_h)`). By default, :math:`f = 1`.

    frame: Optional[:class:`py3dframe.Frame`], optional (default: ``None``)
        The local frame of the surface. By default, the canonical frame. Requires the
        optional package ``py3dframe``.

    t_bounds, h_bounds, t_array, h_array, n_t, n_h: optional
        The grid along :math:`\theta` and :math:`h`: bounds with numbers of vertices, or
        arrays of coordinates (see :func:`pysdic.create_3d_quadrangle_4_cylindrical`).

    direct: bool, optional (default: ``True``)
        If True, the elements are counterclockwise in the :math:`(\theta, h)` plane,
        otherwise clockwise.

    close: bool, optional (default: ``False``)
        If True, the mesh is closed along :math:`\theta`.

    stick: bool, optional (default: ``False``)
        If True, the vertices on the axis are merged (see above).

    stick_eps: Real, optional (default: ``1e-6``)
        The radius below which a vertex is on the axis (non-negative).

    diagonal: str, optional (default: ``"first"``)
        The diagonal used to split the quadrangles: ``"first"``, ``"second"``,
        ``"alternate"`` or ``"random"`` (see :func:`pysdic.quadrangle_4_to_triangle_3`).

    seed: Optional[Union[Integral, numpy.random.Generator]], optional (default: ``None``)
        The seed of ``diagonal="random"``.

    uv_layout, uv_mode: optional
        The UV map (see :func:`pysdic.create_3d_quadrangle_4_cylindrical`).

    Returns
    -------
    :class:`pysdic.Mesh`
        The ``triangle_3`` mesh, with a UV map.

    """
    stick = _validate_bool(stick, "stick")
    stick_eps = _validate_real(stick_eps, "stick_eps", non_negative=True, finite=True)
    mesh, n_t, n_h = _cylindrical_mesh(
        function, t_bounds, h_bounds, t_array, h_array, n_t, n_h, direct, close, uv_layout, uv_mode,
    )
    mesh = quadrangle_4_to_triangle_3(mesh, diagonal, seed=seed)

    if stick:
        # Vertex index i_h * n_t + i_t (local frame): merge the vertices on the axis at each height
        coordinates = mesh.vertices._coordinates.copy()
        on_axis = numpy.linalg.norm(coordinates[:, :2], axis=1) < stick_eps  # (N_v,)
        on_axis_grid = on_axis.reshape((n_h, n_t))
        mapping = numpy.arange(mesh.n_vertices)
        for i_h in numpy.flatnonzero(on_axis_grid.any(axis=1)):
            merged = i_h * n_t + numpy.flatnonzero(on_axis_grid[i_h])
            mapping[merged] = merged[0]
        coordinates[on_axis, :2] = 0.0

        mesh.coordinates = coordinates
        mesh.elements = mapping[mesh.connectivity._elements]
        mesh = mesh.remove_degenerate_elements()  # The methods return a new mesh
        mesh = mesh.remove_unused_vertices()

    return _local_frame_mesh(mesh, frame, "create_3d_triangle_3_cylindrical")


def create_3d_quadrangle_4_spherical(
    function: Optional[Callable[[numpy.ndarray, numpy.ndarray], ArrayLike]] = None,
    *,
    frame: Optional[py3dframe.Frame] = None,
    lon_bounds: Optional[Tuple[Real, Real]] = None,
    lat_bounds: Optional[Tuple[Real, Real]] = None,
    lon_array: Optional[ArrayLike] = None,
    lat_array: Optional[ArrayLike] = None,
    n_lon: Optional[Integral] = None,
    n_lat: Optional[Integral] = None,
    direct: bool = True,
    close: bool = False,
    uv_layout: Integral = 0,
    uv_mode: str = "parametric",
) -> Mesh:
    r"""
    Create a 3D ``quadrangle_4`` mesh of a spherical surface with radius
    :math:`r = f(\phi, \lambda)`.

    **Local frame.** The surface is defined in the local frame ``frame`` (the canonical
    frame by default), centered on its origin: :math:`\lambda` is the latitude, measured
    from the plane :math:`(x, y)` towards the :math:`z`-axis (between :math:`-\pi/2`, south
    pole, and :math:`\pi/2`, north pole), and :math:`\phi` is the longitude, measured from
    the :math:`x`-axis towards the :math:`y`-axis.
    The vertex at :math:`(\phi, \lambda)` is
    :math:`(r \cos\lambda \cos\phi, r \cos\lambda \sin\phi, r \sin\lambda)` in this frame,
    then the vertices are expressed in the canonical frame.

    **Grid.** The longitude :math:`\phi` plays the role of :math:`x` and the latitude
    :math:`\lambda` the role of :math:`y` in :func:`pysdic.create_grid_quadrangle_4_mesh`.
    The grid of vertices is given, for each axis, either by bounds and a number of
    vertices (uniform grid), or by an array of coordinates. The longitudes can take any
    values, as long as they span at most :math:`2\pi`, for example in
    :math:`[-\pi, \pi]` (convention of the examples) or :math:`[0, 2\pi]`. If ``close``
    is True, the last and first longitudes are connected by one more column of elements,
    and the longitudes must span less than :math:`2\pi`. For a uniform closed grid, use
    ``lon_bounds=(-pi, pi - 2 * pi / n_lon)``. The mesh is not closed
    at the poles: use :func:`pysdic.create_3d_triangle_3_spherical` for a closed sphere.

    .. important::

        ``n_lat`` and ``n_lon`` are numbers of **vertices**, not elements.

    **Indexing.** The vertex at :math:`(\phi_{i_{lon}}, \lambda_{i_{lat}})` is
    ``mesh.coordinates[i_lat * n_lon + i_lon]``: with increasing latitudes, from the
    southern ring to the northern one, each ring going east. The element between the
    vertices :math:`(i_{lon}, i_{lat})` and :math:`(i_{lon} + 1, i_{lat} + 1)` is
    ``mesh.elements[i_lat * n_qlon + i_lon]``, with :math:`n_{qlon} = n_{lon} - 1`
    elements per ring (:math:`n_{lon}` if ``close`` is True: the closing element is the
    last of each ring, :math:`i_{lon} = n_{lon} - 1`).

    **Orientation.** If ``direct`` is True, the elements are counterclockwise in the
    :math:`(\phi, \lambda)` plane: for increasing longitudes and latitudes, their normals
    point outwards (away from the center).

    **UV map.** The mesh has a UV map (see ``uv_layout`` and ``uv_mode``). With the
    default ``uv_layout=0`` and increasing coordinates, an equirectangular texture (north
    at the top, east to the right) is mapped with the right orientation.

    .. seealso::

        - :func:`pysdic.create_3d_triangle_3_spherical` for a ``triangle_3`` mesh,
          which can be closed at the poles.
        - :func:`pysdic.create_grid_quadrangle_4_mesh` for the details of the grid and
          of the UV layouts.

    Parameters
    ----------
    function: Optional[Callable[[numpy.ndarray, numpy.ndarray], ArrayLike]], optional
        The radius :math:`f(\phi, \lambda)`, called once with the 2D grids of
        :math:`\phi` and :math:`\lambda` (shape :math:`(n_{lon}, n_{lat})`), in the order
        of the axes of the grid. It must return a scalar or an array of the same shape.
        By default, :math:`f = 1`.

    frame: Optional[:class:`py3dframe.Frame`], optional (default: ``None``)
        The local frame of the surface (see above). By default, the canonical frame.
        Requires the optional package ``py3dframe``.

    lon_bounds, lat_bounds: Optional[Tuple[Real, Real]], optional
        The bounds of the uniform grid along :math:`\phi` and :math:`\lambda` (with
        ``n_lon`` and ``n_lat``).

    lon_array, lat_array: Optional[ArrayLike], optional
        The coordinates of the grid along :math:`\phi` and :math:`\lambda` (instead of
        the bounds), with at least 2 values.

    n_lon, n_lat: Optional[Integral], optional
        The numbers of vertices along :math:`\phi` and :math:`\lambda` (:math:`\geq 2`).
        Required with the bounds, checked against the arrays if given.

    direct: bool, optional (default: ``True``)
        If True, the elements are counterclockwise in the :math:`(\phi, \lambda)` plane
        (see above), otherwise clockwise.

    close: bool, optional (default: ``False``)
        If True, the mesh is closed along :math:`\phi`.

    uv_layout: Integral, optional (default: ``0``)
        The UV mapping strategy, between 0 and 7 (see
        :func:`pysdic.create_grid_quadrangle_4_mesh`), with :math:`\phi` as the
        :math:`x` axis of the grid and :math:`\lambda` as the :math:`y` axis.

    uv_mode: str, optional (default: ``"parametric"``)
        How the UV coordinates are distributed between the corners of the grid. The
        radius :math:`f` is never used: a change of radius is a deformation of the unit
        sphere that the texture follows.

        - ``"parametric"``: proportional to :math:`\phi` and :math:`\lambda`
          (equirectangular projection). The texture does not depend on the discretization
          of the grid, but it is stretched along :math:`\phi` by :math:`1 / \cos\lambda`
          near the poles.
        - ``"parametric-angle"``: proportional to :math:`\phi` and to the isometric
          latitude :math:`\psi = \ln \tan(\pi/4 + \lambda/2)` (Mercator projection), which
          preserves the angles on the unit sphere: the texture is not stretched in one
          direction, only scaled (smaller near the poles). The latitudes must be strictly
          between :math:`-\pi/2` and :math:`\pi/2`. The angles are exactly preserved only if
          the image has the aspect ratio of the projected grid,
          :math:`\text{width} / \text{height} = L_\phi / L_\psi` with :math:`L_\phi = 2\pi`
          if ``close`` else :math:`|\phi_{n_{lon} - 1} - \phi_0|` and
          :math:`L_\psi = |\psi(\lambda_{n_{lat} - 1}) - \psi(\lambda_0)|` (inverse ratio
          with ``uv_layout`` in 1, 2, 4, 6).
        - ``"index"``: proportional to the indices of the vertices (uniform in the grid,
          whatever its coordinates).

        With ``"parametric"`` and ``"parametric-angle"``, the coordinates of the grid must
        be strictly monotonic (with ``close``, the closing column of elements goes up to the
        UV coordinate 1).

    Returns
    -------
    :class:`pysdic.Mesh`
        The ``quadrangle_4`` mesh, with :math:`n_{lon} n_{lat}` vertices and a UV map.

    """
    mesh, _, _, _ = _spherical_mesh(
        function, lon_bounds, lat_bounds, lon_array, lat_array, n_lon, n_lat, direct, close, uv_layout, uv_mode,
    )
    return _local_frame_mesh(mesh, frame, "create_3d_quadrangle_4_spherical")


def create_3d_triangle_3_spherical(
    function: Optional[Callable[[numpy.ndarray, numpy.ndarray], ArrayLike]] = None,
    *,
    frame: Optional[py3dframe.Frame] = None,
    lon_bounds: Optional[Tuple[Real, Real]] = None,
    lat_bounds: Optional[Tuple[Real, Real]] = None,
    lon_array: Optional[ArrayLike] = None,
    lat_array: Optional[ArrayLike] = None,
    n_lon: Optional[Integral] = None,
    n_lat: Optional[Integral] = None,
    direct: bool = True,
    close: bool = False,
    add_south: bool = False,
    add_north: bool = False,
    diagonal: str = "first",
    seed: Optional[Union[Integral, numpy.random.Generator]] = None,
    uv_layout: Integral = 0,
    uv_mode: str = "parametric",
) -> Mesh:
    r"""
    Create a 3D ``triangle_3`` mesh of a spherical surface with radius
    :math:`r = f(\phi, \lambda)`, optionally closed at the poles.

    **Local frame.** The surface is defined in the local frame ``frame`` (the canonical
    frame by default), centered on its origin: :math:`\lambda` is the latitude, measured
    from the plane :math:`(x, y)` towards the :math:`z`-axis (between :math:`-\pi/2`, south
    pole, and :math:`\pi/2`, north pole), and :math:`\phi` is the longitude, measured from
    the :math:`x`-axis towards the :math:`y`-axis.
    The vertex at :math:`(\phi, \lambda)`
    is :math:`(r \cos\lambda \cos\phi, r \cos\lambda \sin\phi, r \sin\lambda)` in this
    frame, then the vertices are expressed in the canonical frame. The longitude plays the
    role of :math:`x` and the latitude the role of :math:`y` in
    :func:`pysdic.create_grid_quadrangle_4_mesh`. If ``close`` is True, the mesh is closed
    along :math:`\phi`. The longitudes can take any values, as long as they span at most
    :math:`2\pi` (less than :math:`2\pi` with ``close``), for example in
    :math:`[-\pi, \pi]`.

    **Poles.** If ``add_south`` (``add_north``) is True, a vertex is added at the south
    pole :math:`\lambda = -\pi/2` (north pole :math:`\lambda = \pi/2`), with the radius
    :math:`f(\phi, -\pi/2)` (:math:`f(\phi, \pi/2)`) averaged over the longitudes, and
    connected to the ring of the lowest (highest) latitude by a fan of triangles. For a
    closed sphere, use latitudes strictly between :math:`-\pi/2` and :math:`\pi/2`, with
    ``close``, ``add_south`` and ``add_north`` True.

    .. important::

        ``n_lat`` and ``n_lon`` are numbers of **vertices**, not elements.

    **Indexing.** Let :math:`s = 1` if ``add_south`` is True, :math:`0` otherwise. The
    south pole is ``mesh.coordinates[0]``, the vertex at
    :math:`(\phi_{i_{lon}}, \lambda_{i_{lat}})` is
    ``mesh.coordinates[i_lat * n_lon + i_lon + s]`` and the north pole is
    ``mesh.coordinates[-1]``. The elements are, in this order:

    - the south fan, ``mesh.elements[:n_qlon]`` (if ``add_south``),
    - the triangles of the grid: the quadrangle between the vertices
      :math:`(i_{lon}, i_{lat})` and :math:`(i_{lon} + 1, i_{lat} + 1)`, of index
      :math:`q = i_{lat} n_{qlon} + i_{lon}`, gives the triangles
      ``mesh.elements[2 * q + s * n_qlon]`` and ``mesh.elements[2 * q + 1 + s * n_qlon]``
      (see :func:`pysdic.quadrangle_4_to_triangle_3`),
    - the north fan, ``mesh.elements[-n_qlon:]`` (if ``add_north``),

    with :math:`n_{qlon} = n_{lon} - 1` elements per ring (:math:`n_{lon}` if ``close``
    is True).

    **Orientation.** If ``direct`` is True, the elements are counterclockwise in the
    :math:`(\phi, \lambda)` plane: for increasing longitudes and latitudes, their normals
    point outwards (away from the center). The pole triangles have the orientation of the
    neighboring triangles.

    **UV map.** The mesh has a UV map (see ``uv_layout`` and ``uv_mode``). With the
    default ``uv_layout=0`` and increasing coordinates, an equirectangular texture (north
    at the top, east to the right) is mapped with the right orientation. In each pole
    triangle, the pole takes the middle of the UV coordinates of the two other vertices:
    the texture is not stretched over the pole caps.

    .. seealso::

        - :func:`pysdic.create_3d_quadrangle_4_spherical` for the ``quadrangle_4`` mesh
          and the details of the parameters.
        - :func:`pysdic.create_grid_quadrangle_4_mesh` for the details of the grid and
          of the UV layouts.

    Parameters
    ----------
    function: Optional[Callable[[numpy.ndarray, numpy.ndarray], ArrayLike]], optional
        The radius :math:`f(\phi, \lambda)`, called with the 2D grids of :math:`\phi`
        and :math:`\lambda` (shape :math:`(n_{lon}, n_{lat})`), and with 2D grids of shape
        :math:`(n_{lon}, 1)` for each added pole. It must return a scalar or an array of
        the same shape as its inputs. By default, :math:`f = 1`.

    frame: Optional[:class:`py3dframe.Frame`], optional (default: ``None``)
        The local frame of the surface. By default, the canonical frame. Requires the
        optional package ``py3dframe``.

    lon_bounds, lat_bounds, lon_array, lat_array, n_lon, n_lat: optional
        The grid along :math:`\phi` and :math:`\lambda`: bounds with numbers of vertices,
        or arrays of coordinates (see :func:`pysdic.create_3d_quadrangle_4_spherical`).

    direct: bool, optional (default: ``True``)
        If True, the elements are counterclockwise in the :math:`(\phi, \lambda)` plane,
        otherwise clockwise.

    close: bool, optional (default: ``False``)
        If True, the mesh is closed along :math:`\phi`.

    add_south: bool, optional (default: ``False``)
        If True, the south pole is added (first vertex). The lowest latitude must be
        greater than :math:`-\pi/2`.

    add_north: bool, optional (default: ``False``)
        If True, the north pole is added (last vertex). The highest latitude must be
        lower than :math:`\pi/2`.

    diagonal: str, optional (default: ``"first"``)
        The diagonal used to split the quadrangles: ``"first"``, ``"second"``,
        ``"alternate"`` or ``"random"`` (see :func:`pysdic.quadrangle_4_to_triangle_3`).

    seed: Optional[Union[Integral, numpy.random.Generator]], optional (default: ``None``)
        The seed of ``diagonal="random"``.

    uv_layout, uv_mode: optional
        The UV map (see :func:`pysdic.create_3d_quadrangle_4_spherical`).

    Returns
    -------
    :class:`pysdic.Mesh`
        The ``triangle_3`` mesh, with a UV map.

    Raises
    ------
    ValueError
        If a pole is added and the latitudes are not monotonic, or reach this pole.

    Examples
    --------
    A closed unit sphere.

    .. code-block:: python
        :linenos:

        import numpy
        from pysdic import create_3d_triangle_3_spherical

        n_lon = 20
        mesh = create_3d_triangle_3_spherical(
            lon_bounds=(-numpy.pi, numpy.pi - 2 * numpy.pi / n_lon), n_lon=n_lon,
            lat_bounds=(-numpy.pi / 2 + 0.1, numpy.pi / 2 - 0.1), n_lat=10, close=True,
            add_south=True, add_north=True,
        )
        print(mesh.n_vertices, mesh.n_elements)  # 202 400
        print(mesh.coordinates[0], mesh.coordinates[-1])  # [ 0.  0. -1.] [0. 0. 1.]

    """
    close = _validate_bool(close, "close")
    direct = _validate_bool(direct, "direct")
    add_south = _validate_bool(add_south, "add_south")
    add_north = _validate_bool(add_north, "add_north")
    quadrangle_mesh, lat, lon, vertices_uv = _spherical_mesh(
        function, lon_bounds, lat_bounds, lon_array, lat_array, n_lon, n_lat, direct, close, uv_layout, uv_mode,
    )  # vertices_uv: (n_lon (+1 if close), n_lat, 2), the closing edge uses the fictive column n_lon
    mesh = quadrangle_4_to_triangle_3(quadrangle_mesh, diagonal, seed=seed)
    n_lon, n_lat = lon.size, lat.size

    # Ring of each pole: the first or the last ring of the grid (monotonic latitudes)
    def pole_ring(name: str, ring: int, limit: float) -> int:
        other = n_lat - 1 - ring
        if not ((lat[ring] < lat[other]) if limit < 0 else (lat[ring] > lat[other])):
            ring, other = other, ring
        extreme = lat.min() if limit < 0 else lat.max()
        if lat[ring] != extreme:
            raise ValueError(f"The latitudes must be monotonic to add the {name} pole.")
        if (limit < 0 and not lat[ring] > limit) or (limit > 0 and not lat[ring] < limit):
            raise ValueError(
                f"The latitudes must not reach the {name} pole to add it. Got the latitude {lat[ring]}."
            )
        return ring

    poles = []  # (name, ring, latitude of the pole)
    if add_south:
        poles.append(("south", pole_ring("south", 0, -0.5 * numpy.pi), -0.5 * numpy.pi))
    if add_north:
        poles.append(("north", pole_ring("north", n_lat - 1, 0.5 * numpy.pi), 0.5 * numpy.pi))

    # Ring edges (a, b) of the fans (local indices of the grid), with the UV coordinates of a and b
    i_lon = numpy.arange(n_lon if close else n_lon - 1)
    next_lon = (i_lon + 1) % n_lon
    next_uv = i_lon + 1  # The closing edge uses the fictive column n_lon of the UV grid
    s = 1 if add_south else 0
    n_grid = n_lon * n_lat
    fans = {}
    for name, ring, pole_lat in poles:
        radius = _evaluate(
            function, 1.0, lon[:, numpy.newaxis], numpy.full((n_lon, 1), pole_lat), "function"
        ).mean()  # 2D grids (n_lon, 1), as the grids (n_lon, n_lat) of the surface
        pole_index = 0 if name == "south" else n_grid + s
        a, b = ring * n_lon + i_lon + s, ring * n_lon + next_lon + s
        uv_a, uv_b = vertices_uv[i_lon, ring], vertices_uv[next_uv, ring]  # (n_fan, 2)
        uv_pole = 0.5 * (uv_a + uv_b)
        pole = numpy.full(i_lon.size, pole_index)
        # The ring edge a -> b is used as a -> b by the quadrangles of the first ring if direct, and of the
        # last ring if not direct, so the fan must use it as b -> a (and conversely).
        if direct == (ring == 0):
            triangles, uvmap = numpy.stack((pole, b, a), axis=1), numpy.concatenate((uv_pole, uv_b, uv_a), axis=1)
        else:
            triangles, uvmap = numpy.stack((pole, a, b), axis=1), numpy.concatenate((uv_pole, uv_a, uv_b), axis=1)
        fans[name] = (numpy.array([[0.0, 0.0, radius * numpy.sin(pole_lat)]]), triangles, uvmap)

    # South pole, grid, north pole (vertices and elements)
    coordinates, elements, uvmaps = [], [], []
    for name, grid_part in (("south", None), ("grid", True), ("north", None)):
        if grid_part:
            coordinates.append(mesh.vertices._coordinates)
            elements.append(mesh.connectivity._elements + s)
            uvmaps.append(mesh.uvmap)
        elif name in fans:
            pole_coordinates, triangles, uvmap = fans[name]
            coordinates.append(pole_coordinates)
            elements.append(triangles)
            uvmaps.append(uvmap)

    mesh = Mesh(numpy.concatenate(coordinates), numpy.concatenate(elements), element_type="triangle_3")
    mesh.uvmap = numpy.concatenate(uvmaps)
    return _local_frame_mesh(mesh, frame, "create_3d_triangle_3_spherical")