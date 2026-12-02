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

from typing import Optional, Tuple, Callable
from numpy.typing import ArrayLike
from numbers import Integral

import numpy

from .._validation import (
    _validate_bool,
    _validate_integer,
    _as_array,
)
from .mesh import Mesh


# =============================================================================
# Internal helpers, shared by the mesh generators (create_2D_surface_meshes, create_3D_surface_meshes):
# axes of the grids, UV fractions and the quadrangle_4 mesh of a grid of vertices.
# =============================================================================


def _validate_uv_layout(uv_layout: Integral) -> int:
    # UV mapping strategy: an integer in [0, 7]
    uv_layout = _validate_integer(uv_layout, "uv_layout", min_value=0)
    if uv_layout > 7:
        raise ValueError(f"Input 'uv_layout' must be an integer between 0 and 7. Got {uv_layout}.")
    return uv_layout


_UV_MODES = ("index", "parametric")
_UV_MODES_ANGLE = ("index", "parametric", "parametric-angle")


def _validate_uv_mode(uv_mode: str, allowed: Tuple[str, ...]) -> str:
    # UV mode: one of the allowed strings
    if not isinstance(uv_mode, str):
        raise TypeError(f"Input 'uv_mode' must be a string. Got type {type(uv_mode)}.")
    if uv_mode not in allowed:
        raise ValueError(f"Input 'uv_mode' must be one of {allowed}. Got {uv_mode!r}.")
    return uv_mode


def _index_uv_fractions(n: int, connect: bool) -> numpy.ndarray:
    # UV fractions of the "index" mode along one axis: (n,), or (n + 1,) with the fictive vertex of a connected axis
    m = n + 1 if connect else n
    return numpy.arange(m, dtype=numpy.float64) / (m - 1)


def _parametric_uv_fractions(values: numpy.ndarray, name: str, period: Optional[float] = None) -> numpy.ndarray:
    # UV fractions of the "parametric" mode along one axis: the coordinates (n,) normalized between the first
    # and the last vertices, or, for a closed axis, (n + 1,) normalized by the period (fictive vertex at
    # values[0] +/- period, fraction 1)
    delta = numpy.diff(values)
    if not (numpy.all(delta > 0) or numpy.all(delta < 0)):
        raise ValueError(
            f"The coordinates along {name} must be strictly monotonic for a parametric UV map "
            f"(use uv_mode='index' for any coordinates)."
        )
    if period is None:
        return (values - values[0]) / (values[-1] - values[0])
    span = abs(values[-1] - values[0])
    if span >= period:
        raise ValueError(
            f"The coordinates along {name} must span less than {period} to close the mesh with a parametric "
            f"UV map. Got a span of {span}."
        )
    return numpy.append((values - values[0]) / (numpy.sign(delta[0]) * period), 1.0)


def _uv_fractions(
    uv_mode: str,
    values: numpy.ndarray,
    connect: bool,
    name: str,
    period: Optional[float] = None,
    conformal: Optional[Callable[[numpy.ndarray], numpy.ndarray]] = None,
) -> numpy.ndarray:
    # UV fractions along one axis of a grid with the parametric coordinates values (n,). conformal is the
    # change of variable of the "parametric-angle" mode along this axis (None: same as "parametric")
    if uv_mode == "index":
        return _index_uv_fractions(values.size, connect)
    if uv_mode == "parametric-angle" and conformal is not None:
        values = conformal(values)
    if connect and period is None:
        raise ValueError(f"A connected axis ({name}) needs a period for a parametric UV map.")
    return _parametric_uv_fractions(values, name, period if connect else None)


def _check_angle_span(values: numpy.ndarray, close: bool, name: str) -> None:
    # The angles along a periodic axis can take any values, but must span at most 2 pi (the surface would
    # overlap itself), and less than 2 pi to close the axis (the closing elements would be degenerate)
    span = float(numpy.ptp(values))
    if span > 2 * numpy.pi or (close and span >= 2 * numpy.pi):
        raise ValueError(
            f"The angles along {name} must span {'less than' if close else 'at most'} 2 pi"
            f"{' to close the mesh' if close else ''}. Got a span of {span}."
        )


def _grid_axis(
    bounds: Optional[Tuple[Real, Real]],
    array: Optional[ArrayLike],
    n: Optional[Integral],
    names: Tuple[str, str, str],
) -> numpy.ndarray:
    # Coordinates (n,) along one axis of a grid, from (bounds, n) or from an array (n checked if given)
    bounds_name, array_name, n_name = names
    if (bounds is None) == (array is None):
        raise ValueError(f"Exactly one of '{bounds_name}' and '{array_name}' must be given.")
    n = _validate_integer(n, n_name, min_value=2, allow_none=True)
    if bounds is not None:
        if n is None:
            raise ValueError(f"Input '{n_name}' must be given with '{bounds_name}'.")
        bounds = _as_array(bounds, bounds_name, numpy.float64, shape=(2,), finite=True)
        if bounds[0] == bounds[1]:
            raise ValueError(f"Input '{bounds_name}' must contain two different values. Got {bounds.tolist()}.")
        return numpy.linspace(bounds[0], bounds[1], n)
    array = _as_array(array, array_name, numpy.float64, shape=(None,), shape_hint=f"({n_name},)", finite=True)
    if array.size < 2:
        raise ValueError(f"Input '{array_name}' must contain at least 2 values. Got {array.size}.")
    if n is not None and array.size != n:
        raise ValueError(f"Input '{array_name}' must contain {n_name}={n} values. Got {array.size}.")
    return array


def _create_vertices_uvmap(fx: numpy.ndarray, fy: numpy.ndarray, uv_layout: int) -> numpy.ndarray:
    # UV coordinates (n_x, n_y, 2) of a grid of vertices from the UV fractions along its two axes, fx (n_x,)
    # and fy (n_y,) from 0 (first vertex) to 1 (last vertex), with the strategy uv_layout in [0, 7]. The
    # strategies (corners of the image <-> corners of the grid) are described in the documentation of
    # create_grid_quadrangle_4_mesh (below).
    # Set the UV mapping strategy (list of 3D points -> [(0,0) ; (Nx,0) ; (0,Ny) ; (Nx,Ny)])
    lower_left = numpy.array([0.0, 0.0])
    upper_left = numpy.array([0.0, 1.0])
    lower_right = numpy.array([1.0, 0.0])
    upper_right = numpy.array([1.0, 1.0])

    if uv_layout == 0:
        uv_mapping = [lower_left, lower_right, upper_left, upper_right]
    elif uv_layout == 1:
        uv_mapping = [lower_left, upper_left, lower_right, upper_right]
    elif uv_layout == 2:
        uv_mapping = [upper_left, lower_left, upper_right, lower_right]
    elif uv_layout == 3:
        uv_mapping = [upper_left, upper_right, lower_left, lower_right]
    elif uv_layout == 4:
        uv_mapping = [lower_right, upper_right, lower_left, upper_left]
    elif uv_layout == 5:
        uv_mapping = [lower_right, lower_left, upper_right, upper_left]
    elif uv_layout == 6:
        uv_mapping = [upper_right, lower_right, upper_left, lower_left]
    elif uv_layout == 7:
        uv_mapping = [upper_right, upper_left, lower_right, lower_left]

    # Compute the UV mapping coordinates
    fx = numpy.asarray(fx, dtype=numpy.float64)  # (n_x,)
    fy = numpy.asarray(fy, dtype=numpy.float64)  # (n_y,)
    uv_fx = fx[:, numpy.newaxis].repeat(fy.size, axis=1)  # (n_x, n_y)
    uv_fy = fy[numpy.newaxis, :].repeat(fx.size, axis=0)  # (n_x, n_y)

    U = (
        uv_mapping[0][0]
        + uv_fx * (uv_mapping[1][0] - uv_mapping[0][0])
        + uv_fy * (uv_mapping[2][0] - uv_mapping[0][0])
    )  # (n_x, n_y)
    V = (
        uv_mapping[0][1]
        + uv_fx * (uv_mapping[1][1] - uv_mapping[0][1])
        + uv_fy * (uv_mapping[2][1] - uv_mapping[0][1])
    )  # (n_x, n_y)
    UV = numpy.stack((U, V), axis=2)  # (n_x, n_y, 2)
    return UV


def _create_grid_quadrangle_4_mesh(
    vertices: ArrayLike,
    *,
    x_connect: bool = False,
    y_connect: bool = False,
    x_swap: bool = False,
    y_swap: bool = False,
    direct: bool = True,
    uv_layout: Integral = 0,
    uv_fx: Optional[numpy.ndarray] = None,
    uv_fy: Optional[numpy.ndarray] = None,
) -> Mesh:
    # Implementation of create_grid_quadrangle_4_mesh with the UV fractions along the two axes of the grid
    # (n_x,) and (n_y,), or (n_x + 1,) and (n_y + 1,) for the connected axes (fictive vertex, fraction 1).
    # None: the "index" mode (uniform fractions)
    vertices = _as_array(vertices, "vertices", numpy.float64, shape=(None, None, None), shape_hint="(n_x, n_y, E)", finite=False)
    if vertices.shape[0] < 2 or vertices.shape[1] < 2 or vertices.shape[2] < 1:
        raise ValueError(
            f"Input 'vertices' must have a shape (n_x, n_y, E) with n_x, n_y >= 2 and E >= 1. "
            f"Got shape {vertices.shape}."
        )
    x_connect = _validate_bool(x_connect, "x_connect")
    y_connect = _validate_bool(y_connect, "y_connect")
    x_swap = _validate_bool(x_swap, "x_swap")
    y_swap = _validate_bool(y_swap, "y_swap")
    direct = _validate_bool(direct, "direct")
    uv_layout = _validate_uv_layout(uv_layout)
    if x_swap and not x_connect:
        raise ValueError("Input 'x_swap' can only be True if 'x_connect' is True.")
    if y_swap and not y_connect:
        raise ValueError("Input 'y_swap' can only be True if 'y_connect' is True.")

    # Initialize the connectivity and properties
    n_x, n_y, _ = vertices.shape
    n_x_quads = n_x - 1
    n_y_quads = n_y - 1
    if x_connect:
        n_x_quads += 1
    if y_connect:
        n_y_quads += 1
    quads = numpy.zeros((n_x_quads, n_y_quads, 4), dtype=numpy.int64)
    quads_uv = numpy.zeros((n_x_quads, n_y_quads, 4, 2), dtype=numpy.float64)

    # Create the uv mapping for the vertices (with the fictive column/row of the connected axes)
    uv_n_x = n_x + 1 if x_connect else n_x
    uv_n_y = n_y + 1 if y_connect else n_y
    uv_fx = _index_uv_fractions(n_x, x_connect) if uv_fx is None else uv_fx
    uv_fy = _index_uv_fractions(n_y, y_connect) if uv_fy is None else uv_fy
    if uv_fx.shape != (uv_n_x,) or uv_fy.shape != (uv_n_y,):
        raise ValueError(
            f"The UV fractions must have the shapes ({uv_n_x},) and ({uv_n_y},). "
            f"Got {uv_fx.shape} and {uv_fy.shape}."
        )
    extended_vertices_uv_map = _create_vertices_uvmap(uv_fx, uv_fy, uv_layout)  # (uv_n_x, uv_n_y, 2)
    vertices_uv_map = extended_vertices_uv_map[:n_x, :n_y]  # (n_x, n_y, 2)

    # Vertex and element indexing (n_x = 5, n_y = 3, no connection):
    #
    #   vertices                     elements
    #   10 -- 11 -- 12 -- 13 -- 14   o -- o -- o -- o -- o
    #   |     |     |     |     |    | 04 | 05 | 06 | 07 |
    #   05 -- 06 -- 07 -- 08 -- 09   o -- o -- o -- o -- o
    #   |     |     |     |     |    | 00 | 01 | 02 | 03 |
    #   00 -- 01 -- 02 -- 03 -- 04   o -- o -- o -- o -- o
    #
    # Vertex (i_X, i_Y): i_Y * n_x + i_X. Element with lower-left vertex (i_X, i_Y): i_Y * n_qx + i_X, with
    # n_qx = n_x - 1 (+ 1 if x_connect) (Fortran order of the (n_qx, n_qy) array of quadrangles below).
    # x_connect: the element connecting the last column to the first one is the last of each row
    # (i_X = n_x - 1). y_connect: the elements connecting the last row to the first one are the last row
    # (i_Y = n_y - 1). Both: the corner element is the last one.

    index = lambda i_X, i_Y: i_Y * n_x + i_X
    idx = numpy.fromfunction(index, (n_x, n_y), dtype=int)  # (n_x, n_y)

    # Create the quadrilateral connectivity (no connect option)
    bottom_left_idx = idx[:-1, :-1]  # (n_x-1, n_y-1)
    bottom_right_idx = idx[1:, :-1]  # (n_x-1, n_y-1)
    top_left_idx = idx[:-1, 1:]  # (n_x-1, n_y-1)
    top_right_idx = idx[1:, 1:]  # (n_x-1, n_y-1)

    bottom_left_uv = vertices_uv_map[:-1, :-1]  # (n_x-1, n_y-1, 2)
    bottom_right_uv = vertices_uv_map[1:, :-1]  # (n_x-1, n_y-1, 2)
    top_left_uv = vertices_uv_map[:-1, 1:]  # (n_x-1, n_y-1, 2)
    top_right_uv = vertices_uv_map[1:, 1:]  # (n_x-1, n_y-1, 2)

    # All the quadrangles are built counterclockwise, then reversed at the end if not direct
    quads[0 : n_x - 1, 0 : n_y - 1] = numpy.stack(
        (bottom_left_idx, bottom_right_idx, top_right_idx, top_left_idx), axis=2
    )  # (n_x-1, n_y-1, 4)
    quads_uv[0 : n_x - 1, 0 : n_y - 1] = numpy.stack(
        (bottom_left_uv, bottom_right_uv, top_right_uv, top_left_uv), axis=2
    )  # (n_x-1, n_y-1, 4, 2)

    # Create the quadrilateral connectivity for the connect options
    if x_connect:
        bottom_left_idx = idx[-1, :-1]  # (n_y-1,)
        top_left_idx = idx[-1, 1:]  # (n_y-1)

        # Warging: uvmap -> use extended for fictive values
        bottom_left_uv = extended_vertices_uv_map[-2, : n_y - 1]  # (n_y-1, 2)
        top_left_uv = extended_vertices_uv_map[-2, 1:n_y]  # (n_y-1, 2)

        if not x_swap:
            bottom_right_idx = idx[0, :-1]  # (n_y-1)
            top_right_idx = idx[0, 1:]  # (n_y-1)
            bottom_right_uv = extended_vertices_uv_map[-1, : n_y - 1]  # (n_y-1, 2)
            top_right_uv = extended_vertices_uv_map[-1, 1:n_y]  # (n_y-1, 2)

        else:
            bottom_right_idx = idx[0, ::-1][:-1]  # (n_y-1)
            top_right_idx = idx[0, ::-1][1:]  # (n_y-1)
            bottom_right_uv = extended_vertices_uv_map[-1, ::-1][
                : n_y - 1
            ]  # (n_y-1, 2)
            top_right_uv = extended_vertices_uv_map[-1, ::-1][1:n_y]  # (n_y-1, 2)

        quads[n_x - 1, 0 : n_y - 1] = numpy.stack(
            (bottom_left_idx, bottom_right_idx, top_right_idx, top_left_idx), axis=1
        )  # (n_y-1, 4)
        quads_uv[n_x - 1, 0 : n_y - 1] = numpy.stack(
            (bottom_left_uv, bottom_right_uv, top_right_uv, top_left_uv), axis=1
        )  # (n_y-1, 4, 2)

    if y_connect:
        bottom_left_idx = idx[:-1, -1]  # (n_x-1,)
        bottom_right_idx = idx[1:, -1]  # (n_x-1)

        # Warging: uvmap -> use extended for fictive values
        bottom_left_uv = extended_vertices_uv_map[: n_x - 1, -2]  # (n_x-1, 2)
        bottom_right_uv = extended_vertices_uv_map[1:n_x, -2]  # (n_x-1, 2)

        if not y_swap:
            top_left_idx = idx[:-1, 0]  # (n_x-1)
            top_right_idx = idx[1:, 0]  # (n_x-1)
            top_left_uv = extended_vertices_uv_map[: n_x - 1, -1]  # (n_x-1, 2)
            top_right_uv = extended_vertices_uv_map[1:n_x, -1]  # (n_x-1, 2)

        else:
            top_left_idx = idx[::-1, 0][:-1]  # (n_x-1)
            top_right_idx = idx[::-1, 0][1:]  # (n_x-1)
            top_left_uv = extended_vertices_uv_map[::-1, -1][: n_x - 1]  # (n_x-1, 2)
            top_right_uv = extended_vertices_uv_map[::-1, -1][1:n_x]  # (n_x-1, 2)

        quads[0 : n_x - 1, n_y - 1] = numpy.stack(
            (bottom_left_idx, bottom_right_idx, top_right_idx, top_left_idx), axis=1
        )  # (n_x-1, 4)
        quads_uv[0 : n_x - 1, n_y - 1] = numpy.stack(
            (bottom_left_uv, bottom_right_uv, top_right_uv, top_left_uv), axis=1
        )  # (n_x-1, 4, 2)

    if x_connect and y_connect:
        bottom_left_idx = idx[-1, -1]  # ()
        bottom_right_idx = idx[0, -1]  # ()
        top_left_idx = idx[-1, 0]  # ()
        top_right_idx = idx[0, 0]  # ()

        # Warging: uvmap -> use extended for fictive values
        bottom_left_uv = extended_vertices_uv_map[-2, -2]  # (2,)
        bottom_right_uv = extended_vertices_uv_map[-1, -2]  # (2,)
        top_left_uv = extended_vertices_uv_map[-2, -1]  # (2,)
        top_right_uv = extended_vertices_uv_map[-1, -1]  # (2,)

        quads[n_x - 1, n_y - 1] = numpy.array(
            [bottom_left_idx, bottom_right_idx, top_right_idx, top_left_idx]
        )  # (4,)
        quads_uv[n_x - 1, n_y - 1] = numpy.array(
            [bottom_left_uv, bottom_right_uv, top_right_uv, top_left_uv]
        )  # (4, 2)

    # Clockwise order (bottom-left, top-left, top-right, bottom-right), also for the connect elements
    if not direct:
        quads = quads[..., [0, 3, 2, 1]]
        quads_uv = quads_uv[..., [0, 3, 2, 1], :]

    # Reshape the connectivity and properties
    quads = quads.reshape(-1, 4, order="F")  # (n_quads, 4)
    quads_uv = quads_uv.reshape(-1, 4, 2, order="F")  # (n_quads, 4, 2)
    quads_uv = quads_uv.reshape(-1, 8)  # (n_quads, 8) -> (u1,v1,u2,v2,u3,v3,...)
    vertices = vertices.reshape(-1, vertices.shape[2], order="F")  # (n_x * n_y, E)
    mesh = Mesh(vertices, quads, element_type="quadrangle_4")
    mesh.uvmap = quads_uv
    return mesh


# =============================================================================
# Public API
# =============================================================================
def create_grid_quadrangle_4_mesh(
    vertices: ArrayLike,
    *,
    x_connect: bool = False,
    y_connect: bool = False,
    x_swap: bool = False,
    y_swap: bool = False,
    direct: bool = True,
    uv_layout: Integral = 0,
) -> Mesh:
    r"""
    Create a ``quadrangle_4`` mesh from a grid of vertices.

    The vertices are given as a grid of shape :math:`(n_x, n_y, E)`: each vertex
    ``vertices[i_x, i_y]`` is connected to its neighbors along both axes of the grid by
    quadrangles. The coordinates of the vertices are free (any dimension :math:`E`), only
    the topology of the grid is used. The other mesh generators of the package are built
    on this function.

    .. important::

        :math:`n_x` and :math:`n_y` are numbers of **vertices**, not elements.

    **Indexing.** The vertex ``vertices[i_x, i_y]`` is ``mesh.coordinates[i_y * n_x + i_x]``.
    The element whose first vertex is :math:`(i_x, i_y)` is
    ``mesh.elements[i_y * n_{qx} + i_x]``, with :math:`n_{qx} = n_x - 1` elements per row
    (:math:`n_x` if ``x_connect`` is True).

    **Connection.** If ``x_connect`` is True, the last column of vertices
    (:math:`i_x = n_x - 1`) is connected to the first one (:math:`i_x = 0`) by one more
    element per row, the last element of each row. If ``x_swap`` is also True, the first
    column is connected in reverse order: the vertex :math:`(n_x - 1, i)` is connected to
    :math:`(0, n_y - 1 - i)` instead of :math:`(0, i)`. The same applies along :math:`y`
    with ``y_connect`` and ``y_swap``: the connecting elements are the last row.

    .. figure:: /_static/meshes/uniform_surface_connectivity.png
        :width: 400
        :align: center

        Grid of :math:`(n_x, n_y)` vertices and the elements with the ``x_connect``,
        ``y_connect``, ``x_swap`` and ``y_swap`` options.

    **Orientation.** If ``direct`` is True, the vertices of the element
    :math:`(i_x, i_y)` are :math:`(i_x, i_y), (i_x + 1, i_y), (i_x + 1, i_y + 1),
    (i_x, i_y + 1)`: counterclockwise in the plane of the grid, with :math:`x` to the
    right and :math:`y` upwards. Otherwise, they are in the reverse (clockwise) order
    :math:`(i_x, i_y), (i_x, i_y + 1), (i_x + 1, i_y + 1), (i_x + 1, i_y)`.

    **UV map.** The mesh has a UV map (see :attr:`pysdic.Mesh.uvmap`), uniform in the grid:
    the UV coordinates are proportional to the indices of the vertices, whatever their
    positions (``uv_mode="index"`` of the other generators). The UV coordinates follow the
    OpenGL convention (see https://learnopengl.com/Getting-started/Textures): :math:`(0, 0)`
    is the lower-left corner of the image (pixel ``image[height - 1, 0]``) and
    :math:`(1, 1)` the upper-right corner (pixel ``image[0, width - 1]``). ``uv_layout``
    gives the vertex of the grid at each corner of the image:

    +-----------+------------------+------------------+------------------+------------------+
    | uv_layout | Lower-left       | Upper-left       | Lower-right      | Upper-right      |
    +===========+==================+==================+==================+==================+
    | 0         | (0, 0)           | (0, n_y-1)       | (n_x-1, 0)       | (n_x-1, n_y-1)   |
    +-----------+------------------+------------------+------------------+------------------+
    | 1         | (0, 0)           | (n_x-1, 0)       | (0, n_y-1)       | (n_x-1, n_y-1)   |
    +-----------+------------------+------------------+------------------+------------------+
    | 2         | (n_x-1, 0)       | (0, 0)           | (n_x-1, n_y-1)   | (0, n_y-1)       |
    +-----------+------------------+------------------+------------------+------------------+
    | 3         | (0, n_y-1)       | (0, 0)           | (n_x-1, n_y-1)   | (n_x-1, 0)       |
    +-----------+------------------+------------------+------------------+------------------+
    | 4         | (0, n_y-1)       | (n_x-1, n_y-1)   | (0, 0)           | (n_x-1, 0)       |
    +-----------+------------------+------------------+------------------+------------------+
    | 5         | (n_x-1, 0)       | (n_x-1, n_y-1)   | (0, 0)           | (0, n_y-1)       |
    +-----------+------------------+------------------+------------------+------------------+
    | 6         | (n_x-1, n_y-1)   | (0, n_y-1)       | (n_x-1, 0)       | (0, 0)           |
    +-----------+------------------+------------------+------------------+------------------+
    | 7         | (n_x-1, n_y-1)   | (n_x-1, 0)       | (0, n_y-1)       | (0, 0)           |
    +-----------+------------------+------------------+------------------+------------------+

    With ``uv_layout`` in 0, 3, 5 and 7, the :math:`x` axis of the grid is along :math:`u`
    (image width) and the :math:`y` axis along :math:`v` (image height). With ``uv_layout``
    in 1, 2, 4 and 6, the axes are swapped. With a connection, the connecting elements go
    up to the UV coordinate 1 (as if a fictive column or row of vertices was added).

    Parameters
    ----------
    vertices: ArrayLike
        An array of shape :math:`(n_x, n_y, E)` with the coordinates of the vertices
        (:math:`n_x, n_y \geq 2`, :math:`E \geq 1`).

    x_connect, y_connect: bool, optional (default: ``False``)
        If True, the last column (row) of vertices is connected to the first one.

    x_swap, y_swap: bool, optional (default: ``False``)
        If True, the connection along :math:`x` (:math:`y`) is made in reverse order.
        Requires ``x_connect`` (``y_connect``).

    direct: bool, optional (default: ``True``)
        If True, the elements are counterclockwise in the plane of the grid, otherwise
        clockwise.

    uv_layout: Integral, optional (default: ``0``)
        The UV mapping strategy, between 0 and 7 (see the table above).

    Returns
    -------
    :class:`pysdic.Mesh`
        The ``quadrangle_4`` mesh with :math:`n_x n_y` vertices and a UV map.

    Examples
    --------
    .. code-block:: python
        :linenos:

        import numpy
        from pysdic import create_grid_quadrangle_4_mesh

        x, y = numpy.meshgrid(numpy.linspace(0, 2, 5), numpy.linspace(0, 1, 3), indexing="ij")
        mesh = create_grid_quadrangle_4_mesh(numpy.stack((x, y), axis=2))
        print(mesh.n_vertices, mesh.n_elements)  # 15 8
        print(mesh.elements[0])                  # [0 1 6 5]

    """
    return _create_grid_quadrangle_4_mesh(
        vertices, x_connect=x_connect, y_connect=y_connect, x_swap=x_swap, y_swap=y_swap,
        direct=direct, uv_layout=uv_layout,
    )