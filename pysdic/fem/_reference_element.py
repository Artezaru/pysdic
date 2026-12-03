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

# Internal tools on the reference element of an element type (natural coordinates), shared
# by the shape functions, the ray casting, the point location and the rasterization:
#
# - _inside_reference_element: mask of the points inside the reference element.
# - _clamp_to_reference_element: move the points just outside onto its boundary.
# - _subdivide_reference_element: regular subdivision of a surface element (K = 2) into
#   flat triangles.
# - _barycentric_to_natural: natural coordinates of a point given by its barycentric
#   coordinates in a sub-triangle.
# - _sample_reference_edges: points along the edges of the reference element.
# - _sample_reference_element: points covering the reference element (subdivision of a
#   surface element, edges of the other ones).
# - _map_reference_points: global coordinates (or values of a property) of the same points
#   of the reference element in every element.
#
# The reference domain is read from get_element_type_properties: "hypercube" ([-1, 1]^K) or
# "simplex" (xi_k >= 0, sum_k xi_k <= 1).

from __future__ import annotations
from typing import Tuple

import numpy
from .element_types import get_element_type_properties


def _unknown_domain(element_type: str, reference_domain: str) -> RuntimeError:
    return RuntimeError(f"[INTERNAL] Unknown reference domain '{reference_domain}' of '{element_type}'.")


def _inside_reference_element(
    natural_coordinates: numpy.ndarray, element_type: str, tolerance: float
) -> numpy.ndarray:
    # Mask (N,) of the natural coordinates (N, K) inside the reference element enlarged by
    # the non-negative tolerance. The points with NaN coordinates are outside.
    reference_domain = get_element_type_properties(element_type)["reference_domain"]
    if reference_domain == "hypercube":
        inside = numpy.all(numpy.abs(natural_coordinates) <= 1.0 + tolerance, axis=1)
    elif reference_domain == "simplex":
        inside = numpy.all(natural_coordinates >= -tolerance, axis=1) & (
            numpy.sum(natural_coordinates, axis=1) <= 1.0 + tolerance
        )
    else:
        raise _unknown_domain(element_type, reference_domain)
    return inside


def _clamp_to_reference_element(natural_coordinates: numpy.ndarray, element_type: str) -> numpy.ndarray:
    # Move the natural coordinates (N, K) just outside the reference element (rounding
    # errors) onto its boundary. Returns a new array.
    reference_domain = get_element_type_properties(element_type)["reference_domain"]
    if reference_domain == "hypercube":
        clamped = numpy.clip(natural_coordinates, -1.0, 1.0)
    elif reference_domain == "simplex":
        clamped = numpy.clip(natural_coordinates, 0.0, None)
        excess = clamped.sum(axis=1) - 1.0
        outside = excess > 0
        clamped[outside] -= excess[outside, numpy.newaxis] / clamped.shape[1]
        clamped = numpy.clip(clamped, 0.0, 1.0)
    else:
        raise _unknown_domain(element_type, reference_domain)
    return clamped


def _subdivide_reference_element(element_type: str, n_subdivisions: int) -> Tuple[numpy.ndarray, numpy.ndarray]:
    # Regular subdivision of the reference element of a surface element type (K = 2) into
    # flat triangles, with n_subdivisions segments per edge. Returns the natural coordinates
    # of the sub-vertices (S_v, 2) and the sub-triangles (S_t, 3), counterclockwise.
    n = n_subdivisions
    reference_domain = get_element_type_properties(element_type)["reference_domain"]
    if reference_domain == "hypercube":
        # Square [-1, 1]^2: (n + 1)^2 vertices, 2 n^2 triangles
        coordinates = numpy.linspace(-1.0, 1.0, n + 1)
        xi, eta = numpy.meshgrid(coordinates, coordinates, indexing="xy")
        vertices = numpy.stack((xi.ravel(), eta.ravel()), axis=1)  # index = j (n + 1) + i
        i, j = numpy.meshgrid(numpy.arange(n), numpy.arange(n), indexing="xy")
        a = (j * (n + 1) + i).ravel()  # (xi_i, eta_j)
        b, c, d = a + 1, a + n + 2, a + n + 1  # (i+1, j), (i+1, j+1), (i, j+1)
        triangles = numpy.concatenate((numpy.stack((a, b, c), axis=1), numpy.stack((a, c, d), axis=1)))
    elif reference_domain == "simplex":
        # Triangle {xi, eta >= 0, xi + eta <= 1}: (n + 1)(n + 2) / 2 vertices, n^2 triangles
        i, j = numpy.meshgrid(numpy.arange(n + 1), numpy.arange(n + 1), indexing="xy")
        keep = (i + j) <= n
        i, j = i[keep], j[keep]
        vertices = numpy.stack((i / n, j / n), axis=1).astype(numpy.float64)
        index = -numpy.ones((n + 1, n + 1), dtype=numpy.int64)
        index[i, j] = numpy.arange(i.size)
        upward = [(index[a, b], index[a + 1, b], index[a, b + 1]) for a in range(n) for b in range(n - a)]
        downward = [(index[a + 1, b], index[a + 1, b + 1], index[a, b + 1]) for a in range(n) for b in range(n - a - 1)]
        triangles = numpy.array(upward + downward, dtype=numpy.int64).reshape((-1, 3))
    else:
        raise _unknown_domain(element_type, reference_domain)
    return vertices, triangles


def _barycentric_to_natural(corners: numpy.ndarray, uv: numpy.ndarray) -> numpy.ndarray:
    # Natural coordinates (M, K) of the points with barycentric coordinates (u, v) (M, 2) in
    # the sub-triangles whose corners have the natural coordinates (M, 3, K):
    # xi = (1 - u - v) c_0 + u c_1 + v c_2
    u, v = uv[:, 0:1], uv[:, 1:2]
    return (1.0 - u - v) * corners[:, 0] + u * corners[:, 1] + v * corners[:, 2]


def _sample_reference_edges(element_type: str, n_subdivisions: int) -> numpy.ndarray:
    # Natural coordinates (N_edges, n + 1, K) of n + 1 equally spaced points along each edge of the
    # reference element (straight from its first node to its last node, see the "edges" of
    # get_element_type_properties)
    properties = get_element_type_properties(element_type)
    nodes = numpy.asarray(properties["nodes_natural_coordinates"], dtype=numpy.float64)  # (N_vpe, K)
    first = nodes[[edge[0] for edge in properties["edges"]]]  # (N_edges, K)
    last = nodes[[edge[-1] for edge in properties["edges"]]]
    t = numpy.linspace(0.0, 1.0, n_subdivisions + 1)[numpy.newaxis, :, numpy.newaxis]
    return first[:, numpy.newaxis] + t * (last - first)[:, numpy.newaxis]


def _sample_reference_element(element_type: str, n_subdivisions: int) -> numpy.ndarray:
    # Natural coordinates (S, K) of points covering the reference element: the vertices of its
    # regular subdivision for a surface element (K = 2), the points along its edges otherwise
    K = get_element_type_properties(element_type)["expected_K"]
    if K == 2:
        natural_coordinates, _ = _subdivide_reference_element(element_type, n_subdivisions)
    elif K in (1, 3):
        natural_coordinates = _sample_reference_edges(element_type, n_subdivisions).reshape((-1, K))
    else:
        raise RuntimeError(f"[INTERNAL] No sampling of the reference element of '{element_type}' (K={K}).")
    return natural_coordinates


def _map_reference_points(
    natural_coordinates: numpy.ndarray, element_type: str, element_values: numpy.ndarray
) -> numpy.ndarray:
    # Values (M, S, P) at the points (S, K) of the reference element in each element, interpolated with
    # the shape functions from the values (M, N_vpe, P) at the nodes of the elements (e.g. the
    # coordinates of their vertices: global coordinates of the points)
    from .shape_functions import compute_shape_functions  # shape_functions imports this module

    shape_functions = compute_shape_functions(natural_coordinates, element_type, default=None)  # (S, N_vpe)
    return numpy.einsum("sv,mvp->msp", shape_functions, element_values)