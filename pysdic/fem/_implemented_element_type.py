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

# Single source of truth of the data of the supported element types (the functions, such as
# the shape functions kernels, stay in their modules and are checked against this registry
# at import). Read with pysdic.fem.get_element_type_properties.
#
# Keys of each element type:
#
# - "expected_N_vpe": number of nodes N_vpe.
# - "expected_K": topological dimension K.
# - "family": "segment", "triangle", "quadrangle", "tetrahedron" or "hexahedron".
# - "order": polynomial order of the geometry (1 linear, 2 quadratic).
# - "reference_domain": "hypercube" ([-1, 1]^K) or "simplex" (xi_k >= 0, sum xi_k <= 1).
# - "reference_measure": length, area (or volume) of the reference element.
# - "reference_center": natural coordinates (K,) of the center of the reference element.
# - "gauss_degree": polynomial degree integrated exactly by the default Gauss rule (in each
#   direction for a hypercube, in total for a simplex).
# - "nodes_natural_coordinates": natural coordinates (N_vpe, K) of the nodes, in the order
#   of the connectivity.
# - "corner_nodes": local indices of the corner nodes (the vertices of the reference shape).
# - "edges": local nodes of each edge, ordered along the edge (2 nodes for a linear edge,
#   3 nodes with the middle one for a quadratic edge). For K = 2, the edges follow the
#   boundary of the reference element counterclockwise.
# - "faces", "face_types": local nodes of each face (K >= 2), in the node order of its element
#   type: the element itself for K = 2, the boundary faces for K = 3, oriented with their
#   normal (right-hand rule on the corners) pointing outward. Empty for K = 1.
# - "meshio_cell_type", "vtk_cell_type": codes of the cell type in meshio and VTK (same node
#   order as pysdic).

from types import MappingProxyType

_REGISTRY = {
    "segment_2": {
        "expected_N_vpe": 2,
        "expected_K": 1,
        "family": "segment",
        "order": 1,
        "reference_domain": "hypercube",
        "reference_measure": 2.0,
        "reference_center": (0.0,),
        "gauss_degree": 1,
        "nodes_natural_coordinates": ((-1.0,), (1.0,)),
        "corner_nodes": (0, 1),
        "edges": ((0, 1),),
        "faces": (),
        "face_types": (),
        "meshio_cell_type": "line",
        "vtk_cell_type": 3,
    },
    "segment_3": {
        "expected_N_vpe": 3,
        "expected_K": 1,
        "family": "segment",
        "order": 2,
        "reference_domain": "hypercube",
        "reference_measure": 2.0,
        "reference_center": (0.0,),
        "gauss_degree": 3,
        "nodes_natural_coordinates": ((-1.0,), (1.0,), (0.0,)),
        "corner_nodes": (0, 1),
        "edges": ((0, 2, 1),),
        "faces": (),
        "face_types": (),
        "meshio_cell_type": "line3",
        "vtk_cell_type": 21,
    },
    "triangle_3": {
        "expected_N_vpe": 3,
        "expected_K": 2,
        "family": "triangle",
        "order": 1,
        "reference_domain": "simplex",
        "reference_measure": 0.5,
        "reference_center": (1.0 / 3.0, 1.0 / 3.0),
        "gauss_degree": 1,
        "nodes_natural_coordinates": ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
        "corner_nodes": (0, 1, 2),
        "edges": ((0, 1), (1, 2), (2, 0)),
        "faces": ((0, 1, 2),),
        "face_types": ("triangle_3",),
        "meshio_cell_type": "triangle",
        "vtk_cell_type": 5,
    },
    "triangle_6": {
        "expected_N_vpe": 6,
        "expected_K": 2,
        "family": "triangle",
        "order": 2,
        "reference_domain": "simplex",
        "reference_measure": 0.5,
        "reference_center": (1.0 / 3.0, 1.0 / 3.0),
        "gauss_degree": 2,
        "nodes_natural_coordinates": (
            (0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5),
        ),
        "corner_nodes": (0, 1, 2),
        "edges": ((0, 3, 1), (1, 4, 2), (2, 5, 0)),
        "faces": ((0, 1, 2, 3, 4, 5),),
        "face_types": ("triangle_6",),
        "meshio_cell_type": "triangle6",
        "vtk_cell_type": 22,
    },
    "quadrangle_4": {
        "expected_N_vpe": 4,
        "expected_K": 2,
        "family": "quadrangle",
        "order": 1,
        "reference_domain": "hypercube",
        "reference_measure": 4.0,
        "reference_center": (0.0, 0.0),
        "gauss_degree": 3,
        "nodes_natural_coordinates": ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)),
        "corner_nodes": (0, 1, 2, 3),
        "edges": ((0, 1), (1, 2), (2, 3), (3, 0)),
        "faces": ((0, 1, 2, 3),),
        "face_types": ("quadrangle_4",),
        "meshio_cell_type": "quad",
        "vtk_cell_type": 9,
    },
    "quadrangle_8": {
        "expected_N_vpe": 8,
        "expected_K": 2,
        "family": "quadrangle",
        "order": 2,
        "reference_domain": "hypercube",
        "reference_measure": 4.0,
        "reference_center": (0.0, 0.0),
        "gauss_degree": 5,
        "nodes_natural_coordinates": (
            (-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0),
            (0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0),
        ),
        "corner_nodes": (0, 1, 2, 3),
        "edges": ((0, 4, 1), (1, 5, 2), (2, 6, 3), (3, 7, 0)),
        "faces": ((0, 1, 2, 3, 4, 5, 6, 7),),
        "face_types": ("quadrangle_8",),
        "meshio_cell_type": "quad8",
        "vtk_cell_type": 23,
    },
    "quadrangle_9": {
        "expected_N_vpe": 9,
        "expected_K": 2,
        "family": "quadrangle",
        "order": 2,
        "reference_domain": "hypercube",
        "reference_measure": 4.0,
        "reference_center": (0.0, 0.0),
        "gauss_degree": 5,
        "nodes_natural_coordinates": (
            (-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0),
            (0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, 0.0),
        ),
        "corner_nodes": (0, 1, 2, 3),
        "edges": ((0, 4, 1), (1, 5, 2), (2, 6, 3), (3, 7, 0)),
        "faces": ((0, 1, 2, 3, 4, 5, 6, 7, 8),),
        "face_types": ("quadrangle_9",),
        "meshio_cell_type": "quad9",
        "vtk_cell_type": 28,
    },
    "tetrahedron_4": {
        "expected_N_vpe": 4,
        "expected_K": 3,
        "family": "tetrahedron",
        "order": 1,
        "reference_domain": "simplex",
        "reference_measure": 1.0 / 6.0,
        "reference_center": (0.25, 0.25, 0.25),
        "gauss_degree": 1,
        "nodes_natural_coordinates": ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        "corner_nodes": (0, 1, 2, 3),
        "edges": ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)),
        "faces": ((0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)),
        "face_types": ("triangle_3",) * 4,
        "meshio_cell_type": "tetra",
        "vtk_cell_type": 10,
    },
    "tetrahedron_10": {
        "expected_N_vpe": 10,
        "expected_K": 3,
        "family": "tetrahedron",
        "order": 2,
        "reference_domain": "simplex",
        "reference_measure": 1.0 / 6.0,
        "reference_center": (0.25, 0.25, 0.25),
        "gauss_degree": 2,
        "nodes_natural_coordinates": (
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
            (0.5, 0.0, 0.0), (0.5, 0.5, 0.0), (0.0, 0.5, 0.0),
            (0.0, 0.0, 0.5), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5),
        ),
        "corner_nodes": (0, 1, 2, 3),
        "edges": ((0, 4, 1), (1, 5, 2), (2, 6, 0), (0, 7, 3), (1, 8, 3), (2, 9, 3)),
        "faces": ((0, 2, 1, 6, 5, 4), (0, 1, 3, 4, 8, 7), (1, 2, 3, 5, 9, 8), (0, 3, 2, 7, 9, 6)),
        "face_types": ("triangle_6",) * 4,
        "meshio_cell_type": "tetra10",
        "vtk_cell_type": 24,
    },
    "hexahedron_8": {
        "expected_N_vpe": 8,
        "expected_K": 3,
        "family": "hexahedron",
        "order": 1,
        "reference_domain": "hypercube",
        "reference_measure": 8.0,
        "reference_center": (0.0, 0.0, 0.0),
        "gauss_degree": 3,
        "nodes_natural_coordinates": (
            (-1.0, -1.0, -1.0), (1.0, -1.0, -1.0), (1.0, 1.0, -1.0), (-1.0, 1.0, -1.0),
            (-1.0, -1.0, 1.0), (1.0, -1.0, 1.0), (1.0, 1.0, 1.0), (-1.0, 1.0, 1.0),
        ),
        "corner_nodes": (0, 1, 2, 3, 4, 5, 6, 7),
        "edges": (
            (0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ),
        "faces": ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)),
        "face_types": ("quadrangle_4",) * 6,
        "meshio_cell_type": "hexahedron",
        "vtk_cell_type": 12,
    },
    "hexahedron_20": {
        "expected_N_vpe": 20,
        "expected_K": 3,
        "family": "hexahedron",
        "order": 2,
        "reference_domain": "hypercube",
        "reference_measure": 8.0,
        "reference_center": (0.0, 0.0, 0.0),
        "gauss_degree": 5,
        "nodes_natural_coordinates": (
            (-1.0, -1.0, -1.0), (1.0, -1.0, -1.0), (1.0, 1.0, -1.0), (-1.0, 1.0, -1.0),
            (-1.0, -1.0, 1.0), (1.0, -1.0, 1.0), (1.0, 1.0, 1.0), (-1.0, 1.0, 1.0),
            (0.0, -1.0, -1.0), (1.0, 0.0, -1.0), (0.0, 1.0, -1.0), (-1.0, 0.0, -1.0),
            (0.0, -1.0, 1.0), (1.0, 0.0, 1.0), (0.0, 1.0, 1.0), (-1.0, 0.0, 1.0),
            (-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (1.0, 1.0, 0.0), (-1.0, 1.0, 0.0),
        ),
        "corner_nodes": (0, 1, 2, 3, 4, 5, 6, 7),
        "edges": (
            (0, 8, 1), (1, 9, 2), (2, 10, 3), (3, 11, 0), (4, 12, 5), (5, 13, 6), (6, 14, 7), (7, 15, 4),
            (0, 16, 4), (1, 17, 5), (2, 18, 6), (3, 19, 7),
        ),
        "faces": (
            (0, 3, 2, 1, 11, 10, 9, 8), (4, 5, 6, 7, 12, 13, 14, 15), (0, 1, 5, 4, 8, 17, 12, 16),
            (1, 2, 6, 5, 9, 18, 13, 17), (2, 3, 7, 6, 10, 19, 14, 18), (3, 0, 4, 7, 11, 16, 15, 19),
        ),
        "face_types": ("quadrangle_8",) * 6,
        "meshio_cell_type": "hexahedron20",
        "vtk_cell_type": 25,
    },

}


def _check_registry() -> None:
    # Consistency of the data of each element type (at import, not stripped by python -O)
    for name, properties in _REGISTRY.items():
        N_vpe, K = properties["expected_N_vpe"], properties["expected_K"]
        nodes = properties["nodes_natural_coordinates"]
        problems = []
        if len(nodes) != N_vpe or any(len(node) != K for node in nodes):
            problems.append(f"nodes_natural_coordinates must have shape ({N_vpe}, {K})")
        if len(properties["reference_center"]) != K:
            problems.append(f"reference_center must have {K} coordinates")
        if not isinstance(properties["gauss_degree"], int) or properties["gauss_degree"] < 1:
            problems.append("gauss_degree must be a positive integer")
        if properties["reference_domain"] not in ("hypercube", "simplex"):
            problems.append("reference_domain must be 'hypercube' or 'simplex'")
        local = [index for edge in properties["edges"] for index in edge] + list(properties["corner_nodes"])
        if any(not 0 <= index < N_vpe for index in local):
            problems.append(f"the local node indices must be in [0, {N_vpe})")
        if any(len(edge) != properties["order"] + 1 for edge in properties["edges"]):
            problems.append(f"each edge must have order + 1 = {properties['order'] + 1} nodes")
        if len(properties["faces"]) != len(properties["face_types"]):
            problems.append("faces and face_types must have the same length")
        for face, face_type in zip(properties["faces"], properties["face_types"]):
            if face_type not in _REGISTRY or len(face) != _REGISTRY[face_type]["expected_N_vpe"]:
                problems.append(f"the face {face} must have the nodes of a '{face_type}'")
            elif any(not 0 <= index < N_vpe for index in face):
                problems.append(f"the local node indices of the face {face} must be in [0, {N_vpe})")
        if (len(properties["faces"]) == 0) != (K == 1):
            problems.append("the elements with K >= 2 (and only them) must have faces")
        if problems:
            raise RuntimeError(f"[INTERNAL] Inconsistent element type '{name}': " + "; ".join(problems) + ".")


_check_registry()

# Read-only mapping (the nested mappings are read-only too, and the sequences are tuples):
# the supported element types and their properties cannot be modified from outside.
_MAPPING_ELEMENT_TYPE_TO_PROPERTIES = MappingProxyType(
    {name: MappingProxyType(properties) for name, properties in _REGISTRY.items()}
)
del _REGISTRY