"""
Promises of the documentation of the geometry functions of ``pysdic.fem``: centers, lengths,
areas, volumes, normals and strains.

Written from the documentation only (black box).
"""

import numpy
import pytest

from pysdic import fem

TETRA_SURFACE = numpy.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
TETRA_FACES = numpy.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])


def rotation(seed=0):
    q, _ = numpy.linalg.qr(numpy.random.default_rng(seed).normal(size=(3, 3)))
    return q * numpy.sign(numpy.linalg.det(q))


def unit_square_quadrangle_8():
    corners = numpy.array([[0, 0], [1, 0], [1, 1], [0, 1.0]])
    mids = 0.5 * (corners + numpy.roll(corners, -1, axis=0))
    return numpy.vstack((corners, mids)), numpy.arange(8)[None]


# =============================================================================
# Centers
# =============================================================================


def test_centers_doc_example():
    vertices = numpy.array([[0, 0, 0], [3, 0, 0], [0, 3, 0], [3, 3, 3]])
    centers = fem.compute_elements_centers(vertices, [[0, 1, 2], [1, 3, 2]], "triangle_3")
    assert centers.shape == (2, 3)
    assert numpy.allclose(centers, [[1, 1, 0], [2, 2, 1]])


@pytest.mark.parametrize("element_type", ["segment_2", "triangle_3", "quadrangle_4", "tetrahedron_4", "hexahedron_8"])
def test_centers_of_linear_elements_are_the_mean_of_the_vertices(element_type):
    p = fem.get_element_type_properties(element_type)
    nodes = numpy.array(p["nodes_natural_coordinates"], dtype=float)
    rng = numpy.random.default_rng(1)
    E = max(p["expected_K"], 3)
    # Random affine image of the reference element (a parallelogram for the quadrangles)
    A = rng.normal(size=(E, p["expected_K"]))
    vertices = nodes @ A.T + rng.normal(size=E)
    centers = fem.compute_elements_centers(vertices, numpy.arange(len(nodes))[None], element_type)
    assert numpy.allclose(centers[0], vertices.mean(axis=0))


def test_centers_quadratic_element_is_the_image_of_the_reference_center():
    vertices, connectivity = unit_square_quadrangle_8()
    vertices[4, 1] = -0.4  # Curved bottom edge
    center = fem.compute_elements_centers(vertices, connectivity, "quadrangle_8")
    expected = fem.compute_property_interpolation(vertices, connectivity, "quadrangle_8", [[0.0, 0.0]], [0])
    assert numpy.allclose(center, expected)


# =============================================================================
# Lengths, areas, volumes
# =============================================================================


def test_lengths_doc_example():
    lengths = fem.compute_elements_lengths([[0, 0, 0], [3, 4, 0], [3, 4, 12]], [[0, 1], [1, 2]], "segment_2")
    assert numpy.allclose(lengths, [5.0, 12.0])


def test_lengths_in_1d_space():
    assert numpy.allclose(fem.compute_elements_lengths([[0.0], [2.5]], [[0, 1]], "segment_2"), [2.5])


def test_lengths_quadratic_straight_and_curved():
    straight = fem.compute_elements_lengths([[0, 0], [2, 0], [1, 0]], [[0, 1, 2]], "segment_3")
    assert numpy.allclose(straight, [2.0])
    # Parabola y = x (1 - x) * 4 h from (0, 0) to (1, 0): longer than the chord
    curved = fem.compute_elements_lengths([[0, 0], [1, 0], [0.5, 0.5]], [[0, 1, 2]], "segment_3")
    assert curved[0] > 1.0


def test_areas_doc_example():
    areas = fem.compute_elements_areas(TETRA_SURFACE, TETRA_FACES, "triangle_3")
    assert numpy.allclose(areas, [0.5, 0.5, 0.5, numpy.sqrt(3) / 2])


def test_areas_parallelogram_exact_and_rigid_invariant():
    vertices = numpy.array([[0, 0, 0], [2, 0, 0], [3, 1, 0], [1, 1, 0.0]])
    area = fem.compute_elements_areas(vertices, [[0, 1, 2, 3]], "quadrangle_4")
    assert numpy.allclose(area, [2.0])
    moved = vertices @ rotation().T + [5, -1, 2]
    assert numpy.allclose(fem.compute_elements_areas(moved, [[0, 1, 2, 3]], "quadrangle_4"), area)


def test_areas_orientation_independent():
    assert numpy.allclose(fem.compute_elements_areas(TETRA_SURFACE, TETRA_FACES[:, ::-1], "triangle_3"),
                          fem.compute_elements_areas(TETRA_SURFACE, TETRA_FACES, "triangle_3"))


def test_areas_quadratic_square():
    vertices, connectivity = unit_square_quadrangle_8()
    assert numpy.allclose(fem.compute_elements_areas(vertices, connectivity, "quadrangle_8"), [1.0])


def test_areas_non_finite_vertex_gives_nan():
    vertices = TETRA_SURFACE.astype(float)
    vertices[3] = numpy.nan
    areas = fem.compute_elements_areas(vertices, TETRA_FACES, "triangle_3")
    assert numpy.allclose(areas[0], 0.5)
    assert numpy.all(numpy.isnan(areas[1:]))


def test_volumes_doc_example():
    volumes = fem.compute_elements_volumes([[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 1]], [[0, 1, 2, 3]], "tetrahedron_4")
    assert numpy.allclose(volumes, [1.0])


def test_volumes_inverted_element_is_positive():
    volumes = fem.compute_elements_volumes([[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 1]], [[0, 2, 1, 3]], "tetrahedron_4")
    assert numpy.allclose(volumes, [1.0])


def test_volumes_parallelepiped_hexahedron():
    p = fem.get_element_type_properties("hexahedron_8")
    nodes = numpy.array(p["nodes_natural_coordinates"], dtype=float)
    A = numpy.array([[1.0, 0.5, 0.0], [0.0, 2.0, 0.0], [0.0, 0.3, 0.5]])  # det = 1, x 8 (reference)
    vertices = nodes @ A.T
    assert numpy.allclose(fem.compute_elements_volumes(vertices, numpy.arange(8)[None], "hexahedron_8"), [8.0])


@pytest.mark.parametrize("function, element_type, vertices, connectivity", [
    (fem.compute_elements_lengths, "triangle_3", TETRA_SURFACE, TETRA_FACES),
    (fem.compute_elements_areas, "segment_2", TETRA_SURFACE, [[0, 1]]),
    (fem.compute_elements_areas, "tetrahedron_4", TETRA_SURFACE, [[0, 1, 2, 3]]),
    (fem.compute_elements_volumes, "triangle_3", TETRA_SURFACE, TETRA_FACES),
])
def test_wrong_topological_dimension_rejected(function, element_type, vertices, connectivity):
    with pytest.raises(ValueError):
        function(vertices, connectivity, element_type)


def test_space_dimension_lower_than_K_rejected():
    with pytest.raises(ValueError):
        fem.compute_elements_areas([[0.0], [1.0], [2.0]], [[0, 1, 2]], "triangle_3")
    with pytest.raises(ValueError):
        fem.compute_elements_volumes([[0, 0], [1, 0], [0, 1], [1, 1.0]], [[0, 1, 2, 3]], "tetrahedron_4")


def test_wrong_connectivity_shape_rejected():
    with pytest.raises(ValueError):
        fem.compute_elements_areas(TETRA_SURFACE, [[0, 1, 2, 3]], "triangle_3")


def test_empty_mesh():
    assert fem.compute_elements_areas(TETRA_SURFACE, numpy.zeros((0, 3), dtype=int), "triangle_3").shape == (0,)


# =============================================================================
# Normals
# =============================================================================


def test_integration_points_normals_doc_example():
    vertices = numpy.array([[-1, -1, 0], [1, -1, 0], [1, 1, 1], [-1, 1, 1]])
    normals = fem.compute_integration_points_normals(vertices, [[0, 1, 2, 3]], "quadrangle_4",
                                                     natural_coordinates=[[0.0, 0.0]], element_indices=[0])
    assert numpy.allclose(normals, [[0.0, -0.4472136, 0.89442719]])


def test_integration_points_normals_right_hand_rule():
    vertices = numpy.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.0]])
    up = fem.compute_integration_points_normals(vertices, [[0, 1, 2]], "triangle_3", [[0.2, 0.2]], [0])
    down = fem.compute_integration_points_normals(vertices, [[0, 2, 1]], "triangle_3", [[0.2, 0.2]], [0])
    assert numpy.allclose(up, [[0, 0, 1]]) and numpy.allclose(down, [[0, 0, -1]])


def test_integration_points_normals_unit_and_unlocated():
    rng = numpy.random.default_rng(2)
    vertices = rng.normal(size=(4, 3))
    normals = fem.compute_integration_points_normals(vertices, [[0, 1, 2, 3]], "quadrangle_4",
                                                     rng.uniform(-1, 1, (6, 2)), [0, 0, 0, 0, 0, -1],
                                                     allow_unlocated_points=True)
    assert numpy.allclose(numpy.linalg.norm(normals[:5], axis=1), 1.0)
    assert numpy.all(numpy.isnan(normals[5]))


@pytest.mark.parametrize("indices, allow", [([-1], False), ([-2], True), ([1], True)])
def test_integration_points_normals_bad_indices_raise_index_error(indices, allow):
    vertices = numpy.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.0]])
    with pytest.raises(IndexError):
        fem.compute_integration_points_normals(vertices, [[0, 1, 2]], "triangle_3", [[0.2, 0.2]], indices,
                                               allow_unlocated_points=allow)


def test_integration_points_normals_outside_point_raises_value_error():
    vertices = numpy.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.0]])
    with pytest.raises(ValueError):
        fem.compute_integration_points_normals(vertices, [[0, 1, 2]], "triangle_3", [[0.8, 0.8]], [0])


def test_integration_points_normals_degenerated_is_nan():
    vertices = numpy.array([[0, 0, 0], [1, 0, 0], [2, 0, 0.0]])
    normals = fem.compute_integration_points_normals(vertices, [[0, 1, 2]], "triangle_3", [[0.2, 0.2]], [0])
    assert numpy.all(numpy.isnan(normals))


def test_integration_points_normals_tolerance():
    vertices = numpy.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.0]])
    normals = fem.compute_integration_points_normals(vertices, [[0, 1, 2]], "triangle_3", [[1.0 + 1e-9, 0.0]], [0],
                                                     tolerance=1e-6)
    assert numpy.allclose(normals, [[0, 0, 1]])


@pytest.mark.parametrize("function", [fem.compute_elements_normals, fem.compute_vertices_normals])
def test_normals_require_3d_surface(function):
    with pytest.raises(ValueError):
        function([[0, 0], [1, 0], [0, 1.0]], [[0, 1, 2]], "triangle_3")  # E = 2
    with pytest.raises(ValueError):
        function(TETRA_SURFACE, [[0, 1, 2, 3]], "tetrahedron_4")  # K = 3


def test_elements_normals_doc_example():
    normals = fem.compute_elements_normals(TETRA_SURFACE, TETRA_FACES, "triangle_3")
    s = 1 / numpy.sqrt(3)
    assert numpy.allclose(normals, [[0, 0, 1], [0, -1, 0], [1, 0, 0], [s, s, s]])


def test_elements_normals_curved_element_at_its_center():
    vertices, connectivity = unit_square_quadrangle_8()
    vertices = numpy.column_stack((vertices, numpy.zeros(8)))
    vertices[4, 2] = 0.3  # Bent along the bottom edge
    normal = fem.compute_elements_normals(vertices, connectivity, "quadrangle_8")
    at_center = fem.compute_integration_points_normals(
        vertices, connectivity, "quadrangle_8",
        [fem.get_gauss_points("quadrangle_8").mean(axis=0)], [0],
    )
    assert numpy.allclose(normal, at_center)


def test_elements_normals_degenerated_is_nan():
    normals = fem.compute_elements_normals([[0, 0, 0], [1, 0, 0], [2, 0, 0.0]], [[0, 1, 2]], "triangle_3")
    assert numpy.all(numpy.isnan(normals))


def test_vertices_normals_doc_example():
    normals = fem.compute_vertices_normals(TETRA_SURFACE, TETRA_FACES, "triangle_3")
    assert numpy.allclose(normals, [
        [0.57735027, -0.57735027, 0.57735027],
        [0.4472136, 0.0, 0.89442719],
        [0.66666667, 0.33333333, 0.66666667],
        [0.89442719, 0.0, 0.4472136],
    ])


def test_vertices_normals_unused_vertex_and_degenerated_element():
    vertices = numpy.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [5, 5, 5], [2, 0, 0.0]])
    connectivity = [[0, 1, 2], [0, 1, 4]]  # The second one is flat (ignored)
    normals = fem.compute_vertices_normals(vertices, connectivity, "triangle_3")
    assert numpy.allclose(normals[[0, 1, 2]], [0, 0, 1])
    assert numpy.all(numpy.isnan(normals[3]))  # Unused
    assert numpy.all(numpy.isnan(normals[4]))  # Only in a degenerated element


def test_vertices_normals_vanishing_sum_is_nan():
    # Two opposite copies of the same triangle: the weighted sum vanishes
    vertices = numpy.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.0]])
    normals = fem.compute_vertices_normals(vertices, [[0, 1, 2], [0, 2, 1]], "triangle_3")
    assert numpy.all(numpy.isnan(normals))


# =============================================================================
# Strains
# =============================================================================


def test_strains_doc_example():
    displacements = 0.1 * TETRA_SURFACE
    xi = numpy.repeat(fem.get_gauss_points("triangle_3"), 4, axis=0)
    strains = fem.compute_strains(displacements, TETRA_SURFACE, TETRA_FACES, "triangle_3", xi, numpy.arange(4))
    assert strains.shape == (4, 3, 3)
    assert numpy.allclose(strains[0], numpy.diag([0.1, 0.1, 0.0]))


def test_strains_symmetric_and_rigid_rotation_free():
    vertices = numpy.array([[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1.0]])
    connectivity = [[0, 1, 4, 3], [1, 2, 5, 4]]
    xi = numpy.random.default_rng(3).uniform(-1, 1, (6, 2))
    idx = [0, 1, 0, 1, 0, 1]
    # Small rigid rotation + translation (linearized): skew gradient, zero strain
    W = numpy.array([[0.0, -0.01], [0.01, 0.0]])
    strains = fem.compute_strains(vertices @ W.T + [3.0, 4.0], vertices, connectivity, "quadrangle_4", xi, idx)
    assert numpy.allclose(strains, 0.0)
    # Homogeneous gradient: strain = sym(G)
    G = numpy.array([[0.02, 0.04], [0.0, -0.01]])
    strains = fem.compute_strains(vertices @ G.T, vertices, connectivity, "quadrangle_4", xi, idx)
    assert numpy.allclose(strains, 0.5 * (G + G.T)[None])
    assert numpy.allclose(strains, numpy.swapaxes(strains, 1, 2))


def test_strains_unlocated_points():
    strains = fem.compute_strains(0.1 * TETRA_SURFACE, TETRA_SURFACE, TETRA_FACES, "triangle_3", [[0.2, 0.2]] * 2,
                                  [0, -1], allow_unlocated_points=True, default=0.0)
    assert numpy.all(strains[1] == 0.0)


@pytest.mark.parametrize("indices, allow", [([-1], False), ([-2], True), ([4], True)])
def test_strains_bad_indices_raise_index_error(indices, allow):
    with pytest.raises(IndexError):
        fem.compute_strains(0.1 * TETRA_SURFACE, TETRA_SURFACE, TETRA_FACES, "triangle_3", [[0.2, 0.2]], indices,
                            allow_unlocated_points=allow)


def test_strains_outside_point_raises_value_error():
    with pytest.raises(ValueError):
        fem.compute_strains(0.1 * TETRA_SURFACE, TETRA_SURFACE, TETRA_FACES, "triangle_3", [[0.8, 0.8]], [0])
    strains = fem.compute_strains(0.1 * TETRA_SURFACE, TETRA_SURFACE, TETRA_FACES, "triangle_3",
                                  [[1.0 + 1e-9, 0.0]], [0], tolerance=1e-6)
    assert numpy.all(numpy.isfinite(strains))


def test_strains_displacement_dimension_mismatch_rejected():
    with pytest.raises(ValueError):
        fem.compute_strains(numpy.zeros((4, 2)), TETRA_SURFACE, TETRA_FACES, "triangle_3", [[0.2, 0.2]], [0])
