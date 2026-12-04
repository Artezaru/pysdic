"""
Promises of the documentation of the operations of ``pysdic.fem``: shape function matrix,
remapping, Jacobian, interpolation, derivative and projection of a nodal property.

Written from the documentation only (black box).
"""

import numpy
import pytest
import scipy.sparse

from pysdic import fem

# Unit square split in two triangles (doc examples)
SQUARE = numpy.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
TRIS = numpy.array([[0, 1, 2], [0, 2, 3]])
XI = numpy.array([[0.2, 0.3], [0.6, 0.2]])
IDX = numpy.array([0, 1])

# Two quadrangles [0, 2] x [0, 1] (3 x 2 vertices)
QUAD_VERTICES = numpy.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]])
QUADS = numpy.array([[0, 1, 4, 3], [1, 2, 5, 4]])


def global_points(vertices, connectivity, element_type, xi, indices):
    return fem.compute_property_interpolation(vertices, connectivity, element_type, xi, indices)


# =============================================================================
# Shape function matrix
# =============================================================================


def test_shape_function_matrix_doc_example():
    N = fem.compute_shape_function_matrix(TRIS, "triangle_3", XI, IDX)
    assert N.shape == (2, 4)
    assert numpy.allclose(N, [[0.5, 0.2, 0.3, 0.0], [0.2, 0.0, 0.6, 0.2]])


@pytest.mark.parametrize("sparse_format, cls", [("csr", scipy.sparse.csr_matrix), ("coo", scipy.sparse.coo_matrix)])
def test_shape_function_matrix_sparse(sparse_format, cls):
    dense = fem.compute_shape_function_matrix(TRIS, "triangle_3", XI, IDX)
    sparse = fem.compute_shape_function_matrix(TRIS, "triangle_3", XI, IDX, sparse=True, sparse_format=sparse_format)
    assert scipy.sparse.issparse(sparse)
    assert sparse.format == sparse_format
    assert numpy.allclose(sparse.toarray(), dense)


def test_shape_function_matrix_ignores_sparse_format_when_dense():
    N = fem.compute_shape_function_matrix(TRIS, "triangle_3", XI, IDX, sparse_format="coo")
    assert isinstance(N, numpy.ndarray)


def test_shape_function_matrix_n_vertices():
    N = fem.compute_shape_function_matrix(TRIS, "triangle_3", XI, IDX, n_vertices=10)
    assert N.shape == (2, 10)
    assert numpy.all(N[:, 4:] == 0)
    # Inferred from the connectivity: max index + 1
    assert fem.compute_shape_function_matrix(numpy.array([[0, 1, 5]]), "triangle_3", XI[:1], [0]).shape == (1, 6)


def test_shape_function_matrix_rows_sum_to_one_and_only_element_vertices():
    rng = numpy.random.default_rng(0)
    xi = rng.uniform(-1, 1, (20, 2))
    idx = rng.integers(0, 2, 20)
    N = fem.compute_shape_function_matrix(QUADS, "quadrangle_4", xi, idx)
    assert numpy.allclose(N.sum(axis=1), 1.0)
    for row, e in zip(N, idx):
        outside = numpy.setdiff1d(numpy.arange(6), QUADS[e])
        assert numpy.all(row[outside] == 0)


def test_shape_function_matrix_unlocated_and_outside_points_are_zero_rows():
    xi = numpy.array([[0.2, 0.3], [0.0, 0.0], [0.9, 0.9]])  # Last one outside its triangle
    idx = numpy.array([0, -1, 0])
    N = fem.compute_shape_function_matrix(TRIS, "triangle_3", xi, idx, allow_unlocated_points=True)
    assert numpy.allclose(N[0].sum(), 1.0)
    assert numpy.all(N[1] == 0) and numpy.all(N[2] == 0)
    sparse = fem.compute_shape_function_matrix(TRIS, "triangle_3", xi, idx, allow_unlocated_points=True, sparse=True)
    assert sparse.getrow(1).nnz == 0 and sparse.getrow(2).nnz == 0  # No entry


def test_shape_function_matrix_tolerance():
    xi = numpy.array([[1.0 + 1e-9, 0.0]])
    assert numpy.all(fem.compute_shape_function_matrix(TRIS, "triangle_3", xi, [0]) == 0)
    assert numpy.isclose(fem.compute_shape_function_matrix(TRIS, "triangle_3", xi, [0], tolerance=1e-6).sum(), 1.0)


def test_assemble_shape_function_matrix_matches_compute():
    shape_functions = fem.compute_shape_functions(XI, "triangle_3")
    a = fem.assemble_shape_function_matrix(TRIS, IDX, shape_functions)
    b = fem.compute_shape_function_matrix(TRIS, "triangle_3", XI, IDX)
    assert numpy.allclose(a, b)


# =============================================================================
# Element indices and connectivity (common to all the functions)
# =============================================================================

FUNCTIONS_WITH_INDICES = {
    "shape_function_matrix": lambda idx, **kw: fem.compute_shape_function_matrix(TRIS, "triangle_3", XI, idx, **kw),
    "remap": lambda idx, **kw: fem.remap_vertices_coordinates(SQUARE, TRIS, idx, **kw),
    "jacobian": lambda idx, **kw: fem.compute_jacobian_matrix(SQUARE, TRIS, "triangle_3", XI, idx, **kw),
    "interpolation": lambda idx, **kw: fem.compute_property_interpolation(SQUARE, TRIS, "triangle_3", XI, idx, **kw),
    "derivative": lambda idx, **kw: fem.compute_property_derivative(SQUARE[:, 0], SQUARE, TRIS, "triangle_3", XI, idx, **kw),
    "projection": lambda idx, **kw: fem.compute_property_projection([1.0, 2.0], TRIS, "triangle_3", XI, idx, **kw),
}


@pytest.mark.parametrize("name", FUNCTIONS_WITH_INDICES)
def test_negative_index_rejected_by_default(name):
    with pytest.raises(IndexError):
        FUNCTIONS_WITH_INDICES[name]([0, -1])


@pytest.mark.parametrize("name", FUNCTIONS_WITH_INDICES)
def test_index_below_minus_one_always_rejected(name):
    with pytest.raises(IndexError):
        FUNCTIONS_WITH_INDICES[name]([0, -2], allow_unlocated_points=True)


@pytest.mark.parametrize("name", FUNCTIONS_WITH_INDICES)
def test_index_too_large_rejected(name):
    with pytest.raises((IndexError, ValueError)):
        FUNCTIONS_WITH_INDICES[name]([0, 2])


@pytest.mark.parametrize("bad_connectivity", [
    [[0, 1, 2], [0, 2, 4]],    # Vertex index >= N_v
    [[0, 1, 2], [0, 2, -1]],   # Negative vertex index
    [[0, 1, 1], [0, 2, 3]],    # Repeated vertex in an element
])
def test_invalid_connectivity_rejected(bad_connectivity):
    with pytest.raises((ValueError, IndexError)):
        fem.remap_vertices_coordinates(SQUARE, bad_connectivity, IDX)
    with pytest.raises((ValueError, IndexError)):
        fem.compute_property_interpolation(SQUARE, bad_connectivity, "triangle_3", XI, IDX)


def test_wrong_number_of_vertices_per_element_rejected():
    with pytest.raises(ValueError):
        fem.compute_property_interpolation(SQUARE, QUADS[:, :3] * 0 + TRIS[:1].repeat(2, 0), "quadrangle_4", XI, IDX)


def test_mismatched_points_and_indices_rejected():
    with pytest.raises(ValueError):
        fem.compute_property_interpolation(SQUARE, TRIS, "triangle_3", XI, [0, 1, 1])


# =============================================================================
# Remapping of the vertices
# =============================================================================


def test_remap_doc_example():
    remapped = fem.remap_vertices_coordinates(SQUARE, TRIS, [0, 1, -1], allow_unlocated_points=True)
    assert remapped.shape == (3, 3, 2)
    assert numpy.allclose(remapped[0], SQUARE[[0, 1, 2]])
    assert numpy.allclose(remapped[1], SQUARE[[0, 2, 3]])
    assert numpy.all(numpy.isnan(remapped[2]))


def test_remap_default_value_and_dtype():
    remapped = fem.remap_vertices_coordinates(SQUARE.astype(int), TRIS, [-1], allow_unlocated_points=True, default=7.0)
    assert remapped.dtype == numpy.float64
    assert numpy.all(remapped == 7.0)


def test_remap_empty():
    assert fem.remap_vertices_coordinates(SQUARE, TRIS, numpy.zeros(0, dtype=int)).shape == (0, 3, 2)


# =============================================================================
# Jacobian
# =============================================================================


def test_jacobian_doc_example():
    J = fem.compute_jacobian_matrix(SQUARE, TRIS, "triangle_3", XI, IDX)
    assert J.shape == (2, 2, 2)
    assert numpy.allclose(J, [[[1, 1], [0, 1]], [[1, 0], [1, 1]]])


def test_jacobian_of_affine_map_quadrangle():
    # Quadrangle [0, 2] x [0, 1] scaled: x = 1 + xi... (half sizes 0.5 for the elements of side 1)
    xi = numpy.random.default_rng(1).uniform(-1, 1, (5, 2))
    J = fem.compute_jacobian_matrix(QUAD_VERTICES, QUADS, "quadrangle_4", xi, [0, 1, 0, 1, 1])
    assert numpy.allclose(J, numpy.diag([0.5, 0.5])[None])


def test_jacobian_surface_in_3d_shape():
    vertices = numpy.hstack((SQUARE, numpy.zeros((4, 1))))
    J = fem.compute_jacobian_matrix(vertices, TRIS, "triangle_3", XI, IDX)
    assert J.shape == (2, 3, 2)
    assert numpy.allclose(J[:, 2], 0.0)


def test_jacobian_unlocated_default_and_outside_raises():
    J = fem.compute_jacobian_matrix(SQUARE, TRIS, "triangle_3", XI, [0, -1], allow_unlocated_points=True, default=-3.0)
    assert numpy.all(J[1] == -3.0)
    assert numpy.all(numpy.isnan(fem.compute_jacobian_matrix(SQUARE, TRIS, "triangle_3", XI, [0, -1],
                                                             allow_unlocated_points=True)[1]))
    with pytest.raises(ValueError):
        fem.compute_jacobian_matrix(SQUARE, TRIS, "triangle_3", [[0.8, 0.8]], [0])


def test_assemble_jacobian_matches_compute():
    _, dN = fem.compute_shape_functions(XI, "triangle_3", return_derivatives=True)
    remapped = fem.remap_vertices_coordinates(SQUARE, TRIS, IDX)
    assert numpy.allclose(fem.assemble_jacobian_matrix(dN, remapped),
                          fem.compute_jacobian_matrix(SQUARE, TRIS, "triangle_3", XI, IDX))


# =============================================================================
# Interpolation
# =============================================================================


def test_interpolation_doc_example():
    values = numpy.array([[10.0, 1.0], [20.0, 2.0], [30.0, 3.0], [40.0, 4.0]])
    result = fem.compute_property_interpolation(
        values, TRIS, "triangle_3", numpy.vstack((XI, [[0.0, 0.0]])), [0, 1, -1],
        allow_unlocated_points=True, default=[-1.0, 0.0],
    )
    assert result.shape == (3, 2)
    assert numpy.allclose(result[1], [28.0, 2.8])
    assert numpy.allclose(result[2], [-1.0, 0.0])
    assert numpy.allclose(result[0], 0.5 * values[0] + 0.2 * values[1] + 0.3 * values[2])


def test_interpolation_1d_values_become_one_component():
    result = fem.compute_property_interpolation([10.0, 20.0, 30.0, 40.0], TRIS, "triangle_3", XI, IDX)
    assert result.shape == (2, 1)


def test_interpolation_of_coordinates_gives_global_points():
    # Isoparametric: interpolating the coordinates gives the points
    points = global_points(QUAD_VERTICES, QUADS, "quadrangle_4", [[0.0, 0.0], [-1.0, 1.0]], [1, 0])
    assert numpy.allclose(points, [[1.5, 0.5], [0.0, 1.0]])


def test_interpolation_outside_raises_and_tolerance():
    with pytest.raises(ValueError):
        fem.compute_property_interpolation(SQUARE, TRIS, "triangle_3", [[0.8, 0.8]], [0])
    result = fem.compute_property_interpolation(SQUARE, TRIS, "triangle_3", [[1.0 + 1e-9, 0.0]], [0], tolerance=1e-6)
    assert numpy.allclose(result, [[1.0, 0.0]], atol=1e-6)


def test_interpolation_default_scalar():
    result = fem.compute_property_interpolation(SQUARE, TRIS, "triangle_3", XI, [-1, -1], allow_unlocated_points=True,
                                                default=5.0)
    assert numpy.all(result == 5.0)


def test_assemble_interpolation_matches_compute():
    shape_functions = fem.compute_shape_functions(XI, "triangle_3")
    assert numpy.allclose(fem.assemble_property_interpolation(SQUARE, TRIS, IDX, shape_functions),
                          fem.compute_property_interpolation(SQUARE, TRIS, "triangle_3", XI, IDX))


# =============================================================================
# Derivative
# =============================================================================


def test_derivative_doc_example_shape_and_linear_field():
    # Values 10, 20, 30, 40 at (0,0), (1,0), (1,1), (0,1)
    gradients = fem.compute_property_derivative([10.0, 20.0, 30.0, 40.0], SQUARE, TRIS, "triangle_3", XI, IDX)
    assert gradients.shape == (2, 1, 2)
    # Triangle 0: f = 10 + 10 x + 10 y; triangle 1: f = 10 - 10 x + 30 y
    assert numpy.allclose(gradients[0, 0], [10.0, 10.0])
    assert numpy.allclose(gradients[1, 0], [-10.0, 30.0])


@pytest.mark.parametrize("element_type, vertices, connectivity", [
    ("quadrangle_4", QUAD_VERTICES, QUADS),
    ("triangle_3", SQUARE, TRIS),
])
def test_derivative_of_linear_field_is_exact(element_type, vertices, connectivity):
    A = numpy.array([[1.0, -2.0], [0.5, 3.0], [0.0, 1.0]])  # 3 components
    values = vertices @ A.T + [1.0, 2.0, 3.0]
    xi = numpy.array([[0.1, 0.1], [0.3, 0.2]])
    gradients = fem.compute_property_derivative(values, vertices, connectivity, element_type, xi, [0, 1])
    assert gradients.shape == (2, 3, 2)
    assert numpy.allclose(gradients, A[None])


def test_derivative_of_coordinates_on_3d_surface_is_tangent_projector():
    # Tilted plane z = x in 3D (K = 2 < E = 3): the gradient of the coordinates is the
    # orthogonal projector on the tangent plane (pseudo-inverse)
    vertices = numpy.column_stack((SQUARE, SQUARE[:, 0]))
    gradients = fem.compute_property_derivative(vertices, vertices, TRIS, "triangle_3", XI, IDX)
    assert gradients.shape == (2, 3, 3)
    normal = numpy.array([-1.0, 0.0, 1.0]) / numpy.sqrt(2)
    projector = numpy.eye(3) - numpy.outer(normal, normal)
    assert numpy.allclose(gradients, projector[None])


def test_derivative_degenerated_element_raises():
    flat = numpy.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0]])  # Triangle 0 is flat
    with pytest.raises(ValueError):
        fem.compute_property_derivative([1.0, 2.0, 3.0, 4.0], flat, TRIS, "triangle_3", XI, IDX)


def test_derivative_unlocated_default_and_outside():
    g = fem.compute_property_derivative([1.0, 2.0, 3.0, 4.0], SQUARE, TRIS, "triangle_3", XI, [0, -1],
                                        allow_unlocated_points=True, default=0.0)
    assert numpy.all(g[1] == 0.0)
    with pytest.raises(ValueError):
        fem.compute_property_derivative([1.0, 2.0, 3.0, 4.0], SQUARE, TRIS, "triangle_3", [[2.0, 0.0]], [0])


def test_assemble_derivative_non_finite_jacobian_raises():
    _, dN = fem.compute_shape_functions(XI, "triangle_3", return_derivatives=True)
    J = numpy.full((2, 2, 2), numpy.nan)
    with pytest.raises(ValueError):
        fem.assemble_property_derivative([1.0, 2.0, 3.0, 4.0], TRIS, IDX, dN, J)


# =============================================================================
# Projection
# =============================================================================


def _doc_projection_points():
    xi = numpy.array([[0.2, 0.2], [0.2, 0.5], [0.5, 0.2], [0.1, 0.1]])
    xi = numpy.vstack([xi] * 2 + [[[0.0, 0.0]]][0])
    idx = numpy.append(numpy.repeat(numpy.arange(2), 4), -1)
    return xi, idx


@pytest.mark.parametrize("sparse", [False, True])
def test_projection_doc_example(sparse):
    xi, idx = _doc_projection_points()
    values = fem.compute_property_interpolation([10.0, 20.0, 30.0, 40.0], TRIS, "triangle_3", xi, idx,
                                                allow_unlocated_points=True)
    assert numpy.isnan(values[-1, 0])
    projected = fem.compute_property_projection(values, TRIS, "triangle_3", xi, idx, sparse=sparse,
                                                allow_unlocated_points=True)
    assert projected.shape == (4, 1)
    assert numpy.allclose(projected[:, 0], [10.0, 20.0, 30.0, 40.0])


def test_projection_unaffected_nodes():
    # Only points of the element 0: the vertex 3 is not affected
    xi = numpy.array([[0.2, 0.2], [0.2, 0.5], [0.5, 0.2]])
    values, mask = fem.compute_property_projection([1.0, 1.0, 1.0], TRIS, "triangle_3", xi, [0, 0, 0],
                                                   default=-9.0, return_unaffected=True)
    assert mask.dtype == bool and mask.shape == (4,)
    assert numpy.array_equal(mask, [False, False, False, True])
    assert values[3, 0] == -9.0
    assert numpy.allclose(values[:3, 0], 1.0)


def test_projection_n_vertices_extra_nodes_unaffected():
    xi, idx = _doc_projection_points()
    values = numpy.ones(len(idx))
    projected, mask = fem.compute_property_projection(values, TRIS, "triangle_3", xi, idx, n_vertices=6,
                                                      allow_unlocated_points=True, return_unaffected=True)
    assert projected.shape == (6, 1)
    assert numpy.array_equal(mask, [False] * 4 + [True] * 2)
    assert numpy.all(numpy.isnan(projected[4:]))


def test_projection_zero_weight_and_nan_ignored():
    xi, idx = _doc_projection_points()
    xi, idx = xi[:-1], idx[:-1]
    values = fem.compute_property_interpolation([10.0, 20.0, 30.0, 40.0], TRIS, "triangle_3", xi, idx)[:, 0]
    reference = fem.compute_property_projection(values, TRIS, "triangle_3", xi, idx)
    # An extra wrong point with zero weight, and an extra NaN point: no change
    xi2 = numpy.vstack((xi, [[0.3, 0.3], [0.3, 0.3]]))
    idx2 = numpy.append(idx, [0, 1])
    values2 = numpy.append(values, [1e6, numpy.nan])
    weights = numpy.append(numpy.ones(len(values)), [0.0, 1.0])
    projected = fem.compute_property_projection(values2, TRIS, "triangle_3", xi2, idx2, weights)
    assert numpy.allclose(projected, reference)


def test_projection_outside_point_raises():
    with pytest.raises(ValueError):
        fem.compute_property_projection([1.0], TRIS, "triangle_3", [[0.9, 0.9]], [0])


def test_projection_negative_weight_rejected():
    xi, idx = _doc_projection_points()
    with pytest.raises(ValueError):
        fem.compute_property_projection(numpy.ones(8), TRIS, "triangle_3", xi[:-1], idx[:-1], -numpy.ones(8))


def test_assemble_projection_sparse_and_dense_agree():
    xi, idx = _doc_projection_points()
    xi, idx = xi[:-1], idx[:-1]
    values = numpy.arange(8.0)
    dense = fem.compute_shape_function_matrix(TRIS, "triangle_3", xi, idx)
    a = fem.assemble_property_projection(values, dense)
    b = fem.assemble_property_projection(values, scipy.sparse.coo_matrix(dense))
    assert numpy.allclose(a, b)
