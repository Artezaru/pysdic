"""
Promises of the documentation of ``pysdic.fem``: location of points (locate_points), ray casting
(triangle_3_cast_rays, cast_rays) and displacement Jacobian (assemble_displacement_jacobian_matrix).

Written from the documentation only (black box). The ray casting requires ``open3d``.
"""

import numpy
import pytest
import scipy.sparse

from pysdic import fem

SQUARE = numpy.array([[0, 0], [1, 0], [1, 1], [0, 1.0]])
TRIS = numpy.array([[0, 1, 2], [0, 2, 3]])
TETRA_SURFACE = numpy.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
TETRA_FACES = numpy.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])


def grid_quadrangle_mesh(nx=3, ny=2):
    x, y = numpy.meshgrid(numpy.linspace(0, nx, nx + 1), numpy.linspace(0, ny, ny + 1))
    vertices = numpy.column_stack((x.ravel(), y.ravel()))
    i, j = numpy.meshgrid(numpy.arange(nx), numpy.arange(ny))
    v0 = (j * (nx + 1) + i).ravel()
    return vertices, numpy.column_stack((v0, v0 + 1, v0 + nx + 2, v0 + nx + 1))


def quadrangle_8_square():
    corners = numpy.array([[0, 0], [1, 0], [1, 1], [0, 1.0]])
    mids = 0.5 * (corners + numpy.roll(corners, -1, axis=0))
    return numpy.vstack((corners, mids)), numpy.arange(8)[None]


# =============================================================================
# locate_points
# =============================================================================


def test_locate_doc_example():
    xi, idx = fem.locate_points(SQUARE, TRIS, "triangle_3", [[0.75, 0.25], [2.0, 0.5]])
    assert xi.shape == (2, 2) and idx.shape == (2,)
    assert numpy.allclose(xi[0], [0.5, 0.25])
    assert numpy.array_equal(idx, [0, -1])
    assert numpy.all(numpy.isnan(xi[1]))


@pytest.mark.parametrize("element_type", ["triangle_3", "quadrangle_4"])
def test_locate_roundtrip(element_type):
    if element_type == "triangle_3":
        vertices, connectivity = SQUARE, TRIS
    else:
        vertices, connectivity = grid_quadrangle_mesh()
        vertices = vertices + 0.1 * numpy.sin(vertices[:, ::-1])  # Distorted (non affine) quadrangles
    rng = numpy.random.default_rng(0)
    idx_true = rng.integers(0, len(connectivity), 50)
    if element_type == "triangle_3":
        xi_true = rng.dirichlet(numpy.ones(3), 50)[:, 1:] * 0.98 + 0.005
    else:
        xi_true = rng.uniform(-0.95, 0.95, (50, 2))
    points = fem.compute_property_interpolation(vertices, connectivity, element_type, xi_true, idx_true)
    xi, idx = fem.locate_points(vertices, connectivity, element_type, points)
    assert numpy.array_equal(idx, idx_true)
    assert numpy.allclose(xi, xi_true, atol=1e-8)


def test_locate_quadratic_curved_element():
    vertices, connectivity = quadrangle_8_square()
    vertices[4, 1] = -0.2  # Curved bottom edge, bulging outward
    xi_true = numpy.array([[0.0, -0.99], [0.3, 0.4], [-0.9, 0.9]])
    points = fem.compute_property_interpolation(vertices, connectivity, "quadrangle_8", xi_true, [0, 0, 0])
    xi, idx = fem.locate_points(vertices, connectivity, "quadrangle_8", points)
    assert numpy.array_equal(idx, [0, 0, 0])
    assert numpy.allclose(xi, xi_true, atol=1e-8)
    # A point in the bulge (outside the chord of the curved edge) is still located
    xi, idx = fem.locate_points(vertices, connectivity, "quadrangle_8", [[0.5, -0.1]])
    assert idx[0] == 0


@pytest.mark.parametrize("n_subdivisions", [1, 2, 5])
def test_locate_n_subdivisions_does_not_change_the_result(n_subdivisions):
    vertices, connectivity = quadrangle_8_square()
    vertices[4, 1] = -0.2
    points = numpy.array([[0.5, 0.5], [0.2, 0.05], [0.5, -0.1]])
    xi, idx = fem.locate_points(vertices, connectivity, "quadrangle_8", points, n_subdivisions=n_subdivisions)
    assert numpy.all(idx == 0)
    back = fem.compute_property_interpolation(vertices, connectivity, "quadrangle_8", xi, idx)
    assert numpy.allclose(back, points, atol=1e-8)


def test_locate_boundary_point_lowest_index():
    # (0.5, 0.5) is on the diagonal shared by both triangles
    _, idx = fem.locate_points(SQUARE, TRIS, "triangle_3", [[0.5, 0.5], [0.0, 0.0]])
    assert numpy.array_equal(idx, [0, 0])
    vertices, connectivity = grid_quadrangle_mesh()
    _, idx = fem.locate_points(vertices, connectivity, "quadrangle_4", [[1.0, 1.0]])  # Shared by 4 elements
    assert idx[0] == 0


def test_locate_non_finite_points_unlocated():
    xi, idx = fem.locate_points(SQUARE, TRIS, "triangle_3", [[numpy.nan, 0.5], [numpy.inf, 0.0]])
    assert numpy.array_equal(idx, [-1, -1]) and numpy.all(numpy.isnan(xi))


def test_locate_result_strictly_inside_for_other_functions():
    # A point on the boundary up to rounding: the natural coordinates are moved onto the
    # reference element, so the strict interpolation accepts them
    points = [[1.0 - 1e-14, 0.3], [1e-15, 0.0]]
    xi, idx = fem.locate_points(SQUARE, TRIS, "triangle_3", points)
    assert numpy.all(idx >= 0)
    fem.compute_property_interpolation(SQUARE, TRIS, "triangle_3", xi, idx)  # No ValueError


def test_locate_empty_points():
    xi, idx = fem.locate_points(SQUARE, TRIS, "triangle_3", numpy.zeros((0, 2)))
    assert xi.shape == (0, 2) and idx.shape == (0,)


def test_locate_rejects_3d_or_non_surface_mesh():
    with pytest.raises(ValueError):
        fem.locate_points(TETRA_SURFACE, TETRA_FACES, "triangle_3", [[0.1, 0.1, 0.0]])
    with pytest.raises(ValueError):
        fem.locate_points([[0.0, 0.0], [1.0, 0.0]], [[0, 1]], "segment_2", [[0.5, 0.0]])


@pytest.mark.parametrize("kwargs", [{"tolerance": 0.0}, {"tolerance": -1.0}, {"max_iteration": 0},
                                    {"n_subdivisions": 0}])
def test_locate_bad_parameters(kwargs):
    vertices, connectivity = grid_quadrangle_mesh()
    with pytest.raises(ValueError):
        fem.locate_points(vertices, connectivity, "quadrangle_4", [[0.5, 0.5]], **kwargs)


def test_locate_bad_point_shape():
    with pytest.raises(ValueError):
        fem.locate_points(SQUARE, TRIS, "triangle_3", [[0.5, 0.5, 0.5]])


def test_locate_non_finite_vertices_rejected():
    vertices = SQUARE.copy()
    vertices[0] = numpy.nan
    with pytest.raises(ValueError):
        fem.locate_points(vertices, TRIS, "triangle_3", [[0.5, 0.5]])


# =============================================================================
# triangle_3_cast_rays
# =============================================================================

try:
    import open3d  # noqa: F401
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False
requires_open3d = pytest.mark.skipif(not HAS_OPEN3D, reason="open3d is not installed")


@requires_open3d
def test_triangle_cast_doc_example():
    xi, idx = fem.triangle_3_cast_rays(TETRA_SURFACE, TETRA_FACES, [[0.1, 0.2, -1.0], [2.0, 2.0, -1.0]],
                                       [[0, 0, 1.0], [0, 0, 1.0]])
    assert numpy.allclose(xi[0], [0.1, 0.2])
    assert numpy.array_equal(idx, [0, -1])
    assert numpy.all(numpy.isnan(xi[1]))


@requires_open3d
def test_triangle_cast_first_intersection_and_half_line():
    # From below, the ray enters by the face z = 0 first (face 0), then exits by the slanted face 3
    xi, idx = fem.triangle_3_cast_rays(TETRA_SURFACE, TETRA_FACES, [[0.1, 0.2, -1.0]], [[0, 0, 1.0]])
    assert idx[0] == 0
    # From above, the first face is the slanted one (both sides are intersected)
    xi, idx = fem.triangle_3_cast_rays(TETRA_SURFACE, TETRA_FACES, [[0.1, 0.2, 2.0]], [[0, 0, -1.0]])
    assert idx[0] == 3
    # Opposite direction: nothing behind the origin
    xi, idx = fem.triangle_3_cast_rays(TETRA_SURFACE, TETRA_FACES, [[0.1, 0.2, -1.0]], [[0, 0, -1.0]])
    assert idx[0] == -1


@requires_open3d
def test_triangle_cast_unnormalized_direction():
    a = fem.triangle_3_cast_rays(TETRA_SURFACE, TETRA_FACES, [[0.1, 0.2, -1.0]], [[0, 0, 1.0]])
    b = fem.triangle_3_cast_rays(TETRA_SURFACE, TETRA_FACES, [[0.1, 0.2, -1.0]], [[0, 0, 123.0]])
    assert numpy.allclose(a[0], b[0]) and numpy.array_equal(a[1], b[1])


@requires_open3d
def test_triangle_cast_double_precision_roundtrip():
    rng = numpy.random.default_rng(1)
    xi_true = rng.dirichlet(numpy.ones(3), 20)[:, 1:] * 0.9 + 0.05
    vertices = numpy.array([[1000.0, 2000.0, 3.0], [1001.0, 2000.0, 3.1], [1000.0, 2001.0, 2.9]])
    points = fem.compute_property_interpolation(vertices, [[0, 1, 2]], "triangle_3", xi_true, numpy.zeros(20, int))
    origins = points + [0, 0, 5.0]
    xi, idx = fem.triangle_3_cast_rays(vertices, [[0, 1, 2]], origins, numpy.tile([0, 0, -1.0], (20, 1)))
    assert numpy.all(idx == 0)
    assert numpy.allclose(xi, xi_true, atol=1e-9)


@requires_open3d
def test_triangle_cast_close_to_edge_is_inside():
    vertices = numpy.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.0]])
    xi, idx = fem.triangle_3_cast_rays(vertices, [[0, 1, 2]], [[0.5, 1e-9, 1.0]], [[0, 0, -1.0]])
    if idx[0] == 0:
        assert numpy.all(xi[0] >= 0) and xi[0].sum() <= 1
        fem.compute_property_interpolation(vertices, [[0, 1, 2]], "triangle_3", xi, idx)  # Strictly inside


@requires_open3d
@pytest.mark.parametrize("bad", [{"ray_directions": [[0, 0, 0.0]]}, {"ray_origins": [[numpy.nan, 0, 0]]}])
def test_triangle_cast_bad_rays(bad):
    kwargs = {"ray_origins": [[0.1, 0.2, -1.0]], "ray_directions": [[0, 0, 1.0]]}
    kwargs.update(bad)
    with pytest.raises(ValueError):
        fem.triangle_3_cast_rays(TETRA_SURFACE, TETRA_FACES, **kwargs)


# =============================================================================
# cast_rays
# =============================================================================


@requires_open3d
def test_cast_doc_example():
    vertices = numpy.array([[-1, -1, 0], [1, -1, 0], [1, 1, 1], [-1, 1, 0]])
    xi, idx = fem.cast_rays(vertices, [[0, 1, 2, 3]], "quadrangle_4", ray_origins=[[0.5, 0.5, 5.0]],
                            ray_directions=[[0.0, 0.0, -1.0]])
    assert numpy.allclose(xi, [[0.5, 0.5]])
    assert numpy.array_equal(idx, [0])


@requires_open3d
def test_cast_triangle_3_same_as_triangle_3_cast_rays():
    origins = [[0.1, 0.2, -1.0], [0.1, 0.2, 2.0], [3.0, 3.0, 3.0]]
    directions = [[0, 0, 1.0], [0, 0, -1.0], [0, 0, 1.0]]
    a = fem.cast_rays(TETRA_SURFACE, TETRA_FACES, "triangle_3", origins, directions)
    b = fem.triangle_3_cast_rays(TETRA_SURFACE, TETRA_FACES, origins, directions)
    assert numpy.allclose(a[0], b[0], equal_nan=True) and numpy.array_equal(a[1], b[1])


@requires_open3d
@pytest.mark.parametrize("retry_neighbors", [False, True])
def test_cast_curved_surface_roundtrip(retry_neighbors):
    # Cylindrical patch of quadrangle_8 elements, rays along -z towards known points
    vertices, connectivity = quadrangle_8_square()
    vertices3 = numpy.column_stack((vertices, 0.3 * numpy.sin(numpy.pi * vertices[:, 0])))
    rng = numpy.random.default_rng(2)
    xi_true = rng.uniform(-0.9, 0.9, (30, 2))
    points = fem.compute_property_interpolation(vertices3, connectivity, "quadrangle_8", xi_true, numpy.zeros(30, int))
    xi, idx = fem.cast_rays(vertices3, connectivity, "quadrangle_8", points + [0, 0, 2.0],
                            numpy.tile([0, 0, -1.0], (30, 1)), retry_neighbors=retry_neighbors)
    assert numpy.all(idx == 0)
    assert numpy.allclose(xi, xi_true, atol=1e-8)


@requires_open3d
def test_cast_miss_and_behind():
    vertices = numpy.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0.0]])
    xi, idx = fem.cast_rays(vertices, [[0, 1, 2, 3]], "quadrangle_4", [[5.0, 5.0, 1.0], [0.0, 0.0, 1.0]],
                            [[0, 0, -1.0], [0, 0, 1.0]])
    assert numpy.array_equal(idx, [-1, -1]) and numpy.all(numpy.isnan(xi))


@requires_open3d
def test_cast_rejects_2d_mesh_and_volume_mesh():
    with pytest.raises(ValueError):
        fem.cast_rays(SQUARE, TRIS, "triangle_3", [[0.5, 0.5]], [[0.0, 1.0]])
    with pytest.raises(ValueError):
        fem.cast_rays(TETRA_SURFACE, [[0, 1, 2, 3]], "tetrahedron_4", [[0.1, 0.1, -1.0]], [[0, 0, 1.0]])


@requires_open3d
@pytest.mark.parametrize("kwargs", [{"n_subdivisions": 0}, {"max_iteration": 0}, {"tolerance": -1.0}])
def test_cast_bad_parameters(kwargs):
    vertices = numpy.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0.0]])
    with pytest.raises(ValueError):
        fem.cast_rays(vertices, [[0, 1, 2, 3]], "quadrangle_4", [[0, 0, 1.0]], [[0, 0, -1.0]], **kwargs)


# =============================================================================
# assemble_displacement_jacobian_matrix
# =============================================================================


def _setup(M=5, P=2, seed=3):
    rng = numpy.random.default_rng(seed)
    xi = rng.dirichlet(numpy.ones(3), M)[:, 1:]
    idx = rng.integers(0, 2, M)
    N = fem.compute_shape_functions(xi, "triangle_3")
    gradients = rng.normal(size=(M, P, 2))
    return gradients, N, idx


def test_displacement_jacobian_shape_and_blocks():
    gradients, N, idx = _setup()
    J = fem.assemble_displacement_jacobian_matrix(gradients, N, TRIS, idx)
    M, P, E, Nv = 5, 2, 2, 4
    assert J.shape == (M * P, Nv * E)
    Nmat = fem.assemble_shape_function_matrix(TRIS, idx, N)
    for p in range(P):
        for e in range(E):
            block = J[p * M:(p + 1) * M, e * Nv:(e + 1) * Nv]
            assert numpy.allclose(block, gradients[:, p, e][:, None] * Nmat)


def test_displacement_jacobian_first_order_variation():
    # dR = grad I . u(m), with the documented orderings of dU (F) and R (F)
    gradients, N, idx = _setup()
    U = numpy.random.default_rng(4).normal(size=(4, 2))
    J = fem.assemble_displacement_jacobian_matrix(gradients, N, TRIS, idx)
    u = fem.assemble_property_interpolation(U, TRIS, idx, N)  # (M, E)
    dR = numpy.einsum("mpe,me->mp", gradients, u)
    assert numpy.allclose(J @ U.flatten(order="F"), dR.flatten(order="F"))


def test_displacement_jacobian_2d_gradients_single_component():
    gradients, N, idx = _setup(P=1)
    a = fem.assemble_displacement_jacobian_matrix(gradients[:, 0, :], N, TRIS, idx)
    b = fem.assemble_displacement_jacobian_matrix(gradients, N, TRIS, idx)
    assert numpy.allclose(a, b)


def test_displacement_jacobian_sparse_csr_matches_dense():
    gradients, N, idx = _setup()
    dense = fem.assemble_displacement_jacobian_matrix(gradients, N, TRIS, idx)
    sparse = fem.assemble_displacement_jacobian_matrix(gradients, N, TRIS, idx, sparse=True)
    assert scipy.sparse.issparse(sparse) and sparse.format == "csr"
    assert numpy.allclose(sparse.toarray(), dense)
    assert sparse.has_sorted_indices
    sparse.sum_duplicates()


def test_displacement_jacobian_non_finite_gradient_explicit_zeros_same_structure():
    gradients, N, idx = _setup()
    reference = fem.assemble_displacement_jacobian_matrix(gradients, N, TRIS, idx, sparse=True)
    gradients[1] = numpy.nan
    sparse = fem.assemble_displacement_jacobian_matrix(gradients, N, TRIS, idx, sparse=True)
    assert numpy.array_equal(sparse.indptr, reference.indptr) and numpy.array_equal(sparse.indices, reference.indices)
    dense = sparse.toarray()
    assert numpy.all(dense[[1, 6]] == 0)  # Rows p * M + 1
    assert numpy.all(numpy.isfinite(dense))


def test_displacement_jacobian_unlocated_point_no_entries():
    gradients, N, idx = _setup()
    idx = idx.copy()
    idx[2] = -1
    sparse = fem.assemble_displacement_jacobian_matrix(gradients, N, TRIS, idx, sparse=True, allow_unlocated_points=True)
    assert sparse.getrow(2).nnz == 0 and sparse.getrow(7).nnz == 0
    with pytest.raises(IndexError):
        fem.assemble_displacement_jacobian_matrix(gradients, N, TRIS, idx)


def test_displacement_jacobian_non_finite_shape_function_raises():
    gradients, N, idx = _setup()
    N = N.copy()
    N[0, 0] = numpy.nan
    with pytest.raises(ValueError):
        fem.assemble_displacement_jacobian_matrix(gradients, N, TRIS, idx)


def test_displacement_jacobian_n_vertices():
    gradients, N, idx = _setup()
    J = fem.assemble_displacement_jacobian_matrix(gradients, N, TRIS, idx, n_vertices=6)
    assert J.shape == (10, 12)
