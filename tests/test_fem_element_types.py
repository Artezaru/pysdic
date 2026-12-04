"""
Promises of the documentation of the element types of ``pysdic.fem``:
list_element_types, get_element_type_properties, compute_shape_functions, get_gauss_points,
get_grid_points.

Written from the documentation only (black box).
"""

import itertools
import math

import numpy
import pytest

from pysdic import fem

ALL_TYPES = fem.list_element_types()


def props(element_type):
    return fem.get_element_type_properties(element_type)


def nodes(element_type):
    return numpy.array(props(element_type)["nodes_natural_coordinates"], dtype=float)


def random_inside(element_type, n, seed=0):
    # Random points strictly inside the reference element
    rng = numpy.random.default_rng(seed)
    K = props(element_type)["expected_K"]
    if props(element_type)["reference_domain"] == "hypercube":
        return rng.uniform(-0.9, 0.9, (n, K))
    points = rng.dirichlet(numpy.ones(K + 1), n)[:, 1:] * 0.98 + 0.005
    return points


# =============================================================================
# list_element_types
# =============================================================================


def test_list_returns_tuple_of_str():
    assert isinstance(ALL_TYPES, tuple)
    assert all(isinstance(t, str) for t in ALL_TYPES)
    assert "segment_2" in ALL_TYPES and "triangle_3" in ALL_TYPES


@pytest.mark.parametrize("K", [1, 2, 3])
def test_list_filter_by_dimension(K):
    selected = fem.list_element_types(n_topological_dimensions=K)
    assert len(selected) > 0
    assert set(selected) <= set(ALL_TYPES)
    assert all(props(t)["expected_K"] == K for t in selected)
    # Every type of dimension K is listed
    assert set(selected) == {t for t in ALL_TYPES if props(t)["expected_K"] == K}


def test_list_doc_example_K2():
    # The doc example prints exactly this tuple
    assert fem.list_element_types(n_topological_dimensions=2) == (
        "triangle_3", "triangle_6", "quadrangle_4", "quadrangle_8", "quadrangle_9"
    )


def test_list_documented_families_per_dimension():
    # 1: segments, 2: triangles and quadrangles, 3: tetrahedra and hexahedra
    families = {1: {"segment"}, 2: {"triangle", "quadrangle"}, 3: {"tetrahedron", "hexahedron"}}
    for K, expected in families.items():
        assert {props(t)["family"] for t in fem.list_element_types(n_topological_dimensions=K)} == expected


def test_list_dimension_without_element_type_is_empty():
    assert fem.list_element_types(n_topological_dimensions=7) == ()


@pytest.mark.parametrize("bad, error", [(0, ValueError), (-1, ValueError), (1.5, TypeError), ("2", TypeError)])
def test_list_bad_dimension(bad, error):
    with pytest.raises(error):
        fem.list_element_types(n_topological_dimensions=bad)


# =============================================================================
# get_element_type_properties
# =============================================================================

KEYS = {
    "expected_N_vpe", "expected_K", "family", "order", "reference_domain", "reference_measure",
    "reference_center", "gauss_degree", "nodes_natural_coordinates", "corner_nodes", "edges", "faces",
    "face_types", "meshio_cell_type", "vtk_cell_type",
}

# Table of fem.rst (K, N_vpe, meshio, vtk)
TABLE = {
    "segment_2": (1, 2, "line", 3),
    "segment_3": (1, 3, "line3", 21),
    "triangle_3": (2, 3, "triangle", 5),
    "triangle_6": (2, 6, "triangle6", 22),
    "quadrangle_4": (2, 4, "quad", 9),
    "quadrangle_8": (2, 8, "quad8", 23),
    "quadrangle_9": (2, 9, "quad9", 28),
    "tetrahedron_4": (3, 4, "tetra", 10),
    "tetrahedron_10": (3, 10, "tetra10", 24),
    "hexahedron_8": (3, 8, "hexahedron", 12),
    "hexahedron_20": (3, 20, "hexahedron20", 25),
}


def test_supported_types_match_the_table():
    assert set(ALL_TYPES) == set(TABLE)


@pytest.mark.parametrize("element_type", ALL_TYPES)
def test_properties_keys_and_table(element_type):
    p = props(element_type)
    assert KEYS <= set(p)
    K, N, meshio_type, vtk_type = TABLE[element_type]
    assert p["expected_K"] == K
    assert p["expected_N_vpe"] == N
    assert p["meshio_cell_type"] == meshio_type
    assert p["vtk_cell_type"] == vtk_type
    assert p["family"] == element_type.split("_")[0]
    assert p["order"] in (1, 2)


@pytest.mark.parametrize("element_type", ALL_TYPES)
def test_properties_are_read_only_and_tuples(element_type):
    p = props(element_type)
    with pytest.raises(TypeError):
        p["order"] = 5
    for key in ("nodes_natural_coordinates", "corner_nodes", "edges", "faces", "face_types"):
        assert isinstance(p[key], tuple), key
    # A second call gives the same values (no mutation leaked)
    assert props(element_type)["order"] == p["order"]


@pytest.mark.parametrize("name", ["TRIANGLE_3", "Triangle_3", "triangle_3"])
def test_properties_case_insensitive(name):
    assert props(name)["expected_N_vpe"] == 3


@pytest.mark.parametrize("bad", ["triangle_4", "", "segment"])
def test_properties_unknown_type(bad):
    with pytest.raises(ValueError):
        props(bad)


def test_properties_doc_example():
    p = props("triangle_6")
    assert (p["expected_K"], p["order"]) == (2, 2)
    assert p["edges"] == ((0, 3, 1), (1, 4, 2), (2, 5, 0))


@pytest.mark.parametrize("element_type", ALL_TYPES)
def test_reference_domain_measure_center(element_type):
    p = props(element_type)
    K = p["expected_K"]
    x = nodes(element_type)
    assert x.shape == (p["expected_N_vpe"], K)
    center = numpy.asarray(p["reference_center"], dtype=float)
    assert center.shape == (K,)
    if p["reference_domain"] == "hypercube":
        assert p["family"] in ("segment", "quadrangle", "hexahedron")
        assert numpy.all(numpy.abs(x) <= 1 + 1e-12)
        assert math.isclose(p["reference_measure"], 2.0**K)
        assert numpy.allclose(center, 0.0)
    else:
        assert p["reference_domain"] == "simplex"
        assert p["family"] in ("triangle", "tetrahedron")
        assert numpy.all(x >= -1e-12) and numpy.all(x.sum(axis=1) <= 1 + 1e-12)
        assert math.isclose(p["reference_measure"], 1.0 / math.factorial(K))
        assert numpy.allclose(center, 1.0 / (K + 1))


@pytest.mark.parametrize("element_type", ALL_TYPES)
def test_corner_nodes_are_vertices_of_the_domain(element_type):
    p = props(element_type)
    K = p["expected_K"]
    corners = nodes(element_type)[list(p["corner_nodes"])]
    if p["reference_domain"] == "hypercube":
        assert len(corners) == 2**K
        assert numpy.allclose(numpy.abs(corners), 1.0)
    else:
        assert len(corners) == K + 1
        assert {tuple(c) for c in corners} == {tuple(r) for r in numpy.vstack((numpy.zeros(K), numpy.eye(K)))}


@pytest.mark.parametrize("element_type", ALL_TYPES)
def test_edges_ordered_along_the_edge(element_type):
    p = props(element_type)
    x = nodes(element_type)
    corners = set(p["corner_nodes"])
    for edge in p["edges"]:
        assert edge[0] in corners and edge[-1] in corners
        if p["order"] == 1:
            assert len(edge) == 2
        else:
            assert len(edge) == 3
            assert numpy.allclose(x[edge[1]], 0.5 * (x[edge[0]] + x[edge[2]]))  # Middle node in between


@pytest.mark.parametrize("element_type", fem.list_element_types(n_topological_dimensions=2))
def test_edges_counterclockwise_for_surfaces(element_type):
    p = props(element_type)
    x = nodes(element_type)
    starts = [x[e[0]] for e in p["edges"]]
    # Chained edges: the end of an edge is the start of the next one
    for e, f in zip(p["edges"], p["edges"][1:] + p["edges"][:1]):
        assert e[-1] == f[0]
    polygon = numpy.array(starts)
    area = 0.5 * numpy.sum(polygon[:, 0] * numpy.roll(polygon[:, 1], -1) - numpy.roll(polygon[:, 0], -1) * polygon[:, 1])
    assert area > 0  # Counterclockwise
    assert math.isclose(area, p["reference_measure"])


@pytest.mark.parametrize("element_type", ALL_TYPES)
def test_faces(element_type):
    p = props(element_type)
    K = p["expected_K"]
    assert len(p["faces"]) == len(p["face_types"])
    if K == 1:
        assert p["faces"] == ()
    elif K == 2:
        assert len(p["faces"]) == 1
        assert sorted(p["faces"][0]) == list(range(p["expected_N_vpe"]))
        assert p["face_types"][0] == element_type
    else:
        x = nodes(element_type)
        center = numpy.asarray(p["reference_center"], dtype=float)
        for face, face_type in zip(p["faces"], p["face_types"]):
            assert len(face) == props(face_type)["expected_N_vpe"]
            assert props(face_type)["expected_K"] == 2
            # Outward orientation: (b - a) x (c - a) points away from the center
            a, b, c = x[face[0]], x[face[1]], x[face[2]]
            normal = numpy.cross(b - a, c - a)
            face_center = x[list(face)].mean(axis=0)
            assert numpy.dot(normal, face_center - center) > 0


# =============================================================================
# compute_shape_functions
# =============================================================================


@pytest.mark.parametrize("element_type", ALL_TYPES)
def test_kronecker_at_nodes(element_type):
    x = nodes(element_type)
    N = fem.compute_shape_functions(x, element_type)
    assert N.shape == (len(x), len(x))
    assert N.dtype == numpy.float64
    assert numpy.allclose(N, numpy.eye(len(x)), atol=1e-12)


@pytest.mark.parametrize("element_type", ALL_TYPES)
def test_partition_of_unity_and_linear_reproduction(element_type):
    x = random_inside(element_type, 50)
    N, dN = fem.compute_shape_functions(x, element_type, return_derivatives=True)
    K = x.shape[1]
    assert N.shape == (50, len(nodes(element_type)))
    assert dN.shape == (50, len(nodes(element_type)), K)
    assert numpy.allclose(N.sum(axis=1), 1.0)
    assert numpy.allclose(dN.sum(axis=1), 0.0)
    # The nodes coordinates are reproduced (isoparametric) and their gradient is the identity
    assert numpy.allclose(N @ nodes(element_type), x)
    assert numpy.allclose(numpy.einsum("pjk,jl->plk", dN, nodes(element_type)), numpy.eye(K)[None])


@pytest.mark.parametrize("element_type", ALL_TYPES)
def test_derivatives_match_finite_differences(element_type):
    x = random_inside(element_type, 10, seed=3)
    _, dN = fem.compute_shape_functions(x, element_type, return_derivatives=True)
    h = 1e-6
    for k in range(x.shape[1]):
        step = numpy.zeros(x.shape[1])
        step[k] = h
        fd = (fem.compute_shape_functions(x + step, element_type, default=None)
              - fem.compute_shape_functions(x - step, element_type, default=None)) / (2 * h)
        assert numpy.allclose(dN[:, :, k], fd, atol=1e-6)


def test_doc_example_triangle_6():
    coords = numpy.array([[0.0, 0.0], [0.5, 0.0], [0.0, 0.5], [0.7, 0.5]])
    N = fem.compute_shape_functions(coords, element_type="triangle_6")
    expected = numpy.zeros((4, 6))
    expected[0, 0] = expected[1, 3] = expected[2, 5] = 1.0
    assert numpy.allclose(N, expected)


def test_one_dimensional_input_accepted_for_segments():
    a = fem.compute_shape_functions(numpy.array([-1.0, 0.0, 1.0]), "segment_2")
    b = fem.compute_shape_functions(numpy.array([[-1.0], [0.0], [1.0]]), "segment_2")
    assert numpy.allclose(a, b)
    assert numpy.allclose(a, [[1, 0], [0.5, 0.5], [0, 1]])


def test_integer_input_converted_to_float():
    N = fem.compute_shape_functions([[0, 0], [1, 0]], "triangle_3")
    assert N.dtype == numpy.float64
    assert numpy.allclose(N, [[1, 0, 0], [0, 1, 0]])


def test_empty_input():
    N, dN = fem.compute_shape_functions(numpy.zeros((0, 2)), "quadrangle_4", return_derivatives=True)
    assert N.shape == (0, 4) and dN.shape == (0, 4, 2)


@pytest.mark.parametrize("element_type, outside", [
    ("segment_2", [[1.5]]), ("triangle_3", [[0.7, 0.5]]), ("quadrangle_4", [[1.2, 0.0]]),
    ("tetrahedron_4", [[0.5, 0.5, 0.5]]), ("hexahedron_8", [[0.0, 0.0, -1.1]]),
])
def test_default_outside(element_type, outside):
    N, dN = fem.compute_shape_functions(outside, element_type, return_derivatives=True)
    assert numpy.all(N == 0.0) and numpy.all(dN == 0.0)
    N = fem.compute_shape_functions(outside, element_type, default=numpy.nan)
    assert numpy.all(numpy.isnan(N))
    N = fem.compute_shape_functions(outside, element_type, default=None)  # Extrapolation
    assert numpy.isclose(N.sum(), 1.0)


def test_tolerance_enlarges_the_valid_range():
    point = [[1.0 + 1e-9, 0.0]]
    assert numpy.all(fem.compute_shape_functions(point, "quadrangle_4") == 0.0)
    N = fem.compute_shape_functions(point, "quadrangle_4", tolerance=1e-6)
    assert numpy.isclose(N.sum(), 1.0)


def test_boundary_points_are_inside():
    # Points exactly on the boundary are valid (with tolerance 0)
    N = fem.compute_shape_functions([[0.5, 0.5], [0.0, 0.3]], "triangle_3")
    assert numpy.allclose(N.sum(axis=1), 1.0)


@pytest.mark.parametrize("bad_tolerance", [-1.0])
def test_negative_tolerance_rejected(bad_tolerance):
    with pytest.raises(ValueError):
        fem.compute_shape_functions([[0.0, 0.0]], "triangle_3", tolerance=bad_tolerance)


def test_wrong_dimension_rejected():
    with pytest.raises(ValueError):
        fem.compute_shape_functions([[0.0, 0.0, 0.0]], "triangle_3")
    with pytest.raises(ValueError):
        fem.compute_shape_functions([0.0, 0.0], "triangle_3")  # 1D input only for K = 1


def test_unknown_type_rejected():
    with pytest.raises(ValueError):
        fem.compute_shape_functions([[0.0, 0.0]], "pentagon_5")


def test_case_insensitive_type():
    assert numpy.allclose(fem.compute_shape_functions([[0.2, 0.3]], "QUADRANGLE_4"),
                          fem.compute_shape_functions([[0.2, 0.3]], "quadrangle_4"))


# =============================================================================
# get_gauss_points
# =============================================================================

N_GP = {
    "segment_2": 1, "segment_3": 2, "triangle_3": 1, "tetrahedron_4": 1, "triangle_6": 3, "tetrahedron_10": 4,
    "quadrangle_4": 4, "hexahedron_8": 8, "quadrangle_8": 9, "quadrangle_9": 9, "hexahedron_20": 27,
}
DEGREE = {
    "segment_2": 1, "segment_3": 3, "triangle_3": 1, "tetrahedron_4": 1, "triangle_6": 2, "tetrahedron_10": 2,
    "quadrangle_4": 3, "hexahedron_8": 3, "quadrangle_8": 5, "quadrangle_9": 5, "hexahedron_20": 5,
}


def exact_monomial_integral(element_type, exponents):
    # Integral of prod xi_k^a_k over the reference element
    p = props(element_type)
    if p["reference_domain"] == "hypercube":
        return math.prod(0.0 if a % 2 else 2.0 / (a + 1) for a in exponents)
    K = len(exponents)
    return math.prod(math.factorial(a) for a in exponents) / math.factorial(sum(exponents) + K)


@pytest.mark.parametrize("element_type", ALL_TYPES)
def test_gauss_table(element_type):
    points, weights = fem.get_gauss_points(element_type, return_weights=True)
    K = props(element_type)["expected_K"]
    assert points.shape == (N_GP[element_type], K)
    assert weights.shape == (N_GP[element_type],)
    assert props(element_type)["gauss_degree"] == DEGREE[element_type]
    assert math.isclose(weights.sum(), props(element_type)["reference_measure"])
    assert numpy.all(weights > 0)
    # Points inside the element
    assert numpy.allclose(fem.compute_shape_functions(points, element_type).sum(axis=1), 1.0)
    # Without weights: same points
    assert numpy.allclose(fem.get_gauss_points(element_type), points)


@pytest.mark.parametrize("element_type", ALL_TYPES)
def test_gauss_exactness(element_type):
    points, weights = fem.get_gauss_points(element_type, return_weights=True)
    p = props(element_type)
    K, degree = p["expected_K"], p["gauss_degree"]
    for exponents in itertools.product(range(degree + 1), repeat=K):
        if p["reference_domain"] == "simplex" and sum(exponents) > degree:
            continue  # Total degree for a simplex, degree in each direction for a hypercube
        value = numpy.sum(weights * numpy.prod(points**numpy.array(exponents), axis=1))
        assert math.isclose(value, exact_monomial_integral(element_type, exponents), abs_tol=1e-12), exponents


@pytest.mark.parametrize("element_type", [t for t in ALL_TYPES if props(t)["reference_domain"] == "hypercube"])
def test_gauss_order_xi_fastest(element_type):
    points = fem.get_gauss_points(element_type)
    K = points.shape[1]
    n = round(len(points) ** (1 / K))
    grid = points.reshape((n,) * K + (K,))
    # Along the last axis of the reshaped grid (the fastest), only xi varies
    if K >= 2:
        assert numpy.allclose(numpy.diff(grid[..., 1], axis=-1), 0.0)
        assert numpy.all(numpy.diff(grid[..., 0], axis=-1) > 0)


@pytest.mark.parametrize("element_type", ["triangle_6", "tetrahedron_10"])
def test_gauss_simplex_one_point_near_each_vertex(element_type):
    points = fem.get_gauss_points(element_type)
    K = points.shape[1]
    vertices = numpy.vstack((numpy.zeros(K), numpy.eye(K)))
    distances = numpy.linalg.norm(points[:, None] - vertices[None], axis=2)
    assert numpy.array_equal(distances.argmin(axis=1), numpy.arange(K + 1))


@pytest.mark.parametrize("element_type", ["triangle_3", "tetrahedron_4"])
def test_gauss_simplex_centroid(element_type):
    points = fem.get_gauss_points(element_type)
    K = points.shape[1]
    assert numpy.allclose(points, 1.0 / (K + 1))


def test_gauss_doc_example():
    points, weights = fem.get_gauss_points("triangle_6", return_weights=True)
    assert math.isclose(numpy.sum(weights * points[:, 0] * points[:, 1]), 1 / 24)


def test_gauss_unknown_type():
    with pytest.raises(ValueError):
        fem.get_gauss_points("triangle_7")


# =============================================================================
# get_grid_points
# =============================================================================


@pytest.mark.parametrize("element_type", ALL_TYPES)
@pytest.mark.parametrize("n", [1, 2, 3])
def test_grid_shapes_and_weights(element_type, n):
    points, weights = fem.get_grid_points(element_type, n, return_weights=True)
    p = props(element_type)
    K = p["expected_K"]
    assert points.shape == (n**K, K)
    assert numpy.allclose(weights, p["reference_measure"] / n**K)
    assert math.isclose(weights.sum(), p["reference_measure"])
    assert numpy.allclose(fem.compute_shape_functions(points, element_type).sum(axis=1), 1.0)  # Inside
    assert len({tuple(numpy.round(x, 12)) for x in points}) == n**K  # Distinct


@pytest.mark.parametrize("element_type", [t for t in ALL_TYPES if props(t)["reference_domain"] == "hypercube"])
def test_grid_hypercube_centers(element_type):
    n = 3
    points = fem.get_grid_points(element_type, n)
    K = points.shape[1]
    centers = -1 + (2 * numpy.arange(n) + 1) / n
    expected = numpy.stack(numpy.meshgrid(*([centers] * K), indexing="ij")[::-1], axis=-1).reshape(-1, K)
    expected = numpy.array([p[::-1] for p in itertools.product(centers, repeat=K)])  # xi fastest
    assert numpy.allclose(points, expected)


def test_grid_n1_is_the_center():
    for element_type in ALL_TYPES:
        point = fem.get_grid_points(element_type, 1)
        assert numpy.allclose(point[0], props(element_type)["reference_center"])


@pytest.mark.parametrize("element_type", ["triangle_3", "tetrahedron_4"])
def test_grid_simplex_midpoint_rule_exact_for_linear(element_type):
    # Centroids of cells of equal measure: exact for the linear functions
    points, weights = fem.get_grid_points(element_type, 4, return_weights=True)
    K = points.shape[1]
    for k in range(K):
        exponents = [0] * K
        exponents[k] = 1
        assert math.isclose(numpy.sum(weights * points[:, k]), exact_monomial_integral(element_type, exponents))


def test_grid_doc_example():
    points, weights = fem.get_grid_points("quadrangle_4", 2, return_weights=True)
    assert numpy.allclose(points, [[-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5], [0.5, 0.5]])
    assert numpy.allclose(weights, 1.0)
    points = fem.get_grid_points("triangle_3", 2)
    expected = {(1 / 6, 1 / 6), (2 / 3, 1 / 6), (1 / 3, 1 / 3), (1 / 6, 2 / 3)}
    assert {tuple(numpy.round(p, 12)) for p in points} == {tuple(numpy.round(p, 12)) for p in expected}


def test_grid_doc_example_order():
    # The doc gives the 4 centroids in the order (1/6, 1/6), (2/3, 1/6), (1/3, 1/3), (1/6, 2/3)
    points = fem.get_grid_points("triangle_3", 2)
    assert numpy.allclose(points, [[1 / 6, 1 / 6], [2 / 3, 1 / 6], [1 / 3, 1 / 3], [1 / 6, 2 / 3]])


@pytest.mark.parametrize("bad_n", [0, -1, 1.5])
def test_grid_bad_n(bad_n):
    with pytest.raises((ValueError, TypeError)):
        fem.get_grid_points("quadrangle_4", bad_n)
