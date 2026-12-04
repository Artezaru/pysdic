"""
Promises of the documentation of the adjacency functions of ``pysdic.fem``: graphs, distances,
neighborhoods and statistics.

Written from the documentation only (black box).
"""

import collections

import numpy
import pytest
import scipy.sparse

from pysdic import fem

# Doc mesh: 4 quadrangles, 10 vertices
QUADS = numpy.array([[0, 1, 4, 5], [1, 2, 5, 6], [2, 3, 6, 7], [6, 7, 8, 9]])

# Doc graph: 7 nodes, two components
EDGES = numpy.array([[0, 1], [0, 2], [1, 2], [2, 3], [3, 4], [5, 6]])


def doc_graph():
    graph = numpy.zeros((7, 7), dtype=bool)
    graph[EDGES[:, 0], EDGES[:, 1]] = True
    graph[EDGES[:, 1], EDGES[:, 0]] = True
    return graph


def reference_distances(graph):
    # Brute force BFS on a dense boolean matrix
    graph = numpy.asarray(graph.toarray() if scipy.sparse.issparse(graph) else graph, dtype=bool)
    n = len(graph)
    result = numpy.full((n, n), -1)
    for start in range(n):
        result[start, start] = 0
        queue = collections.deque([start])
        while queue:
            i = queue.popleft()
            for j in numpy.flatnonzero(graph[i]):
                if result[start, j] < 0:
                    result[start, j] = result[start, i] + 1
                    queue.append(j)
    return result


def random_graph(n=25, p=0.12, seed=0):
    rng = numpy.random.default_rng(seed)
    a = rng.random((n, n)) < p
    a = numpy.triu(a, 1)
    return a | a.T


# =============================================================================
# Graphs
# =============================================================================


def test_vertices_graph_doc_example():
    graph = fem.assemble_vertices_adjacency_graph(QUADS)
    assert scipy.sparse.isspmatrix_csr(graph) or isinstance(graph, scipy.sparse.csr_array)
    assert graph.shape == (10, 10)
    assert numpy.array_equal(graph[1].indices, [0, 2, 4, 5, 6])


def test_vertices_graph_properties():
    graph = fem.assemble_vertices_adjacency_graph(QUADS)
    dense = graph.toarray()
    assert dense.dtype == bool
    assert numpy.array_equal(dense, dense.T)
    assert not numpy.any(numpy.diag(dense))
    # Diagonal vertices of a quadrangle are neighbors
    assert dense[0, 5] and dense[1, 4]


def test_vertices_graph_n_vertices():
    graph = fem.assemble_vertices_adjacency_graph(QUADS, n_vertices=12)
    assert graph.shape == (12, 12)
    assert graph[10].nnz == 0 and graph[11].nnz == 0


def test_vertices_graph_quadratic_triangle_all_connected():
    dense = fem.assemble_vertices_adjacency_graph([[0, 1, 2, 3, 4, 5]]).toarray()
    assert numpy.array_equal(dense, ~numpy.eye(6, dtype=bool))


def test_elements_graph_doc_example():
    graph = fem.assemble_elements_adjacency_graph(QUADS)
    assert graph.shape == (4, 4)
    assert numpy.array_equal(graph[3].indices, [1, 2])
    dense = graph.toarray()
    assert dense.dtype == bool and numpy.array_equal(dense, dense.T) and not numpy.any(numpy.diag(dense))


def test_elements_graph_corner_contact_is_neighbor():
    # Two triangles sharing only the vertex 2
    graph = fem.assemble_elements_adjacency_graph([[0, 1, 2], [2, 3, 4]])
    assert graph[0, 1]


def test_elements_graph_matches_incidence_formula():
    rng = numpy.random.default_rng(1)
    connectivity = numpy.array([rng.choice(15, 3, replace=False) for _ in range(12)])
    B = numpy.zeros((12, 15), dtype=int)
    numpy.put_along_axis(B, connectivity, 1, axis=1)
    expected = (B @ B.T) > 0
    numpy.fill_diagonal(expected, False)
    assert numpy.array_equal(fem.assemble_elements_adjacency_graph(connectivity).toarray(), expected)


# =============================================================================
# Distances
# =============================================================================


def test_bfs_distance_doc_example():
    distances = fem.bfs_distance(doc_graph(), start=0)
    assert numpy.issubdtype(distances.dtype, numpy.integer)
    assert numpy.array_equal(distances, [0, 1, 1, 2, 3, -1, -1])


def test_bfs_distance_max_distance():
    assert numpy.array_equal(fem.bfs_distance(doc_graph(), 0, max_distance=2), [0, 1, 1, 2, -1, -1, -1])
    assert numpy.array_equal(fem.bfs_distance(doc_graph(), 0, max_distance=0), [0, -1, -1, -1, -1, -1, -1])


def test_bfs_distance_sparse_input_and_random_graph():
    graph = random_graph()
    expected = reference_distances(graph)
    for start in (0, 7, 24):
        assert numpy.array_equal(fem.bfs_distance(scipy.sparse.csr_matrix(graph), start), expected[start])
        assert numpy.array_equal(fem.bfs_distance(graph, start), expected[start])


def test_bfs_distance_isolated_node():
    graph = numpy.zeros((3, 3), dtype=bool)
    assert numpy.array_equal(fem.bfs_distance(graph, 1), [-1, 0, -1])


def test_distance_matrix_doc_example():
    D = fem.compute_distance_matrix(doc_graph())
    assert D.shape == (7, 7)
    assert numpy.array_equal(D, [
        [0, 1, 1, 2, 3, -1, -1],
        [1, 0, 1, 2, 3, -1, -1],
        [1, 1, 0, 1, 2, -1, -1],
        [2, 2, 1, 0, 1, -1, -1],
        [3, 3, 2, 1, 0, -1, -1],
        [-1, -1, -1, -1, -1, 0, 1],
        [-1, -1, -1, -1, -1, 1, 0],
    ])
    S = fem.compute_distance_matrix(doc_graph(), max_distance=2, sparse=True)
    assert scipy.sparse.issparse(S)
    assert numpy.array_equal(S[0].indices, [1, 2, 3])
    assert numpy.array_equal(S[0].data, [1, 1, 2])


@pytest.mark.parametrize("max_distance", [None, 1, 2, 3])
def test_distance_matrix_dense_and_sparse_agree_with_bfs(max_distance):
    graph = random_graph(seed=2)
    expected = reference_distances(graph)
    if max_distance is not None:
        expected[expected > max_distance] = -1
    D = fem.compute_distance_matrix(graph, max_distance=max_distance)
    assert numpy.array_equal(D, expected)
    S = fem.compute_distance_matrix(graph, max_distance=max_distance, sparse=True)
    dense_from_sparse = S.toarray()
    assert numpy.all(numpy.diag(dense_from_sparse) == 0)
    reachable = expected >= 1
    assert numpy.array_equal(dense_from_sparse[reachable], expected[reachable])
    assert numpy.all(dense_from_sparse[~reachable] == 0)
    assert numpy.issubdtype(S.dtype, numpy.integer)


def test_vertices_distance_matrix_doc_example():
    D = fem.compute_vertices_distance_matrix(QUADS)
    assert D.shape == (10, 10)
    assert numpy.array_equal(D[1], [1, 0, 1, 2, 1, 1, 1, 2, 2, 2])


def test_vertices_distance_matrix_n_vertices_isolated():
    D = fem.compute_vertices_distance_matrix(QUADS, n_vertices=11)
    assert D[10, 10] == 0
    assert numpy.all(D[10, :10] == -1)


def test_elements_distance_matrix():
    D = fem.compute_elements_distance_matrix(QUADS)
    assert numpy.array_equal(D, reference_distances(fem.assemble_elements_adjacency_graph(QUADS)))
    assert D[0, 3] == 2


# =============================================================================
# Neighborhoods
# =============================================================================


def test_bfs_neighborhood_doc_example():
    assert numpy.array_equal(fem.bfs_neighborhood(doc_graph(), start=0, max_distance=2), [0, 1, 2, 3])


def test_bfs_neighborhood_self_and_zero():
    assert numpy.array_equal(fem.bfs_neighborhood(doc_graph(), 0), [0, 1, 2])  # Default max_distance=1
    assert numpy.array_equal(fem.bfs_neighborhood(doc_graph(), 0, self_neighborhood=False), [1, 2])
    assert numpy.array_equal(fem.bfs_neighborhood(doc_graph(), 5, max_distance=0), [5])
    assert fem.bfs_neighborhood(doc_graph(), 5, max_distance=0, self_neighborhood=False).size == 0


def test_neighborhood_doc_example():
    N = fem.compute_neighborhood(doc_graph(), max_distance=2)
    assert N.shape == (7, 7)
    assert numpy.array_equal(N[0].indices, [0, 1, 2, 3])


@pytest.mark.parametrize("d", [0, 1, 2, 3])
@pytest.mark.parametrize("self_neighborhood", [True, False])
def test_neighborhood_matches_distances(d, self_neighborhood):
    graph = random_graph(seed=4)
    D = reference_distances(graph)
    expected = (D >= 0) & (D <= d)
    if not self_neighborhood:
        numpy.fill_diagonal(expected, False)
    N = fem.compute_neighborhood(scipy.sparse.csr_matrix(graph), max_distance=d, self_neighborhood=self_neighborhood)
    dense = N.toarray()
    assert dense.dtype == bool
    assert numpy.array_equal(dense, expected)
    for i in range(len(graph)):
        assert numpy.all(numpy.diff(N[i].indices) > 0)  # Sorted


def test_elements_and_vertices_neighborhood_doc():
    assert numpy.array_equal(fem.compute_elements_neighborhood(QUADS, max_distance=1)[0].indices, [0, 1])
    V = fem.compute_vertices_neighborhood(QUADS)
    assert numpy.array_equal(V[1].indices, [0, 1, 2, 4, 5, 6])


def test_remap_points_neighborhood_doc_example():
    element_indices = numpy.array([0, 0, 1, 1, 2, 2, 3, 3, -1])
    P = fem.remap_integration_points_neighborhood(fem.compute_elements_neighborhood(QUADS), element_indices)
    assert P.shape == (4, 9)
    expected = {0: [0, 1, 2, 3], 1: [0, 1, 2, 3, 4, 5, 6, 7], 2: [2, 3, 4, 5, 6, 7], 3: [2, 3, 4, 5, 6, 7]}
    for e, points in expected.items():
        assert numpy.array_equal(P[e].indices, points)
    assert P[:, 8].nnz == 0  # The point outside the mesh belongs to no neighborhood


def test_remap_points_neighborhood_skip_m1_false_raises():
    with pytest.raises(IndexError):
        fem.remap_integration_points_neighborhood(fem.compute_elements_neighborhood(QUADS), [0, -1], skip_m1=False)


def test_remap_points_neighborhood_dense_input():
    neighborhood = numpy.eye(4, dtype=bool)
    P = fem.remap_integration_points_neighborhood(neighborhood, [3, 2, 1, 0])
    assert numpy.array_equal(P.toarray(), numpy.eye(4, dtype=bool)[:, [3, 2, 1, 0]])


def test_points_neighborhood_doc_example():
    P = fem.compute_integration_points_neighborhood(QUADS, [0, 0, 1, 1, 2, 2, 3, 3], max_distance=1)
    assert P.shape == (4, 8)
    assert numpy.array_equal(P[1].indices, numpy.arange(8))
    assert numpy.array_equal(P[3].indices, [2, 3, 4, 5, 6, 7])


def test_points_neighborhood_without_self():
    P = fem.compute_integration_points_neighborhood(QUADS, [0, 0, 1, 1, 2, 2, 3, 3], self_neighborhood=False)
    assert numpy.array_equal(P[0].indices, [2, 3])


# =============================================================================
# Statistics
# =============================================================================


def test_statistics_doc_example():
    rows, columns = EDGES.T
    graph = scipy.sparse.coo_matrix((numpy.ones(len(EDGES)), (rows, columns)), shape=(7, 7))
    graph = graph + graph.T
    N = fem.compute_neighborhood(graph, max_distance=2, self_neighborhood=True)
    stats = fem.compute_neighborhood_statistics([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0], N, ["min", "max", "mean"])
    assert set(stats) == {"min", "max", "mean"}
    assert stats["min"].shape == (7, 1)
    assert numpy.allclose(stats["min"].ravel(), [10, 10, 10, 10, 30, 60, 60])
    assert numpy.allclose(stats["max"].ravel(), [40, 40, 50, 50, 50, 70, 70])
    assert numpy.allclose(stats["mean"].ravel(), [25, 25, 30, 30, 40, 65, 65])


def test_statistics_all_against_numpy():
    rng = numpy.random.default_rng(5)
    values = rng.normal(size=(30, 2))
    neighborhood = rng.random((6, 30)) < 0.4
    names = ["mean", "median", "min", "max", "std", "var", "Q1", "Q3", "IQR"]
    stats = fem.compute_neighborhood_statistics(values, scipy.sparse.csr_matrix(neighborhood), names)
    for i in range(6):
        v = values[neighborhood[i]]
        expected = {
            "mean": v.mean(0), "median": numpy.median(v, 0), "min": v.min(0), "max": v.max(0),
            "std": v.std(0), "var": v.var(0), "Q1": numpy.percentile(v, 25, 0), "Q3": numpy.percentile(v, 75, 0),
        }
        expected["IQR"] = expected["Q3"] - expected["Q1"]
        for name in names:
            assert stats[name].shape == (6, 2)
            assert numpy.allclose(stats[name][i], expected[name]), name


def test_statistics_single_string_and_dense_neighborhood():
    stats = fem.compute_neighborhood_statistics([1.0, 2.0, 3.0], numpy.ones((2, 3)), "mean")
    assert set(stats) == {"mean"}
    assert numpy.allclose(stats["mean"], 2.0)


def test_statistics_nan_propagates_and_empty_is_nan():
    neighborhood = numpy.array([[1, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=bool)
    stats = fem.compute_neighborhood_statistics([1.0, numpy.nan, 3.0], neighborhood, ["mean", "max"])
    assert numpy.isnan(stats["mean"][0, 0]) and numpy.isnan(stats["max"][0, 0])
    assert stats["mean"][1, 0] == 3.0
    assert numpy.isnan(stats["mean"][2, 0]) and numpy.isnan(stats["max"][2, 0])


def test_statistics_errors():
    with pytest.raises(ValueError):
        fem.compute_neighborhood_statistics([1.0, 2.0], numpy.ones((1, 2)), "mode")
    with pytest.raises(TypeError):
        fem.compute_neighborhood_statistics([1.0, 2.0], numpy.ones((1, 2)), 3)
    with pytest.raises(TypeError):
        fem.compute_neighborhood_statistics([1.0, 2.0], numpy.ones((1, 2)), ["mean", 3])
    with pytest.raises(ValueError):
        fem.compute_neighborhood_statistics([1.0, 2.0, 3.0], numpy.ones((1, 2)), "mean")  # M mismatch
