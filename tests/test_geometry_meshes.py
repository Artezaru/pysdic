"""
Promises of the documentation of the mesh conversions and generators of ``pysdic``:
quadrangle_4_to_triangle_3, triangle_3_to_triangle_6, quadrangle_4_to_quadrangle_8,
hexahedron_8_to_tetrahedron_4, tetrahedron_4_to_tetrahedron_10, hexahedron_8_to_hexahedron_20,
create_grid_quadrangle_4_mesh, create_grid_hexahedron_8_mesh and the 2D / 3D surface and
volume generators.

Written from the documentation only (black box).
"""

import numpy
import pytest

import pysdic
from pysdic import Mesh

PI = numpy.pi


def signed_areas_2d(mesh):
    # Signed area of the polygon of the corners of each element (2D mesh, linear elements)
    x = mesh.coordinates[mesh.elements]
    return 0.5 * numpy.sum(x[..., 0] * numpy.roll(x[..., 1], -1, axis=1) - numpy.roll(x[..., 0], -1, axis=1) * x[..., 1],
                           axis=1)


def tetra_signed_volumes(mesh):
    x = mesh.coordinates[mesh.elements]
    return numpy.einsum("ij,ij->i", numpy.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0]) / 6


def hexa_jacobian_signs(mesh):
    # Sign of the Jacobian at the center of each hexahedron (Gauss center)
    J = mesh.compute_jacobian_matrix(pysdic.IntegrationPoints([[0.0, 0.0, 0.0]] * mesh.n_elements,
                                                               numpy.arange(mesh.n_elements)))
    return numpy.sign(numpy.linalg.det(J))


def unit_square_quad():
    return Mesh([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]], element_type="quadrangle_4")


def quad_strip(n=4):
    return pysdic.create_2d_quadrangle_4_rectangle(x_bounds=(0, n), y_bounds=(0, 1), n_x=n + 1, n_y=2)


def outward_normals_ok(mesh, center):
    normals = mesh.compute_elements_normals()
    centers = mesh.compute_elements_centers()
    return numpy.einsum("ij,ij->i", normals, centers - center)


# =============================================================================
# quadrangle_4_to_triangle_3
# =============================================================================


def test_q4_to_t3_doc_example():
    t = pysdic.quadrangle_4_to_triangle_3(unit_square_quad(), "second")
    assert t.element_type == "triangle_3"
    assert numpy.array_equal(t.elements, [[0, 1, 3], [1, 2, 3]])


@pytest.mark.parametrize("diagonal, expected", [
    ("first", [[0, 1, 2], [0, 2, 3]]),
    ("second", [[0, 1, 3], [1, 2, 3]]),
])
def test_q4_to_t3_diagonals(diagonal, expected):
    t = pysdic.quadrangle_4_to_triangle_3(unit_square_quad(), diagonal)
    assert numpy.array_equal(t.elements, expected)


def test_q4_to_t3_alternate_and_counts():
    q = quad_strip(4)
    t = pysdic.quadrangle_4_to_triangle_3(q, "alternate")
    assert t.n_elements == 2 * q.n_elements
    assert numpy.array_equal(t.coordinates, q.coordinates)  # Vertices unchanged
    first = pysdic.quadrangle_4_to_triangle_3(q, "first").elements
    second = pysdic.quadrangle_4_to_triangle_3(q, "second").elements
    for k in range(q.n_elements):
        expected = first if k % 2 == 0 else second
        assert numpy.array_equal(t.elements[2 * k:2 * k + 2], expected[2 * k:2 * k + 2])


def test_q4_to_t3_random_is_reproducible_and_valid():
    q = quad_strip(30)
    a = pysdic.quadrangle_4_to_triangle_3(q, "random", seed=3)
    b = pysdic.quadrangle_4_to_triangle_3(q, "random", seed=3)
    assert numpy.array_equal(a.elements, b.elements)
    first = pysdic.quadrangle_4_to_triangle_3(q, "first").elements
    second = pysdic.quadrangle_4_to_triangle_3(q, "second").elements
    used_first = [numpy.array_equal(a.elements[2 * k:2 * k + 2], first[2 * k:2 * k + 2]) for k in range(30)]
    used_second = [numpy.array_equal(a.elements[2 * k:2 * k + 2], second[2 * k:2 * k + 2]) for k in range(30)]
    assert all(f or s for f, s in zip(used_first, used_second))
    assert any(used_first) and any(used_second)
    rng = numpy.random.default_rng(3)
    pysdic.quadrangle_4_to_triangle_3(q, "random", seed=rng)  # A generator is accepted


def test_q4_to_t3_orientation_area_and_uvmap():
    q = quad_strip(3)
    t = pysdic.quadrangle_4_to_triangle_3(q, "alternate")
    assert numpy.all(signed_areas_2d(t) > 0)  # Same orientation as the quadrangles (counterclockwise)
    assert numpy.isclose(t.compute_elements_areas().sum(), q.compute_elements_areas().sum())
    assert t.uvmap is not None and t.uvmap.shape == (t.n_elements, 6)
    # The UV of each triangle vertex is the UV of this vertex in its quadrangle
    quv = q.uvmap.reshape(q.n_elements, 4, 2)
    tuv = t.uvmap.reshape(t.n_elements, 3, 2)
    for e in range(t.n_elements):
        k = e // 2
        for local, vertex in enumerate(t.elements[e]):
            j = list(q.elements[k]).index(vertex)
            assert numpy.allclose(tuv[e, local], quv[k, j])


def test_q4_to_t3_properties():
    q = quad_strip(2)
    q.vertices["temperature"] = numpy.arange(q.n_vertices, dtype=float)
    q.connectivity["label"] = numpy.array([7, 9])
    t = pysdic.quadrangle_4_to_triangle_3(q)
    # The properties are stored as 2D arrays: (N,) is read back as (N, 1)
    assert t.vertices["temperature"].shape == (q.n_vertices, 1)
    assert numpy.array_equal(t.vertices["temperature"], numpy.arange(q.n_vertices)[:, None])
    assert t.connectivity["label"].shape == (4, 1)
    assert numpy.array_equal(t.connectivity["label"], [[7], [7], [9], [9]])
    t = pysdic.quadrangle_4_to_triangle_3(q, propagate_vertex_properties=False, propagate_element_properties=False)
    with pytest.raises(Exception):
        t.vertices["temperature"]
    with pytest.raises(Exception):
        t.connectivity["label"]


def test_q4_to_t3_errors():
    with pytest.raises(ValueError):
        pysdic.quadrangle_4_to_triangle_3(unit_square_quad(), "third")
    with pytest.raises(ValueError):
        pysdic.quadrangle_4_to_triangle_3(pysdic.quadrangle_4_to_triangle_3(unit_square_quad()))


# =============================================================================
# Quadratic conversions
# =============================================================================


def test_t3_to_t6_doc_example():
    mesh = Mesh([[0, 0], [1, 0], [0, 1], [1, 1]], [[0, 1, 2], [1, 3, 2]], element_type="triangle_3")
    quadratic = pysdic.triangle_3_to_triangle_6(mesh)
    assert quadratic.element_type == "triangle_6"
    assert quadratic.n_vertices == 9
    assert numpy.array_equal(quadratic.elements, [[0, 1, 2, 4, 6, 5], [1, 3, 2, 7, 8, 6]])


def test_q4_to_q8_doc_example():
    mesh = Mesh([[0, 0], [1, 0], [1, 1], [0, 1]], [[0, 1, 2, 3]], element_type="quadrangle_4")
    assert numpy.array_equal(pysdic.quadrangle_4_to_quadrangle_8(mesh).elements, [[0, 1, 2, 3, 4, 6, 7, 5]])


def test_t4_to_t10_doc_example():
    mesh = Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 1, 2, 3]], element_type="tetrahedron_4")
    quadratic = pysdic.tetrahedron_4_to_tetrahedron_10(mesh)
    assert quadratic.n_vertices == 10
    x = quadratic.coordinates
    e = quadratic.elements[0]
    for m, (a, b) in zip(e[4:], [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]):  # VTK order
        assert numpy.allclose(x[m], 0.5 * (x[e[a]] + x[e[b]]))


def test_h8_to_h20_doc_example_and_order():
    mesh = pysdic.create_3d_hexahedron_8_box(x_bounds=(0, 1), y_bounds=(0, 1), z_bounds=(0, 1), n_x=2, n_y=2, n_z=2)
    quadratic = pysdic.hexahedron_8_to_hexahedron_20(mesh)
    assert quadratic.element_type == "hexahedron_20"
    assert quadratic.n_vertices == 20
    x = quadratic.coordinates
    e = quadratic.elements[0]
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    for m, (a, b) in zip(e[8:], edges):
        assert numpy.allclose(x[m], 0.5 * (x[e[a]] + x[e[b]]))
    assert numpy.isclose(quadratic.compute_elements_volumes().sum(), 1.0)


@pytest.mark.parametrize("convert, linear", [
    (pysdic.triangle_3_to_triangle_6,
     lambda: pysdic.create_2d_triangle_3_rectangle(x_bounds=(0, 3), y_bounds=(0, 2), n_x=4, n_y=3)),
    (pysdic.quadrangle_4_to_quadrangle_8,
     lambda: pysdic.create_2d_quadrangle_4_rectangle(x_bounds=(0, 3), y_bounds=(0, 2), n_x=4, n_y=3)),
    (pysdic.tetrahedron_4_to_tetrahedron_10,
     lambda: pysdic.create_3d_tetrahedron_4_box(x_bounds=(0, 1), y_bounds=(0, 1), z_bounds=(0, 1), n_x=3, n_y=2, n_z=2)),
    (pysdic.hexahedron_8_to_hexahedron_20,
     lambda: pysdic.create_3d_hexahedron_8_box(x_bounds=(0, 1), y_bounds=(0, 1), z_bounds=(0, 1), n_x=3, n_y=2, n_z=2)),
])
def test_quadratic_conversion_common_promises(convert, linear):
    mesh = linear()
    mesh.vertices["u"] = mesh.coordinates[:, 0] ** 2
    mesh.connectivity["label"] = numpy.arange(mesh.n_elements)
    quadratic = convert(mesh)
    n_corners = mesh.n_vertices_per_element
    # Same elements, original vertices first and unchanged
    assert quadratic.n_elements == mesh.n_elements
    assert numpy.array_equal(quadratic.coordinates[:mesh.n_vertices], mesh.coordinates)
    assert numpy.array_equal(quadratic.elements[:, :n_corners], mesh.elements)
    # One mid-edge vertex per edge, shared (conforming), in the lexicographic order of the sorted edges
    edges = {}
    props = pysdic.fem.get_element_type_properties(quadratic.element_type)
    for element in quadratic.elements:
        for a, m, b in props["edges"]:
            key = tuple(sorted((element[a], element[b])))
            assert edges.setdefault(key, element[m]) == element[m]
    assert quadratic.n_vertices == mesh.n_vertices + len(edges)
    assert [edges[k] for k in sorted(edges)] == list(range(mesh.n_vertices, quadratic.n_vertices))
    # Middle of the straight edges, geometry unchanged
    for (a, b), m in edges.items():
        assert numpy.allclose(quadratic.coordinates[m], 0.5 * (mesh.coordinates[a] + mesh.coordinates[b]))
        assert numpy.isclose(quadratic.vertices["u"][m].ravel()[0],
                             0.5 * (mesh.vertices["u"][a] + mesh.vertices["u"][b]).ravel()[0])
    assert numpy.array_equal(numpy.ravel(quadratic.connectivity["label"]), numpy.arange(mesh.n_elements))
    K = mesh.n_topological_dimensions
    measure = {2: "compute_elements_areas", 3: "compute_elements_volumes"}[K]
    assert numpy.allclose(getattr(quadratic, measure)(), getattr(mesh, measure)())


@pytest.mark.parametrize("convert, mesh", [
    (pysdic.triangle_3_to_triangle_6,
     lambda: pysdic.create_2d_triangle_3_rectangle(x_bounds=(0, 1), y_bounds=(0, 1), n_x=2, n_y=2)),
    (pysdic.quadrangle_4_to_quadrangle_8,
     lambda: pysdic.create_2d_quadrangle_4_rectangle(x_bounds=(0, 1), y_bounds=(0, 1), n_x=2, n_y=2)),
])
def test_quadratic_conversion_integer_property_raises(convert, mesh):
    m = mesh()
    m.vertices["label"] = numpy.arange(m.n_vertices)
    with pytest.raises(ValueError):
        convert(m)
    out = convert(m, propagate_vertex_properties=False)
    assert out.n_vertices > m.n_vertices


def test_quadratic_conversion_uvmap_interpolated_per_element():
    mesh = pysdic.create_2d_quadrangle_4_rectangle(x_bounds=(0, 2), y_bounds=(0, 1), n_x=3, n_y=2)
    quadratic = pysdic.quadrangle_4_to_quadrangle_8(mesh)
    uv4 = mesh.uvmap.reshape(mesh.n_elements, 4, 2)
    uv8 = quadratic.uvmap.reshape(quadratic.n_elements, 8, 2)
    assert numpy.allclose(uv8[:, :4], uv4)
    for local, (a, b) in zip(range(4, 8), [(0, 1), (1, 2), (2, 3), (3, 0)]):
        assert numpy.allclose(uv8[:, local], 0.5 * (uv4[:, a] + uv4[:, b]))


@pytest.mark.parametrize("convert, wrong", [
    (pysdic.triangle_3_to_triangle_6, unit_square_quad),
    (pysdic.quadrangle_4_to_quadrangle_8, lambda: pysdic.quadrangle_4_to_triangle_3(unit_square_quad())),
])
def test_quadratic_conversion_errors(convert, wrong):
    with pytest.raises(ValueError):
        convert(wrong())
    with pytest.raises(TypeError):
        convert(numpy.zeros((3, 3)))


def test_h8_to_t4_doc_example_and_kuhn():
    mesh = pysdic.create_3d_hexahedron_8_box(x_bounds=(0, 1), y_bounds=(0, 1), z_bounds=(0, 1), n_x=2, n_y=2, n_z=2)
    t = pysdic.hexahedron_8_to_tetrahedron_4(mesh)
    assert t.n_elements == 6
    assert round(t.compute_elements_volumes().sum(), 6) == 1.0
    h = mesh.elements[0]
    kuhn = [(0, 1, 2, 6), (0, 1, 6, 5), (0, 3, 6, 2), (0, 3, 7, 6), (0, 4, 5, 6), (0, 4, 6, 7)]
    assert numpy.array_equal(t.elements, h[numpy.array(kuhn)])


def test_h8_to_t4_positive_conforming_and_properties():
    mesh = pysdic.create_3d_hexahedron_8_box(x_bounds=(0, 2), y_bounds=(0, 1), z_bounds=(0, 3), n_x=3, n_y=3, n_z=2)
    mesh.connectivity["label"] = numpy.arange(mesh.n_elements)
    t = pysdic.hexahedron_8_to_tetrahedron_4(mesh)
    assert numpy.all(tetra_signed_volumes(t) > 0)
    assert numpy.isclose(t.compute_elements_volumes().sum(), 6.0)
    assert numpy.array_equal(numpy.ravel(t.connectivity["label"]), numpy.repeat(numpy.arange(mesh.n_elements), 6))
    # Conforming: every interior triangular face is shared by exactly two tetrahedra
    faces = {}
    for e in t.elements:
        for f in [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]:
            key = tuple(sorted(e[list(f)]))
            faces[key] = faces.get(key, 0) + 1
    assert max(faces.values()) == 2
    boundary = sum(1 for c in faces.values() if c == 1)
    # Boundary: 2 triangles per boundary quadrangle of the box (2*2 + 2*2 + 2*2) * 2 sides
    assert boundary == 2 * 2 * (2 * 2 + 2 * 1 + 2 * 1)


# =============================================================================
# create_grid_quadrangle_4_mesh / create_grid_hexahedron_8_mesh
# =============================================================================


def grid(nx, ny):
    x, y = numpy.meshgrid(numpy.linspace(0, 2, nx), numpy.linspace(0, 1, ny), indexing="ij")
    return numpy.stack((x, y), axis=2)


def test_grid_q4_doc_example_and_indexing():
    vertices = grid(5, 3)
    mesh = pysdic.create_grid_quadrangle_4_mesh(vertices)
    assert (mesh.n_vertices, mesh.n_elements) == (15, 8)
    assert numpy.array_equal(mesh.elements[0], [0, 1, 6, 5])
    for ix in range(5):
        for iy in range(3):
            assert numpy.allclose(mesh.coordinates[iy * 5 + ix], vertices[ix, iy])
    for ix in range(4):
        for iy in range(2):
            e = mesh.elements[iy * 4 + ix]
            assert e[0] == iy * 5 + ix
            assert numpy.array_equal(e, [iy * 5 + ix, iy * 5 + ix + 1, (iy + 1) * 5 + ix + 1, (iy + 1) * 5 + ix])
    assert numpy.all(signed_areas_2d(mesh) > 0)


def test_grid_q4_indirect():
    mesh = pysdic.create_grid_quadrangle_4_mesh(grid(3, 3), direct=False)
    assert numpy.array_equal(mesh.elements[0], [0, 3, 4, 1])
    assert numpy.all(signed_areas_2d(mesh) < 0)


def test_grid_q4_connections():
    nx, ny = 4, 3
    mesh = pysdic.create_grid_quadrangle_4_mesh(grid(nx, ny), x_connect=True)
    assert mesh.n_elements == nx * (ny - 1)
    last = mesh.elements[0 * nx + nx - 1]  # Last element of the first row
    assert set(last) == {nx - 1, 0, nx + nx - 1, nx}
    mesh = pysdic.create_grid_quadrangle_4_mesh(grid(nx, ny), y_connect=True)
    assert mesh.n_elements == (nx - 1) * ny
    mesh = pysdic.create_grid_quadrangle_4_mesh(grid(nx, ny), x_connect=True, y_connect=True)
    assert mesh.n_elements == nx * ny


def test_grid_q4_swap():
    nx, ny = 3, 4
    mesh = pysdic.create_grid_quadrangle_4_mesh(grid(nx, ny), x_connect=True, x_swap=True)
    for i in range(ny - 1):
        e = set(mesh.elements[i * nx + nx - 1])
        # (n_x - 1, i) connected to (0, n_y - 1 - i)
        assert i * nx + nx - 1 in e and (ny - 1 - i) * nx + 0 in e
    with pytest.raises(ValueError):
        pysdic.create_grid_quadrangle_4_mesh(grid(nx, ny), x_swap=True)  # Requires x_connect


def uv_of_vertex(mesh, vertex):
    uv = mesh.uvmap.reshape(mesh.n_elements, -1, 2)
    e, local = numpy.argwhere(mesh.elements == vertex)[0]
    return uv[e, local]


LAYOUTS = {
    0: {(0, 0): (0, 0), "ul": (0, -1), "lr": (-1, 0), "ur": (-1, -1)},
    1: {(0, 0): (0, 0), "ul": (-1, 0), "lr": (0, -1), "ur": (-1, -1)},
    2: {(0, 0): (-1, 0), "ul": (0, 0), "lr": (-1, -1), "ur": (0, -1)},
    3: {(0, 0): (0, -1), "ul": (0, 0), "lr": (-1, -1), "ur": (-1, 0)},
    4: {(0, 0): (0, -1), "ul": (-1, -1), "lr": (0, 0), "ur": (-1, 0)},
    5: {(0, 0): (-1, 0), "ul": (-1, -1), "lr": (0, 0), "ur": (0, -1)},
    6: {(0, 0): (-1, -1), "ul": (0, -1), "lr": (-1, 0), "ur": (0, 0)},
    7: {(0, 0): (-1, -1), "ul": (-1, 0), "lr": (0, -1), "ur": (0, 0)},
}


@pytest.mark.parametrize("layout", range(8))
def test_grid_q4_uv_layouts(layout):
    nx, ny = 4, 3
    mesh = pysdic.create_grid_quadrangle_4_mesh(grid(nx, ny), uv_layout=layout)
    assert mesh.uvmap.shape == (mesh.n_elements, 8)
    corners = {(0, 0): "ll", "ul": "ul", "lr": "lr", "ur": "ur"}
    uv_corner = {"ll": (0, 0), "ul": (0, 1), "lr": (1, 0), "ur": (1, 1)}
    for key, (ix, iy) in LAYOUTS[layout].items():
        ix, iy = ix % nx, iy % ny
        assert numpy.allclose(uv_of_vertex(mesh, iy * nx + ix), uv_corner[corners[key]])


def test_grid_q4_uv_is_uniform_in_indices():
    vertices = grid(4, 3)
    vertices[..., 0] = vertices[..., 0] ** 2  # Non uniform coordinates
    mesh = pysdic.create_grid_quadrangle_4_mesh(vertices)
    for ix in range(4):
        assert numpy.allclose(uv_of_vertex(mesh, ix), [ix / 3, 0.0])


def test_grid_q4_connected_uv_goes_up_to_one():
    nx = 4
    mesh = pysdic.create_grid_quadrangle_4_mesh(grid(nx, 2), x_connect=True)
    uv = mesh.uvmap.reshape(mesh.n_elements, 4, 2)
    assert numpy.isclose(uv[nx - 1, :, 0].max(), 1.0)
    assert numpy.allclose(uv_of_vertex(mesh, nx - 1)[0], (nx - 1) / nx)


@pytest.mark.parametrize("bad, kwargs", [
    (numpy.zeros((1, 3, 2)), {}), (numpy.zeros((3, 3, 1)), {}), (numpy.zeros((3, 3)), {}),
    (None, {"uv_layout": 8}), (None, {"uv_layout": -1}),
])
def test_grid_q4_errors(bad, kwargs):
    vertices = grid(3, 3) if bad is None else bad
    with pytest.raises(ValueError):
        pysdic.create_grid_quadrangle_4_mesh(vertices, **kwargs)


def test_grid_q4_3d_vertices():
    vertices = numpy.concatenate((grid(3, 3), numpy.ones((3, 3, 1))), axis=2)
    mesh = pysdic.create_grid_quadrangle_4_mesh(vertices)
    assert mesh.n_dimensions == 3


def test_grid_h8_doc_example_indexing_and_orientation():
    x, y, z = numpy.meshgrid(numpy.linspace(0, 2, 3), numpy.linspace(0, 1, 2), numpy.linspace(0, 1, 2), indexing="ij")
    vertices = numpy.stack((x, y, z), axis=3)
    mesh = pysdic.create_grid_hexahedron_8_mesh(vertices)
    assert (mesh.n_vertices, mesh.n_elements) == (12, 2)
    assert numpy.array_equal(mesh.elements[0], [0, 1, 4, 3, 6, 7, 10, 9])
    with pytest.raises(ValueError):  # The UV map is not defined for volume elements
        mesh.uvmap
    for ix in range(3):
        for iy in range(2):
            for iz in range(2):
                assert numpy.allclose(mesh.coordinates[(iz * 2 + iy) * 3 + ix], vertices[ix, iy, iz])
    assert numpy.all(hexa_jacobian_signs(mesh) > 0)


def test_grid_h8_connections():
    x, y, z = numpy.meshgrid(numpy.arange(3.0), numpy.arange(3.0), numpy.arange(2.0), indexing="ij")
    vertices = numpy.stack((x, y, z), axis=3)
    assert pysdic.create_grid_hexahedron_8_mesh(vertices, x_connect=True).n_elements == 3 * 2 * 1
    assert pysdic.create_grid_hexahedron_8_mesh(vertices, x_connect=True, y_connect=True, z_connect=True).n_elements == 18


def test_grid_h8_errors():
    with pytest.raises(ValueError):
        pysdic.create_grid_hexahedron_8_mesh(numpy.zeros((1, 2, 2, 3)))
    with pytest.raises(ValueError):
        pysdic.create_grid_hexahedron_8_mesh(numpy.zeros((2, 2, 2, 2)))


# =============================================================================
# 2D generators
# =============================================================================


def test_2d_rectangle_q4_doc_example():
    mesh = pysdic.create_2d_quadrangle_4_rectangle(x_bounds=(0, 2), y_bounds=(0, 1), n_x=5, n_y=3)
    assert (mesh.n_dimensions, mesh.n_vertices, mesh.n_elements) == (2, 15, 8)
    assert numpy.allclose(mesh.coordinates[1 * 5 + 2], [1.0, 0.5])
    assert numpy.all(signed_areas_2d(mesh) > 0)
    assert numpy.isclose(mesh.compute_elements_areas().sum(), 2.0)


def test_2d_rectangle_arrays_and_uv_modes():
    x = numpy.array([0.0, 0.1, 1.0])
    y = numpy.array([0.0, 2.0])
    param = pysdic.create_2d_quadrangle_4_rectangle(x_array=x, y_array=y)
    index = pysdic.create_2d_quadrangle_4_rectangle(x_array=x, y_array=y, uv_mode="index")
    assert numpy.allclose(uv_of_vertex(param, 1), [0.1, 0.0])
    assert numpy.allclose(uv_of_vertex(index, 1), [0.5, 0.0])
    uniform = dict(x_bounds=(0, 3), y_bounds=(0, 1), n_x=4, n_y=3)
    assert numpy.allclose(pysdic.create_2d_quadrangle_4_rectangle(**uniform).uvmap,
                          pysdic.create_2d_quadrangle_4_rectangle(**uniform, uv_mode="index").uvmap)


@pytest.mark.parametrize("kwargs", [
    dict(x_bounds=(0, 1), y_bounds=(0, 1), n_x=1, n_y=3),             # n < 2
    dict(x_bounds=(0, 1), y_bounds=(0, 1), n_x=3),                     # n_y missing
    dict(x_array=[0, 1, 2], y_array=[0, 1], n_x=4),                    # n_x inconsistent with the array
    dict(x_array=[0, 2, 1], y_array=[0, 1]),                           # parametric: not monotonic
    dict(x_bounds=(0, 1), y_bounds=(0, 1), n_x=3, n_y=3, uv_mode="angle"),
    dict(x_bounds=(0, 1), y_bounds=(0, 1), n_x=3, n_y=3, uv_layout=9),
])
def test_2d_rectangle_errors(kwargs):
    with pytest.raises((ValueError, TypeError)):
        pysdic.create_2d_quadrangle_4_rectangle(**kwargs)


def test_2d_rectangle_non_monotonic_ok_with_index_mode():
    mesh = pysdic.create_2d_quadrangle_4_rectangle(x_array=[0, 2, 1], y_array=[0, 1], uv_mode="index")
    assert mesh.n_elements == 2


def test_2d_rectangle_t3():
    mesh = pysdic.create_2d_triangle_3_rectangle(x_bounds=(0, 2), y_bounds=(0, 1), n_x=5, n_y=3)
    assert (mesh.n_vertices, mesh.n_elements) == (15, 16)
    assert numpy.all(signed_areas_2d(mesh) > 0)
    q = pysdic.create_2d_quadrangle_4_rectangle(x_bounds=(0, 2), y_bounds=(0, 1), n_x=5, n_y=3)
    assert numpy.array_equal(mesh.elements, pysdic.quadrangle_4_to_triangle_3(q).elements)
    indirect = pysdic.create_2d_triangle_3_rectangle(x_bounds=(0, 2), y_bounds=(0, 1), n_x=5, n_y=3, direct=False)
    assert numpy.all(signed_areas_2d(indirect) < 0)
    a = pysdic.create_2d_triangle_3_rectangle(x_bounds=(0, 2), y_bounds=(0, 1), n_x=5, n_y=3, diagonal="random", seed=1)
    b = pysdic.create_2d_triangle_3_rectangle(x_bounds=(0, 2), y_bounds=(0, 1), n_x=5, n_y=3, diagonal="random", seed=1)
    assert numpy.array_equal(a.elements, b.elements)


def test_2d_polar_q4_doc_example():
    n_t = 24
    mesh = pysdic.create_2d_quadrangle_4_polar(r_bounds=(1, 2), n_r=4, t_bounds=(-PI, PI - 2 * PI / n_t), n_t=n_t,
                                               close=True)
    assert (mesh.n_vertices, mesh.n_elements) == (96, 72)
    assert numpy.all(signed_areas_2d(mesh) > 0)
    # Area of the annulus (polygonal approximation, slightly smaller)
    area = mesh.compute_elements_areas().sum()
    assert 0.97 * 3 * PI < area < 3 * PI


def test_2d_polar_q4_indexing():
    r = numpy.array([1.0, 1.5, 3.0])
    t = numpy.array([0.0, 0.5, 1.0])
    mesh = pysdic.create_2d_quadrangle_4_polar(r_array=r, t_array=t)
    for it in range(3):
        for ir in range(3):
            assert numpy.allclose(mesh.coordinates[it * 3 + ir], [r[ir] * numpy.cos(t[it]), r[ir] * numpy.sin(t[it])])


@pytest.mark.parametrize("r_bounds", [(0, 1), (-1, 1)])
def test_2d_polar_q4_rejects_non_positive_radius(r_bounds):
    with pytest.raises(ValueError):
        pysdic.create_2d_quadrangle_4_polar(r_bounds=r_bounds, n_r=3, t_bounds=(0, 1), n_t=3)


def test_2d_polar_q4_rejects_more_than_2pi():
    with pytest.raises(ValueError):
        pysdic.create_2d_quadrangle_4_polar(r_bounds=(1, 2), n_r=3, t_bounds=(0, 7.0), n_t=5)
    with pytest.raises(ValueError):
        pysdic.create_2d_quadrangle_4_polar(r_bounds=(1, 2), n_r=3, t_bounds=(0, 2 * PI), n_t=5, close=True)


def test_2d_polar_q4_parametric_angle_uv():
    mesh = pysdic.create_2d_quadrangle_4_polar(r_array=[1.0, numpy.e, numpy.e ** 2], t_array=[0.0, 1.0],
                                               uv_mode="parametric-angle")
    assert numpy.allclose(uv_of_vertex(mesh, 1)[0], 0.5)  # ln r proportional


def test_2d_polar_t3_doc_example_disk():
    n_t = 24
    mesh = pysdic.create_2d_triangle_3_polar(r_bounds=(0, 1), n_r=5, t_bounds=(-PI, PI - 2 * PI / n_t), n_t=n_t,
                                             close=True, stick=True)
    assert (mesh.n_vertices, mesh.n_elements) == (97, 168)
    assert numpy.all(signed_areas_2d(mesh) > 0)
    assert numpy.sum(numpy.linalg.norm(mesh.coordinates, axis=1) < 1e-12) == 1  # A single center
    assert numpy.all(mesh.compute_elements_areas() > 0)


def test_2d_polar_t3_parametric_angle_rejects_zero_radius():
    with pytest.raises(ValueError):
        pysdic.create_2d_triangle_3_polar(r_bounds=(0, 1), n_r=3, t_bounds=(0, 1), n_t=3, uv_mode="parametric-angle")


# =============================================================================
# 3D surface generators
# =============================================================================


def test_heightmap_q4_doc_example_and_geometry():
    f = lambda x, y: numpy.sin(x) * numpy.cos(y)
    mesh = pysdic.create_3d_quadrangle_4_heightmap(f, x_bounds=(0, PI), y_bounds=(0, PI), n_x=10, n_y=20)
    assert (mesh.n_vertices, mesh.n_elements) == (200, 171)
    x = numpy.linspace(0, PI, 10)
    y = numpy.linspace(0, PI, 20)
    assert numpy.allclose(mesh.coordinates[3 * 10 + 4], [x[4], y[3], f(x[4], y[3])])
    flat = pysdic.create_3d_quadrangle_4_heightmap(x_bounds=(0, 1), y_bounds=(0, 1), n_x=3, n_y=3)
    assert numpy.allclose(flat.coordinates[:, 2], 0.0)
    assert numpy.allclose(flat.compute_elements_normals(), [0, 0, 1])
    down = pysdic.create_3d_quadrangle_4_heightmap(x_bounds=(0, 1), y_bounds=(0, 1), n_x=3, n_y=3, direct=False)
    assert numpy.allclose(down.compute_elements_normals(), [0, 0, -1])


def test_heightmap_function_called_with_2d_grids_and_scalar_return():
    shapes = []

    def f(x, y):
        shapes.append((x.shape, y.shape))
        return 2.0

    mesh = pysdic.create_3d_quadrangle_4_heightmap(f, x_bounds=(0, 1), y_bounds=(0, 1), n_x=4, n_y=3)
    assert shapes == [((4, 3), (4, 3))]
    assert numpy.allclose(mesh.coordinates[:, 2], 2.0)


def test_heightmap_parametric_uv_independent_of_height():
    a = pysdic.create_3d_quadrangle_4_heightmap(lambda x, y: x ** 3, x_array=[0, 0.2, 1], y_array=[0, 1])
    b = pysdic.create_3d_quadrangle_4_heightmap(x_array=[0, 0.2, 1], y_array=[0, 1])
    assert numpy.allclose(a.uvmap, b.uvmap)
    assert numpy.allclose(uv_of_vertex(a, 1), [0.2, 0.0])


def test_heightmap_t3():
    mesh = pysdic.create_3d_triangle_3_heightmap(lambda x, y: x * y, x_bounds=(0, 1), y_bounds=(0, 1), n_x=4, n_y=3)
    assert (mesh.n_vertices, mesh.n_elements) == (12, 12)
    assert numpy.all(mesh.compute_elements_normals()[:, 2] > 0)


def test_cylindrical_q4_geometry_and_normals():
    mesh = pysdic.create_3d_quadrangle_4_cylindrical(lambda t, h: 2.0, t_bounds=(0, PI), h_bounds=(0, 1), n_t=7, n_h=3)
    assert mesh.n_vertices == 21 and mesh.n_elements == 12
    t = numpy.linspace(0, PI, 7)
    assert numpy.allclose(mesh.coordinates[1 * 7 + 2], [2 * numpy.cos(t[2]), 2 * numpy.sin(t[2]), 0.5])
    centers = mesh.compute_elements_centers()
    radial = centers.copy()
    radial[:, 2] = 0
    assert numpy.all(numpy.einsum("ij,ij->i", mesh.compute_elements_normals(), radial) > 0)  # Away from the axis


def test_cylindrical_q4_close_and_default_radius():
    n_t = 12
    mesh = pysdic.create_3d_quadrangle_4_cylindrical(t_bounds=(-PI, PI - 2 * PI / n_t), n_t=n_t, h_bounds=(0, 1), n_h=2,
                                                     close=True)
    assert mesh.n_elements == n_t
    assert numpy.allclose(numpy.linalg.norm(mesh.coordinates[:, :2], axis=1), 1.0)
    last = mesh.elements[n_t - 1]
    assert {0, n_t - 1} <= set(last)
    uv = mesh.uvmap.reshape(mesh.n_elements, 4, 2)
    assert numpy.isclose(uv[n_t - 1, :, 0].max(), 1.0)
    with pytest.raises(ValueError):
        pysdic.create_3d_quadrangle_4_cylindrical(t_bounds=(-PI, PI), n_t=n_t, h_bounds=(0, 1), n_h=2, close=True)


def test_cylindrical_t3_stick_sphere():
    mesh = pysdic.create_3d_triangle_3_cylindrical(
        lambda t, h: numpy.sqrt(numpy.clip(1 - h ** 2, 0, None)),
        t_bounds=(-PI, PI - 2 * PI / 16), n_t=16, h_bounds=(-1, 1), n_h=9, close=True, stick=True,
    )
    on_axis = numpy.linalg.norm(mesh.coordinates[:, :2], axis=1) < 1e-6
    assert on_axis.sum() == 2  # One vertex per pole
    assert numpy.all(mesh.compute_elements_areas() > 0)  # No degenerate triangle
    used = numpy.zeros(mesh.n_vertices, bool)
    used[mesh.elements.ravel()] = True
    assert used.all()  # No unused vertex


def test_spherical_q4_indexing_and_outward():
    lon = numpy.linspace(-PI / 2, PI / 2, 5)
    lat = numpy.linspace(-1.0, 1.0, 4)
    mesh = pysdic.create_3d_quadrangle_4_spherical(lon_array=lon, lat_array=lat)
    i_lon, i_lat = 3, 2
    expected = [numpy.cos(lat[i_lat]) * numpy.cos(lon[i_lon]), numpy.cos(lat[i_lat]) * numpy.sin(lon[i_lon]),
                numpy.sin(lat[i_lat])]
    assert numpy.allclose(mesh.coordinates[i_lat * 5 + i_lon], expected)
    assert numpy.all(outward_normals_ok(mesh, numpy.zeros(3)) > 0)


def test_spherical_q4_parametric_angle_rejects_poles():
    with pytest.raises(ValueError):
        pysdic.create_3d_quadrangle_4_spherical(lon_bounds=(0, 1), n_lon=3, lat_bounds=(-PI / 2, 0), n_lat=3,
                                                uv_mode="parametric-angle")


def test_spherical_t3_doc_example_closed_sphere():
    n_lon = 20
    mesh = pysdic.create_3d_triangle_3_spherical(
        lon_bounds=(-PI, PI - 2 * PI / n_lon), n_lon=n_lon, lat_bounds=(-PI / 2 + 0.1, PI / 2 - 0.1), n_lat=10,
        close=True, add_south=True, add_north=True,
    )
    assert (mesh.n_vertices, mesh.n_elements) == (202, 400)
    assert numpy.allclose(mesh.coordinates[0], [0, 0, -1]) and numpy.allclose(mesh.coordinates[-1], [0, 0, 1])
    assert numpy.all(outward_normals_ok(mesh, numpy.zeros(3)) > 0)
    # South fan first, north fan last
    assert numpy.all(numpy.any(mesh.elements[:n_lon] == 0, axis=1))
    assert numpy.all(numpy.any(mesh.elements[-n_lon:] == mesh.n_vertices - 1, axis=1))
    # Closed surface: every edge shared by exactly two triangles
    edges = {}
    for e in mesh.elements:
        for a, b in ((0, 1), (1, 2), (2, 0)):
            key = tuple(sorted((e[a], e[b])))
            edges[key] = edges.get(key, 0) + 1
    assert set(edges.values()) == {2}


def test_spherical_t3_pole_radius_is_the_mean():
    mesh = pysdic.create_3d_triangle_3_spherical(lambda lon, lat: 2.0 + 0 * lon, lon_bounds=(0, 1), n_lon=3,
                                                 lat_bounds=(0, 1), n_lat=2, add_north=True)
    assert numpy.allclose(mesh.coordinates[-1], [0, 0, 2.0])


@pytest.mark.parametrize("lat_bounds, flag", [((-PI / 2, 0.5), "add_south"), ((-0.5, PI / 2), "add_north")])
def test_spherical_t3_pole_reached_raises(lat_bounds, flag):
    with pytest.raises(ValueError):
        pysdic.create_3d_triangle_3_spherical(lon_bounds=(0, 1), n_lon=3, lat_bounds=lat_bounds, n_lat=3, **{flag: True})


def test_spherical_t3_pole_with_non_monotonic_latitudes_raises():
    with pytest.raises(ValueError):
        pysdic.create_3d_triangle_3_spherical(lon_bounds=(0, 1), n_lon=3, lat_array=[0.0, 0.5, 0.2], add_north=True,
                                              uv_mode="index")


# =============================================================================
# 3D volume generators
# =============================================================================


def test_box_h8_doc_example():
    mesh = pysdic.create_3d_hexahedron_8_box(x_bounds=(0, 2), y_bounds=(0, 1), z_bounds=(0, 1), n_x=5, n_y=3, n_z=2)
    assert (mesh.n_vertices, mesh.n_elements) == (30, 8)
    assert numpy.isclose(mesh.compute_elements_volumes().sum(), 2.0)
    assert numpy.all(hexa_jacobian_signs(mesh) > 0)
    x, y, z = numpy.linspace(0, 2, 5), numpy.linspace(0, 1, 3), numpy.linspace(0, 1, 2)
    assert numpy.allclose(mesh.coordinates[(1 * 3 + 2) * 5 + 3], [x[3], y[2], z[1]])


def test_box_t4():
    mesh = pysdic.create_3d_tetrahedron_4_box(x_bounds=(0, 2), y_bounds=(0, 1), z_bounds=(0, 1), n_x=5, n_y=3, n_z=2)
    h = pysdic.create_3d_hexahedron_8_box(x_bounds=(0, 2), y_bounds=(0, 1), z_bounds=(0, 1), n_x=5, n_y=3, n_z=2)
    assert mesh.n_elements == 6 * 8
    assert numpy.array_equal(mesh.coordinates, h.coordinates)
    assert numpy.array_equal(mesh.elements, pysdic.hexahedron_8_to_tetrahedron_4(h).elements)
    assert numpy.all(tetra_signed_volumes(mesh) > 0)


def test_cylindrical_h8_doc_example():
    n_t = 36
    mesh = pysdic.create_3d_hexahedron_8_cylindrical(r_bounds=(1, 2), n_r=3, t_bounds=(-PI, PI - 2 * PI / n_t), n_t=n_t,
                                                     h_bounds=(0, 1), n_h=2, close=True)
    assert (mesh.n_vertices, mesh.n_elements) == (216, 72)
    assert numpy.all(hexa_jacobian_signs(mesh) > 0)
    assert 0.98 * 3 * PI < mesh.compute_elements_volumes().sum() < 3 * PI


def test_cylindrical_h8_indexing():
    r, t, h = numpy.array([1.0, 2.0]), numpy.array([0.0, 0.3, 0.6]), numpy.array([0.0, 1.0])
    mesh = pysdic.create_3d_hexahedron_8_cylindrical(r_array=r, t_array=t, h_array=h)
    assert numpy.allclose(mesh.coordinates[(1 * 3 + 2) * 2 + 1], [2 * numpy.cos(0.6), 2 * numpy.sin(0.6), 1.0])


@pytest.mark.parametrize("r_bounds", [(0, 1), (-1, 2)])
def test_cylindrical_h8_rejects_non_positive_radius(r_bounds):
    with pytest.raises(ValueError):
        pysdic.create_3d_hexahedron_8_cylindrical(r_bounds=r_bounds, n_r=2, t_bounds=(0, 1), n_t=2, h_bounds=(0, 1), n_h=2)


def test_cylindrical_t4():
    kw = dict(r_bounds=(1, 2), n_r=2, t_bounds=(0, 1), n_t=3, h_bounds=(0, 1), n_h=2)
    mesh = pysdic.create_3d_tetrahedron_4_cylindrical(**kw)
    h = pysdic.create_3d_hexahedron_8_cylindrical(**kw)
    assert mesh.n_elements == 6 * h.n_elements
    assert numpy.all(tetra_signed_volumes(mesh) > 0)