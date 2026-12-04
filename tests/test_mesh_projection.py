"""
Promises of the documentation of the projection of meshes of ``pysdic``: bounding box, ROI, UV
map, mask, map of the elements, projected areas, visibility, pixel integration points and the
2D displays (smoke tests).

Written from the documentation only (black box).
"""

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy  # noqa: E402
import pytest  # noqa: E402

import pysdic  # noqa: E402
from pysdic import (  # noqa: E402
    BrownDistortion, Camera, Image, IntegrationPoints, Mesh, NoExtrinsic, PerspectiveExtrinsic, PinholeIntrinsic,
    View,
)

try:
    import open3d  # noqa: F401
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False
requires_open3d = pytest.mark.skipif(not HAS_OPEN3D, reason="open3d is not installed")

SCALE, OFFSET, SIZE = 10.0, 5.0, 40


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def plane_camera(size=SIZE):
    # x_image = 10 x_world + 5, y_image = 10 y_world + 5
    return Camera(size, size, extrinsic=NoExtrinsic(2), intrinsic=PinholeIntrinsic([SCALE, SCALE, OFFSET, OFFSET]))


def square_mesh(element_type="quadrangle_4", x=(0, 2), y=(0, 1), n=(3, 2)):
    mesh = pysdic.create_2d_quadrangle_4_rectangle(x_bounds=x, y_bounds=y, n_x=n[0], n_y=n[1])
    if element_type == "triangle_3":
        mesh = pysdic.quadrangle_4_to_triangle_3(mesh)
    return mesh


def perspective_camera(size=60, focal=300.0):
    # Camera at (0, 0, -5) looking along +z
    return Camera(size, size, extrinsic=PerspectiveExtrinsic.from_rt(rvec=[0, 0, 0], tvec=[0, 0, 5.0]),
                  intrinsic=PinholeIntrinsic([focal, focal, (size - 1) / 2, (size - 1) / 2]))


def two_plates():
    # Front plate z = 0 (elements 0..), back plate z = 1, both centered on the axis; the front plate is smaller
    front = pysdic.create_3d_quadrangle_4_heightmap(x_bounds=(-0.2, 0.2), y_bounds=(-0.2, 0.2), n_x=2, n_y=2)
    back = pysdic.create_3d_quadrangle_4_heightmap(lambda x, y: 1.0, x_bounds=(-0.5, 0.5), y_bounds=(-0.5, 0.5),
                                                   n_x=3, n_y=3)
    mesh = Mesh(numpy.vstack((front.coordinates, back.coordinates)),
                numpy.vstack((front.elements, back.elements + front.n_vertices)), element_type="quadrangle_4")
    return mesh, front.n_elements


# =============================================================================
# Bounding box and ROI
# =============================================================================


def test_bounding_box_exact_for_plane_camera():
    box = pysdic.compute_projected_bounding_box(square_mesh(), plane_camera())
    assert numpy.allclose(box, (5.0, 5.0, 25.0, 15.0))
    box = pysdic.compute_projected_bounding_box(square_mesh(), plane_camera(), margin=2.0)
    assert numpy.allclose(box, (3.0, 3.0, 27.0, 17.0))


def test_bounding_box_warp_by_and_view():
    mesh = square_mesh()
    shift = numpy.tile([1.0, 0.5], (mesh.n_vertices, 1))
    box = pysdic.compute_projected_bounding_box(mesh, plane_camera(), warp_by=shift)
    assert numpy.allclose(box, (15.0, 10.0, 35.0, 20.0))
    mesh.vertices["u"] = shift
    assert numpy.allclose(pysdic.compute_projected_bounding_box(mesh, plane_camera(), warp_by="u"), box)
    view = View(plane_camera(), Image(numpy.zeros((SIZE, SIZE))))
    assert numpy.allclose(pysdic.compute_projected_bounding_box(mesh, view, warp_by="u"), box)


def test_bounding_box_not_clipped_and_unused_vertices_ignored():
    mesh = square_mesh(x=(-5, 10))
    box = pysdic.compute_projected_bounding_box(mesh, plane_camera())
    assert box[0] == -45.0 and box[2] == 105.0
    with_far_vertex = Mesh(numpy.vstack((square_mesh().coordinates, [[100.0, 100.0]])), square_mesh().elements,
                           element_type="quadrangle_4")
    assert numpy.allclose(pysdic.compute_projected_bounding_box(with_far_vertex, plane_camera()), (5, 5, 25, 15))


def test_bounding_box_curved_element_converges_with_subdivisions():
    mesh = pysdic.quadrangle_4_to_quadrangle_8(square_mesh(x=(0, 1), y=(0, 1), n=(2, 2)))
    coords = mesh.coordinates.copy()
    bottom_mid = numpy.argmin(numpy.linalg.norm(coords - [0.5, 0.0], axis=1))
    coords[bottom_mid] = [0.5, -0.4]  # Parabola reaching y = -0.4 at the middle node
    mesh.coordinates = coords
    box_default = pysdic.compute_projected_bounding_box(mesh, plane_camera())
    box_fine = pysdic.compute_projected_bounding_box(mesh, plane_camera(), n_subdivisions=8)
    assert numpy.isclose(box_default[1], 10 * -0.4 + 5)  # The middle node is sampled (order 2)
    assert box_fine[1] <= box_default[1] + 1e-12


def test_bounding_box_volume_mesh_any_element_type():
    camera = Camera(50, 50, extrinsic=NoExtrinsic(3), intrinsic=PinholeIntrinsic([10.0, 10.0, 5.0, 5.0]))
    box = pysdic.create_3d_hexahedron_8_box(x_bounds=(0, 1), y_bounds=(0, 2), z_bounds=(0, 1), n_x=2, n_y=2, n_z=2)
    assert numpy.allclose(pysdic.compute_projected_bounding_box(box, camera), (5, 5, 15, 25))


def test_bounding_box_none_when_no_finite_projection():
    mesh = square_mesh()
    nan_warp = numpy.full((mesh.n_vertices, 2), numpy.nan)
    assert pysdic.compute_projected_bounding_box(mesh, plane_camera(), warp_by=nan_warp) is None
    assert pysdic.compute_projected_roi(mesh, plane_camera(), warp_by=nan_warp) is None


@pytest.mark.parametrize("margin", [-1.0, numpy.inf, numpy.nan])
def test_bounding_box_bad_margin(margin):
    with pytest.raises(ValueError):
        pysdic.compute_projected_bounding_box(square_mesh(), plane_camera(), margin=margin)
    with pytest.raises(ValueError):
        pysdic.compute_projected_roi(square_mesh(), plane_camera(), margin=margin)


def test_bounding_box_dimension_mismatch_and_types():
    camera3d = Camera(10, 10, extrinsic=NoExtrinsic(3))
    with pytest.raises(ValueError):
        pysdic.compute_projected_bounding_box(square_mesh(), camera3d)
    with pytest.raises(TypeError):
        pysdic.compute_projected_bounding_box("mesh", plane_camera())


def test_roi_rounding_and_clipping():
    mesh = square_mesh(x=(0.03, 2.07), y=(0.0, 1.0))  # x from 5.3 to 25.7
    roi = pysdic.compute_projected_roi(mesh, plane_camera())
    assert roi == (5, 5, 22, 11)  # floor(5.3) = 5, ceil(25.7) = 26 -> width 22
    assert all(isinstance(v, int) for v in roi)


def test_roi_formula():
    mesh = square_mesh(x=(0.03, 2.07), y=(0.0, 1.0))
    x_min, y_min, x_max, y_max = pysdic.compute_projected_bounding_box(mesh, plane_camera())
    roi = pysdic.compute_projected_roi(mesh, plane_camera())
    x = max(math.floor(x_min), 0)
    y = max(math.floor(y_min), 0)
    assert roi == (x, y, min(math.ceil(x_max), SIZE - 1) - x + 1, min(math.ceil(y_max), SIZE - 1) - y + 1)


def test_roi_clipped_and_out_of_sensor():
    big = square_mesh(x=(-1, 10), y=(-1, 10))
    assert pysdic.compute_projected_roi(big, plane_camera()) == (0, 0, SIZE, SIZE)
    far = square_mesh(x=(100, 101), y=(100, 101))
    assert pysdic.compute_projected_roi(far, plane_camera()) is None


def test_roi_usable_as_image_roi():
    roi = pysdic.compute_projected_roi(square_mesh(), plane_camera(), margin=2)
    Image(numpy.zeros((SIZE, SIZE)), roi=roi)


# =============================================================================
# UV map
# =============================================================================


def test_projected_uvmap_formula_and_corners():
    mesh = square_mesh()
    uv = pysdic.compute_projected_uvmap(mesh, plane_camera())
    assert uv.shape == (mesh.n_elements, 8)
    points = plane_camera().project(mesh.coordinates).image_points
    expected = numpy.column_stack(((points[:, 0] + 0.5) / SIZE, 1 - (points[:, 1] + 0.5) / SIZE))
    assert numpy.allclose(uv.reshape(mesh.n_elements, 4, 2), expected[mesh.elements])


def test_projected_uvmap_out_of_image_is_nan_both():
    mesh = square_mesh(x=(0, 5))  # x image up to 55 > 39.5
    uv = pysdic.compute_projected_uvmap(mesh, plane_camera()).reshape(mesh.n_elements, 4, 2)
    out = numpy.isnan(uv)
    assert numpy.array_equal(out[..., 0], out[..., 1])
    assert out.any() and not out.all()


def test_projected_uvmap_roundtrip_with_interpolate_texture():
    # With the image as texture, each vertex shows the gray level of its pixel
    mesh = square_mesh()
    image = numpy.random.default_rng(0).random((SIZE, SIZE))
    mesh.uvmap = pysdic.compute_projected_uvmap(mesh, plane_camera())
    corner = IntegrationPoints([[-1.0, -1.0]], [0])  # Vertex 0 at the pixel (5, 5)
    value = pysdic.interpolate_texture(mesh, corner, Image.from_array(image, ku=1, kv=1))
    assert numpy.isclose(value[0, 0], image[5, 5])


def test_projected_uvmap_rejects_volume_mesh():
    camera = Camera(50, 50, extrinsic=NoExtrinsic(3))
    box = pysdic.create_3d_hexahedron_8_box(x_bounds=(0, 1), y_bounds=(0, 1), z_bounds=(0, 1), n_x=2, n_y=2, n_z=2)
    with pytest.raises(ValueError):
        pysdic.compute_projected_uvmap(box, camera)


# =============================================================================
# Mask and elements map
# =============================================================================


def test_mask_exact_for_plane_camera():
    mask = pysdic.compute_projected_mesh_mask(square_mesh(), plane_camera())
    assert mask.shape == (SIZE, SIZE) and mask.dtype == bool
    expected = numpy.zeros((SIZE, SIZE), bool)
    expected[5:16, 5:26] = True  # Centers on the edges are inside
    assert numpy.array_equal(mask, expected)
    flat = pysdic.compute_projected_mesh_mask(square_mesh(), plane_camera(), flatten=True)
    assert flat.shape == (SIZE * SIZE,) and numpy.array_equal(flat, expected.ravel())


def test_mask_equals_map_without_occlusions():
    mesh, _ = two_plates()
    camera = perspective_camera()
    mask = pysdic.compute_projected_mesh_mask(mesh, camera)
    emap = pysdic.compute_projected_elements_map(mesh, camera, occlusions=False)
    assert numpy.array_equal(mask, emap >= 0)


def test_elements_map_indices_and_minus_one():
    mesh = square_mesh()  # Element 0: x in [0, 1], element 1: x in [1, 2]
    emap = pysdic.compute_projected_elements_map(mesh, plane_camera())
    assert numpy.issubdtype(emap.dtype, numpy.integer)
    assert emap[0, 0] == -1
    assert emap[10, 8] == 0 and emap[10, 20] == 1
    assert emap[10, 15] in (0, 1)  # On the shared edge


def test_elements_map_occlusions():
    mesh, n_front = two_plates()
    camera = perspective_camera()
    center = camera.sensor_height // 2
    with_occ = pysdic.compute_projected_elements_map(mesh, camera)
    without = pysdic.compute_projected_elements_map(mesh, camera, occlusions=False)
    assert with_occ[center, center] < n_front  # Front plate seen
    assert without[center, center] < n_front  # Smallest index (the front plate is first)
    # Reverse the order of the plates: without occlusions, the back plate (now first) wins
    reordered = Mesh(mesh.coordinates, numpy.vstack((mesh.elements[n_front:], mesh.elements[:n_front])),
                     element_type="quadrangle_4")
    n_back = mesh.n_elements - n_front
    assert pysdic.compute_projected_elements_map(reordered, camera, occlusions=False)[center, center] < n_back
    assert pysdic.compute_projected_elements_map(reordered, camera)[center, center] >= n_back


def test_elements_map_2d_occlusions_no_effect():
    a = pysdic.compute_projected_elements_map(square_mesh(), plane_camera(), occlusions=True)
    b = pysdic.compute_projected_elements_map(square_mesh(), plane_camera(), occlusions=False)
    assert numpy.array_equal(a, b)


def test_mask_n_subdivisions_with_distortion():
    camera = Camera(SIZE, SIZE, extrinsic=NoExtrinsic(2), distortion=BrownDistortion([0.3, 0.0, 0.0, 0.0, 0.0]),
                    intrinsic=PinholeIntrinsic([SCALE, SCALE, OFFSET, OFFSET]))
    mesh = square_mesh(n=(2, 2))
    coarse = pysdic.compute_projected_mesh_mask(mesh, camera, n_subdivisions=1)
    fine = pysdic.compute_projected_mesh_mask(mesh, camera, n_subdivisions=16)
    finer = pysdic.compute_projected_mesh_mask(mesh, camera, n_subdivisions=32)
    assert numpy.sum(fine != finer) <= numpy.sum(coarse != finer)


@pytest.mark.parametrize("function", [pysdic.compute_projected_mesh_mask, pysdic.compute_projected_elements_map])
def test_mask_and_map_errors(function):
    volume = pysdic.create_3d_hexahedron_8_box(x_bounds=(0, 1), y_bounds=(0, 1), z_bounds=(0, 1), n_x=2, n_y=2, n_z=2)
    with pytest.raises(ValueError):
        function(volume, Camera(10, 10, extrinsic=NoExtrinsic(3)))
    with pytest.raises(ValueError):
        function(square_mesh(), Camera(10, 10, extrinsic=NoExtrinsic(3)))
    with pytest.raises(TypeError):
        function(square_mesh(), "camera")
    with pytest.raises(ValueError):
        function(square_mesh(), plane_camera(), n_subdivisions=0)


# =============================================================================
# Projected areas
# =============================================================================


def test_projected_areas_plane_camera():
    areas = pysdic.compute_projected_elements_areas(square_mesh(), plane_camera())
    assert numpy.allclose(areas, 100.0)  # 1 x 1 world -> 10 x 10 pixels


def test_projected_areas_signed_orientation():
    signed = pysdic.compute_projected_elements_areas(square_mesh(), plane_camera(), signed=True)
    reverse = Mesh(square_mesh().coordinates, square_mesh().elements[:, ::-1], element_type="quadrangle_4")
    signed_reverse = pysdic.compute_projected_elements_areas(reverse, plane_camera(), signed=True)
    assert numpy.allclose(numpy.abs(signed), 100.0)
    assert numpy.allclose(signed, -signed_reverse)


def test_projected_areas_ignore_occlusions_and_match_pixel_counts():
    mesh, n_front = two_plates()
    camera = perspective_camera(size=200, focal=1000.0)
    areas = pysdic.compute_projected_elements_areas(mesh, camera)
    emap = pysdic.compute_projected_elements_map(mesh, camera, occlusions=False)
    counts = numpy.bincount(emap[emap >= 0], minlength=mesh.n_elements)
    assert numpy.allclose(counts[:n_front], areas[:n_front], rtol=0.05)  # Front plate fully visible
    # Perspective: area = (focal / Z)^2 * area in the world
    assert numpy.isclose(areas[:n_front].sum(), (1000.0 / 5.0) ** 2 * 0.16)
    assert numpy.isclose(areas[n_front:].sum(), (1000.0 / 6.0) ** 2 * 1.0)


def test_projected_areas_warp_and_nan():
    mesh = square_mesh()
    warp = numpy.zeros((mesh.n_vertices, 2))
    warp[0] = numpy.nan
    areas = pysdic.compute_projected_elements_areas(mesh, plane_camera(), warp_by=warp)
    assert numpy.isnan(areas[0]) and numpy.isclose(areas[1], 100.0)


# =============================================================================
# Pixel integration points
# =============================================================================


@pytest.mark.parametrize("method", ["raycast", "raster"])
@pytest.mark.parametrize("element_type", ["quadrangle_4", "triangle_3"])
def test_pixel_points_2d(method, element_type):
    mesh = square_mesh(element_type)
    camera = plane_camera()
    points, pixels = pysdic.compute_pixel_integration_points(mesh, camera, method=method)
    mask = pysdic.compute_projected_mesh_mask(mesh, camera)
    assert numpy.issubdtype(pixels.dtype, numpy.integer) and pixels.shape == (points.n_points, 2)
    assert numpy.array_equal(pixels, numpy.argwhere(mask))  # Row-major order
    world = mesh.compute_integration_points_coordinates(points)
    expected = (pixels[:, ::-1] - OFFSET) / SCALE  # (column, row) -> (x, y)
    assert numpy.allclose(world, expected, atol=1e-8)


def test_pixel_points_mask_flat_and_2d():
    mesh = square_mesh()
    mask = numpy.zeros((SIZE, SIZE), bool)
    mask[10, 10:13] = True
    points, pixels = pysdic.compute_pixel_integration_points(mesh, plane_camera(), mask=mask)
    assert numpy.array_equal(pixels, [[10, 10], [10, 11], [10, 12]])
    points2, pixels2 = pysdic.compute_pixel_integration_points(mesh, plane_camera(), mask=mask.ravel())
    assert numpy.array_equal(pixels, pixels2)


def test_pixel_points_raster_3d_and_occlusions():
    mesh, n_front = two_plates()
    camera = perspective_camera()
    points, pixels = pysdic.compute_pixel_integration_points(mesh, camera, method="raster")
    center = camera.sensor_height // 2
    k = numpy.flatnonzero((pixels[:, 0] == center) & (pixels[:, 1] == center))[0]
    assert points.element_indices[k] < n_front


@requires_open3d
def test_pixel_points_raycast_3d_on_rays():
    mesh, n_front = two_plates()
    camera = perspective_camera()
    points, pixels = pysdic.compute_pixel_integration_points(mesh, camera)
    world = mesh.compute_integration_points_coordinates(points)
    projected = camera.project(world).image_points
    assert numpy.allclose(projected, pixels[:, ::-1], atol=1e-6)


def test_pixel_points_errors():
    with pytest.raises(ValueError):
        pysdic.compute_pixel_integration_points(square_mesh(), plane_camera(), method="zbuffer")
    volume = pysdic.create_3d_hexahedron_8_box(x_bounds=(0, 1), y_bounds=(0, 1), z_bounds=(0, 1), n_x=2, n_y=2, n_z=2)
    with pytest.raises(ValueError):
        pysdic.compute_pixel_integration_points(volume, Camera(10, 10, extrinsic=NoExtrinsic(3)), method="raster")


# =============================================================================
# Visibility
# =============================================================================


def visibility_points(mesh):
    return IntegrationPoints.from_gauss_points(mesh.element_type, mesh.n_elements)


@pytest.mark.parametrize("method", [pytest.param("raycast", marks=requires_open3d), "raster"])
def test_visibility_occlusion(method):
    mesh, n_front = two_plates()
    camera = perspective_camera()
    points = visibility_points(mesh)
    visible = pysdic.compute_visibility(mesh, points, camera, method=method)
    assert visible.dtype == bool and visible.shape == (points.n_points,)
    front = points.element_indices < n_front
    assert numpy.all(visible[front])
    # The back points behind the front plate are hidden: their projection is in the front plate
    world = mesh.compute_integration_points_coordinates(points)
    behind = ~front & (numpy.abs(world[:, 0] / 6) < 0.2 / 5 - 1e-3) & (numpy.abs(world[:, 1] / 6) < 0.2 / 5 - 1e-3)
    assert behind.any() and not visible[behind].any()
    clear = ~front & ((numpy.abs(world[:, 0] / 6) > 0.2 / 5 + 1e-3) | (numpy.abs(world[:, 1] / 6) > 0.2 / 5 + 1e-3))
    assert visible[clear].all()


def test_visibility_out_of_sensor_and_view_roi():
    mesh, _ = two_plates()
    camera = perspective_camera(size=20)  # Small sensor: the outer back points are out
    points = visibility_points(mesh)
    visible = pysdic.compute_visibility(mesh, points, camera, method="raster")
    projected = camera.project(mesh.compute_integration_points_coordinates(points)).image_points
    outside = (projected < 0).any(axis=1) | (projected > 19).any(axis=1)
    assert outside.any() and not visible[outside].any()
    roi_view = View(camera, Image(numpy.zeros((20, 20)), roi=(0, 0, 10, 20)))
    visible_roi = pysdic.compute_visibility(mesh, points, roi_view, method="raster")
    right = projected[:, 0] > 10
    assert not visible_roi[right].any()


def test_visibility_unlocated_points_not_visible():
    mesh, _ = two_plates()
    points = IntegrationPoints([[0.0, 0.0], [0.0, 0.0]], [0, -1])
    visible = pysdic.compute_visibility(mesh, points, perspective_camera(), method="raster")
    assert numpy.array_equal(visible, [True, False])


def test_visibility_errors():
    mesh, _ = two_plates()
    points = visibility_points(mesh)
    with pytest.raises(ValueError):
        pysdic.compute_visibility(mesh, points, perspective_camera(), method="zbuffer")
    with pytest.raises(ValueError):
        pysdic.compute_visibility(square_mesh(), visibility_points(square_mesh()), plane_camera(), method="raster")
    with pytest.raises(IndexError):  # Element out of the mesh
        pysdic.compute_visibility(mesh, IntegrationPoints([[0.0, 0.0]], [999]), perspective_camera(), method="raster")


# =============================================================================
# Displays (smoke tests)
# =============================================================================


@pytest.mark.parametrize("display", [
    pysdic.display_projected_bounding_box, pysdic.display_projected_roi, pysdic.display_projected_mesh_mask,
    pysdic.display_projected_elements_areas,
])
def test_2d_displays_return_figure(display):
    figure = display(square_mesh(), plane_camera(), show=False)
    assert isinstance(figure, matplotlib.figure.Figure)
    view = View(plane_camera(), Image(numpy.random.default_rng(0).random((SIZE, SIZE))))
    assert isinstance(display(square_mesh(), view, show=False, title="t"), matplotlib.figure.Figure)


def test_display_areas_annotate():
    figure = pysdic.display_projected_elements_areas(square_mesh(), plane_camera(), annotate=True,
                                                     n_points_per_element=4, show=False)
    assert isinstance(figure, matplotlib.figure.Figure)