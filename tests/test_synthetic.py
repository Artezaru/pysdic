"""
Promises of the documentation of the synthetic images of ``pysdic``: compute_wave_speckle, the
acquisition functions (blur, noises, quantization), interpolate_texture, generate_synthetic_image
and get_lena_image.

Written from the documentation only (black box).
"""

import numpy
import pytest

import pysdic
from pysdic import (
    Camera, Image, IntegrationPoints, NoExtrinsic, PinholeIntrinsic, add_gaussian_blur, add_gaussian_noise,
    add_poisson_noise, add_salt_and_pepper_noise, compute_wave_speckle, generate_synthetic_image, interpolate_texture,
    quantize_image,
)

try:
    import open3d  # noqa: F401
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False


def plane_points(n=50, size=1.0):
    x, y = numpy.meshgrid(numpy.linspace(0, size, n), numpy.linspace(0, size, n))
    return numpy.stack((x, y), axis=-1)


# =============================================================================
# compute_wave_speckle
# =============================================================================


def test_speckle_doc_example_shapes():
    points = plane_points(200)
    image = compute_wave_speckle(points, wavelength=0.05)
    assert image.shape == (200, 200) and image.dtype.kind == "f"
    image, gradient = compute_wave_speckle(points, wavelength=0.05, gradient=True)
    assert gradient.shape == (200, 200, 2)


def test_speckle_strictly_inside_gray_levels():
    g = compute_wave_speckle(plane_points(100), wavelength=0.05, seed=1, gray_levels=(10.0, 50.0))
    assert numpy.all(g > 10.0) and numpy.all(g < 50.0)
    assert g.std() > 1.0  # Not constant


def test_speckle_reproducible_with_seed():
    a = compute_wave_speckle(plane_points(), seed=4)
    b = compute_wave_speckle(plane_points(), seed=4)
    c = compute_wave_speckle(plane_points(), seed=5)
    assert numpy.array_equal(a, b)
    assert not numpy.allclose(a, c)


def test_speckle_none_seed_differs():
    a = compute_wave_speckle(plane_points())
    b = compute_wave_speckle(plane_points())
    assert not numpy.allclose(a, b)


@pytest.mark.parametrize("D", [1, 2, 3])
def test_speckle_gradient_matches_finite_differences(D):
    rng = numpy.random.default_rng(0)
    points = rng.uniform(0, 1, (30, D))
    g, grad = compute_wave_speckle(points, wavelength=0.3, seed=2, gradient=True)
    assert grad.shape == (30, D)
    h = 1e-6
    for k in range(D):
        step = numpy.zeros(D)
        step[k] = h
        fd = (compute_wave_speckle(points + step, wavelength=0.3, seed=2)
              - compute_wave_speckle(points - step, wavelength=0.3, seed=2)) / (2 * h)
        assert numpy.allclose(grad[:, k], fd, atol=1e-4 * numpy.abs(grad).max())


def test_speckle_gradient_values_equal_plain_call():
    g1 = compute_wave_speckle(plane_points(), seed=3)
    g2, _ = compute_wave_speckle(plane_points(), seed=3, gradient=True)
    assert numpy.allclose(g1, g2)


def test_speckle_spot_size_scales_with_wavelength():
    # Mean absolute gradient ~ 1 / wavelength
    g1, d1 = compute_wave_speckle(plane_points(200), wavelength=0.1, seed=0, gradient=True)
    g2, d2 = compute_wave_speckle(plane_points(200), wavelength=0.2, seed=0, gradient=True)
    ratio = numpy.abs(d1).mean() / numpy.abs(d2).mean()
    assert 1.5 < ratio < 2.7


@pytest.mark.parametrize("kwargs", [
    {"wavelength": 0.0}, {"wavelength": -1.0}, {"wavelength": numpy.inf}, {"n_waves": 0},
    {"gray_levels": (10.0, 10.0)}, {"gray_levels": (20.0, 10.0)}, {"gray_levels": (0.0, numpy.inf)},
])
def test_speckle_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        compute_wave_speckle(plane_points(5), **kwargs)


@pytest.mark.parametrize("points", [numpy.zeros((5, 4)), numpy.array([[0.0, numpy.nan]])])
def test_speckle_bad_points(points):
    with pytest.raises(ValueError):
        compute_wave_speckle(points)


def test_speckle_bad_types():
    with pytest.raises(TypeError):
        compute_wave_speckle(plane_points(5), n_waves=2.5)


# =============================================================================
# Acquisition
# =============================================================================


def test_blur_constant_image_unchanged_and_shapes():
    image = numpy.full((20, 30), 7.0)
    assert numpy.allclose(add_gaussian_blur(image, sigma=2.0), 7.0)
    color = numpy.random.default_rng(0).random((20, 30, 3))
    out = add_gaussian_blur(color, sigma=1.0)
    assert out.shape == (20, 30, 3) and out.dtype == numpy.float64
    # Not blurred along the channels: each channel equals the blur of the channel alone
    assert numpy.allclose(out[..., 1], add_gaussian_blur(color[..., 1], sigma=1.0))


def test_blur_sigma_zero_is_identity_and_mean_preserved():
    image = numpy.random.default_rng(1).random((25, 25))
    assert numpy.allclose(add_gaussian_blur(image, sigma=0.0), image)
    blurred = add_gaussian_blur(image, sigma=1.5)
    assert blurred.std() < image.std()
    assert abs(blurred.mean() - image.mean()) < 0.02


@pytest.mark.parametrize("image, sigma", [
    (numpy.zeros((5, 5)), -1.0), (numpy.zeros(5), 1.0), (numpy.array([[numpy.nan, 0.0]]), 1.0),
])
def test_blur_errors(image, sigma):
    with pytest.raises(ValueError):
        add_gaussian_blur(image, sigma=sigma)


def test_poisson_statistics_and_multiples_of_gain():
    image = numpy.full((300, 300), 100.0)
    noisy = add_poisson_noise(image, gain=0.5, seed=0)
    assert noisy.shape == image.shape and noisy.dtype == numpy.float64
    assert abs(noisy.mean() - 100.0) < 0.2
    assert abs(noisy.var() - 0.5 * 100.0) < 3.0
    assert numpy.allclose(noisy / 0.5, numpy.round(noisy / 0.5))
    assert numpy.array_equal(noisy, add_poisson_noise(image, gain=0.5, seed=0))
    assert numpy.all(add_poisson_noise(numpy.zeros((4, 4)), gain=1.0, seed=0) == 0)


@pytest.mark.parametrize("image, kwargs", [
    (numpy.array([-1.0]), {"gain": 1.0}), (numpy.array([numpy.nan]), {"gain": 1.0}),
    (numpy.array([1.0]), {"gain": 0.0}), (numpy.array([1.0]), {"gain": 1.0, "seed": -1}),
])
def test_poisson_errors(image, kwargs):
    with pytest.raises(ValueError):
        add_poisson_noise(image, **kwargs)


def test_gaussian_noise_statistics():
    image = numpy.full((300, 300, 2), 50.0)
    noisy = add_gaussian_noise(image, std=2.0, seed=1)
    assert noisy.shape == image.shape
    assert abs(noisy.mean() - 50.0) < 0.05 and abs(noisy.std() - 2.0) < 0.05
    assert numpy.array_equal(add_gaussian_noise(image, std=0.0, seed=1), image)
    assert not numpy.allclose(noisy[..., 0], noisy[..., 1])  # Independent per channel


@pytest.mark.parametrize("kwargs", [{"std": -1.0}, {"std": 1.0, "seed": -3}])
def test_gaussian_noise_errors(kwargs):
    with pytest.raises(ValueError):
        add_gaussian_noise(numpy.zeros(4), **kwargs)
    with pytest.raises(ValueError):
        add_gaussian_noise(numpy.array([numpy.inf]), std=1.0)


def test_salt_and_pepper():
    image = numpy.full((200, 200), 100.0)
    noisy = add_salt_and_pepper_noise(image, fraction=0.2, values=(1.0, 9.0), seed=0)
    replaced = noisy != 100.0
    assert set(numpy.unique(noisy)) <= {1.0, 9.0, 100.0}
    assert abs(replaced.mean() - 0.2) < 0.01
    assert abs((noisy == 1.0).sum() - (noisy == 9.0).sum()) < 0.1 * replaced.sum()
    assert numpy.array_equal(add_salt_and_pepper_noise(image, fraction=0.0, seed=0), image)
    full = add_salt_and_pepper_noise(image, fraction=1.0, seed=0)
    assert set(numpy.unique(full)) <= {0.0, 255.0}


@pytest.mark.parametrize("kwargs", [{"fraction": -0.1}, {"fraction": 1.1}, {"fraction": 0.1, "values": (0.0, numpy.nan)}])
def test_salt_and_pepper_errors(kwargs):
    with pytest.raises(ValueError):
        add_salt_and_pepper_noise(numpy.zeros(4), **kwargs)


@pytest.mark.parametrize("bits, dtype", [(1, numpy.uint8), (8, numpy.uint8), (9, numpy.uint16), (16, numpy.uint16)])
def test_quantize(bits, dtype):
    image = numpy.array([-5.0, 0.4, 0.6, 1.5, 2.5, 1e9])
    q = quantize_image(image, bit_depth=bits)
    assert q.dtype == dtype and q.shape == image.shape
    expected = numpy.clip(numpy.round(image), 0, 2**bits - 1)
    assert numpy.array_equal(q, expected.astype(dtype))


@pytest.mark.parametrize("bits", [0, 17])
def test_quantize_errors(bits):
    with pytest.raises(ValueError):
        quantize_image(numpy.zeros(3), bit_depth=bits)
    with pytest.raises(ValueError):
        quantize_image(numpy.array([numpy.nan]), bit_depth=8)


def test_acquisition_doc_example():
    image = compute_wave_speckle(plane_points(64), wavelength=0.1, seed=0)[..., None]
    acquired = add_gaussian_blur(image[..., 0], sigma=0.5)
    acquired = add_poisson_noise(acquired, gain=0.1, seed=0)
    acquired = add_gaussian_noise(acquired, std=1.0, seed=1)
    acquired = quantize_image(acquired, bit_depth=8)
    assert acquired.dtype == numpy.uint8 and acquired.shape == (64, 64)


# =============================================================================
# interpolate_texture
# =============================================================================


def unit_square_mesh(element_type="quadrangle_4"):
    mesh = pysdic.create_2d_quadrangle_4_rectangle(x_bounds=(0, 1), y_bounds=(0, 1), n_x=3, n_y=3)
    if element_type == "triangle_3":
        mesh = pysdic.quadrangle_4_to_triangle_3(mesh)
    return mesh


def test_interpolate_texture_opengl_convention():
    # Texture with a known linear content: value = column index (x) + 1000 * row index (y)
    H, W = 40, 60
    rows, columns = numpy.mgrid[0:H, 0:W]
    texture = columns + 1000.0 * rows
    mesh = unit_square_mesh()  # UV = (x, y) for the unit square (parametric, layout 0)
    points = IntegrationPoints.from_grid(mesh.element_type, mesh.n_elements, 3)
    uv = mesh.compute_property_interpolation(mesh.coordinates, points)  # = (u, v)
    values = interpolate_texture(mesh, points, Image.from_array(texture, ku=1, kv=1))
    assert values.shape == (points.n_points, 1)
    x = uv[:, 0] * W - 0.5
    y = (1 - uv[:, 1]) * H - 0.5
    assert numpy.allclose(values[:, 0], numpy.clip(x, 0, W - 1) + 1000 * numpy.clip(y, 0, H - 1), atol=1e-6)


def test_interpolate_texture_array_and_color_and_unlocated():
    mesh = unit_square_mesh("triangle_3")
    texture = numpy.random.default_rng(0).random((16, 16, 3))
    points = IntegrationPoints([[0.2, 0.2], [0.3, 0.3]], [0, -1])
    values = interpolate_texture(mesh, points, texture)
    assert values.shape == (2, 3)
    assert numpy.all(numpy.isfinite(values[0])) and numpy.all(numpy.isnan(values[1]))


def test_interpolate_texture_clamped_to_edges():
    texture = numpy.arange(16.0).reshape(4, 4)
    mesh = unit_square_mesh()
    # The corner of the mesh (UV (0, 1)) maps out of the centers of the pixels: clamped to the corner pixel
    corner = IntegrationPoints([[-1.0, 1.0]], [mesh.n_elements - 2])
    point = mesh.compute_property_interpolation(mesh.coordinates, corner)
    assert numpy.allclose(point, [[0.0, 1.0]])
    value = interpolate_texture(mesh, corner, Image.from_array(texture, ku=1, kv=1))
    assert numpy.isclose(value[0, 0], texture[0, 0])


def test_interpolate_texture_errors():
    mesh = unit_square_mesh()
    points = IntegrationPoints([[0.0, 0.0]], [0])
    with pytest.raises(ValueError):
        interpolate_texture(mesh, points, numpy.zeros(5))  # Wrong texture shape
    volume = pysdic.create_3d_hexahedron_8_box(x_bounds=(0, 1), y_bounds=(0, 1), z_bounds=(0, 1), n_x=2, n_y=2, n_z=2)
    with pytest.raises(ValueError):
        interpolate_texture(volume, IntegrationPoints([[0.0, 0.0, 0.0]], [0]), numpy.zeros((4, 4)))
    with pytest.raises(IndexError):  # Element out of the mesh
        interpolate_texture(mesh, IntegrationPoints([[0.0, 0.0]], [5]), numpy.zeros((4, 4)))
    with pytest.raises(TypeError):
        interpolate_texture("mesh", points, numpy.zeros((4, 4)))


# =============================================================================
# generate_synthetic_image
# =============================================================================


def plane_camera(size=40, scale=20.0):
    # 2D camera: world (x, y) -> image (scale * x + c, scale * y + c)
    return Camera(size, size, extrinsic=NoExtrinsic(2), intrinsic=PinholeIntrinsic([scale, scale, 5.0, 5.0]))


@pytest.mark.parametrize("method", ["raycast", "raster"])
def test_synthetic_2d_image_matches_texture(method):
    mesh = unit_square_mesh()
    camera = plane_camera()
    H, W = 32, 32
    rows, columns = numpy.mgrid[0:H, 0:W]
    texture = Image.from_array(columns + 100.0 * rows, ku=1, kv=1)
    image = generate_synthetic_image(mesh, camera, texture, background=-1.0, method=method)
    assert image.shape == (40, 40, 1)
    # The mesh covers x, y in [0, 1]: image points in [5, 25]
    assert numpy.all(image[:3, :3] == -1.0)  # Background
    y, x = 15, 12  # Pixel inside the mesh: world point ((x - 5) / 20, (y - 5) / 20)
    u, v = (x - 5) / 20, (y - 5) / 20
    expected = (u * W - 0.5) + 100.0 * ((1 - v) * H - 0.5)
    assert numpy.isclose(image[y, x, 0], expected, atol=1e-6 if method == "raycast" else 1e-3)


def test_synthetic_displacement_moves_the_texture():
    mesh = unit_square_mesh()
    camera = plane_camera()
    texture = numpy.random.default_rng(0).random((32, 32))
    reference = generate_synthetic_image(mesh, camera, texture)
    shift = numpy.tile([0.1, 0.0], (mesh.n_vertices, 1))  # 2 pixels to the right
    moved = generate_synthetic_image(mesh, camera, texture, displacement=shift)
    assert numpy.allclose(moved[10:20, 12:20, 0], reference[10:20, 10:18, 0], atol=1e-6)
    mesh.vertices["u"] = shift
    by_name = generate_synthetic_image(mesh, camera, texture, displacement="u")
    assert numpy.allclose(by_name, moved)


def test_synthetic_samples_mask_margin_background():
    mesh = unit_square_mesh()
    camera = plane_camera()
    texture = numpy.full((8, 8), 10.0)
    image = generate_synthetic_image(mesh, camera, texture, n_samples=4, background=2.0)
    # Edge pixel (center at 5, half covered by the mesh): mean of the samples
    assert numpy.isclose(image[15, 5, 0], 6.0)
    assert numpy.isclose(image[15, 15, 0], 10.0)
    mask = numpy.zeros((40, 40), bool)
    mask[15, 15] = True
    masked = generate_synthetic_image(mesh, camera, texture, mask=mask, background=2.0)
    assert masked[15, 15, 0] == 10.0 and numpy.sum(masked != 2.0) == 1
    assert numpy.allclose(generate_synthetic_image(mesh, camera, texture, mask=mask.ravel(), background=2.0), masked)
    assert numpy.allclose(generate_synthetic_image(mesh, camera, texture, margin=None),
                          generate_synthetic_image(mesh, camera, texture, margin=0.0))


def test_synthetic_errors():
    mesh = unit_square_mesh()
    texture = numpy.zeros((8, 8))
    camera3d = Camera(10, 10, extrinsic=NoExtrinsic(3))
    with pytest.raises(ValueError):
        generate_synthetic_image(mesh, camera3d, texture)  # Dimension mismatch
    with pytest.raises(ValueError):
        generate_synthetic_image(mesh, plane_camera(), texture, n_samples=0)
    with pytest.raises(ValueError):
        generate_synthetic_image(mesh, plane_camera(), texture, method="zbuffer")
    with pytest.raises(ValueError):
        generate_synthetic_image(mesh, plane_camera(), texture, margin=-1.0)
    with pytest.raises(TypeError):
        generate_synthetic_image(plane_camera(), mesh, texture)  # Swapped arguments
    no_uv = pysdic.Mesh(mesh.coordinates, mesh.elements, element_type="quadrangle_4")
    with pytest.raises(ValueError):
        generate_synthetic_image(no_uv, plane_camera(), texture)


@pytest.mark.skipif(not HAS_OPEN3D, reason="open3d is not installed")
def test_synthetic_3d_occlusion_and_raster_agree():
    # Two parallel plates seen from above (orthographic NoExtrinsic 3D): the upper one hides the lower one
    low = pysdic.create_3d_quadrangle_4_heightmap(x_bounds=(0, 1), y_bounds=(0, 1), n_x=2, n_y=2)
    high = pysdic.create_3d_quadrangle_4_heightmap(lambda x, y: 1.0, x_bounds=(0.25, 0.75), y_bounds=(0.25, 0.75),
                                                   n_x=2, n_y=2)
    mesh = pysdic.Mesh(numpy.vstack((low.coordinates, high.coordinates)),
                       numpy.vstack((low.elements, high.elements + 4)), element_type="quadrangle_4")
    mesh.uvmap = numpy.vstack((low.uvmap * 0.5, low.uvmap * 0.5 + 0.5))  # Two halves of the texture
    texture = numpy.zeros((10, 10))
    texture[:5, 5:] = 1.0  # Upper-right quarter (UV in [0.5, 1]^2) for the high plate
    camera = Camera(40, 40, extrinsic=NoExtrinsic(3), intrinsic=PinholeIntrinsic([20.0, 20.0, 5.0, 5.0]))
    # NoExtrinsic 3D: orthographic along z, both plates visible from z -> which one is first
    # depends on the direction of the rays; the plates do not overlap at the corners
    raycast = generate_synthetic_image(mesh, camera, texture, background=-1.0)
    raster = generate_synthetic_image(mesh, camera, texture, background=-1.0, method="raster")
    assert raycast.shape == (40, 40, 1)
    assert numpy.allclose(raycast[7, 7], raster[7, 7])  # Corner of the low plate only
    assert numpy.mean(numpy.abs(raycast - raster) > 1e-3) < 0.05


# =============================================================================
# get_lena_image
# =============================================================================


def test_lena():
    pytest.importorskip("cv2")
    image = pysdic.get_lena_image()
    assert image.shape == (474, 474)
    assert image.dtype == numpy.uint8