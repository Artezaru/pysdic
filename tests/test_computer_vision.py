"""
Promises of the documentation of the computer vision functions of ``pysdic``: compose_projection,
project_points, distort_points, undistort_points, compute_rays, intersect_rays, distort_image,
undistort_image, compute_optical_flow and the display functions (smoke tests).

Written from the documentation only (black box).
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy  # noqa: E402
import pytest  # noqa: E402

import pysdic  # noqa: E402
from pysdic import (  # noqa: E402
    BrownDistortion, NoExtrinsic, PerspectiveExtrinsic, PinholeIntrinsic, Rays, compose_projection, compute_rays,
    distort_points, intersect_rays, project_points, undistort_points,
)

K = [[1000.0, 0.0, 320.0], [0.0, 1000.0, 240.0], [0.0, 0.0, 1.0]]


@pytest.fixture(autouse=True)
def no_show(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    yield
    plt.close("all")


def setup():
    intrinsic = PinholeIntrinsic.from_matrix(K)
    distortion = BrownDistortion([0.1, -0.05, 0.001, 0.002, 0.01])
    extrinsic = PerspectiveExtrinsic.from_rt(rvec=[0.1, 0.2, 0.3], tvec=[0.0, 0.0, 5.0])
    return intrinsic, distortion, extrinsic


def world_points(n=20, seed=0):
    return numpy.random.default_rng(seed).uniform(-0.5, 0.5, (n, 3))


# =============================================================================
# compose_projection / project_points
# =============================================================================


def test_compose_projection_parameters_concatenated_and_shared():
    intrinsic, distortion, extrinsic = setup()
    T = compose_projection(intrinsic, distortion, extrinsic)
    assert isinstance(T, pysdic.ComposedTransformation)
    expected = numpy.concatenate((extrinsic.parameters, distortion.parameters, intrinsic.parameters))
    assert numpy.allclose(T.parameters, expected)
    new = T.parameters.copy()
    new[-1] += 1.0  # Last intrinsic parameter
    T.parameters = new
    assert numpy.isclose(intrinsic.parameters[-1], expected[-1] + 1.0)  # Not copied


def test_compose_projection_defaults_world_dim():
    T2 = compose_projection(None, None, None, world_dim=2)
    assert numpy.allclose(T2.apply(numpy.array([[1.0, 2.0]])).x, [[1.0, 2.0]])
    T3 = compose_projection(None, None, None)
    assert numpy.allclose(T3.apply(numpy.array([[1.0, 2.0, 7.0]])).x, [[1.0, 2.0]])


def test_project_points_pinhole_formula():
    intrinsic = PinholeIntrinsic.from_matrix(K)
    extrinsic = PerspectiveExtrinsic.from_rt(rvec=[0.0, 0.0, 0.0], tvec=[0.0, 0.0, 5.0])
    X = numpy.array([[0.5, -0.25, 0.0], [0.0, 0.0, 5.0]])
    x = project_points(X, intrinsic, None, extrinsic).image_points
    Z = X[:, 2] + 5.0
    assert numpy.allclose(x, numpy.column_stack((1000 * X[:, 0] / Z + 320, 1000 * X[:, 1] / Z + 240)))


def test_project_points_composition_and_batch_shape():
    intrinsic, distortion, extrinsic = setup()
    X = world_points(12).reshape(3, 4, 3)
    result = project_points(X, intrinsic, distortion, extrinsic)
    assert result.x.shape == (3, 4, 2) and numpy.array_equal(result.x, result.image_points)
    step = intrinsic.apply(distortion.apply(extrinsic.apply(X).x).x).x
    assert numpy.allclose(result.x, step)
    assert numpy.allclose(result.x, compose_projection(intrinsic, distortion, extrinsic).apply(X).x)


def test_project_points_jacobians_match_finite_differences():
    intrinsic, distortion, extrinsic = setup()
    X = world_points(5)
    result = project_points(X, intrinsic, distortion, extrinsic, dx=True, dp=True)
    Ne, Nd, Ni = len(extrinsic.parameters), len(distortion.parameters), len(intrinsic.parameters)
    assert result.jacobian_dx.shape == (5, 2, 3)
    assert result.jacobian_dp.shape == (5, 2, Ne + Nd + Ni)
    assert numpy.allclose(result.jacobian_dextrinsic, result.jacobian_dp[..., :Ne])
    assert numpy.allclose(result.jacobian_ddistortion, result.jacobian_dp[..., Ne:Ne + Nd])
    assert numpy.allclose(result.jacobian_dintrinsic, result.jacobian_dp[..., Ne + Nd:])
    h = 1e-6
    for k in range(3):
        step = numpy.zeros(3)
        step[k] = h
        fd = (project_points(X + step, intrinsic, distortion, extrinsic).x
              - project_points(X - step, intrinsic, distortion, extrinsic).x) / (2 * h)
        assert numpy.allclose(result.jacobian_dx[..., k], fd, rtol=1e-5, atol=1e-4)
    T = compose_projection(intrinsic, distortion, extrinsic)
    p0 = T.parameters.copy()
    for k in range(len(p0)):
        dp = numpy.zeros_like(p0)
        dp[k] = h
        T.parameters = p0 + dp
        a = project_points(X, intrinsic, distortion, extrinsic).x
        T.parameters = p0 - dp
        b = project_points(X, intrinsic, distortion, extrinsic).x
        assert numpy.allclose(result.jacobian_dp[..., k], (a - b) / (2 * h), rtol=1e-4, atol=1e-3)
    T.parameters = p0


def test_project_points_bypass_dp():
    intrinsic, distortion, extrinsic = setup()
    full = project_points(world_points(3), intrinsic, distortion, extrinsic, dp=True)
    partial = project_points(world_points(3), intrinsic, distortion, extrinsic, dp=True, bypass_dp=(False, True, True))
    assert numpy.allclose(partial.jacobian_dextrinsic, full.jacobian_dextrinsic)
    assert numpy.all(numpy.isnan(partial.jacobian_ddistortion)) and numpy.all(numpy.isnan(partial.jacobian_dintrinsic))


def test_project_points_planar_default_extrinsic():
    result = project_points(numpy.array([[1.0, 2.0]]), PinholeIntrinsic([10.0, 20.0, 1.0, 2.0]), None, None)
    assert numpy.allclose(result.x, [[11.0, 42.0]])


# =============================================================================
# distort_points / undistort_points
# =============================================================================


def doc_image_points():
    return numpy.array([[320.0, 240.0], [420.0, 440.0], [520.0, 540.0]])


def test_undistort_doc_example_and_roundtrip():
    intrinsic, distortion, _ = setup()
    normalized = undistort_points(doc_image_points(), intrinsic, distortion).x
    assert normalized.shape == (3, 2)
    # Back: distortion then intrinsic gives the image points
    back = intrinsic.apply(distortion.apply(normalized).x).x
    assert numpy.allclose(back, doc_image_points(), atol=1e-6)
    # Principal point -> (0, 0)
    assert numpy.allclose(normalized[0], 0.0, atol=1e-12)


def test_undistort_with_P_intrinsic_is_in_image_coordinates():
    intrinsic, distortion, _ = setup()
    normalized = undistort_points(doc_image_points(), intrinsic, distortion).x
    undistorted = undistort_points(doc_image_points(), intrinsic, distortion, P=intrinsic).x
    assert numpy.allclose(undistorted, intrinsic.apply(normalized).x)


def test_distort_is_the_inverse_of_undistort():
    intrinsic, distortion, _ = setup()
    undistorted = undistort_points(doc_image_points(), intrinsic, distortion, P=intrinsic).x
    distorted = distort_points(undistorted, intrinsic, distortion, P=intrinsic).x
    assert numpy.allclose(distorted, doc_image_points(), atol=1e-6)


def test_distort_points_formula():
    intrinsic, distortion, _ = setup()
    x = distort_points(doc_image_points(), intrinsic, distortion).x
    assert numpy.allclose(x, distortion.apply(intrinsic.invert(doc_image_points()).x).x)


def test_undistort_identity_without_transformations():
    points = numpy.random.default_rng(0).random((4, 2))
    assert numpy.allclose(undistort_points(points, None, None).x, points)
    assert numpy.allclose(distort_points(points, None, None).x, points)


def test_undistort_rectification_with_3d_R():
    intrinsic, distortion, _ = setup()
    R = PerspectiveExtrinsic.from_rt(rvec=[0.0, 0.0, 0.0], tvec=[0.0, 0.0, 0.0])  # Identity rotation
    a = undistort_points(doc_image_points(), intrinsic, distortion).x
    b = undistort_points(doc_image_points(), intrinsic, distortion, R=R).x  # Lifted to (x, y, 1)
    assert numpy.allclose(a, b)


def test_undistort_jacobian_dx():
    intrinsic, distortion, _ = setup()
    points = doc_image_points()
    result = undistort_points(points, intrinsic, distortion, dx=True)
    assert result.jacobian_dx.shape == (3, 2, 2)
    h = 1e-4
    for k in range(2):
        step = numpy.zeros(2)
        step[k] = h
        fd = (undistort_points(points + step, intrinsic, distortion).x
              - undistort_points(points - step, intrinsic, distortion).x) / (2 * h)
        assert numpy.allclose(result.jacobian_dx[..., k], fd, rtol=1e-4, atol=1e-8)


def test_undistort_same_transformation_twice_blocks():
    intrinsic, distortion, _ = setup()
    result = undistort_points(doc_image_points(), intrinsic, distortion, P=intrinsic, dp=True)
    Ni, Nd = len(intrinsic.parameters), len(distortion.parameters)
    assert result.jacobian_dp.shape == (3, 2, Ni + Nd + Ni)


# =============================================================================
# compute_rays / intersect_rays
# =============================================================================


def test_compute_rays_doc_example_shapes_and_unit():
    height, width = 48, 64
    intrinsic = PinholeIntrinsic.from_matrix([[1000.0, 0.0, width / 2], [0.0, 1000.0, height / 2], [0.0, 0.0, 1.0]])
    distortion = BrownDistortion([0.1, -0.05, 0.0, 0.0, 0.0])
    extrinsic = PerspectiveExtrinsic.from_rt(rvec=[0.1, 0.2, 0.3], tvec=[0.0, 0.0, 5.0])
    y, x = numpy.indices((height, width))
    rays = compute_rays(numpy.stack((x, y), axis=-1), intrinsic, distortion, extrinsic)
    assert isinstance(rays, Rays)
    assert rays.origins.shape == (height, width, 3) and rays.directions.shape == (height, width, 3)
    assert numpy.allclose(numpy.linalg.norm(rays.directions, axis=-1), 1.0)


def test_compute_rays_pass_through_the_projected_points():
    intrinsic, distortion, extrinsic = setup()
    X = world_points(10)
    image_points = project_points(X, intrinsic, distortion, extrinsic).x
    rays = compute_rays(image_points, intrinsic, distortion, extrinsic)
    v = X - rays.origins
    t = numpy.einsum("ij,ij->i", v, rays.directions)
    assert numpy.all(t > 0)  # In front of the origin (half-line)
    assert numpy.allclose(numpy.linalg.norm(v - t[:, None] * rays.directions, axis=1), 0.0, atol=1e-6)
    # All the origins are the center of the camera
    assert numpy.allclose(rays.origins, rays.origins[0])


def test_compute_rays_default_extrinsic_parallel_to_z():
    rays = compute_rays(numpy.array([[1.0, 2.0], [3.0, 4.0]]), None, None, None)
    assert numpy.allclose(numpy.abs(rays.directions), [0, 0, 1])
    assert numpy.allclose(rays.origins[:, :2], [[1.0, 2.0], [3.0, 4.0]])


def test_intersect_rays_triangulation():
    intrinsic, distortion, extrinsic0 = setup()
    extrinsic1 = PerspectiveExtrinsic.from_rt(rvec=[0.0, -0.3, 0.0], tvec=[1.0, 0.0, 5.0])
    X = world_points(15)
    rays = [compute_rays(project_points(X, intrinsic, distortion, e).x, intrinsic, distortion, e)
            for e in (extrinsic0, extrinsic1)]
    assert numpy.allclose(intersect_rays(rays), X, atol=1e-6)


def test_intersect_rays_two_skew_rays_middle_of_common_perpendicular():
    a = Rays(numpy.array([[0, 0, 0, 1, 0, 0.0]]))
    b = Rays(numpy.array([[0, 1, 1, 0, 1, 0.0]]))  # Along y at z = 1
    assert numpy.allclose(intersect_rays([a, b]), [[0, 0, 0.5]])


def test_intersect_rays_parallel_or_nan_is_nan_and_batch():
    parallel = intersect_rays([Rays(numpy.array([[0, 0, 0, 1, 0, 0.0]])), Rays(numpy.array([[0, 1, 0, 1, 0, 0.0]]))])
    assert numpy.all(numpy.isnan(parallel))
    rays = numpy.zeros((2, 3, 6))
    rays[..., 3:] = [1, 0, 0]
    rays2 = rays.copy()
    rays2[..., 3:] = [0, 1, 0]
    rays2[..., :3] = [0, 0, 1]
    rays2[1, 2, 0] = numpy.nan
    out = intersect_rays([Rays(rays), Rays(rays2)])
    assert out.shape == (2, 3, 3)
    assert numpy.all(numpy.isnan(out[1, 2])) and numpy.allclose(out[0, 0], [0, 0, 0.5])


def test_intersect_rays_needs_two():
    with pytest.raises(ValueError):
        intersect_rays([Rays(numpy.array([[0, 0, 0, 1, 0, 0.0]]))])


def test_rays_read_only():
    rays = Rays(numpy.array([[0, 0, 0, 1, 0, 0.0]]))
    with pytest.raises((ValueError, AttributeError, TypeError)):
        rays.origins[0, 0] = 5.0


# =============================================================================
# distort_image / undistort_image
# =============================================================================


def smooth_image(h=40, w=50):
    y, x = numpy.mgrid[0:h, 0:w]
    return (100 + 50 * numpy.sin(x / 6.0) * numpy.cos(y / 7.0)).astype(numpy.float64)


@pytest.mark.parametrize("interpolation", ["linear", "nearest", "cubic", "lanczos4", "spline3"])
def test_undistort_image_identity_without_distortion(interpolation):
    pytest.importorskip("cv2")
    src = smooth_image()
    out = pysdic.undistort_image(src, None, None, interpolation)
    assert out.shape == src.shape
    assert numpy.allclose(out, src, atol=1e-6)


def test_undistort_image_dtypes():
    pytest.importorskip("cv2")
    src = smooth_image().astype(numpy.uint8)
    assert pysdic.undistort_image(src, None, None, "linear").dtype == numpy.uint8
    assert pysdic.undistort_image(src, None, None, "spline3").dtype == numpy.float64


def test_distort_then_undistort_image_close_to_source():
    pytest.importorskip("cv2")
    intrinsic = PinholeIntrinsic([200.0, 200.0, 24.5, 19.5])
    distortion = BrownDistortion([0.05, 0.0, 0.0, 0.0, 0.0])
    src = smooth_image()
    # "spline3": the cv2 interpolations round the positions to 1/32 pixel (see the doc), which would
    # erase the small shifts of this distortion (< 0.01 pixel in the center)
    distorted = pysdic.distort_image(src, intrinsic, distortion, interpolation="spline3")
    back = pysdic.undistort_image(distorted, intrinsic, distortion, interpolation="spline3")
    center = (slice(8, 32), slice(8, 42))
    assert numpy.abs(back[center] - src[center]).max() < 2.0
    assert numpy.abs(distorted[center] - src[center]).max() > 0.01  # Really distorted


def test_distort_image_methods_agree_and_color():
    pytest.importorskip("cv2")
    intrinsic = PinholeIntrinsic([200.0, 200.0, 24.5, 19.5])
    distortion = BrownDistortion([0.05, 0.0, 0.0, 0.0, 0.0])
    src = numpy.stack([smooth_image()] * 3, axis=-1)
    a = pysdic.distort_image(src, intrinsic, distortion, method="undistort")
    b = pysdic.distort_image(src, intrinsic, distortion, method="distort")
    assert a.shape == src.shape and b.shape == src.shape and b.dtype == numpy.float64
    center = (slice(8, 32), slice(8, 42))
    assert numpy.abs(a[center] - b[center]).max() < 2.0


def test_image_distortion_errors():
    pytest.importorskip("cv2")
    with pytest.raises(ValueError):
        pysdic.undistort_image(smooth_image(), None, None, "bicubic")
    with pytest.raises(ValueError):
        pysdic.distort_image(smooth_image(), None, None, method="warp")
    with pytest.raises(ValueError):
        pysdic.distort_image(smooth_image(), None, None, method="distort", interpolation="cubic")


# =============================================================================
# Optical flow
# =============================================================================


def test_optical_flow_doc_example():
    pytest.importorskip("cv2")
    image1 = pysdic.get_lena_image()
    image2 = numpy.roll(numpy.roll(image1, 5, axis=1), 3, axis=0)
    flow_x, flow_y = pysdic.compute_optical_flow(image1, image2)
    assert flow_x.shape == image1.shape and flow_y.shape == image1.shape
    assert numpy.isclose(flow_x[100:300, 100:300], 5, atol=0.5).all()
    assert numpy.isclose(flow_y[100:300, 100:300], 3, atol=0.5).all()
    config = pysdic.DisflowConfig(patch_size=20, patch_stride=5)
    fx, fy = pysdic.compute_optical_flow(image1, image2, disflow_config=config)
    assert numpy.isclose(numpy.median(fx[100:300, 100:300]), 5, atol=0.5)


def test_optical_flow_region_and_channel():
    pytest.importorskip("cv2")
    image1 = pysdic.get_lena_image()
    image2 = numpy.roll(image1, 4, axis=1)
    region = (100, 120, 200, 150)  # (x, y, width, height)
    fx, fy = pysdic.compute_optical_flow(image1, image2, region=region)
    inside = (slice(120, 270), slice(100, 300))
    outside = numpy.ones(image1.shape, bool)
    outside[inside] = False
    assert numpy.all(numpy.isnan(fx[outside])) and numpy.all(numpy.isnan(fy[outside]))
    assert numpy.isclose(numpy.median(fx[inside]), 4, atol=0.5)
    color1 = numpy.stack((numpy.zeros_like(image1), image1), axis=-1)
    color2 = numpy.stack((numpy.zeros_like(image2), image2), axis=-1)
    fx, _ = pysdic.compute_optical_flow(color1, color2, channel=1)
    assert numpy.isclose(numpy.median(fx[100:300, 100:300]), 4, atol=0.5)


def test_optical_flow_estimate():
    pytest.importorskip("cv2")
    image1 = pysdic.get_lena_image()
    image2 = numpy.roll(image1, 6, axis=1)
    fx, fy = pysdic.compute_optical_flow(image1, image2, estimate_flow_x=numpy.full(image1.shape, 6.0),
                                         estimate_flow_y=numpy.zeros(image1.shape))
    assert numpy.isclose(numpy.median(fx[100:300, 100:300]), 6, atol=0.5)


# =============================================================================
# Displays (smoke tests)
# =============================================================================


def test_display_distortion_field_returns_axes():
    intrinsic = PinholeIntrinsic([200.0, 200.0, 24.5, 19.5])
    distortion = BrownDistortion([0.05, 0.0, 0.0, 0.0, 0.0])
    ax = pysdic.display_distortion_field(distortion, (40, 50), intrinsic, show=False)
    assert isinstance(ax, matplotlib.axes.Axes)
    axes = pysdic.display_distortion_field(distortion, (40, 50), intrinsic, axis=["x", "y"], show=False)
    assert isinstance(axes, tuple) and len(axes) == 2


def test_display_distortion_field_errors():
    distortion = BrownDistortion([0.05, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        pysdic.display_distortion_field(distortion, (40, 50), None, axis=["x", "x"], show=False)
    with pytest.raises(ValueError):
        pysdic.display_distortion_field(distortion, (40, 50), None, mask=numpy.ones((3, 3), bool), show=False)
    with pytest.raises(TypeError):
        pysdic.display_distortion_field(distortion, (40, 50), None, mask=numpy.ones((40, 50)), show=False)


def test_display_optical_flow_smoke():
    image = (smooth_image()).astype(numpy.uint8)
    flow = numpy.ones(image.shape)
    assert pysdic.display_optical_flow(image, flow, flow) is None
    assert pysdic.display_optical_flow_quiver(image, image, flow, flow, step=5) is None