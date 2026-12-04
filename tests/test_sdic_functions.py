"""
Promises of the documentation of the SDIC functions of ``pysdic``: the setups (create_*_analysis),
the gray level corrections, compute_supported_vertices, check_same_problem and the residuals.

Written from the documentation only (black box).
"""

import types

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy  # noqa: E402
import pytest  # noqa: E402
import scipy.sparse  # noqa: E402

import pysdic  # noqa: E402
from pysdic import (  # noqa: E402
    BrownDistortion, Camera, Image, ImageProjectionResult, IntegrationPoints, NoExtrinsic, Pairing,
    PinholeIntrinsic, PlanarRigidExtrinsic,
)

SIZE = 40


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def mesh_2d():
    return pysdic.create_2d_quadrangle_4_rectangle(x_bounds=(0, 2), y_bounds=(0, 1), n_x=3, n_y=2)


def camera_2d(theta=0.0):
    return Camera(SIZE, SIZE, extrinsic=PlanarRigidExtrinsic([theta, 0.0, 0.0]),
                  intrinsic=PinholeIntrinsic([10.0, 10.0, 5.0, 5.0]))


def image(seed=0, shape=(SIZE, SIZE)):
    y, x = numpy.mgrid[0:shape[0], 0:shape[1]]
    data = 100 + 40 * numpy.sin(x / 3.0 + seed) * numpy.cos(y / 4.0)
    return Image(data)


# =============================================================================
# Setups
# =============================================================================


def test_multicamera_structure_and_shared_cameras():
    cameras = [camera_2d(), camera_2d(0.1), camera_2d(0.2)]
    images = [[image(10 * i + f) for f in range(4)] for i in range(3)]
    analysis = pysdic.create_multicamera_analysis(mesh_2d(), cameras, images, times=[0.0, 1.0, 2.5, 3.0])
    assert analysis.n_frames == 4
    assert all(analysis.n_views(f) == 3 for f in range(4))
    for f in range(4):
        for i in range(3):
            view = analysis.get_view(f, i)
            assert view.camera is cameras[i]
            assert view.image is images[i][f]
    assert not analysis.has_displacement(0)


def test_multicamera_mesh_not_copied_and_locked():
    mesh = mesh_2d()
    analysis = pysdic.create_multicamera_analysis(mesh, [camera_2d()], [[image()]])
    assert analysis.mesh is mesh
    with pytest.raises(RuntimeError):
        mesh.coordinates = mesh.coordinates + 1.0


@pytest.mark.parametrize("images", [
    [[image(), image()]],                               # 1 series for 2 cameras
    [[image(), image()], [image()]],                    # Different lengths
    [[image()], [image(shape=(SIZE, SIZE + 1))]],       # Wrong sensor size
])
def test_multicamera_errors(images):
    with pytest.raises(ValueError):
        pysdic.create_multicamera_analysis(mesh_2d(), [camera_2d(), camera_2d()], images)


def test_multicamera_type_and_times_errors():
    with pytest.raises(TypeError):
        pysdic.create_multicamera_analysis(mesh_2d(), [camera_2d()], [[numpy.zeros((SIZE, SIZE))]])
    with pytest.raises(ValueError):
        pysdic.create_multicamera_analysis(mesh_2d(), [camera_2d()], [[image(), image()]], times=[1.0, 1.0])


def test_bicamera():
    a, b = camera_2d(), camera_2d(0.1)
    analysis = pysdic.create_bicamera_analysis(mesh_2d(), a, b, [image(0), image(1)], [image(2), image(3)])
    assert analysis.n_frames == 2 and analysis.n_views(1) == 2
    assert analysis.get_view(1, 0).camera is a and analysis.get_view(1, 1).camera is b


def test_splitscreen_shares_the_image():
    images = [image(0), image(1), image(2)]
    cameras = [camera_2d(), camera_2d(0.1)]
    analysis = pysdic.create_splitscreen_analysis(mesh_2d(), cameras, images)
    assert analysis.n_frames == 3
    for f in range(3):
        assert analysis.get_view(f, 0).image is images[f] and analysis.get_view(f, 1).image is images[f]
        assert analysis.get_view(f, 1).camera is cameras[1]
    with pytest.raises(ValueError):
        pysdic.create_splitscreen_analysis(mesh_2d(), cameras, [image(shape=(SIZE + 2, SIZE))])


def test_cordin_shared_transformations():
    intrinsic = PinholeIntrinsic([10.0, 10.0, 5.0, 5.0])
    extrinsics = [PlanarRigidExtrinsic([0.0, 0.0, 0.0]), PlanarRigidExtrinsic([0.1, 0.0, 0.0])]
    distortions = [BrownDistortion([0.01 * f, 0, 0, 0, 0]) for f in range(3)]
    images = [image(f) for f in range(3)]
    analysis = pysdic.create_cordin_analysis(mesh_2d(), extrinsics, intrinsic, distortions, images)
    assert analysis.n_frames == 3 and analysis.n_views(0) == 2
    for f in range(3):
        for i in range(2):
            camera = analysis.get_view(f, i).camera
            assert camera.intrinsic is intrinsic
            assert camera.distortion is distortions[f]
            assert camera.extrinsic is extrinsics[i]
            assert analysis.get_view(f, i).image is images[f]
            assert (camera.sensor_height, camera.sensor_width) == (SIZE, SIZE)


def test_cordin_single_distortion_and_errors():
    intrinsic = PinholeIntrinsic([10.0, 10.0, 5.0, 5.0])
    extrinsics = [PlanarRigidExtrinsic([0.0, 0.0, 0.0])]
    shared = BrownDistortion([0.0, 0, 0, 0, 0])
    analysis = pysdic.create_cordin_analysis(mesh_2d(), extrinsics, intrinsic, shared, [image(0), image(1)])
    assert analysis.get_view(0, 0).camera.distortion is shared and analysis.get_view(1, 0).camera.distortion is shared
    with pytest.raises(ValueError):
        pysdic.create_cordin_analysis(mesh_2d(), extrinsics, intrinsic, [shared], [image(0), image(1)])
    with pytest.raises(ValueError):
        pysdic.create_cordin_analysis(mesh_2d(), extrinsics, intrinsic, shared, [image(0), image(shape=(SIZE, 30))])


# =============================================================================
# compute_supported_vertices
# =============================================================================


def test_supported_vertices():
    mesh = mesh_2d()  # Element 0: vertices 0, 1, 4, 3; element 1: 1, 2, 5, 4
    points = IntegrationPoints([[0.0, 0.0], [0.5, 0.5], [0.0, 0.0]], [1, 1, -1])
    vertices = pysdic.compute_supported_vertices(mesh, points)
    assert numpy.array_equal(vertices, sorted(mesh.elements[1]))
    assert pysdic.compute_supported_vertices(mesh, IntegrationPoints([[0.0, 0.0]], [-1])).size == 0
    all_points = IntegrationPoints.from_gauss_points(mesh.element_type, mesh.n_elements)
    assert numpy.array_equal(pysdic.compute_supported_vertices(mesh, all_points), numpy.arange(mesh.n_vertices))


# =============================================================================
# Gray level groups and corrections
# =============================================================================


def strip_mesh(n=4):
    return pysdic.create_2d_quadrangle_4_rectangle(x_bounds=(0, n), y_bounds=(0, 1), n_x=n + 1, n_y=2)


def test_groups_global_and_local():
    mesh = strip_mesh(4)
    points = IntegrationPoints.from_gauss_points(mesh.element_type, mesh.n_elements)
    glob = pysdic.compute_gray_level_groups(mesh, points)
    assert glob.n_groups == 1 and numpy.all(glob.point_groups == 0)
    local = pysdic.compute_gray_level_groups(mesh, points, neighborhood=0)
    assert local.n_groups == mesh.n_elements
    assert numpy.array_equal(local.point_groups, points.element_indices)
    neighbors = pysdic.compute_gray_level_groups(mesh, points, neighborhood=1)
    group_elements = scipy.sparse.csr_matrix(neighbors.group_elements)
    assert numpy.array_equal(group_elements[1].indices, [0, 1, 2])  # Strip: elements sharing a vertex


def test_groups_errors():
    mesh = strip_mesh(2)
    with pytest.raises(ValueError):
        pysdic.compute_gray_level_groups(mesh, IntegrationPoints([[0.0, 0.0]], [-1]))
    with pytest.raises((ValueError, IndexError)):
        pysdic.compute_gray_level_groups(mesh, IntegrationPoints([[0.0, 0.0]], [9]))
    with pytest.raises(ValueError):
        pysdic.compute_gray_level_groups(mesh, IntegrationPoints([[0.0, 0.0]], [0]), neighborhood=-1)


def results(n=12, C=1, seed=0, jac=True):
    rng = numpy.random.default_rng(seed)
    g1 = rng.normal(100, 10, (n, C))
    g2 = 3.0 * g1 + 7.0 + rng.normal(0, 0.1, (n, C))  # Affine change of the gray levels
    J1 = rng.normal(size=(n, C, 2)) if jac else None
    J2 = rng.normal(size=(n, C, 2)) if jac else None
    return ImageProjectionResult(g1, jacobian_dx=J1), ImageProjectionResult(g2, jacobian_dx=J2)


def global_groups(n=12):
    mesh = strip_mesh(2)
    points = IntegrationPoints(numpy.zeros((n, 2)), numpy.arange(n) % 2)
    return pysdic.compute_gray_level_groups(mesh, points)


def test_znssd_correction_formula():
    r1, r2 = results()
    c1, c2 = pysdic.znssd_correction(r1, r2, global_groups(), scale=255.0)
    for raw, corrected in ((r1, c1), (r2, c2)):
        g = raw.gray_levels
        m, s = g.mean(), g.std()
        assert numpy.allclose(corrected.gray_levels, 255.0 * (g - m) / s)
        assert numpy.allclose(corrected.jacobian_dx, 255.0 / s * raw.jacobian_dx)
    assert c1 is not r1 and numpy.allclose(r1.gray_levels, results()[0].gray_levels)  # New objects, inputs unchanged
    assert numpy.allclose(c1.gray_levels, c2.gray_levels, atol=0.1 * 255 / 10)  # Affine change removed


def test_matching_correction_formula():
    r1, r2 = results()
    c1, c2 = pysdic.matching_correction(r1, r2, global_groups(), scale=2.0)
    g1, g2 = r1.gray_levels, r2.gray_levels
    assert numpy.allclose(c1.gray_levels, 2.0 * g1)
    assert numpy.allclose(c2.gray_levels, 2.0 * ((g2 - g2.mean()) * g1.std() / g2.std() + g1.mean()))


@pytest.mark.parametrize("exact, approximate", [
    (pysdic.znssd_correction_exact, pysdic.znssd_correction),
    (pysdic.matching_correction_exact, pysdic.matching_correction),
])
def test_exact_corrections_values_and_derivative(exact, approximate):
    r1, r2 = results(n=8, C=1, jac=False)
    groups = global_groups(8)
    e1, e2, derivative = exact(r1, r2, groups, scale=1.5)
    a1, a2 = approximate(r1, r2, groups, scale=1.5)
    assert numpy.allclose(e1.gray_levels, a1.gray_levels) and numpy.allclose(e2.gray_levels, a2.gray_levels)
    assert e1.jacobian_dx is None and e1.jacobian_dp is None
    assert scipy.sparse.issparse(derivative) and derivative.shape == (16, 16)
    # Finite differences of the corrected gray levels with respect to the raw ones
    raw = numpy.concatenate((r1.gray_levels.ravel(order="F"), r2.gray_levels.ravel(order="F")))
    D = derivative.toarray()
    h = 1e-6
    for j in range(16):
        bumped = raw.copy()
        bumped[j] += h
        b1, b2 = approximate(ImageProjectionResult(bumped[:8, None]), ImageProjectionResult(bumped[8:, None]), groups,
                             scale=1.5)
        fd = (numpy.concatenate((b1.gray_levels.ravel(), b2.gray_levels.ravel()))
              - numpy.concatenate((a1.gray_levels.ravel(), a2.gray_levels.ravel()))) / h
        assert numpy.allclose(D[:, j], fd, atol=1e-4)


def test_znssd_exact_is_block_diagonal():
    r1, r2 = results(n=6, jac=False)
    _, _, derivative = pysdic.znssd_correction_exact(r1, r2, global_groups(6))
    D = derivative.toarray()
    assert numpy.all(D[:6, 6:] == 0) and numpy.all(D[6:, :6] == 0)


def test_corrections_bad_scale():
    r1, r2 = results()
    for function in (pysdic.znssd_correction, pysdic.matching_correction):
        with pytest.raises(ValueError):
            function(r1, r2, global_groups(), scale=0.0)


# =============================================================================
# check_same_problem
# =============================================================================


def fake(analysis, unknowns):
    return types.SimpleNamespace(analysis=analysis, unknowns=unknowns)


def make_analysis():
    return pysdic.create_bicamera_analysis(mesh_2d(), camera_2d(), camera_2d(0.1), [image(0)], [image(1)])


def make_unknowns(analysis):
    # SDICUnknowns(optimized_frames, optimized_transformations): a description, independent of the analysis
    return pysdic.SDICUnknowns([0], [])


def test_check_same_problem():
    analysis = make_analysis()
    unknowns = make_unknowns(analysis)
    pysdic.check_same_problem([fake(analysis, unknowns), fake(analysis, unknowns)])
    with pytest.raises(ValueError):
        pysdic.check_same_problem([fake(analysis, unknowns), fake(make_analysis(), unknowns)])
    with pytest.raises(ValueError):
        pysdic.check_same_problem([fake(analysis, unknowns), fake(analysis, make_unknowns(analysis))])
    with pytest.raises(ValueError):
        pysdic.check_same_problem([])
    with pytest.raises(TypeError):
        pysdic.check_same_problem(fake(analysis, unknowns))
    with pytest.raises(TypeError):
        pysdic.check_same_problem([object()])
    with pytest.raises(TypeError):
        pysdic.check_same_problem([fake("analysis", unknowns)])


# =============================================================================
# Residuals
# =============================================================================


def residual_analysis(shift_pixels=0.0):
    # The same smooth image in both views, the second one translated: the residual is zero with the right displacement
    mesh = mesh_2d()
    data = numpy.fromfunction(lambda y, x: 100 + 40 * numpy.sin(x / 3.0) * numpy.cos(y / 4.0), (SIZE, SIZE))
    shifted = numpy.fromfunction(lambda y, x: 100 + 40 * numpy.sin((x - shift_pixels) / 3.0) * numpy.cos(y / 4.0),
                                 (SIZE, SIZE))
    camera = camera_2d()
    analysis = pysdic.create_multicamera_analysis(mesh, [camera], [[Image(data), Image(shifted)]])
    return analysis


def test_residuals_zero_for_the_right_displacement():
    analysis = residual_analysis(shift_pixels=5.0)
    analysis.set_zero_displacement(0)
    displacement = numpy.tile([0.5, 0.0], (analysis.mesh.n_vertices, 1))  # 0.5 world = 5 pixels
    analysis.set_displacement(1, displacement)
    points = IntegrationPoints.from_grid(analysis.mesh.element_type, analysis.mesh.n_elements, 3)
    pairing = Pairing.temporal(0, 1, 0) if _temporal_signature_is_view_first() else Pairing.temporal(0, 0, 1)
    residuals = pysdic.compute_residuals(analysis, pairing, points)
    assert isinstance(residuals, pysdic.PairingResiduals)
    assert residuals.residuals.shape == (points.n_points, 1)
    assert numpy.allclose(residuals.residuals, residuals.gray_levels_2 - residuals.gray_levels_1)
    assert numpy.nanmax(numpy.abs(residuals.residuals)) < 0.5
    assert residuals.gl_correction is None
    corrected = pysdic.compute_residuals(analysis, pairing, points, gl_correction={"mode": "ZNSSD"})
    assert corrected.gl_correction is not None and corrected.gl_correction["mode"] == "ZNSSD"


def _temporal_signature_is_view_first():
    import inspect
    names = list(inspect.signature(Pairing.temporal).parameters)
    return names[0].startswith("view")


def test_residuals_errors():
    analysis = residual_analysis()
    analysis.set_zero_displacement(0)
    points = IntegrationPoints.from_grid(analysis.mesh.element_type, analysis.mesh.n_elements, 2)
    pairing = Pairing.temporal(0, 1, 0) if _temporal_signature_is_view_first() else Pairing.temporal(0, 0, 1)
    with pytest.raises(ValueError):
        pysdic.compute_residuals(analysis, pairing, points)  # Displacement of the frame 1 not set
    analysis.set_zero_displacement(1)
    with pytest.raises(ValueError):
        pysdic.compute_residuals(analysis, pairing, IntegrationPoints([[0.0, 0.0]], [-1]))
    with pytest.raises(ValueError):
        pysdic.compute_residuals(analysis, pairing, points, gl_correction={"mode": "NCC"})


def test_pixel_residual_maps_and_display():
    analysis = residual_analysis()
    analysis.set_zero_displacement(0)
    analysis.set_zero_displacement(1)
    points = IntegrationPoints.from_grid(analysis.mesh.element_type, analysis.mesh.n_elements, 2)
    pairing = Pairing.temporal(0, 1, 0) if _temporal_signature_is_view_first() else Pairing.temporal(0, 0, 1)
    residuals = pysdic.compute_residuals(analysis, pairing, points)
    map_1, map_2 = pysdic.compute_pixel_residual_maps(analysis, residuals)
    assert map_1.shape == (SIZE, SIZE) and map_2.shape == (SIZE, SIZE)
    assert numpy.isnan(map_1[0, 0])  # No point projected there
    assert numpy.isfinite(map_1).sum() <= points.n_points
    filled, _ = pysdic.compute_pixel_residual_maps(analysis, residuals, fill_radius=3.0)
    assert numpy.isfinite(filled).sum() >= numpy.isfinite(map_1).sum()
    figure = pysdic.display_residual_maps(analysis, residuals, show=False)
    assert isinstance(figure, matplotlib.figure.Figure)