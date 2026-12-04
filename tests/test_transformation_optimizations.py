"""
Promises of the documentation of the optimization of transformations of ``pysdic``: parameters
(build_transformation_term, build_chains_transformation_term, optimize_*_parameters) and input
points (build_*_input_points_term, optimize_*_input_points).

Written from the documentation only (black box). Requires ``pysolvegn``.
"""

import numpy
import pytest

import pysdic
from pysdic import BrownDistortion, PerspectiveExtrinsic, PinholeIntrinsic, project_points

pysolvegn = pytest.importorskip("pysolvegn")
if not hasattr(getattr(pysolvegn, "Term", None), "from_rJ"):
    pytest.skip("pysolvegn is not the real package", allow_module_level=True)


def target(n=30, seed=0):
    rng = numpy.random.default_rng(seed)
    return numpy.column_stack((rng.uniform(-0.5, 0.5, (n, 2)), rng.uniform(-0.1, 0.1, n)))


def true_camera():
    intrinsic = PinholeIntrinsic([1000.0, 1000.0, 320.0, 240.0])
    distortion = BrownDistortion([0.05, -0.01, 0.0, 0.0, 0.0])
    extrinsics = [PerspectiveExtrinsic.from_rt(rvec=[0.1, 0.2, 0.0], tvec=[0.0, 0.0, 5.0]),
                  PerspectiveExtrinsic.from_rt(rvec=[-0.2, 0.1, 0.1], tvec=[0.3, 0.0, 6.0])]
    return intrinsic, distortion, extrinsics


# =============================================================================
# Parameters of a single transformation
# =============================================================================


def test_optimize_single_transformation_recovers_parameters_and_does_not_modify():
    intrinsic = PinholeIntrinsic([1000.0, 900.0, 320.0, 240.0])
    X = numpy.random.default_rng(1).uniform(-0.3, 0.3, (40, 2))
    Y = intrinsic.apply(X).x
    start = PinholeIntrinsic([800.0, 800.0, 300.0, 200.0])
    before = start.parameters.copy()
    p, result = pysdic.optimize_transformation_parameters(start, X, Y, max_iteration=50, xtol=1e-12)
    assert numpy.allclose(p, intrinsic.parameters, rtol=1e-8)
    assert numpy.array_equal(start.parameters, before)  # Not modified


def test_build_transformation_term_p0():
    start = PinholeIntrinsic([800.0, 800.0, 300.0, 200.0])
    X = numpy.zeros((3, 2))
    _, p0 = pysdic.build_transformation_term(start, X, X)
    assert numpy.allclose(p0, start.parameters) and p0.shape == (4,)
    _, p0 = pysdic.build_transformation_term(start, X, X, parameters=[1.0, 2.0, 3.0, 4.0])
    assert numpy.allclose(p0, [1.0, 2.0, 3.0, 4.0])


@pytest.mark.parametrize("mode, sparse", [("rJ", False), ("rJ", True), ("gH", False), ("gH", True)])
def test_modes_and_sparse_give_the_same_solution(mode, sparse):
    intrinsic = PinholeIntrinsic([1000.0, 900.0, 320.0, 240.0])
    X = numpy.random.default_rng(1).uniform(-0.3, 0.3, (20, 2))
    p, _ = pysdic.optimize_transformation_parameters(PinholeIntrinsic([800.0, 800.0, 300.0, 200.0]), X,
                                                     intrinsic.apply(X).x, mode=mode, sparse=sparse,
                                                     max_iteration=50, xtol=1e-12)
    assert numpy.allclose(p, intrinsic.parameters, rtol=1e-8)


def test_gH_rejects_robust_loss():
    X = numpy.zeros((3, 2))
    with pytest.raises(ValueError):
        pysdic.build_transformation_term(PinholeIntrinsic([1.0, 1.0, 0.0, 0.0]), X, X, mode="gH", loss="soft_l1")


@pytest.mark.parametrize("kwargs", [{"weight": 0.0}, {"weight": -1.0}, {"mode": "JJ"}])
def test_term_bad_arguments(kwargs):
    X = numpy.zeros((3, 2))
    with pytest.raises(ValueError):
        pysdic.build_transformation_term(PinholeIntrinsic([1.0, 1.0, 0.0, 0.0]), X, X, **kwargs)


def test_robust_loss_resists_outliers():
    intrinsic = PinholeIntrinsic([1000.0, 900.0, 320.0, 240.0])
    X = numpy.random.default_rng(2).uniform(-0.3, 0.3, (60, 2))
    Y = intrinsic.apply(X).x
    Y[:5] += 200.0  # Outliers
    # Negative focal lengths allowed: the trial steps of the linear loss (pulled by the outliers) may
    # cross 0, which a default PinholeIntrinsic rejects (see the note of build_chains_transformation_term)
    start = PinholeIntrinsic([950.0, 950.0, 310.0, 230.0], allow_negative_focal=True)
    p_linear, _ = pysdic.optimize_transformation_parameters(start, X, Y, max_iteration=50)
    p_robust, _ = pysdic.optimize_transformation_parameters(start, X, Y, loss="soft_l1", loss_scale=1.0,
                                                            max_iteration=100)
    error_linear = numpy.abs(p_linear - intrinsic.parameters).max()
    error_robust = numpy.abs(p_robust - intrinsic.parameters).max()
    assert error_robust < 0.1 * error_linear


def test_filter_nans_warns():
    X = numpy.random.default_rng(2).uniform(-0.3, 0.3, (10, 2))
    Y = X.copy()
    Y[0] = numpy.nan
    term, p0 = pysdic.build_transformation_term(PinholeIntrinsic([1.0, 1.0, 0.0, 0.0]), X, Y, filter_nans=True)
    with pytest.warns(RuntimeWarning):
        pysolvegn.solve(term, p0, max_iteration=2)


# =============================================================================
# Chains of transformations
# =============================================================================


def test_chains_calibration_and_seq_optimize():
    intrinsic, distortion, (e0, e1) = true_camera()
    worlds = [target(seed=0), target(seed=1)]
    images = [project_points(w, intrinsic, distortion, e).x for w, e in zip(worlds, (e0, e1))]
    # Known camera: only the extrinsics, from a perturbed start
    s0 = PerspectiveExtrinsic(e0.parameters + [0.02, -0.01, 0.01, 0.05, 0.0, 0.1])
    s1 = PerspectiveExtrinsic(e1.parameters + [-0.01, 0.02, 0.0, 0.0, 0.05, -0.1])
    seq = [s0, s1, distortion, intrinsic]
    term, p0 = pysdic.build_chains_transformation_term(seq, [(0, 2, 3), (1, 2, 3)], worlds, images,
                                                       seq_optimize=[True, True, False, False])
    assert p0.shape == (12,)  # Only the parameters of the optimized transformations
    params, result = pysdic.optimize_chains_transformation_parameters(
        seq, [(0, 2, 3), (1, 2, 3)], worlds, images, seq_optimize=[True, True, False, False],
        max_iteration=50, xtol=1e-12,
    )
    assert len(params) == 4
    assert numpy.allclose(params[0], e0.parameters, atol=1e-7)
    assert numpy.allclose(params[1], e1.parameters, atol=1e-7)
    assert numpy.allclose(params[2], distortion.parameters) and params[2] is not distortion.parameters
    assert numpy.allclose(params[3], intrinsic.parameters)
    assert numpy.allclose(s0.parameters, e0.parameters + [0.02, -0.01, 0.01, 0.05, 0.0, 0.1])  # Not modified


@pytest.mark.parametrize("chains", [[(0, 0)], [()], [(5,)]])
def test_chains_invalid_chains(chains):
    intrinsic = PinholeIntrinsic([1.0, 1.0, 0.0, 0.0])
    X = numpy.zeros((3, 2))
    with pytest.raises((ValueError, IndexError)):
        pysdic.build_chains_transformation_term([intrinsic], chains, [X], [X])


def test_chains_transformation_given_twice_rejected():
    intrinsic = PinholeIntrinsic([1.0, 1.0, 0.0, 0.0])
    X = numpy.zeros((3, 2))
    with pytest.raises(ValueError):
        pysdic.build_chains_transformation_term([intrinsic, intrinsic], [(0,), (1,)], [X, X], [X, X])


def test_chains_chain_without_optimized_transformation_rejected():
    a, b = PinholeIntrinsic([1.0, 1.0, 0.0, 0.0]), PinholeIntrinsic([2.0, 2.0, 0.0, 0.0])
    X = numpy.zeros((3, 2))
    with pytest.raises(ValueError):
        pysdic.build_chains_transformation_term([a, b], [(0,), (1,)], [X, X], [X, X], seq_optimize=[True, False])


def test_chains_parametrization_kwarg_not_supported():
    a = PinholeIntrinsic([1.0, 1.0, 0.0, 0.0])
    X = numpy.zeros((3, 2))
    with pytest.raises((TypeError, ValueError)):
        pysdic.optimize_chains_transformation_parameters([a], [(0,)], [X], [X], parametrization=object())


# =============================================================================
# Input points
# =============================================================================


def test_optimize_input_points_inverts_distortion():
    distortion = BrownDistortion([0.1, -0.05, 0.001, 0.002, 0.01])
    normalized = numpy.random.default_rng(3).uniform(-0.4, 0.4, (5, 7, 2))
    distorted = distortion.apply(normalized).x
    points, result = pysdic.optimize_transformation_input_points(distortion, distorted, guess=distorted,
                                                                 max_iteration=30, ptol=1e-14)
    assert points.shape == (5, 7, 2)
    assert numpy.allclose(points, normalized, atol=1e-10)


def test_build_input_points_term_p0_flattened():
    distortion = BrownDistortion([0.1, 0.0, 0.0, 0.0, 0.0])
    guess = numpy.zeros((4, 3, 2))
    _, p0 = pysdic.build_transformation_input_points_term(distortion, guess, guess)
    assert p0.shape == (12, 2)


def test_triangulation_with_chains():
    intrinsic, distortion, (e0, e1) = true_camera()
    X = target(12).reshape(3, 4, 3)
    images = [project_points(X, intrinsic, distortion, e).x for e in (e0, e1)]
    guess = X + 0.05
    seq = [e0, e1, distortion, intrinsic]
    points, result = pysdic.optimize_chains_transformation_input_points(seq, [(0, 2, 3), (1, 2, 3)], images, guess,
                                                                        max_iteration=30, xtol=1e-12)
    assert points.shape == (3, 4, 3)
    assert numpy.allclose(points, X, atol=1e-8)
    assert result.success.reshape(points.shape[:-1]).shape == (3, 4)


def test_input_points_under_determined_rejected():
    intrinsic = PinholeIntrinsic([1.0, 1.0, 0.0, 0.0])
    extrinsic = PerspectiveExtrinsic.from_rt(rvec=[0, 0, 0], tvec=[0, 0, 5.0])
    with pytest.raises(ValueError):
        # 3D inputs, one chain of 2D outputs: 3 > 2
        pysdic.build_chains_transformation_input_points_term([extrinsic, intrinsic], [(0, 1)], [numpy.zeros((2, 2))],
                                                             numpy.zeros((2, 3)))


def test_input_points_weight_per_point():
    distortion = BrownDistortion([0.1, 0.0, 0.0, 0.0, 0.0])
    guess = numpy.zeros((4, 2))
    pysdic.build_transformation_input_points_term(distortion, guess, guess, weight=numpy.ones(4))
    with pytest.raises(ValueError):
        pysdic.build_transformation_input_points_term(distortion, guess, guess, weight=numpy.ones(3))