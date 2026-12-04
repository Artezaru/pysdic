"""
pysdic - Python Stereo-Digital Image Correlation (Computer Vision
Cameras Models, Image Processing, Meshes and tools for SDIC analysis)
Copyright (C) 2026 Artezaru, artezaru.github@proton.me

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

# Calibration of a camera (pinhole, perspective, any distortion) from one set of non planar
# 3D <-> 2D correspondences, without initial guess: DLT, then Levenberg-Marquardt by stages.

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Any, Optional, Sequence, Tuple

import numpy
import scipy.linalg
from numpy.typing import ArrayLike
from scipy.spatial.transform import Rotation

from ..computer_vision.project_points import project_points
from ..parametrizations.subset_parametrization import SubsetParametrization
from ..transformations.no_transformation import NoDistortion
from ..transformations.pinhole_intrinsic import PinholeIntrinsic
from ..transformations.reparametrized_transformation import ReparametrizedTransformation
from ..transformations.rigid_extrinsic import PerspectiveExtrinsic
from ..transformations.transformation import Transformation
from ..transformation_optimizations.optimize_transformation_parameters import (
    optimize_chains_transformation_parameters,
)
from .._validation import _as_array, _validate_bool, _validate_real

_FEATURE = "pysdic.workflows.calibrate_camera_from_correspondences"

# The 3D points are planar if the smallest singular value of their scatter is lower than this
# fraction of the middle one (same test as OpenCV)
_PLANARITY_THRESHOLD = 1e-3


@dataclass(frozen=True)
class CameraCalibrationResult:
    r"""
    The camera calibrated by :func:`calibrate_camera_from_correspondences`.

    Attributes
    ----------
    intrinsic : :class:`pysdic.PinholeIntrinsic`
        The calibrated intrinsic transformation.

    distortion : :class:`pysdic.Transformation`
        The calibrated distortion, a copy of the given model.

    extrinsic : :class:`pysdic.PerspectiveExtrinsic`
        The calibrated extrinsic transformation (pose of the camera).

    residuals : numpy.ndarray
        The reprojection residuals (projection minus image points) in pixels, shape
        :math:`(N, 2)`.

    rms : float
        The RMS of the reprojection residuals in pixels.

    initial_rms : float
        The RMS of the reprojection residuals after the DLT initialization, without
        distortion.

    stages : Tuple[Tuple[str, Any], ...]
        The name and the ``pysolvegn.SolveResult`` of each optimization stage, in order.

    """

    intrinsic: PinholeIntrinsic
    distortion: Transformation
    extrinsic: PerspectiveExtrinsic
    residuals: numpy.ndarray
    rms: float
    initial_rms: float
    stages: Tuple[Tuple[str, Any], ...]


# =============================================================================
# Initialization: DLT
# =============================================================================
def _normalization(points: numpy.ndarray) -> numpy.ndarray:
    # Similarity (D + 1, D + 1) moving the centroid to 0 and the mean distance to sqrt(D) (Hartley)
    D = points.shape[1]
    centroid = points.mean(axis=0)
    scale = numpy.sqrt(D) / numpy.mean(numpy.linalg.norm(points - centroid, axis=1))
    T = numpy.eye(D + 1)
    T[:D, :D] *= scale
    T[:D, D] = -scale * centroid
    return T


def _dlt(world_points: numpy.ndarray, image_points: numpy.ndarray) -> numpy.ndarray:
    # Projection matrix P (3, 4) such that image ~ P [world, 1], normalized DLT
    T3 = _normalization(world_points)
    T2 = _normalization(image_points)
    X = (T3 @ numpy.column_stack((world_points, numpy.ones(len(world_points)))).T).T  # (N, 4)
    x = (T2 @ numpy.column_stack((image_points, numpy.ones(len(image_points)))).T).T  # (N, 3)
    zeros = numpy.zeros_like(X)
    A = numpy.vstack((
        numpy.hstack((X, zeros, -x[:, 0:1] * X)),
        numpy.hstack((zeros, X, -x[:, 1:2] * X)),
    ))  # (2N, 12)
    P_normalized = numpy.linalg.svd(A)[2][-1].reshape(3, 4)
    return numpy.linalg.inv(T2) @ P_normalized @ T3


def _decompose(P: numpy.ndarray, world_points: numpy.ndarray) -> Tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    # K (3, 3), R (3, 3) and t (3,) of P = K [R | t], with the points in front of the camera
    if numpy.linalg.det(P[:, :3]) < 0:
        P = -P  # The global sign of P is free: det(K R) > 0 with det(K) > 0 and det(R) = 1
    K, R = scipy.linalg.rq(P[:, :3])
    signs = numpy.diag(numpy.sign(numpy.diag(K)))  # Positive diagonal of K
    K, R = K @ signs, signs @ R
    t = numpy.linalg.solve(K, P[:, 3])
    K = K / K[2, 2]
    depths = (world_points @ R.T + t)[:, 2]
    if not numpy.all(depths > 0):
        raise ValueError(
            f"'{_FEATURE}': the DLT puts {int(numpy.sum(depths <= 0))} of the {len(depths)} points behind the "
            f"camera. Check the correspondences (order of the coordinates, outliers)."
        )
    return K, R, t


# =============================================================================
# Workflow
# =============================================================================
def calibrate_camera_from_correspondences(
    world_points: ArrayLike,
    image_points: ArrayLike,
    distortion: Optional[Transformation] = None,
    *,
    use_skew: bool = False,
    distortion_stages: Optional[Sequence[Sequence[int]]] = None,
    loss: Optional[str] = None,
    loss_scale: Real = 1.0,
    **solve_kwargs,
) -> CameraCalibrationResult:
    r"""
    Calibrate a camera (:class:`pysdic.PinholeIntrinsic`, a distortion model and
    :class:`pysdic.PerspectiveExtrinsic`) from one set of **non planar** 3D :math:`\leftrightarrow`
    2D correspondences, without initial guess.

    1. **Initialization (DLT).** The projection matrix :math:`P = K [R | t]` is estimated by the
       normalized direct linear transformation (Hartley normalization of the points, SVD of the
       :math:`2N \times 12` system), then decomposed (RQ decomposition) into the intrinsic matrix
       :math:`K` and the pose :math:`(R, t)`, with the points in front of the camera. The
       distortion starts at zero parameters (no distortion).
    2. **Optimization by stages.** The reprojection error in pixels is minimized with
       :func:`pysdic.optimize_chains_transformation_parameters`, each stage starting from the
       previous one:

       - the pose (extrinsic) alone;
       - the pose and the intrinsic;
       - the pose, the intrinsic and the parameters of the distortion, opened group by group
         (``distortion_stages``);
       - the same with the robust loss ``loss``, if given.

    .. important::

        The 3D points must not be coplanar: a planar target does not determine the whole
        intrinsic matrix from one view. At least 6 correspondences are needed, and many more
        are recommended (the distortion is only determined if the points cover the image up to
        its borders).

    Parameters
    ----------
    world_points : ArrayLike
        The 3D points, an array of shape :math:`(N, 3)` with finite values, not coplanar.

    image_points : ArrayLike
        The observed image points :math:`(x, y)` in pixels, an array of shape :math:`(N, 2)` with
        finite values.

    distortion : Optional[:class:`pysdic.Transformation`], optional
        The distortion model (2D to 2D), for example a :class:`pysdic.BrownDistortion`. It is not
        modified: the result contains a calibrated copy. Its zero parameters must give the
        identity (no distortion). By default, :class:`pysdic.NoDistortion`.

    use_skew : bool, optional (default: ``False``)
        If True, the skew of the intrinsic matrix is calibrated, otherwise it is zero.

    distortion_stages : Optional[Sequence[Sequence[int]]], optional
        The groups of parameters of the distortion opened by the successive stages (indices in
        :math:`[0, n_d)`), e.g. ``[[0], [0, 1], [0, 1, 2, 3, 4]]`` for a
        :class:`pysdic.BrownDistortion` with 5 parameters: :math:`k_1`, then :math:`k_1, k_2`, then
        all. The parameters not in a group keep their current values. By default, all the
        parameters in one stage.

    loss : Optional[str], optional
        The robust loss of a last stage (see ``pysolvegn.Term``, e.g. ``"soft_l1"``). By default,
        no robust stage.

    loss_scale : Real, optional (default: ``1.0``)
        The soft threshold of the robust loss in pixels (strictly positive).

    **solve_kwargs
        Additional keyword arguments passed to ``pysolvegn.solve`` at each stage. By default,
        ``max_iteration=100``, ``xtol=1e-10`` and ``damping="lm-diag"`` (Levenberg-Marquardt).

    Returns
    -------
    :class:`CameraCalibrationResult`
        The calibrated intrinsic, distortion and extrinsic, the residuals and the results of
        the stages.

    Raises
    ------
    TypeError
        If an input has a wrong type.

    ValueError
        If the points have wrong shapes or values, are less than 6 or coplanar, the DLT puts
        points behind the camera, the zero parameters of the distortion do not give the
        identity, or ``distortion_stages`` is not valid.

    Examples
    --------
    .. code-block:: python

        from pysdic import BrownDistortion
        from pysdic.workflows import calibrate_camera_from_correspondences

        calibration = calibrate_camera_from_correspondences(
            world_points, image_points, BrownDistortion(n_parameters=5),
            distortion_stages=[[0], [0, 1], [0, 1, 2, 3, 4]],
        )
        print(calibration.rms)  # Pixels
        camera = Camera(height, width, intrinsic=calibration.intrinsic,
                        distortion=calibration.distortion, extrinsic=calibration.extrinsic)

    """
    # Inputs
    world_points = _as_array(world_points, "world_points", numpy.float64, shape=(None, 3), finite=True)
    image_points = _as_array(image_points, "image_points", numpy.float64, shape=(None, 2), finite=True)
    N = world_points.shape[0]
    if image_points.shape[0] != N:
        raise ValueError(
            f"'{_FEATURE}': 'world_points' and 'image_points' must have the same number of points. Got {N} "
            f"and {image_points.shape[0]}."
        )
    if N < 6:
        raise ValueError(f"'{_FEATURE}' needs at least 6 correspondences. Got {N}.")
    singular_values = numpy.linalg.svd(world_points - world_points.mean(axis=0), compute_uv=False)
    if singular_values[2] < _PLANARITY_THRESHOLD * singular_values[1]:
        raise ValueError(
            f"'{_FEATURE}' needs non coplanar 3D points: one view of a planar target does not determine the "
            f"intrinsic matrix (ratio of the singular values {singular_values[2] / singular_values[1]:.1e})."
        )
    use_skew = _validate_bool(use_skew, "use_skew")
    loss_scale = _validate_real(loss_scale, "loss_scale", positive=True, finite=True)
    if loss is not None and not isinstance(loss, str):
        raise TypeError(f"Input 'loss' must be a string or None. Got type {type(loss)}.")
    solve_kwargs = {"max_iteration": 100, "xtol": 1e-10, "damping": "lm-diag", **solve_kwargs}

    if distortion is None:
        distortion = NoDistortion()
    if not isinstance(distortion, Transformation):
        raise TypeError(f"Input 'distortion' must be a Transformation or None. Got type {type(distortion)}.")
    if distortion.input_dim != 2 or distortion.output_dim != 2:
        raise ValueError(
            f"Input 'distortion' must transform 2D points into 2D points. Got {distortion.input_dim}D to "
            f"{distortion.output_dim}D."
        )
    distortion = distortion.copy()
    n_distortion = distortion.n_parameters
    if distortion_stages is None:
        distortion_stages = [list(range(n_distortion))] if n_distortion > 0 else []
    groups = []
    for group in distortion_stages:
        indices = numpy.unique(_as_array(group, "distortion_stages", numpy.int64, shape=(None,), finite=True))
        if indices.size == 0 or indices[0] < 0 or indices[-1] >= n_distortion:
            raise ValueError(
                f"Each group of 'distortion_stages' must be a non-empty sequence of indices in "
                f"[0, {n_distortion}). Got {list(group)}."
            )
        groups.append(indices)

    # 1. Initialization: DLT, no distortion
    K, R, t = _decompose(_dlt(world_points, image_points), world_points)
    intrinsic_parameters = [K[0, 0], K[1, 1], K[0, 2], K[1, 2]] + ([K[0, 1]] if use_skew else [])
    intrinsic = PinholeIntrinsic(intrinsic_parameters, use_skew=use_skew)
    extrinsic = PerspectiveExtrinsic.from_rt(rvec=Rotation.from_matrix(R).as_rotvec(), tvec=t)
    if n_distortion > 0:
        distortion.parameters = numpy.zeros(n_distortion)
        normalized = extrinsic.apply(world_points).x
        if not numpy.allclose(distortion.apply(normalized).x, normalized, rtol=0.0, atol=1e-12):
            raise ValueError(
                f"'{_FEATURE}': the zero parameters of the distortion {type(distortion).__name__} must give the "
                f"identity (the calibration starts without distortion)."
            )
    initial_residuals = project_points(world_points, intrinsic, distortion, extrinsic).x - image_points
    initial_rms = float(numpy.sqrt(numpy.mean(initial_residuals**2)))

    # 2. Optimization by stages: chain extrinsic -> distortion -> intrinsic
    stages = []

    def run(name: str, optimized_distortion: Optional[numpy.ndarray], optimize_intrinsic: bool, **kwargs) -> None:
        # optimized_distortion: indices of the optimized parameters of the distortion, or None
        if optimized_distortion is None or optimized_distortion.size == n_distortion:
            distortion_model = distortion  # Fixed, or all its parameters optimized
        else:
            mask = numpy.zeros(n_distortion, dtype=bool)
            mask[optimized_distortion] = True
            distortion_model = ReparametrizedTransformation(  # On a copy: the wrapped transformation is locked
                distortion.copy(), SubsetParametrization(mask, fixed_values=numpy.where(mask, 0.0, distortion.parameters))
            )
        (p_extrinsic, p_distortion, p_intrinsic), result = optimize_chains_transformation_parameters(
            [extrinsic, distortion_model, intrinsic],
            [(0, 1, 2)],
            [world_points],
            [image_points],
            seq_optimize=[True, optimized_distortion is not None, optimize_intrinsic],
            **kwargs,
            **solve_kwargs,
        )
        extrinsic.parameters = p_extrinsic
        intrinsic.parameters = p_intrinsic
        if distortion_model is distortion:
            distortion.parameters = p_distortion  # Unchanged if fixed
        else:
            full = distortion.parameters.copy()
            full[optimized_distortion] = p_distortion
            distortion.parameters = full
        stages.append((name, result))

    run("extrinsic", None, False)
    run("extrinsic + intrinsic", None, True)
    for indices in groups:
        run(f"extrinsic + intrinsic + distortion {indices.tolist()}", indices, True)
    if loss is not None:
        last = groups[-1] if groups else None
        run(f"robust ({loss})", last, True, loss=loss, loss_scale=loss_scale)

    residuals = project_points(world_points, intrinsic, distortion, extrinsic).x - image_points
    return CameraCalibrationResult(
        intrinsic=intrinsic,
        distortion=distortion,
        extrinsic=extrinsic,
        residuals=residuals,
        rms=float(numpy.sqrt(numpy.mean(residuals**2))),
        initial_rms=initial_rms,
        stages=tuple(stages),
    )