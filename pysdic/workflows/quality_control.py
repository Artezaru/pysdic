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

# Quality control of a measure: RMS of the residuals per element and per pairing, detection of
# the badly correlated elements, and uncertainty of the unknowns from the Hessian and the noise.

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy
import pysolvegn
import scipy.sparse
from numpy.typing import ArrayLike

from ..geometry.integration_points import IntegrationPoints
from .._validation import _as_array, _validate_integer, _validate_real
from ..sdic.pairing import Pairing
from ..sdic.problem import check_same_problem
from ..sdic.residuals import PairingResiduals
from ..sdic.sdic_analysis import SDICAnalysis
from ..sdic.sdic_parametrization import SDICFixedParametrization
from ..sdic.sdic_term import SDICCorrelationTerm


# =============================================================================
# RMS of the residuals per element
# =============================================================================
@dataclass(frozen=True)
class ElementsResidualRMSResult:
    r"""
    The RMS of the residuals per element and per pairing, returned by
    :func:`compute_elements_residual_rms`.

    Attributes
    ----------
    pairings : Tuple[:class:`pysdic.Pairing`, ...]
        The pairings, in the order of the rows.

    rms : numpy.ndarray
        The RMS of the residuals of each element in each pairing, shape
        :math:`(n_{pairings}, N_e)` (NaN for an element without finite residual).

    n_points : numpy.ndarray
        The number of points with finite residuals of each element in each pairing, shape
        :math:`(n_{pairings}, N_e)`.

    pairing_rms : numpy.ndarray
        The RMS of all the finite residuals of each pairing, shape :math:`(n_{pairings},)`.

    outliers : numpy.ndarray
        The badly correlated elements of each pairing, boolean of shape
        :math:`(n_{pairings}, N_e)`.

    """

    pairings: Tuple[Pairing, ...]
    rms: numpy.ndarray
    n_points: numpy.ndarray
    pairing_rms: numpy.ndarray
    outliers: numpy.ndarray

    @property
    def bad_elements(self) -> numpy.ndarray:
        r"""The indices of the elements that are outliers in at least one pairing."""
        return numpy.flatnonzero(self.outliers.any(axis=0))


def compute_elements_residual_rms(
    analysis: SDICAnalysis,
    integration_points: IntegrationPoints,
    residuals: Sequence[PairingResiduals],
    *,
    threshold: Real = 3.0,
) -> ElementsResidualRMSResult:
    r"""
    Compute the RMS of the residuals of each element in each pairing, and detect the badly
    correlated elements (reflections, occlusions, damaged speckle, ...).

    For an element :math:`e` and a pairing, with the points :math:`p \in e` whose residuals
    are finite in all the channels, of weights :math:`w_p`:

    .. math::

        \text{RMS}_e = \sqrt{\frac{\sum_{p \in e} w_p \sum_c r_{p,c}^2}{C \sum_{p \in e} w_p}}

    An element is an outlier of a pairing if its RMS is far above the RMS of the other
    elements of the pairing, with a robust estimate of their spread (median and median
    absolute deviation, MAD):

    .. math::

        \text{RMS}_e > \text{med} + k \times 1.4826 \, \text{MAD}

    with :math:`k` the ``threshold``. The elements without finite residual are not outliers
    (their RMS is NaN).

    Parameters
    ----------
    analysis : :class:`pysdic.SDICAnalysis`
        The analysis (its mesh gives the elements).

    integration_points : :class:`pysdic.IntegrationPoints`
        The integration points of the residuals.

    residuals : Sequence[:class:`pysdic.PairingResiduals`]
        The residuals of the pairings, computed with ``integration_points`` (see
        :func:`pysdic.compute_residuals` or :meth:`pysdic.SDICCorrelationTerm.compute_residuals`).

    threshold : Real, optional (default: ``3.0``)
        The number :math:`k` of robust standard deviations above the median.

    Returns
    -------
    :class:`ElementsResidualRMSResult`
        The RMS per element and per pairing, and the outliers.

    Raises
    ------
    ValueError
        If the residuals do not match the integration points.

    IndexError
        If a point refers to an element out of the mesh (see
        :meth:`pysdic.Mesh.validate_integration_points`).

    Examples
    --------
    .. code-block:: python

        from pysdic.workflows import compute_elements_residual_rms

        quality = compute_elements_residual_rms(analysis, integration_points, correlation.compute_residuals())
        for pairing, rms in zip(quality.pairings, quality.pairing_rms):
            print(f"{pairing}: RMS {rms:.2f}")
        print(f"Badly correlated elements: {quality.bad_elements}")

    """
    if not isinstance(analysis, SDICAnalysis):
        raise TypeError(f"Input 'analysis' must be a SDICAnalysis. Got type {type(analysis)}.")
    mesh = analysis.mesh
    mesh.validate_integration_points(integration_points)
    threshold = _validate_real(threshold, "threshold", non_negative=True, finite=True)
    residuals = list(residuals)
    if not residuals:
        raise ValueError("Input 'residuals' must contain at least one PairingResiduals.")
    N_p, N_e = integration_points.n_points, mesh.n_elements
    elements = integration_points.element_indices
    weights = numpy.asarray(integration_points.weights, dtype=numpy.float64)

    rms = numpy.full((len(residuals), N_e), numpy.nan)
    n_points = numpy.zeros((len(residuals), N_e), dtype=numpy.int64)
    pairing_rms = numpy.full(len(residuals), numpy.nan)
    outliers = numpy.zeros((len(residuals), N_e), dtype=bool)
    for k, result in enumerate(residuals):
        if not isinstance(result, PairingResiduals):
            raise TypeError(f"Input 'residuals[{k}]' must be a PairingResiduals. Got type {type(result)}.")
        if result.n_points != N_p:
            raise ValueError(
                f"The residuals of {result.pairing} have {result.n_points} points, the integration points {N_p}."
            )
        valid = numpy.isfinite(result.residuals).all(axis=1) & (elements >= 0)
        squares = numpy.sum(numpy.square(result.residuals[valid]), axis=1) / result.n_channels  # (n,)
        w, e = weights[valid], elements[valid]
        sums = numpy.bincount(e, weights=w * squares, minlength=N_e)
        totals = numpy.bincount(e, weights=w, minlength=N_e)
        n_points[k] = numpy.bincount(e, minlength=N_e)
        with numpy.errstate(invalid="ignore", divide="ignore"):
            rms[k] = numpy.where(totals > 0, numpy.sqrt(sums / totals), numpy.nan)
        if valid.any():
            pairing_rms[k] = numpy.sqrt(numpy.sum(w * squares) / numpy.sum(w))
        finite = numpy.isfinite(rms[k])
        if finite.any():
            median = numpy.median(rms[k, finite])
            spread = 1.4826 * numpy.median(numpy.abs(rms[k, finite] - median))
            outliers[k, finite] = rms[k, finite] > median + threshold * spread

    return ElementsResidualRMSResult(
        pairings=tuple(result.pairing for result in residuals),
        rms=rms,
        n_points=n_points,
        pairing_rms=pairing_rms,
        outliers=outliers,
    )


# =============================================================================
# Uncertainty of the unknowns
# =============================================================================
@dataclass(frozen=True)
class UncertaintyResult:
    r"""
    The approximate covariance of the unknowns of a measure, returned by
    :func:`compute_uncertainty`.

    Attributes
    ----------
    covariances : Dict[int, numpy.ndarray]
        For each optimized frame, the covariance :math:`(N_v, E, E)` of the displacement of each
        vertex (NaN for the vertices not computed or not constrained by the terms).

    standard_deviations : Dict[int, numpy.ndarray]
        For each optimized frame, the standard deviation :math:`(N_v, E)` of each component
        (square root of the diagonal of the covariances).

    transformation_covariances : Dict[Tuple[str, int], numpy.ndarray]
        For each optimized transformation, the covariance :math:`(n_p, n_p)` of its parameters.

    residual_variance : float
        The variance :math:`s^2` of the residuals (gray levels²) used for the covariance.

    n_residuals : int
        The number of finite residuals :math:`m`.

    n_unknowns : int
        The number of parameters of the solver constrained by the terms (non-zero diagonal of
        the Hessian).

    """

    covariances: Dict[int, numpy.ndarray]
    standard_deviations: Dict[int, numpy.ndarray]
    transformation_covariances: Dict[Tuple[str, int], numpy.ndarray]
    residual_variance: float
    n_residuals: int
    n_unknowns: int


def _row_weights(residuals: List[PairingResiduals], weights: numpy.ndarray) -> Tuple[numpy.ndarray, numpy.ndarray]:
    # Weights and raw residuals of the rows of the term: pairing by pairing, Fortran order of (N_p, C)
    row_weights = numpy.concatenate([numpy.tile(weights, result.n_channels) for result in residuals])
    raw = numpy.concatenate([result.residuals.ravel(order="F") for result in residuals])
    return row_weights, raw


def compute_uncertainty(
    correlation: SDICCorrelationTerm,
    parameters: Optional[ArrayLike] = None,
    *,
    terms: Optional[Sequence[Any]] = None,
    parametrization: Optional[SDICFixedParametrization] = None,
    image_noise_std: Optional[Real] = None,
    vertices: Optional[ArrayLike] = None,
    batch_size: Integral = 256,
) -> UncertaintyResult:
    r"""
    Estimate the covariance of the unknowns of a measure (displacements and parameters of
    transformations) from the noise of the gray levels of its correlation term, propagated
    through all the terms of the problem (see :func:`pysolvegn.compute_covariance`).

    Near the solution, the update of the solver is linear in the residuals. The correlation
    term weights the residuals by :math:`\sqrt{w_p}`: with a noise of variance :math:`s^2` on
    the raw residuals :math:`g_2 - g_1`, the noise of the weighted residuals has the covariance
    :math:`s^2 W` with :math:`W = \text{diag}(w_p)`, and

    .. math::

        \text{Cov}(\vec{p}) \approx s^2 \, H^{-1} (J^T W J) H^{-1}

    with :math:`J` the Jacobian of the correlation term and :math:`H` the Hessian of the whole
    problem: the correlation term and the other ``terms`` (e.g. a
    :class:`pysdic.SDICTemporalRegularizationTerm`), which are not noisy but constrain the
    unknowns and reduce the covariance. The variance :math:`s^2` is:

    - by default, estimated a posteriori from the finite raw residuals at the solution,
      :math:`s^2 = \sum r^2 / (m - n)` with :math:`n` the number of unknowns constrained by the
      correlation term: it includes the noise of the images and the errors of the model
      (interpolation, gray level changes, ...);
    - with ``image_noise_std`` :math:`\sigma`, the noise of the two images of a pairing,
      :math:`s^2 = 2 \sigma^2`: only valid for the raw gray levels (term without gray level
      correction, the correction rescales the noise).

    The unknowns not constrained by any term (e.g. the vertices without integration points and
    without regularization) have a NaN covariance. A combination of unknowns not observable
    (e.g. the tangential displacement with stereo pairings only) makes the Hessian singular:
    fix it with a ``parametrization`` (e.g. normal displacement only) or a regularization.

    .. note::

        The covariance of a vertex needs two sparse solves per unknown of the vertex: give
        ``vertices`` to compute only some of them on a large mesh.

    Parameters
    ----------
    correlation : :class:`pysdic.SDICCorrelationTerm`
        The correlation term (the measure, the only noisy term), in mode ``"rJ"``.

    parameters : Optional[ArrayLike], optional
        The parameters of the solver at convergence (``result.parameters``): the complete
        vector of unknowns, or the reduced vector :math:`\vec{q}` with a ``parametrization``.
        By default, the current state of the analysis (:meth:`pysdic.SDICAnalysis.pack_unknowns`,
        or :meth:`pysdic.SDICFixedParametrization.reparametrized_pack`).

    terms : Optional[Sequence], optional
        The other terms of the problem (objects with a ``term`` property, e.g. a
        :class:`pysdic.SDICTemporalRegularizationTerm`), built on the same analysis and unknowns
        (see :func:`pysdic.check_same_problem`). By default, the correlation term only.

    parametrization : Optional[:class:`pysdic.SDICFixedParametrization`], optional
        The parametrization of the solver, if any. The covariances are given for the complete
        vector of unknowns (the fixed unknowns have a zero variance).

    image_noise_std : Optional[Real], optional
        The standard deviation of the noise of the images (gray levels). By default, the
        variance is estimated from the residuals.

    vertices : Optional[ArrayLike], optional
        The vertices whose covariance is computed (indices). By default, all the vertices.

    batch_size : Integral, optional (default: ``256``)
        The number of columns solved at once (memory :math:`n \times` ``batch_size``).

    Returns
    -------
    :class:`UncertaintyResult`
        The covariances of the displacements and of the transformations.

    Raises
    ------
    TypeError
        If an input has a wrong type.

    ValueError
        If the term is not in mode ``"rJ"``, ``image_noise_std`` is used with a gray level
        correction, the objects are not built on the same problem, there are not more finite
        residuals than constrained unknowns, or the Hessian is singular.

    Examples
    --------
    .. code-block:: python

        from pysdic.workflows import compute_uncertainty

        result = pysolvegn.solve([correlation.term, regularization.term], p0, max_iteration=20)
        uncertainty = compute_uncertainty(correlation, result.parameters, terms=[regularization])
        std = uncertainty.standard_deviations[1]  # (N_v, 3), frame 1
        print(f"Median uncertainty: {numpy.nanmedian(std, axis=0)} mm")

    """
    if not isinstance(correlation, SDICCorrelationTerm):
        raise TypeError(f"Input 'correlation' must be a SDICCorrelationTerm. Got type {type(correlation)}.")
    if correlation.mode != "rJ":
        raise ValueError(f"The term must be in mode 'rJ' (Jacobian of the residuals). Got {correlation.mode!r}.")
    if terms is None:
        terms = []
    if not isinstance(terms, (list, tuple)):
        raise TypeError(f"Input 'terms' must be a list or a tuple. Got type {type(terms)}.")
    if parametrization is not None and not isinstance(parametrization, SDICFixedParametrization):
        raise TypeError(
            f"Input 'parametrization' must be a SDICFixedParametrization or None. Got type {type(parametrization)}."
        )
    check_same_problem([correlation, *terms] + ([parametrization] if parametrization is not None else []))
    if image_noise_std is not None:
        image_noise_std = _validate_real(image_noise_std, "image_noise_std", non_negative=True, finite=True)
        if correlation.gl_correction is not None:
            raise ValueError(
                "Input 'image_noise_std' is only valid without gray level correction (the correction rescales the "
                "noise): leave it to None to estimate the variance from the residuals."
            )
    batch_size = _validate_integer(batch_size, "batch_size", min_value=1)
    unknowns = correlation.unknowns
    analysis = correlation.analysis
    n_unknowns = analysis.n_unknowns(unknowns)
    mesh = analysis.mesh
    N_v, E = mesh.n_vertices, mesh.n_dimensions
    if vertices is None:
        vertices = numpy.arange(N_v)
    else:
        vertices = numpy.unique(_as_array(numpy.atleast_1d(vertices), "vertices", numpy.int64, shape=(None,), finite=True))
        if numpy.any((vertices < 0) | (vertices >= N_v)):
            raise ValueError(f"Input 'vertices' must be in [0, {N_v - 1}].")

    # Parameters of the solver (q with a parametrization) and complete vector of unknowns p
    if parametrization is None:
        solver_parametrization = None
        if parameters is None:
            parameters = analysis.pack_unknowns(unknowns)
        parameters = _as_array(parameters, "parameters", numpy.float64, shape=(n_unknowns,), finite=True)
        complete = parameters
    elif parametrization is not None:
        solver_parametrization = parametrization.parametrization
        if parameters is None:
            parameters = parametrization.reparametrized_pack()
        parameters = _as_array(parameters, "parameters", numpy.float64, shape=(None,), finite=True)
        complete = numpy.asarray(solver_parametrization.p_func(parameters), dtype=numpy.float64)
    else:
        raise RuntimeError("[INTERNAL] pysdic.workflows.compute_uncertainty: unreachable parametrization branch.")

    # Noise of the rows of the correlation term: s^2 w_p (0 for the non-finite rows, set to zero by the term)
    residuals = correlation.compute_residuals(complete)
    row_weights, raw = _row_weights(residuals, numpy.asarray(correlation.integration_points.weights, dtype=numpy.float64))
    rows = numpy.isfinite(raw)
    m = int(numpy.count_nonzero(rows))
    if image_noise_std is None:
        jacobian = scipy.sparse.csr_matrix(correlation.term.jacobian_func(complete))
        if jacobian.shape[0] != raw.size:
            raise ValueError(f"The Jacobian has {jacobian.shape[0]} rows, the residuals of the pairings {raw.size}.")
        jacobian = jacobian[rows]
        if parametrization is not None:
            jacobian = jacobian @ scipy.sparse.csr_matrix(solver_parametrization.J_func(parameters))
        n = int(numpy.count_nonzero(numpy.diff(jacobian.tocsc().indptr) > 0))  # Unknowns constrained by the term
        if m <= n:
            raise ValueError(f"The term must have more finite residuals than constrained unknowns. Got m={m}, n={n}.")
        variance = float(numpy.sum(numpy.square(raw[rows])) / (m - n))
    else:
        variance = 2.0 * image_noise_std**2
    row_variances = numpy.where(rows, variance * row_weights, 0.0)

    # Blocks of the covariance: E components of a vertex, parameters of a transformation
    groups = []
    for frame in unknowns.optimized_frames:
        start = analysis.get_unknowns_frame_slice(unknowns, frame).start
        for vertex in vertices:
            groups.append((frame, int(vertex), start + numpy.arange(E) * N_v + vertex))
    for entry in unknowns.optimized_transformations:
        groups.append((entry, None, numpy.arange(n_unknowns)[analysis.get_unknowns_transformation_slice(unknowns, *entry)]))

    try:
        covariance = pysolvegn.compute_covariance(
            [correlation.term] + [term.term for term in terms],
            parameters,
            noisy_terms=[0],
            noise_variances=[row_variances],
            parametrization=solver_parametrization,
            space="out",
            blocks=[indices for _, _, indices in groups],
            batch_size=batch_size,
        )
    except ValueError as error:
        raise ValueError(
            f"'pysdic.workflows.compute_uncertainty': {error} Some unknowns are not observable (e.g. the tangential "
            f"displacement with stereo pairings only): reduce the unknowns (normal displacement, fixed "
            f"parametrization) or add a regularization."
        ) from error

    covariances = {frame: numpy.full((N_v, E, E), numpy.nan) for frame in unknowns.optimized_frames}
    transformation_covariances = {}
    for (key, vertex, _), block in zip(groups, covariance.blocks):
        if vertex is None:
            transformation_covariances[key] = block
        else:
            covariances[key][vertex] = block
    standard_deviations = {
        frame: numpy.sqrt(numpy.diagonal(values, axis1=1, axis2=2)) for frame, values in covariances.items()
    }
    return UncertaintyResult(
        covariances=covariances,
        standard_deviations=standard_deviations,
        transformation_covariances=transformation_covariances,
        residual_variance=variance,
        n_residuals=m,
        n_unknowns=covariance.n_observable,
    )