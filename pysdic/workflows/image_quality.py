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

# Quality of the images seen through a mesh: statistics of the gray levels (mean, contrast,
# saturation, quantization, entropy), of the gradients (MIG, sharpness) and size of the
# speckle, on the whole projected mesh and per element (to filter the elements).

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Dict, Optional, Tuple, Union

import numpy
from numpy.typing import ArrayLike

from ..geometry.mesh import Mesh
from ..imaging.mesh_projection import compute_projected_elements_areas, compute_projected_elements_map
from ..imaging.view import View
from .._validation import _validate_bool, _validate_integer
from ..sdic.sdic_analysis import SDICAnalysis


# =============================================================================
# Internal helpers
# =============================================================================
_CONTRAST_PERCENTILES = (1.0, 99.0)  # Robust range of the gray levels
_MIN_SPECKLE_PIXELS = 16  # Minimum number of pixels to estimate the size of the speckle


def _frame_displacement(analysis: SDICAnalysis, frame: int) -> numpy.ndarray:
    # The displacement of a frame, which must be set (no hidden zero displacement)
    if not analysis.has_displacement(frame):
        raise ValueError(
            f"The displacement of the frame {frame} is not set: set it before (e.g. "
            f"analysis.set_zero_displacement({frame}))."
        )
    return analysis.get_displacement(frame)


def _bit_depth(dtype: numpy.dtype, bit_depth: Optional[Integral]) -> int:
    # The bit depth given, or the one of an unsigned integer dtype
    if bit_depth is not None:
        bit_depth = _validate_integer(bit_depth, "bit_depth", min_value=1)
        if bit_depth > 32:
            raise ValueError(f"Input 'bit_depth' must be lower or equal to 32. Got {bit_depth}.")
        return bit_depth
    if numpy.issubdtype(dtype, numpy.unsignedinteger):
        return 8 * dtype.itemsize
    raise ValueError(
        f"Input 'bit_depth' is required for an image of dtype {dtype} (it is only inferred for "
        f"an unsigned integer dtype)."
    )


def _grouped_mean(labels: numpy.ndarray, values: numpy.ndarray, counts: numpy.ndarray) -> numpy.ndarray:
    # Mean of the values of each group (NaN for an empty group)
    sums = numpy.bincount(labels, weights=values, minlength=counts.size)
    with numpy.errstate(invalid="ignore", divide="ignore"):
        return numpy.where(counts > 0, sums / counts, numpy.nan)


def _grouped_percentiles(
    labels: numpy.ndarray, values: numpy.ndarray, counts: numpy.ndarray, percentiles: Tuple[float, ...]
) -> Tuple[numpy.ndarray, ...]:
    # Percentiles of the values of each group (lower nearest rank, NaN for an empty group)
    order = numpy.lexsort((values, labels))
    sorted_values = values[order]
    starts = numpy.cumsum(counts) - counts
    outputs = []
    for percentile in percentiles:
        output = numpy.full(counts.size, numpy.nan)
        filled = counts > 0
        ranks = numpy.floor(percentile / 100.0 * (counts[filled] - 1)).astype(numpy.int64)
        output[filled] = sorted_values[starts[filled] + ranks]
        outputs.append(output)
    return tuple(outputs)


def _grouped_levels(
    labels: numpy.ndarray, levels: numpy.ndarray, counts: numpy.ndarray
) -> Tuple[numpy.ndarray, numpy.ndarray]:
    # Number of distinct gray levels and Shannon entropy (bits) of the histogram of each group
    n_levels = numpy.zeros(counts.size, dtype=numpy.int64)
    entropy = numpy.full(counts.size, numpy.nan)
    if labels.size == 0:
        return n_levels, entropy
    order = numpy.lexsort((levels, labels))
    sorted_labels, sorted_levels = labels[order], levels[order]
    new_run = numpy.ones(order.size, dtype=bool)
    new_run[1:] = (sorted_labels[1:] != sorted_labels[:-1]) | (sorted_levels[1:] != sorted_levels[:-1])
    run_starts = numpy.flatnonzero(new_run)
    run_labels = sorted_labels[run_starts]
    run_counts = numpy.diff(numpy.append(run_starts, order.size))  # Pixels of each (group, level)
    n_levels = numpy.bincount(run_labels, minlength=counts.size)
    probabilities = run_counts / counts[run_labels]
    entropy = numpy.bincount(run_labels, weights=-probabilities * numpy.log2(probabilities), minlength=counts.size)
    entropy[counts == 0] = numpy.nan
    return n_levels, entropy


def _speckle_size(values: numpy.ndarray, mask: numpy.ndarray) -> Tuple[float, float]:
    # Full width at half maximum (pixels) of the normalized autocorrelation of the gray levels in
    # the mask, along x (columns) and y (rows). The autocorrelation of the masked zero-mean image
    # is divided by the autocorrelation of the mask (number of pairs of pixels for each lag), with
    # a zero padding to avoid the circular wrap-around. NaN if it does not fall below 1/2.
    height, width = mask.shape
    if numpy.count_nonzero(mask) < _MIN_SPECKLE_PIXELS:
        return numpy.nan, numpy.nan
    centered = numpy.where(mask, values - values[mask].mean(), 0.0)
    shape = (2 * height, 2 * width)
    spectrum = numpy.fft.rfft2(centered, s=shape)
    autocorrelation = numpy.fft.irfft2(spectrum * numpy.conj(spectrum), s=shape)
    mask_spectrum = numpy.fft.rfft2(mask.astype(numpy.float64), s=shape)
    pairs = numpy.fft.irfft2(mask_spectrum * numpy.conj(mask_spectrum), s=shape)
    if autocorrelation[0, 0] <= 0.0:
        return numpy.nan, numpy.nan  # Uniform gray levels

    def half_width(correlation: numpy.ndarray, n_pairs: numpy.ndarray) -> float:
        # Lags with at least a quarter of the pairs of the lag 0, until the first lag below 1/2
        valid = n_pairs > max(0.25 * n_pairs[0], 0.5)
        n_valid = int(numpy.argmin(valid)) if not valid.all() else valid.size
        normalized = correlation[:n_valid] / n_pairs[:n_valid]
        normalized = normalized / normalized[0]
        below = numpy.flatnonzero(normalized < 0.5)
        if below.size == 0:
            return numpy.nan
        k = below[0]
        return 2.0 * (k - 1 + (normalized[k - 1] - 0.5) / (normalized[k - 1] - normalized[k]))

    size_x = half_width(autocorrelation[0, :width], pairs[0, :width])
    size_y = half_width(autocorrelation[:height, 0], pairs[:height, 0])
    return float(size_x), float(size_y)


# =============================================================================
# Results
# =============================================================================
@dataclass(frozen=True)
class ImageQualityMetrics:
    r"""
    The metrics of the quality of an image, on the whole projected mesh (each field is a
    ``float``) or per element (each field is an array of shape :math:`(N_e,)`, NaN for an element
    seen by no pixel). See :func:`compute_image_quality` for their definitions.

    Attributes
    ----------
    n_pixels : Union[int, numpy.ndarray]
        The number of pixels used.

    coverage : Union[float, numpy.ndarray]
        The number of pixels used divided by the projected area in pixels² (see
        :func:`pysdic.compute_projected_elements_areas`): about 1 for an element entirely seen, less
        for an element hidden, out of the sensor or out of the ROI of the image.

    mean : Union[float, numpy.ndarray]
        The mean gray level.

    std : Union[float, numpy.ndarray]
        The standard deviation of the gray levels.

    contrast : Union[float, numpy.ndarray]
        The robust range of the gray levels (1st to 99th percentile) divided by the dynamic range
        :math:`2^b - 1`, in :math:`[0, 1]`.

    saturation_low : Union[float, numpy.ndarray]
        The fraction of the pixels at the minimum gray level :math:`0` or below.

    saturation_high : Union[float, numpy.ndarray]
        The fraction of the pixels at the maximum gray level :math:`2^b - 1` or above.

    n_levels : Union[int, numpy.ndarray]
        The number of distinct gray levels.

    effective_bits : Union[float, numpy.ndarray]
        :math:`\log_2` of the number of distinct gray levels.

    entropy : Union[float, numpy.ndarray]
        The Shannon entropy of the histogram of the gray levels, in bits.

    mig : Union[float, numpy.ndarray]
        The mean intensity gradient, mean of :math:`\|\nabla g\|` in gray levels per pixel.

    sharpness : Union[float, numpy.ndarray]
        The variance of the Laplacian :math:`\Delta g` (NaN if the spline degrees of the image are
        lower than 3).

    speckle_size_x : Union[float, numpy.ndarray]
        The size of the speckle along :math:`x` (columns), in pixels (NaN if not computed).

    speckle_size_y : Union[float, numpy.ndarray]
        The size of the speckle along :math:`y` (rows), in pixels (NaN if not computed).

    """

    n_pixels: Union[int, numpy.ndarray]
    coverage: Union[float, numpy.ndarray]
    mean: Union[float, numpy.ndarray]
    std: Union[float, numpy.ndarray]
    contrast: Union[float, numpy.ndarray]
    saturation_low: Union[float, numpy.ndarray]
    saturation_high: Union[float, numpy.ndarray]
    n_levels: Union[int, numpy.ndarray]
    effective_bits: Union[float, numpy.ndarray]
    entropy: Union[float, numpy.ndarray]
    mig: Union[float, numpy.ndarray]
    sharpness: Union[float, numpy.ndarray]
    speckle_size_x: Union[float, numpy.ndarray]
    speckle_size_y: Union[float, numpy.ndarray]


@dataclass(frozen=True)
class ImageQualityResult:
    r"""
    The quality of an image seen through a mesh, returned by :func:`compute_image_quality` and
    :func:`compute_analysis_image_quality`.

    Attributes
    ----------
    mesh : :class:`ImageQualityMetrics`
        The metrics on all the pixels used (``float`` fields).

    elements : :class:`ImageQualityMetrics`
        The metrics of each element (fields of shape :math:`(N_e,)`), e.g. to filter the elements.

    element_map : numpy.ndarray
        The element seen by each pixel used, shape :math:`(H, W)`, ``-1`` for the pixels not used
        (out of the mesh or out of the ROI of the image), see
        :func:`pysdic.compute_projected_elements_map`.

    bit_depth : int
        The bit depth :math:`b` of the gray levels.

    """

    mesh: ImageQualityMetrics
    elements: ImageQualityMetrics
    element_map: numpy.ndarray
    bit_depth: int


# =============================================================================
# Quality of an image
# =============================================================================
def compute_image_quality(
    mesh: Mesh,
    view: View,
    *,
    warp_by: Optional[Union[str, ArrayLike]] = None,
    channel: Integral = 0,
    bit_depth: Optional[Integral] = None,
    element_speckle_size: bool = False,
    n_subdivisions: Optional[Integral] = None,
) -> ImageQualityResult:
    r"""
    Compute the quality of the image of a view seen through a surface mesh, on the whole projected
    mesh and per element.

    The pixels used are those of the elements map (see
    :func:`pysdic.compute_projected_elements_map`, with the occlusions) inside the ROI of the
    image. Each pixel belongs to the element seen by its center, so the metrics of an element are
    those of its visible part. With :math:`g` the gray levels of the pixels of a group (the whole
    mesh or an element) and :math:`b` the bit depth:

    ===================================== ===================================================
    Metric                                Definition
    ===================================== ===================================================
    ``n_pixels``, ``coverage``            Number of pixels, and its ratio to the projected area
    ``mean``, ``std``                     Mean and standard deviation of :math:`g`
    ``contrast``                          :math:`(P_{99}(g) - P_{1}(g)) / (2^b - 1)`
    ``saturation_low``, ``_high``         Fractions of :math:`g \leq 0` and :math:`g \geq 2^b - 1`
    ``n_levels``, ``effective_bits``      Number of distinct values of :math:`g`, and its
                                          :math:`\log_2`
    ``entropy``                           :math:`-\sum_k p_k \log_2 p_k` of the histogram of
                                          :math:`g`
    ``mig``                               Mean of :math:`\|\nabla g\|`
    ``sharpness``                         Variance of :math:`\Delta g`
    ``speckle_size_x``, ``_y``            Full width at half maximum of the autocorrelation of
                                          :math:`g` along :math:`x` and :math:`y`
    ===================================== ===================================================

    The gradient :math:`\nabla g = (\partial_x g, \partial_y g)` and the Laplacian
    :math:`\Delta g = \partial_x^2 g + \partial_y^2 g` are evaluated at the centers of the pixels
    with the interpolation function of the image (see
    :meth:`pysdic.Image.evaluate_at_pixel_points`), as seen by the correlation. The other metrics
    use the gray levels of the pixels.

    The size of the speckle uses the autocorrelation of the zero-mean gray levels in the group,
    normalized by the number of pairs of pixels at each lag (FFT with zero padding). It is always
    computed on the whole mesh, and per element only if ``element_speckle_size`` (one FFT per
    element). It is NaN for a group of less than 16 pixels, or if the autocorrelation does not
    fall below :math:`1/2`.

    .. note::

        For a float image, ``bit_depth`` is required and the gray levels are rounded to integers
        for ``n_levels``, ``effective_bits`` and ``entropy``.

    .. note::

        The elements map is a rasterization: the elements are approximated at their boundaries
        (see :func:`pysdic.compute_projected_elements_map`, more accurate with a larger
        ``n_subdivisions``). The metrics of an element are NaN
        (``n_pixels`` and ``n_levels`` are 0) if no pixel sees it.

    Parameters
    ----------
    mesh : :class:`pysdic.Mesh`
        The surface mesh (:math:`K = 2`, see :attr:`pysdic.Mesh.is_surface`), of dimension
        :math:`E` equal to the input dimension of the camera of the view.

    view : :class:`pysdic.View`
        The view: its camera and its image (with a constructed interpolation function).

    warp_by : Optional[Union[str, ArrayLike]], optional
        The displacement of the vertices (name of a vertex property or array of shape
        :math:`(N_v, E)`), e.g. the displacement of the frame of the view.

    channel : Integral, optional (default: ``0``)
        The channel of the image, for an image with several channels.

    bit_depth : Optional[Integral], optional
        The bit depth :math:`b` of the gray levels, e.g. 12 for a 12-bit camera stored in
        ``uint16``. By default, the number of bits of the dtype of an unsigned integer image.

    element_speckle_size : bool, optional (default: ``False``)
        If True, the size of the speckle is also computed per element (one FFT per element).

    n_subdivisions : Optional[Integral], optional
        The subdivision of the elements used by the rasterization of the elements map (see
        :func:`pysdic.compute_projected_elements_map`). By default, the order of the element.

    Returns
    -------
    :class:`ImageQualityResult`
        The metrics on the whole mesh and per element, and the elements map.

    Raises
    ------
    TypeError
        If an input has a wrong type.

    ValueError
        If the mesh is not a surface mesh or not consistent with the camera of the view,
        ``channel`` is out of range,
        or ``bit_depth`` is missing for an image which is not of unsigned integer dtype.

    Examples
    --------
    .. code-block:: python
        :linenos:

        from pysdic.workflows import compute_image_quality

        quality = compute_image_quality(mesh, view)
        print(f"MIG: {quality.mesh.mig:.1f}, saturation: {100 * quality.mesh.saturation_high:.2f} %")

        # Keep the elements entirely seen, with a sharp and not saturated speckle
        keep = (
            (quality.elements.coverage > 0.9)
            & (quality.elements.mig > 10.0)
            & (quality.elements.saturation_high < 0.01)
        )
        filtered_mesh = mesh.filter_elements(keep)

    """
    if not isinstance(mesh, Mesh):
        raise TypeError(f"Input 'mesh' must be a Mesh. Got type {type(mesh)}.")
    if not mesh.is_surface:
        raise ValueError(
            f"'pysdic.workflows.compute_image_quality' is only defined for a surface mesh (K = 2). Got "
            f"element type '{mesh.element_type}' with K={mesh.n_topological_dimensions}."
        )
    if not isinstance(view, View):
        raise TypeError(f"Input 'view' must be a View. Got type {type(view)}.")
    element_speckle_size = _validate_bool(element_speckle_size, "element_speckle_size")
    image = view.image
    channel = _validate_integer(channel, "channel", min_value=0)
    if channel >= image.n_channels:
        raise ValueError(f"Input 'channel' must be in [0, {image.n_channels - 1}]. Got {channel}.")
    bit_depth = _bit_depth(image.dtype, bit_depth)
    maximum = 2.0**bit_depth - 1.0

    # Pixels used: in the elements map (with the occlusions) and in the ROI of the image
    element_map = compute_projected_elements_map(mesh, view, warp_by=warp_by, n_subdivisions=n_subdivisions)  # (H, W)
    x_roi, y_roi, width_roi, height_roi = image.roi if image.roi is not None else (0, 0, image.width, image.height)
    in_roi = numpy.zeros(element_map.shape, dtype=bool)
    in_roi[y_roi : y_roi + height_roi, x_roi : x_roi + width_roi] = True
    element_map = numpy.where(in_roi, element_map, -1)
    n_elements = mesh.n_elements
    rows, columns = numpy.nonzero(element_map >= 0)  # Row-major order
    labels = element_map[rows, columns]

    # Gray levels of the pixels, and derivatives from the interpolation function of the image
    data = numpy.asarray(image.image)
    data = data[:, :, channel] if data.ndim == 3 else data
    values = data[rows, columns].astype(numpy.float64)
    levels = numpy.rint(values).astype(numpy.int64)
    with_laplacian = image.ku >= 3 and image.kv >= 3
    orders = ((1, 0), (0, 1), (2, 0), (0, 2)) if with_laplacian else ((1, 0), (0, 1))
    pixel_points = numpy.stack((rows, columns), axis=1).astype(numpy.float64)
    derivatives = image.evaluate_at_pixel_points(pixel_points, orders)
    if image.is_color:
        derivatives = tuple(d[:, channel] for d in derivatives)
    gradient_norms = numpy.hypot(derivatives[0], derivatives[1])
    laplacians = derivatives[2] + derivatives[3] if with_laplacian else None

    areas = compute_projected_elements_areas(mesh, view, warp_by=warp_by)  # (N_e,)

    def metrics(group_labels: numpy.ndarray, n_groups: int, group_areas: numpy.ndarray) -> Dict[str, numpy.ndarray]:
        # The metrics of each group (arrays of shape (n_groups,))
        counts = numpy.bincount(group_labels, minlength=n_groups)
        empty = counts == 0
        mean = _grouped_mean(group_labels, values, counts)
        variance = _grouped_mean(group_labels, values**2, counts) - mean**2
        low, high = _grouped_percentiles(group_labels, values, counts, _CONTRAST_PERCENTILES)
        n_levels, entropy = _grouped_levels(group_labels, levels, counts)
        with numpy.errstate(invalid="ignore", divide="ignore"):
            coverage = numpy.where(group_areas > 0, counts / group_areas, numpy.nan)
            effective_bits = numpy.where(empty, numpy.nan, numpy.log2(numpy.maximum(n_levels, 1)))
        if with_laplacian:
            laplacian_mean = _grouped_mean(group_labels, laplacians, counts)
            sharpness = _grouped_mean(group_labels, laplacians**2, counts) - laplacian_mean**2
        else:
            sharpness = numpy.full(n_groups, numpy.nan)
        return {
            "n_pixels": counts,
            "coverage": coverage,
            "mean": mean,
            "std": numpy.sqrt(numpy.maximum(variance, 0.0)),
            "contrast": (high - low) / maximum,
            "saturation_low": _grouped_mean(group_labels, (values <= 0.0).astype(numpy.float64), counts),
            "saturation_high": _grouped_mean(group_labels, (values >= maximum).astype(numpy.float64), counts),
            "n_levels": n_levels,
            "effective_bits": effective_bits,
            "entropy": entropy,
            "mig": _grouped_mean(group_labels, gradient_norms, counts),
            "sharpness": sharpness,
            "speckle_size_x": numpy.full(n_groups, numpy.nan),
            "speckle_size_y": numpy.full(n_groups, numpy.nan),
        }

    elements = metrics(labels, n_elements, areas)
    whole = metrics(numpy.zeros_like(labels), 1, numpy.array([numpy.nansum(areas)]))

    # Size of the speckle: on the whole mesh, and per element (in its bounding box) if required
    gray = data.astype(numpy.float64)
    used = element_map >= 0
    whole["speckle_size_x"][0], whole["speckle_size_y"][0] = _speckle_size(gray, used)
    if element_speckle_size and labels.size > 0:
        order = numpy.argsort(labels, kind="stable")
        starts = numpy.cumsum(elements["n_pixels"]) - elements["n_pixels"]
        for element in numpy.flatnonzero(elements["n_pixels"] >= _MIN_SPECKLE_PIXELS):
            pixels = order[starts[element] : starts[element] + elements["n_pixels"][element]]
            r, c = rows[pixels], columns[pixels]
            r0, c0 = r.min(), c.min()
            box = (slice(r0, r.max() + 1), slice(c0, c.max() + 1))
            size_x, size_y = _speckle_size(gray[box], element_map[box] == element)
            elements["speckle_size_x"][element] = size_x
            elements["speckle_size_y"][element] = size_y

    mesh_metrics = ImageQualityMetrics(
        **{name: (int(value[0]) if name in ("n_pixels", "n_levels") else float(value[0])) for name, value in whole.items()}
    )
    return ImageQualityResult(
        mesh=mesh_metrics,
        elements=ImageQualityMetrics(**elements),
        element_map=element_map,
        bit_depth=bit_depth,
    )


def compute_analysis_image_quality(
    analysis: SDICAnalysis,
    frame: Integral,
    view: Integral,
    *,
    channel: Integral = 0,
    bit_depth: Optional[Integral] = None,
    element_speckle_size: bool = False,
    n_subdivisions: Optional[Integral] = None,
) -> ImageQualityResult:
    r"""
    Compute the quality of the image of a view of an analysis, seen through its mesh deformed by
    the displacement of the frame (see :func:`compute_image_quality`).

    Parameters
    ----------
    analysis : :class:`pysdic.SDICAnalysis`
        The analysis (its mesh, its views and the displacements of its frames).

    frame : Integral
        The frame, whose displacement must be set.

    view : Integral
        The index of the view in the frame.

    channel : Integral, optional (default: ``0``)
        The channel of the image, see :func:`compute_image_quality`.

    bit_depth : Optional[Integral], optional
        The bit depth of the gray levels, see :func:`compute_image_quality`.

    element_speckle_size : bool, optional (default: ``False``)
        If True, the size of the speckle is also computed per element.

    n_subdivisions : Optional[Integral], optional
        The subdivision of the elements, see :func:`compute_image_quality`.

    Returns
    -------
    :class:`ImageQualityResult`
        The metrics on the whole mesh and per element, and the elements map.

    Raises
    ------
    TypeError
        If ``analysis`` is not a :class:`pysdic.SDICAnalysis`.

    ValueError
        If the displacement of the frame is not set, or see :func:`compute_image_quality`.

    Examples
    --------
    .. code-block:: python
        :linenos:

        from pysdic.workflows import compute_analysis_image_quality

        # Evolution of the saturation during the test, in the first view of each frame
        for frame in range(analysis.n_frames):
            quality = compute_analysis_image_quality(analysis, frame, 0)
            print(frame, quality.mesh.saturation_high, quality.mesh.mig)

    """
    if not isinstance(analysis, SDICAnalysis):
        raise TypeError(f"Input 'analysis' must be a SDICAnalysis. Got type {type(analysis)}.")
    frame = _validate_integer(frame, "frame", min_value=0)
    view = _validate_integer(view, "view", min_value=0)
    return compute_image_quality(
        analysis.mesh,
        analysis.get_view(frame, view),
        warp_by=_frame_displacement(analysis, frame),
        channel=channel,
        bit_depth=bit_depth,
        element_speckle_size=element_speckle_size,
        n_subdivisions=n_subdivisions,
    )