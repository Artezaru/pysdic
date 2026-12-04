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

# Preparation of the integration points of an analysis: the size of the regular grid of points
# in each element (see IntegrationPoints.from_grid) from a target density of points per pixel,
# and the selection of the points visible in all the views.

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Dict, Optional, Sequence, Tuple

import numpy

from ..geometry.integration_points import IntegrationPoints
from ..imaging.mesh_projection import (
    compute_projected_elements_areas,
    compute_projected_elements_map,
    compute_visibility,
)
from .._validation import _validate_bool, _validate_choice, _validate_integer, _validate_real
from ..sdic.sdic_analysis import SDICAnalysis


# =============================================================================
# Internal helpers
# =============================================================================
def _frame_displacement(analysis: SDICAnalysis, frame: int) -> numpy.ndarray:
    # The displacement of a frame, which must be set (no hidden zero displacement)
    if not analysis.has_displacement(frame):
        raise ValueError(
            f"The displacement of the frame {frame} is not set: set it before (e.g. "
            f"analysis.set_zero_displacement({frame}))."
        )
    return analysis.get_displacement(frame)


def _check_surface(mesh, feature: str) -> None:
    # The workflows on the images need a surface mesh (K = 2)
    if not mesh.is_surface:
        raise ValueError(
            f"'{feature}' is only defined for a surface mesh (K = 2). Got element type '{mesh.element_type}' "
            f"with K={mesh.n_topological_dimensions}."
        )


# =============================================================================
# Size of the grid of integration points
# =============================================================================
def compute_grid_size(
    analysis: SDICAnalysis,
    density: Real,
    *,
    frame: Integral = 0,
    statistic: str = "max",
    occlusions: bool = False,
    n_subdivisions: Optional[Integral] = None,
) -> int:
    r"""
    Compute the grid size :math:`n` of :meth:`pysdic.IntegrationPoints.from_grid` giving a
    target density of points per pixel in the views of a frame.

    The area :math:`A_e` (pixels²) of each element is computed in each view of the frame, with
    the displacement of the frame, and the largest one over the views is kept:

    - ``occlusions=False`` (default): the projected area of the element (see
      :func:`pysdic.compute_projected_elements_areas`, exact), visible or not;
    - ``occlusions=True``: the number of pixels seeing the element (see
      :func:`pysdic.compute_projected_elements_map`, raster with the occlusions), i.e. the
      area of its visible part. The elements seen by no pixel in any view are ignored.

    The grid size is

    .. math::

        n = \left\lceil \sqrt{\rho \, A} \right\rceil

    with :math:`\rho` the density and :math:`A` a statistic of the areas :math:`A_e` over the
    elements: with ``"max"``, every element gets at least the density in every view.

    .. note::

        With ``occlusions=False``, a hidden element also has an area: a large hidden element
        can increase :math:`n` for nothing with ``"max"``. Use ``occlusions=True`` for a scene
        with occlusions (and :func:`select_visible_integration_points` to remove the hidden
        points).

    Parameters
    ----------
    analysis : :class:`pysdic.SDICAnalysis`
        The analysis, with the displacement of ``frame`` set.

    density : Real
        The target number of points per pixel (strictly positive), e.g. 1 for about one point
        per pixel.

    frame : Integral, optional (default: ``0``)
        The frame whose views give the projected areas.

    statistic : str, optional (default: ``"max"``)
        ``"max"``, ``"median"`` or ``"mean"`` of the areas over the elements.

    occlusions : bool, optional (default: ``False``)
        If True, the area of an element is the number of pixels seeing it (its visible part).

    n_subdivisions : Optional[Integral], optional
        The subdivision of the elements used by the rasterization with ``occlusions=True`` (see
        :func:`pysdic.compute_projected_elements_map`). By default, the order of the element.

    Returns
    -------
    int
        The grid size :math:`n \geq 1`.

    Raises
    ------
    ValueError
        If the mesh is not a surface mesh, the frame has no view, its displacement is not set, or
        no element has a finite area.

    """
    if not isinstance(analysis, SDICAnalysis):
        raise TypeError(f"Input 'analysis' must be a SDICAnalysis. Got type {type(analysis)}.")
    density = _validate_real(density, "density", positive=True, finite=True)
    frame = _validate_integer(frame, "frame", min_value=0)
    statistic = _validate_choice(statistic, "statistic", ("max", "median", "mean"))
    occlusions = _validate_bool(occlusions, "occlusions")
    mesh = analysis.mesh
    _check_surface(mesh, "pysdic.workflows.compute_grid_size")
    if analysis.n_views(frame) == 0:
        raise ValueError(f"The frame {frame} has no view.")
    displacement = _frame_displacement(analysis, frame)

    def element_areas(view) -> numpy.ndarray:
        # Projected areas, or number of pixels seeing each element (NaN if none)
        if not occlusions:
            return compute_projected_elements_areas(mesh, view, warp_by=displacement)
        element_map = compute_projected_elements_map(mesh, view, warp_by=displacement, n_subdivisions=n_subdivisions)
        n_pixels = numpy.bincount(element_map[element_map >= 0], minlength=mesh.n_elements).astype(numpy.float64)
        return numpy.where(n_pixels > 0, n_pixels, numpy.nan)

    areas = numpy.stack([element_areas(view) for view in analysis.get_views(frame)])  # (n_views, N_e)
    with numpy.errstate(invalid="ignore"):
        areas = numpy.nanmax(numpy.where(numpy.isfinite(areas), areas, numpy.nan), axis=0)  # (N_e,)
    areas = areas[numpy.isfinite(areas)]
    if areas.size == 0:
        raise ValueError(f"No element has a finite projected area in the views of the frame {frame}.")
    area = {"max": numpy.max, "median": numpy.median, "mean": numpy.mean}[statistic](areas)
    return max(1, int(numpy.ceil(numpy.sqrt(density * area))))


# =============================================================================
# Visible integration points
# =============================================================================
@dataclass(frozen=True)
class VisibleIntegrationPointsResult:
    r"""
    The integration points visible in all the views of the selected frames, returned by
    :func:`select_visible_integration_points`.

    Attributes
    ----------
    integration_points : :class:`pysdic.IntegrationPoints`
        The visible points (weights and properties kept), to give to the terms.

    mask : numpy.ndarray
        The boolean mask :math:`(N_p,)` of the visible points among the input points.

    visibility : Dict[Tuple[int, int], numpy.ndarray]
        For each view ``(frame, view)``, the boolean mask :math:`(N_p,)` of the input points
        visible in this view (to find the view that removes points).

    """

    integration_points: IntegrationPoints
    mask: numpy.ndarray
    visibility: Dict[Tuple[int, int], numpy.ndarray]

    @property
    def n_removed(self) -> int:
        r"""The number of removed points."""
        return int(self.mask.size - numpy.count_nonzero(self.mask))


def select_visible_integration_points(
    analysis: SDICAnalysis,
    integration_points: IntegrationPoints,
    *,
    frames: Optional[Sequence[Integral]] = None,
    tolerance: Optional[Real] = None,
    method: str = "raycast",
    n_subdivisions: Optional[Integral] = None,
) -> VisibleIntegrationPointsResult:
    r"""
    Select the integration points visible in all the views of some frames of an analysis.

    A point of a surface mesh (:math:`K = 2`) of dimension :math:`E = 2` or :math:`3` is kept if
    it is located in the mesh and, in every view ``(f, v)`` of the frames, with the mesh
    deformed by the displacement of the frame :math:`f`:

    - **3D mesh**: it is visible (see :func:`pysdic.compute_visibility`): projected in the
      domain of the pixel centers and in the ROI of the image, and not hidden by the mesh,
      exactly (``method="raycast"``) or with the rasterization of the mesh
      (``method="raster"``, fast, approximate close to the silhouettes of the occlusions);
    - **2D mesh**: its gray level is finite (projected in the ROI of the image), the plane
      cannot hide itself.

    Use it before building a :class:`pysdic.SDICCorrelationTerm`: the term does not handle the
    occlusions, and a point out of a ROI gives NaN residuals.

    .. important::

        A 3D mesh with ``method="raycast"`` requires the optional package ``open3d``
        (``pip install open3d``).

    Parameters
    ----------
    analysis : :class:`pysdic.SDICAnalysis`
        The analysis, with the displacements of the frames set.

    integration_points : :class:`pysdic.IntegrationPoints`
        The points to select, consistent with the mesh of the analysis.

    frames : Optional[Sequence[Integral]], optional
        The frames whose views are checked. By default, all the frames with views.

    tolerance : Optional[Real], optional
        The tolerance of the occlusions (3D mesh), see :func:`pysdic.compute_visibility`.

    method : str, optional (default: ``"raycast"``)
        ``"raycast"`` (exact) or ``"raster"`` (approximate) test of the occlusions (3D mesh),
        see :func:`pysdic.compute_visibility`.

    n_subdivisions : Optional[Integral], optional
        The subdivision of the elements of the test of the occlusions (3D mesh), see
        :func:`pysdic.compute_visibility`. By default, the order of the element.

    Returns
    -------
    :class:`VisibleIntegrationPointsResult`
        The visible points, their mask and the visibility in each view.

    Raises
    ------
    ValueError
        If the mesh is not a surface mesh of dimension 2 or 3, a frame has no view or no
        displacement set, ``method`` is unknown, or the integration points are not consistent
        with the mesh.

    IndexError
        If a point refers to an element out of the mesh (see
        :meth:`pysdic.Mesh.validate_integration_points`).

    Examples
    --------
    .. code-block:: python

        from pysdic import IntegrationPoints
        from pysdic.workflows import select_visible_integration_points

        grid = IntegrationPoints.from_grid(analysis.mesh.element_type, analysis.mesh.n_elements, 6)
        selection = select_visible_integration_points(analysis, grid)
        print(f"{selection.n_removed} hidden points removed")
        integration_points = selection.integration_points

    """
    if not isinstance(analysis, SDICAnalysis):
        raise TypeError(f"Input 'analysis' must be a SDICAnalysis. Got type {type(analysis)}.")
    mesh = analysis.mesh
    _check_surface(mesh, "pysdic.workflows.select_visible_integration_points")
    if mesh.n_dimensions not in (2, 3):
        raise ValueError(
            f"'pysdic.workflows.select_visible_integration_points' is only defined for a mesh of dimension E = 2 "
            f"or 3. Got E={mesh.n_dimensions}."
        )
    mesh.validate_integration_points(integration_points)
    method = _validate_choice(method, "method", ("raycast", "raster"))
    if frames is None:
        frames = [frame for frame in range(analysis.n_frames) if analysis.n_views(frame) > 0]
    else:
        frames = [_validate_integer(frame, "frame of 'frames'", min_value=0) for frame in frames]
        empty = [frame for frame in frames if analysis.n_views(frame) == 0]
        if empty:
            raise ValueError(f"The frames {empty} have no view.")

    mask = numpy.asarray(integration_points.is_located(), dtype=bool).copy()
    visibility = {}
    for frame in frames:
        displacement = _frame_displacement(analysis, frame)
        if mesh.n_dimensions == 3:
            for index, view in enumerate(analysis.get_views(frame)):
                visibility[(frame, index)] = compute_visibility(
                    mesh, integration_points, view, warp_by=displacement, tolerance=tolerance, method=method,
                    n_subdivisions=n_subdivisions,
                )
        elif mesh.n_dimensions == 2:
            points = mesh.compute_property_interpolation(
                analysis.get_deformed_coordinates(frame), integration_points, allow_unlocated_points=True
            )
            for index, view in enumerate(analysis.get_views(frame)):
                gray_levels = view.image_project(points).gray_levels
                visibility[(frame, index)] = mask & numpy.isfinite(gray_levels).all(axis=1)
        else:
            raise RuntimeError(f"[INTERNAL] No visibility test in dimension E={mesh.n_dimensions}.")
        for index in range(analysis.n_views(frame)):
            mask &= visibility[(frame, index)]

    return VisibleIntegrationPointsResult(
        integration_points=integration_points.filter_points(mask),
        mask=mask,
        visibility=visibility,
    )