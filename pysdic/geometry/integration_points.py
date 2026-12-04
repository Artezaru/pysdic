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

from __future__ import annotations

from collections.abc import Mapping
from typing import Optional, Tuple, Dict, Any, Union
from numpy.typing import ArrayLike
from numbers import Integral

import numpy

from ..core.property_container import PropertyContainer
from ..core.lockable import LockableMixin
from ..core.serialization import (
    JsonSerializerMixin,
    NpzSerializerMixin,
    Hdf5SerializerMixin,
)
from .._validation import (
    _validate_bool,
    _validate_choice,
    _validate_integer,
    _as_array,
    _as_integer_array,
    _as_bool_mask,
    _as_index_array,
)
from ..fem._validation import _validate_element_type
from ..fem.gauss_points import get_gauss_points
from ..fem.grid_points import get_grid_points


class IntegrationPoints(LockableMixin, JsonSerializerMixin, NpzSerializerMixin, Hdf5SerializerMixin):
    r"""
    A set of :math:`N_p` integration points located in the elements of a mesh.

    Each point is defined by the index of its element and its natural coordinates
    :math:`\Xi = (\xi, \eta, ...)` in the reference element. There are :math:`K`
    natural coordinates, the topological dimension of the elements (1 for segments, 2
    for triangles and quadrangles). Each point also has a weight (e.g. a Gauss
    quadrature weight).

    Each point can carry additional properties stored in a
    :class:`pysdic.core.property_container.PropertyContainer`, accessible through the ``properties`` attribute
    or directly with ``integration_points[name]``.

    A point outside the mesh is **unlocated**: its element index is ``-1``. Only the
    element index defines the location: the natural coordinates of an unlocated point
    are ignored by the :mod:`pysdic.fem` functions (the methods of this class set them
    to ``numpy.nan``).

    .. note::

        The arrays are copied when they are set and stored as ``numpy.float64``
        (natural coordinates, weights) and ``numpy.int64`` (element indices) arrays.
        The attributes return read-only views: to change the values, assign a new
        array.

    .. important::

        The integration points do not know their mesh: use
        :meth:`pysdic.Mesh.validate_integration_points` to check that they are
        consistent with a mesh (topological dimension and element indices).

    .. important::

        The properties are stored in a :class:`pysdic.core.property_container.PropertyContainer` with
        ``force_2d=True``, i.e. as 2D arrays of shape :math:`(N_p, P)`: a 1D array of shape
        :math:`(N_p,)` is stored (and read back) with shape :math:`(N_p, 1)`. A container given by the
        user with other settings is accepted, but some operations may behave
        unexpectedly.

    Parameters
    ----------
    natural_coordinates: ArrayLike
        An array of shape :math:`(N_p, K)` with the natural coordinates of the points.
        A 1D array of shape :math:`(N_p,)` is accepted if ``n_topological_dimensions=1``.

    element_indices: ArrayLike
        An integer array of shape :math:`(N_p,)` with the index of the element of each
        point, or ``-1`` for an unlocated point. Floats are accepted only if they are
        integral (no truncation).

    weights: Optional[ArrayLike], optional (default: ``None``)
        An array of shape :math:`(N_p,)` with the finite and non-negative weights of
        the points. By default, all the weights are 1.

    n_topological_dimensions: Optional[Integral], optional (default: ``None``)
        The topological dimension :math:`K`. By default, it is inferred from the shape
        of ``natural_coordinates``. If given, it must match this shape.

    properties: Optional[Union[Dict[str, ArrayLike], PropertyContainer]], optional
        The properties of the points:

        - a dictionary mapping names to arrays of shape :math:`(N_p, \dots)`, which
          are copied into a new :class:`pysdic.core.property_container.PropertyContainer`,
        - or a :class:`pysdic.core.property_container.PropertyContainer` with :math:`N = N_p`, which is
          **shared** (not copied).


    Notes
    -----
    ``len(integration_points)`` gives the number of points :math:`N_p`, while
    ``integration_points[name]``, ``name in integration_points`` and
    ``iter(integration_points)`` refer to the properties.

    The methods never modify the integration points in place: the methods that change
    the points return new integration points. Only the setters (same number of points) and
    the properties modify existing integration points.

    **Filtering.** These methods select points and **reject** the others:

    - by point: :meth:`filter_points` (boolean mask), :meth:`remove_points` and
      :meth:`keep_points` (indices), and :meth:`remove_unlocated`,
    - by element: :meth:`filter_elements` (boolean mask), :meth:`remove_elements` and
      :meth:`keep_elements` (element indices).

    The parameter ``unlocate`` sets what happens to the rejected points:

    - ``unlocate=False`` (default): they are **removed**, :math:`N_p` decreases,
    - ``unlocate=True``: they are **unlocated**, :math:`N_p` is unchanged (element index
      ``-1``, natural coordinates ``numpy.nan``, weights and properties kept).

    The element methods also **require** the parameter ``renumber``: ``False`` to select
    points on an unchanged mesh, ``True`` to follow the same operation on the mesh (the
    element indices of the kept points are renumbered). They never affect the unlocated
    points: use :meth:`remove_unlocated` to remove them.

    .. note::

        Integration points can be locked by an object of the package that uses them (for
        example a term built with :func:`pysdic.build_sdic_term`, which computes the shape
        functions of the points once, see :class:`pysdic.core.lockable.LockableMixin`): the
        setters ``natural_coordinates``, ``element_indices`` and ``weights`` then raise a
        :class:`RuntimeError` explaining why. The locked points can still be read and used
        everywhere, and their properties can be modified. A copy (``copy``) is always
        unlocked.

    """

    __slots__ = [
        "_natural_coordinates",
        "_element_indices",
        "_weights",
        "_properties",
    ]

    def __init__(
        self,
        natural_coordinates: ArrayLike,
        element_indices: ArrayLike,
        *,
        weights: Optional[ArrayLike] = None,
        n_topological_dimensions: Optional[Integral] = None,
        properties: Optional[Union[Dict[str, ArrayLike], PropertyContainer]] = None,
    ) -> None:
        n_topological_dimensions = _validate_integer(
            n_topological_dimensions, "n_topological_dimensions", min_value=1, allow_none=True
        )
        natural_coordinates = self._as_natural_coordinates(
            natural_coordinates, n_topological_dimensions
        )
        N = natural_coordinates.shape[0]
        element_indices = self._as_element_indices(element_indices, N)
        weights = self._as_weights(weights, N)

        if properties is None:
            props = PropertyContainer(N=N, force_2d=True)
        elif isinstance(properties, PropertyContainer):
            if properties.N != N:
                raise ValueError(
                    f"The number of entities in 'properties' must match the number of "
                    f"integration points. Got N={properties.N} for properties and N_p={N} "
                    f"for integration points."
                )
            props = properties
        elif isinstance(properties, Mapping):
            props = PropertyContainer(N=N, properties=properties, force_2d=True)
        else:
            raise TypeError(
                f"Input 'properties' must be None, a dictionary of arrays or a "
                f"PropertyContainer. Got type {type(properties)}."
            )

        self._natural_coordinates = natural_coordinates
        self._element_indices = element_indices
        self._weights = weights
        self._properties = props
        self.validate(recursive=True)

    @staticmethod
    def _as_natural_coordinates(value: ArrayLike, n_topological_dimensions: Optional[int]) -> numpy.ndarray:
        # Copy the input to a (N_p, K) float64 array (NaN allowed for unlocated points).
        # 1D input is only accepted for K = 1.
        natural_coordinates = _as_array(
            value, "natural_coordinates", numpy.float64,
            shape=(None, n_topological_dimensions),
            shape_hint="(N_p, K)" if n_topological_dimensions is None else f"(N_p, {n_topological_dimensions})",
            finite=False, accept_1d_as_column=(n_topological_dimensions == 1), copy=True,
        )
        if natural_coordinates.shape[1] == 0:
            raise ValueError(
                "Input 'natural_coordinates' must have at least one dimension (K >= 1)."
            )
        return natural_coordinates

    @staticmethod
    def _as_element_indices(value: ArrayLike, n_points: int) -> numpy.ndarray:
        # Copy the input to a (N_p,) int64 array of indices >= -1
        element_indices = _as_integer_array(
            value, "element_indices", shape=(n_points,), shape_hint=f"({n_points},)", copy=True
        )
        if element_indices.size > 0 and element_indices.min() < -1:
            raise ValueError(
                f"Input 'element_indices' must contain element indices >= 0, or -1 for "
                f"unlocated points. Got a minimum index of {element_indices.min()}."
            )
        return element_indices

    @staticmethod
    def _as_weights(value: Optional[ArrayLike], n_points: int) -> numpy.ndarray:
        # Copy the input to a (N_p,) float64 array of finite non-negative weights (1 by default)
        if value is None:
            return numpy.ones(n_points, dtype=numpy.float64)
        weights = _as_array(
            value, "weights", numpy.float64, shape=(n_points,), shape_hint=f"({n_points},)",
            finite=True, copy=True,
        )
        if weights.size > 0 and weights.min() < 0:
            raise ValueError(
                f"Input 'weights' must contain non-negative values. Got a minimum weight "
                f"of {weights.min()}."
            )
        return weights

    def validate(self, *, recursive: bool = True) -> None:
        r"""
        Validate the integrity of the integration points.

        The following conditions are checked:

        - The natural coordinates are a ``numpy.float64`` array of shape
          :math:`(N_p, K)` with :math:`K \geq 1`.
        - The element indices are a ``numpy.int64`` array of shape :math:`(N_p,)` with
          values :math:`\geq -1`.
        - The weights are a ``numpy.float64`` array of shape :math:`(N_p,)` with finite
          non-negative values.
        - The properties are a :class:`pysdic.core.property_container.PropertyContainer` with
          :math:`N = N_p`.

        Parameters
        ----------
        recursive: bool, optional (default: ``True``)
            If True, the property container is also validated (see
            :meth:`pysdic.core.property_container.PropertyContainer.validate`).

        Raises
        ------
        TypeError
            If an attribute has a wrong type.

        ValueError
            If an attribute has a wrong shape or value.

        """
        recursive = _validate_bool(recursive, "recursive")

        # --- natural coordinates: 2D float64 array of shape (Np, K) ---
        if not isinstance(self._natural_coordinates, numpy.ndarray):
            raise TypeError("[IntegrationPoints validate] natural_coordinates should be a numpy ndarray.")
        if self._natural_coordinates.ndim != 2 or self._natural_coordinates.shape[1] == 0:
            raise ValueError(
                f"[IntegrationPoints validate] natural_coordinates should be a 2D array of "
                f"shape (Np, K) with K >= 1. Got shape {self._natural_coordinates.shape}."
            )
        if self._natural_coordinates.dtype != numpy.float64:
            raise TypeError(
                f"[IntegrationPoints validate] natural_coordinates should have dtype "
                f"float64. Got {self._natural_coordinates.dtype}."
            )
        N = self._natural_coordinates.shape[0]

        # --- element indices: int64 array of shape (Np,) with values >= -1 ---
        if not isinstance(self._element_indices, numpy.ndarray):
            raise TypeError("[IntegrationPoints validate] element_indices should be a numpy ndarray.")
        if self._element_indices.shape != (N,):
            raise ValueError(
                f"[IntegrationPoints validate] element_indices should have shape ({N},). "
                f"Got shape {self._element_indices.shape}."
            )
        if self._element_indices.dtype != numpy.int64:
            raise TypeError(
                f"[IntegrationPoints validate] element_indices should have dtype int64. "
                f"Got {self._element_indices.dtype}."
            )
        if N > 0 and self._element_indices.min() < -1:
            raise ValueError(
                f"[IntegrationPoints validate] element_indices should be >= -1. "
                f"Minimum index found: {self._element_indices.min()}."
            )

        # --- weights: float64 array of shape (Np,) with finite non-negative values ---
        if not isinstance(self._weights, numpy.ndarray):
            raise TypeError("[IntegrationPoints validate] weights should be a numpy ndarray.")
        if self._weights.shape != (N,):
            raise ValueError(
                f"[IntegrationPoints validate] weights should have shape ({N},). "
                f"Got shape {self._weights.shape}."
            )
        if self._weights.dtype != numpy.float64:
            raise TypeError(
                f"[IntegrationPoints validate] weights should have dtype float64. "
                f"Got {self._weights.dtype}."
            )
        if not numpy.all(numpy.isfinite(self._weights)) or (N > 0 and self._weights.min() < 0):
            raise ValueError(
                "[IntegrationPoints validate] weights should be finite and non-negative."
            )

        # --- properties: PropertyContainer with the same number of points ---
        if not isinstance(self._properties, PropertyContainer):
            raise TypeError("[IntegrationPoints validate] properties should be a PropertyContainer.")
        if self._properties.N != N:
            raise ValueError(
                f"[IntegrationPoints validate] The number of entities in properties should "
                f"match the number of points. Got N={self._properties.N} for properties and "
                f"N_p={N} for points."
            )

        if recursive:
            self._properties.validate()

    # ==========================
    # API interface
    # ==========================
    @property
    def natural_coordinates(self) -> numpy.ndarray:
        r"""
        [Get/Set] The natural coordinates of the points, an array of shape
        :math:`(N_p, K)`.

        The getter returns a read-only view. The setter copies the given array, whose
        shape must be :math:`(N_p, K)`. The setter is refused (``RuntimeError``) if the
        integration points are locked.

        Parameters
        ----------
        value: ArrayLike
            An array of shape :math:`(N_p, K)`. A 1D array of shape :math:`(N_p,)` is
            accepted if :math:`K = 1`.

        Returns
        -------
        numpy.ndarray
            A read-only view of shape :math:`(N_p, K)` on the natural coordinates.

        """
        view = self._natural_coordinates.view()
        view.flags.writeable = False
        return view

    @natural_coordinates.setter
    def natural_coordinates(self, value: ArrayLike) -> None:
        self._check_unlocked("set the natural coordinates")
        natural_coordinates = self._as_natural_coordinates(value, self.n_topological_dimensions)
        if natural_coordinates.shape[0] != self.n_points:
            raise ValueError(
                f"Input 'natural_coordinates' must keep the number of points "
                f"N_p={self.n_points}. Got {natural_coordinates.shape[0]} points. Consider "
                f"using the filter/concatenate methods to change the number of points."
            )
        self._natural_coordinates = natural_coordinates

    @property
    def element_indices(self) -> numpy.ndarray:
        r"""
        [Get/Set] The element index of each point (``-1`` for an unlocated point), an
        array of shape :math:`(N_p,)`.

        The getter returns a read-only view. The setter copies the given array. The
        setter is refused (``RuntimeError``) if the integration points are locked.

        Parameters
        ----------
        value: ArrayLike
            An integer array of shape :math:`(N_p,)` with values :math:`\geq -1`.

        Returns
        -------
        numpy.ndarray
            A read-only view of shape :math:`(N_p,)` on the element indices.

        """
        view = self._element_indices.view()
        view.flags.writeable = False
        return view

    @element_indices.setter
    def element_indices(self, value: ArrayLike) -> None:
        self._check_unlocked("set the element indices")
        self._element_indices = self._as_element_indices(value, self.n_points)

    @property
    def weights(self) -> numpy.ndarray:
        r"""
        [Get/Set] The weights of the points, an array of shape :math:`(N_p,)`.

        The getter returns a read-only view. The setter copies the given array. The
        setter is refused (``RuntimeError``) if the integration points are locked.

        Parameters
        ----------
        value: Optional[ArrayLike]
            An array of shape :math:`(N_p,)` with finite non-negative values, or
            ``None`` to set all the weights to 1.

        Returns
        -------
        numpy.ndarray
            A read-only view of shape :math:`(N_p,)` on the weights.

        """
        view = self._weights.view()
        view.flags.writeable = False
        return view

    @weights.setter
    def weights(self, value: Optional[ArrayLike]) -> None:
        self._check_unlocked("set the weights")
        self._weights = self._as_weights(value, self.n_points)

    @property
    def n_topological_dimensions(self) -> int:
        r"""
        [Get] The topological dimension :math:`K` of the elements.

        Returns
        -------
        int
            The number of natural coordinates.

        """
        return self._natural_coordinates.shape[1]

    @property
    def n_points(self) -> int:
        r"""
        [Get] The number of points :math:`N_p` (located or not).

        Returns
        -------
        int
            The number of points.

        """
        return self._natural_coordinates.shape[0]

    def __len__(self) -> int:
        r"""Return the number of points :math:`N_p`."""
        return self.n_points

    def is_located(self) -> numpy.ndarray:
        r"""
        Check which points are located in an element (element index :math:`\neq -1`).

        Returns
        -------
        numpy.ndarray
            A boolean array of shape :math:`(N_p,)`, True for the located points.

        """
        return self._element_indices != -1

    @property
    def n_located(self) -> int:
        r"""
        [Get] The number of points located in an element (element index
        :math:`\neq -1`).

        Returns
        -------
        int
            The number of located points.

        """
        return int(numpy.count_nonzero(self.is_located()))

    @property
    def shape(self) -> Tuple[int, int]:
        r"""
        [Get] The shape :math:`(N_p, K)` of the natural coordinates.

        Returns
        -------
        Tuple[int, int]
            The number of points and the topological dimension.

        """
        return (self.n_points, self.n_topological_dimensions)

    @property
    def properties(self) -> PropertyContainer:
        r"""
        [Get] The properties of the points.

        Returns
        -------
        :class:`pysdic.core.property_container.PropertyContainer`
            The property container (not a copy).

        """
        return self._properties

    def __getitem__(self, key):
        r"""Shortcut for ``integration_points.properties[key]``."""
        return self._properties[key]

    def __setitem__(self, key, value):
        r"""Shortcut for ``integration_points.properties[key] = value``."""
        self._properties[key] = value

    def __delitem__(self, key):
        r"""Shortcut for ``del integration_points.properties[key]``."""
        del self._properties[key]

    def __contains__(self, key):
        r"""Shortcut for ``key in integration_points.properties``."""
        return key in self._properties

    def __iter__(self):
        r"""Shortcut for ``iter(integration_points.properties)`` (iterates over the names)."""
        return iter(self._properties)

    @property
    def n_properties(self) -> int:
        r"""
        [Get] The number of properties of the points.

        Returns
        -------
        int
            The number of properties.

        """
        return self._properties.n_properties

    def __repr__(self) -> str:
        string = (
            f"IntegrationPoints(n_points={self.n_points}, n_located={self.n_located}, "
            f"n_topological_dimensions={self.n_topological_dimensions})"
        )
        for key in self._properties.keys():
            string += f"\n  - Property: '{key}' with shape {self._properties.get_shape(key)}"
        return string

    # ==========================
    # Creation and I/O Methods
    # ==========================
    @classmethod
    def from_gauss_points(cls, element_type: str, n_elements: Integral) -> IntegrationPoints:
        r"""
        Create the Gauss quadrature points of all the elements of a mesh.

        The :math:`N_{gp}` Gauss points of the element type (see
        :func:`pysdic.fem.get_gauss_points`) are repeated for each element, with their
        quadrature weights. The points are sorted by element: the points
        :math:`e N_{gp}` to :math:`(e + 1) N_{gp} - 1` belong to the element :math:`e`.

        Parameters
        ----------
        element_type: str
            The type of the elements (case insensitive, see
            :class:`pysdic.Connectivity`).

        n_elements: Integral
            The number of elements :math:`N_e` of the mesh (non-negative).

        Returns
        -------
        :class:`pysdic.IntegrationPoints`
            :math:`N_p = N_e N_{gp}` integration points, all located.

        Examples
        --------
        .. code-block:: python
            :linenos:

            from pysdic import IntegrationPoints

            integration_points = IntegrationPoints.from_gauss_points("quadrangle_4", 2)
            print(integration_points.element_indices)  # [0 0 0 0 1 1 1 1]
            print(integration_points.weights)          # [1. 1. 1. 1. 1. 1. 1. 1.]

        """
        element_type = _validate_element_type(element_type)
        n_elements = _validate_integer(n_elements, "n_elements", min_value=0)

        gauss_points, gauss_weights = get_gauss_points(element_type, return_weights=True)
        n_gauss = gauss_points.shape[0]
        return cls(
            natural_coordinates=numpy.tile(gauss_points, (n_elements, 1)),
            element_indices=numpy.repeat(numpy.arange(n_elements), n_gauss),
            weights=numpy.tile(gauss_weights, n_elements),
            n_topological_dimensions=gauss_points.shape[1],
        )

    @classmethod
    def from_grid(
        cls, element_type: str, n_elements: Integral, n: Integral, *, weights: str = "area"
    ) -> IntegrationPoints:
        r"""
        Create a regular grid of :math:`n^K` points in each element of a mesh.

        The grid points of the element type (see :func:`pysdic.fem.get_grid_points`: each edge
        of the reference element is divided into :math:`n` segments, and a point is placed at
        the center of each cell) are repeated for each element. The points are sorted by
        element: the points :math:`e n^K` to :math:`(e + 1) n^K - 1` belong to the element
        :math:`e`. The weight of each point is:

        - ``weights="area"`` (default): the measure of its cell in the reference element
          (midpoint rule), so that the weights of an element sum to the measure of the
          reference element, as the Gauss weights;
        - ``weights="unit"``: :math:`1.0`, each point counts the same in the sums over the
          points (e.g. a correlation over the pixels).

        .. seealso::

            - :meth:`from_gauss_points` for the Gauss quadrature points.
            - :meth:`filter_elements` (``renumber=False``) to keep the points of some
              elements only.

        Parameters
        ----------
        element_type: str
            The type of the elements (case insensitive, see
            :class:`pysdic.Connectivity`).

        n_elements: Integral
            The number of elements :math:`N_e` of the mesh (non-negative).

        n: Integral
            The number of subdivisions of each edge of the reference element
            (:math:`n \geq 1`): :math:`n^2` points per element for a surface element.

        weights: str, optional (default: ``"area"``)
            ``"area"`` for the measure of the cell of each point, ``"unit"`` for :math:`1.0`.

        Returns
        -------
        :class:`pysdic.IntegrationPoints`
            :math:`N_p = N_e n^K` integration points, all located.

        Examples
        --------
        .. code-block:: python
            :linenos:

            from pysdic import IntegrationPoints

            integration_points = IntegrationPoints.from_grid("quadrangle_4", mesh.n_elements, 6)  # 36 points per element

            # Only in some elements (e.g. a boolean mask of the elements to keep)
            integration_points = integration_points.filter_elements(mask, renumber=False)

        """
        element_type = _validate_element_type(element_type)
        n_elements = _validate_integer(n_elements, "n_elements", min_value=0)
        weights = _validate_choice(weights, "weights", ("area", "unit"))

        grid_points, grid_weights = get_grid_points(element_type, n, return_weights=True)
        n_grid = grid_points.shape[0]
        return cls(
            natural_coordinates=numpy.tile(grid_points, (n_elements, 1)),
            element_indices=numpy.repeat(numpy.arange(n_elements), n_grid),
            weights=numpy.tile(grid_weights, n_elements) if weights == "area" else None,
            n_topological_dimensions=grid_points.shape[1],
        )

    @classmethod
    def from_dict(cls, data: Dict[str, Any], *, load_properties: bool = True) -> IntegrationPoints:
        r"""
        Create integration points from a dictionary.

        The dictionary must contain the keys ``"natural_coordinates"`` (shape
        :math:`(N_p, K)`) and ``"element_indices"`` (shape :math:`(N_p,)`), and may
        contain the key ``"weights"`` (shape :math:`(N_p,)`, all 1 if missing). The
        properties are read from the keys ``"_property/{property_name}"``.

        .. note::

            The dictionary is flat (one level), as required by the NPZ format. See
            :class:`pysdic.core.serialization.NpzSerializerMixin`.

        Parameters
        ----------
        data: Dict[str, Any]
            The dictionary to read.

        load_properties: bool, optional (default: ``True``)
            If False, the properties are ignored.

        Returns
        -------
        :class:`pysdic.IntegrationPoints`
            The new integration points.

        """
        if not isinstance(data, Mapping):
            raise TypeError(f"Input 'data' must be a dictionary. Got type {type(data)}.")
        for key, shape in (("natural_coordinates", "(N_p, K)"), ("element_indices", "(N_p,)")):
            if key not in data:
                raise ValueError(f"Input dictionary must contain a key '{key}' with shape {shape}.")
        load_properties = _validate_bool(load_properties, "load_properties")

        properties = {}
        if load_properties:
            prefix = "_property/"
            for key in data:
                if isinstance(key, str) and key.startswith(prefix):
                    properties[key[len(prefix):]] = data[key]

        return cls(
            natural_coordinates=data["natural_coordinates"],
            element_indices=data["element_indices"],
            weights=data.get("weights"),
            properties=properties,
        )

    def to_dict(self, *, save_properties: bool = True) -> Dict[str, Any]:
        r"""
        Convert the integration points to a flat dictionary.

        The natural coordinates, element indices and weights are stored under the keys
        ``"natural_coordinates"``, ``"element_indices"`` and ``"weights"``, and the
        properties under the keys ``"_property/{property_name}"``. All the arrays are
        copies.

        .. note::

            The dictionary is flat (one level), as required by the NPZ format. See
            :class:`pysdic.core.serialization.NpzSerializerMixin`.

        Parameters
        ----------
        save_properties: bool, optional (default: ``True``)
            If False, the properties are not included.

        Returns
        -------
        Dict[str, Any]
            The dictionary representation of the integration points.

        """
        save_properties = _validate_bool(save_properties, "save_properties")

        data = {
            "natural_coordinates": self._natural_coordinates.copy(),
            "element_indices": self._element_indices.copy(),
            "weights": self._weights.copy(),
        }
        if save_properties:
            for key, values in self._properties.to_dict().items():
                data[f"_property/{key}"] = values
        return data

    # =======================
    # Structure Methods
    # =======================
    def _new(
        self,
        natural_coordinates: numpy.ndarray,
        element_indices: numpy.ndarray,
        weights: numpy.ndarray,
        properties: Optional[PropertyContainer],
    ) -> IntegrationPoints:
        # New instance with the same topological dimension (the arrays are copied by the constructor)
        return self.__class__(
            natural_coordinates=natural_coordinates,
            element_indices=element_indices,
            weights=weights,
            n_topological_dimensions=self.n_topological_dimensions,
            properties=properties,
        )

    def concatenate(
        self, other: IntegrationPoints, *, propagate_properties: bool = True
    ) -> IntegrationPoints:
        r"""
        Concatenate two sets of integration points (the points of ``other`` come after).

        .. note::

            The element indices are not shifted: both sets must refer to the same mesh.

        The properties are concatenated with :meth:`pysdic.core.property_container.PropertyContainer.concatenate`:
        a property present in only one set is completed with ``numpy.nan`` for the points
        of the other one (integer and boolean properties are then promoted to float).

        Parameters
        ----------
        other: :class:`pysdic.IntegrationPoints`
            The integration points to append, with the same :math:`K`.

        propagate_properties: bool, optional (default: ``True``)
            If False, the new integration points have no properties.

        Returns
        -------
        :class:`pysdic.IntegrationPoints`
            New integration points with :math:`N_p + N_p^{other}` points.

        """
        if not isinstance(other, IntegrationPoints):
            raise TypeError(f"Input 'other' must be an IntegrationPoints. Got type {type(other)}.")
        propagate_properties = _validate_bool(propagate_properties, "propagate_properties")
        if self.n_topological_dimensions != other.n_topological_dimensions:
            raise ValueError(
                f"IntegrationPoints instances must have the same topological dimension to "
                f"be concatenated. Got K={self.n_topological_dimensions} and "
                f"K={other.n_topological_dimensions}."
            )

        concatenated_properties = None
        if propagate_properties:
            concatenated_properties = self._properties.concatenate(other._properties, fill=numpy.nan)

        return self._new(
            numpy.vstack((self._natural_coordinates, other._natural_coordinates)),
            numpy.concatenate((self._element_indices, other._element_indices)),
            numpy.concatenate((self._weights, other._weights)),
            concatenated_properties,
        )

    def copy(self, *, copy_properties: bool = True) -> IntegrationPoints:
        r"""
        Create a copy of the integration points. The copy is always unlocked.

        Parameters
        ----------
        copy_properties: bool, optional (default: ``True``)
            If False, the copy has no properties.

        Returns
        -------
        :class:`pysdic.IntegrationPoints`
            New integration points with copies of the arrays and properties.

        """
        copy_properties = _validate_bool(copy_properties, "copy_properties")

        copied_properties = None
        if copy_properties:
            copied_properties = self._properties.copy()

        return self._new(
            self._natural_coordinates, self._element_indices, self._weights, copied_properties
        )


    # =======================
    # Filtering Methods
    # =======================
    def _apply_rejection(
        self,
        rejected: numpy.ndarray,
        unlocate: bool,
        propagate_properties: bool,
        element_indices: Optional[numpy.ndarray] = None,
    ) -> IntegrationPoints:
        # Build the result of a filtering operation from a validated mask (N_p,) of the rejected
        # points: they are removed (unlocate=False) or unlocated (unlocate=True).
        # 'element_indices' (N_p,) replaces the current element indices (renumbering), if given.
        if element_indices is None:
            element_indices = self._element_indices

        if unlocate:
            new_natural_coordinates = self._natural_coordinates.copy()
            new_natural_coordinates[rejected, :] = numpy.nan
            new_element_indices = element_indices.copy()
            new_element_indices[rejected] = -1
            new_weights = self._weights  # Weights of the unlocated points are kept
            new_properties = self._properties.copy() if propagate_properties else None
        else:
            kept = ~rejected  # Advanced indexing: copies
            new_natural_coordinates = self._natural_coordinates[kept]
            new_element_indices = element_indices[kept]
            new_weights = self._weights[kept]
            new_properties = self._properties.filter(kept) if propagate_properties else None

        return self._new(new_natural_coordinates, new_element_indices, new_weights, new_properties)

    # -----------------------
    # Points
    # -----------------------
    def filter_points(
        self,
        mask: ArrayLike,
        *,
        unlocate: bool = False,
        propagate_properties: bool = True,
    ) -> IntegrationPoints:
        r"""
        Keep the points selected by a boolean mask, and reject the others.

        The **rejected** points (False in the mask) are:

        - **removed** if ``unlocate=False`` (default): :math:`N_p` decreases,
        - **unlocated** if ``unlocate=True``: :math:`N_p` is unchanged, their element
          index is set to ``-1`` and their natural coordinates to ``numpy.nan``, their
          weights and properties are kept.

        The element indices of the kept points are never changed.

        .. seealso::

            - :meth:`remove_points` and :meth:`keep_points` to select the points by index.
            - :meth:`remove_elements` to filter the points according to their element.

        Parameters
        ----------
        mask: ArrayLike
            A boolean array of shape :math:`(N_p,)`, True for the points to keep.

        unlocate: bool, optional (default: ``False``)
            If False, the rejected points are removed. If True, they are unlocated.

        propagate_properties: bool, optional (default: ``True``)
            If False, the new integration points have no properties.

        Returns
        -------
        :class:`pysdic.IntegrationPoints`
            The filtered integration points.

        Raises
        ------
        TypeError
            If the mask is not a boolean array (use :meth:`keep_points` for indices).

        ValueError
            If the mask does not have the shape :math:`(N_p,)`.

        Examples
        --------
        .. code-block:: python
            :linenos:

            from pysdic import IntegrationPoints

            integration_points = IntegrationPoints([[0.2], [0.5], [0.1]], [0, 1, 2])

            removed = integration_points.filter_points([True, False, True])
            print(removed.element_indices)  # [0 2]

            unlocated = integration_points.filter_points([True, False, True], unlocate=True)
            print(unlocated.element_indices)  # [ 0 -1  2]

            # Remove the unlocated points
            located = unlocated.remove_unlocated()
            print(located.element_indices)  # [0 2]

        """
        mask = _as_bool_mask(mask, self.n_points)
        unlocate = _validate_bool(unlocate, "unlocate")
        propagate_properties = _validate_bool(propagate_properties, "propagate_properties")
        return self._apply_rejection(~mask, unlocate, propagate_properties)

    def remove_points(
        self,
        indices: ArrayLike,
        *,
        unlocate: bool = False,
        propagate_properties: bool = True,
    ) -> IntegrationPoints:
        r"""
        Reject the points with the given indices.

        The **rejected** points (the given indices) are **removed** if
        ``unlocate=False`` (default, :math:`N_p` decreases) or **unlocated** if
        ``unlocate=True`` (:math:`N_p` unchanged). See :meth:`filter_points`.

        Parameters
        ----------
        indices: ArrayLike
            An integer array of shape :math:`(R,)` with the indices of the points to
            reject, in :math:`[0, N_p)`. Duplicates are allowed.

        unlocate: bool, optional (default: ``False``)
            If False, the rejected points are removed. If True, they are unlocated.

        propagate_properties: bool, optional (default: ``True``)
            If False, the new integration points have no properties.

        Returns
        -------
        :class:`pysdic.IntegrationPoints`
            The filtered integration points.

        Raises
        ------
        TypeError
            If the indices are not integers.

        IndexError
            If an index is out of :math:`[0, N_p)`.

        """
        indices = _as_index_array(indices, self.n_points)
        mask = numpy.ones(self.n_points, dtype=bool)
        mask[indices] = False
        return self.filter_points(
            mask, unlocate=unlocate, propagate_properties=propagate_properties
        )

    def keep_points(
        self,
        indices: ArrayLike,
        *,
        unlocate: bool = False,
        propagate_properties: bool = True,
    ) -> IntegrationPoints:
        r"""
        Keep the points with the given indices, and reject the others.

        The **rejected** points (all the points not given) are **removed** if
        ``unlocate=False`` (default, :math:`N_p` decreases) or **unlocated** if
        ``unlocate=True`` (:math:`N_p` unchanged). See :meth:`filter_points`.

        .. note::

            The points keep their original order and duplicated indices are ignored.

        Parameters
        ----------
        indices: ArrayLike
            An integer array of shape :math:`(R,)` with the indices of the points to
            keep, in :math:`[0, N_p)`.

        unlocate: bool, optional (default: ``False``)
            If False, the rejected points are removed. If True, they are unlocated.

        propagate_properties: bool, optional (default: ``True``)
            If False, the new integration points have no properties.

        Returns
        -------
        :class:`pysdic.IntegrationPoints`
            The filtered integration points.

        Raises
        ------
        TypeError
            If the indices are not integers.

        IndexError
            If an index is out of :math:`[0, N_p)`.

        """
        indices = _as_index_array(indices, self.n_points)
        mask = numpy.zeros(self.n_points, dtype=bool)
        mask[indices] = True
        return self.filter_points(
            mask, unlocate=unlocate, propagate_properties=propagate_properties
        )

    def remove_unlocated(self, *, propagate_properties: bool = True) -> IntegrationPoints:
        r"""
        Remove the unlocated points (element index ``-1``): :math:`N_p` decreases.

        Useful after a filtering with ``unlocate=True``, to remove the unlocated points
        once they are no longer needed. The element methods (:meth:`remove_elements`,
        :meth:`keep_elements`, :meth:`filter_elements`) never affect the unlocated points,
        so this method is the way to remove them.

        Equivalent to ``filter_points(is_located())``.

        Parameters
        ----------
        propagate_properties: bool, optional (default: ``True``)
            If False, the new integration points have no properties.

        Returns
        -------
        :class:`pysdic.IntegrationPoints`
            The integration points without the unlocated points.

        """
        return self.filter_points(
            self.is_located(), propagate_properties=propagate_properties
        )

    # -----------------------
    # Elements
    # -----------------------
    @staticmethod
    def _as_element_set(value: ArrayLike) -> numpy.ndarray:
        # Sorted unique (R,) int64 array of element indices >= 0
        element_indices = _as_integer_array(
            value, "element_indices", shape=(None,), shape_hint="(R,)"
        )
        if element_indices.size > 0 and element_indices.min() < 0:
            raise ValueError(
                f"Input 'element_indices' must contain element indices >= 0. Got a minimum "
                f"index of {element_indices.min()}."
            )
        return numpy.unique(element_indices)

    def _n_referenced_elements(self) -> int:
        # 1 + the maximum element index of the located points (0 if no point is located)
        located_indices = self._element_indices[self.is_located()]
        return int(located_indices.max()) + 1 if located_indices.size > 0 else 0

    def remove_elements(
        self,
        element_indices: ArrayLike,
        *,
        renumber: bool,
        unlocate: bool = False,
        propagate_properties: bool = True,
    ) -> IntegrationPoints:
        r"""
        Reject the points located in the given elements.

        The **rejected** points (located in the given elements) are **removed** if
        ``unlocate=False`` (default, :math:`N_p` decreases) or **unlocated** if
        ``unlocate=True`` (:math:`N_p` unchanged, see :meth:`filter_points`).

        The parameter ``renumber`` is **required** and sets what happens to the element
        indices of the other points:

        - ``renumber=False``: they are unchanged. Use it to select points according to
          their element, on an unchanged mesh.
        - ``renumber=True``: they are renumbered as if the given elements were removed
          from the mesh (an element :math:`e` becomes :math:`e - r`, with :math:`r` the
          number of removed elements lower than :math:`e`). Use it after the same
          operation on the mesh (see :meth:`pysdic.Mesh.remove_elements`).

        The unlocated points (element index ``-1``) are never affected.

        .. seealso::

            :meth:`keep_elements` and :meth:`filter_elements`, which call this method.

        Parameters
        ----------
        element_indices: ArrayLike
            An integer array of shape :math:`(R,)` with the indices (:math:`\geq 0`) of
            the elements. Duplicates and elements without points are allowed.

        renumber: bool
            Required. If True, the element indices of the other points are renumbered
            for the mesh without the given elements. If False, they are unchanged.

        unlocate: bool, optional (default: ``False``)
            If False, the rejected points are removed. If True, they are unlocated.

        propagate_properties: bool, optional (default: ``True``)
            If False, the new integration points have no properties.

        Returns
        -------
        :class:`pysdic.IntegrationPoints`
            The filtered integration points.

        Raises
        ------
        TypeError
            If ``renumber`` is missing, or if the element indices are not integers.

        ValueError
            If an element index is negative.

        Examples
        --------
        .. code-block:: python
            :linenos:

            from pysdic import IntegrationPoints

            integration_points = IntegrationPoints([[0.2], [0.5], [0.1]], [0, 1, 2])

            # Select points on the same mesh
            selected = integration_points.remove_elements([1], renumber=False)
            print(selected.element_indices)  # [0 2]

            # The element 1 is removed from the mesh: the element 2 becomes 1
            updated = integration_points.remove_elements([1], renumber=True, unlocate=True)
            print(updated.element_indices)  # [ 0 -1  1]

        """
        removed = self._as_element_set(element_indices)
        renumber = _validate_bool(renumber, "renumber")
        unlocate = _validate_bool(unlocate, "unlocate")
        propagate_properties = _validate_bool(propagate_properties, "propagate_properties")

        located = self.is_located()
        rejected = located & numpy.isin(self._element_indices, removed)

        new_element_indices = None
        if renumber:
            # e -> e - (number of removed elements < e). Rejected points are dropped or set to -1 later.
            new_element_indices = self._element_indices.copy()
            new_element_indices[located] -= numpy.searchsorted(
                removed, self._element_indices[located], side="left"
            )

        return self._apply_rejection(rejected, unlocate, propagate_properties, new_element_indices)

    def keep_elements(
        self,
        element_indices: ArrayLike,
        *,
        renumber: bool,
        unlocate: bool = False,
        propagate_properties: bool = True,
    ) -> IntegrationPoints:
        r"""
        Keep the points located in the given elements, and reject the points located in
        the other elements.

        Equivalent to :meth:`remove_elements` with all the other elements (see it for
        ``renumber`` and ``unlocate``). With ``renumber=True``, the kept elements are
        renumbered :math:`0, 1, 2, \dots` in increasing order, as after
        :meth:`pysdic.Mesh.keep_elements`.

        The unlocated points (element index ``-1``) are never affected.

        Parameters
        ----------
        element_indices: ArrayLike
            An integer array of shape :math:`(R,)` with the indices (:math:`\geq 0`) of
            the elements to keep. Duplicates and elements without points are allowed.

        renumber: bool
            Required. If True, the element indices of the kept points are renumbered
            for the mesh with only the given elements. If False, they are unchanged.

        unlocate: bool, optional (default: ``False``)
            If False, the rejected points are removed. If True, they are unlocated.

        propagate_properties: bool, optional (default: ``True``)
            If False, the new integration points have no properties.

        Returns
        -------
        :class:`pysdic.IntegrationPoints`
            The filtered integration points.

        Raises
        ------
        TypeError
            If ``renumber`` is missing, or if the element indices are not integers.

        ValueError
            If an element index is negative.

        """
        kept = self._as_element_set(element_indices)
        # The elements above the last referenced one do not change the result
        removed = numpy.setdiff1d(
            numpy.arange(self._n_referenced_elements()), kept, assume_unique=True
        )
        return self.remove_elements(
            removed,
            renumber=renumber,
            unlocate=unlocate,
            propagate_properties=propagate_properties,
        )

    def filter_elements(
        self,
        mask: ArrayLike,
        *,
        renumber: bool,
        unlocate: bool = False,
        propagate_properties: bool = True,
    ) -> IntegrationPoints:
        r"""
        Keep the points located in the elements selected by a boolean mask, and reject
        the points located in the other elements.

        Equivalent to :meth:`remove_elements` with the elements False in the mask (see
        it for ``renumber`` and ``unlocate``). With ``renumber=True``, the element
        indices are those of the mesh filtered with the same mask (see
        :meth:`pysdic.Mesh.filter_elements`).

        Use it with the ``element_mask`` returned by the mesh methods that remove
        elements not chosen by the user (:meth:`pysdic.Mesh.filter_vertices`,
        :meth:`pysdic.Mesh.remove_degenerate_elements`, ... with
        ``return_element_mask=True``).

        The unlocated points (element index ``-1``) are never affected.

        Parameters
        ----------
        mask: ArrayLike
            A boolean array of shape :math:`(N_e,)`, with :math:`N_e` the number of
            elements of the mesh, True for the elements to keep.

        renumber: bool
            Required. If True, the element indices of the kept points are renumbered
            for the filtered mesh. If False, they are unchanged.

        unlocate: bool, optional (default: ``False``)
            If False, the rejected points are removed. If True, they are unlocated.

        propagate_properties: bool, optional (default: ``True``)
            If False, the new integration points have no properties.

        Returns
        -------
        :class:`pysdic.IntegrationPoints`
            The filtered integration points.

        Raises
        ------
        TypeError
            If ``renumber`` is missing, or if the mask is not a boolean array.

        IndexError
            If a point refers to an element :math:`\geq N_e`.

        Examples
        --------
        .. code-block:: python
            :linenos:

            from pysdic import IntegrationPoints

            integration_points = IntegrationPoints([[0.2], [0.5], [0.1]], [0, 1, 2])
            mask = [True, False, True]

            print(integration_points.filter_elements(mask, renumber=False).element_indices)
            # [0 2]
            print(integration_points.filter_elements(mask, renumber=True).element_indices)
            # [0 1]
            print(integration_points.filter_elements(mask, renumber=True, unlocate=True).element_indices)
            # [ 0 -1  1]

        """
        mask = _as_bool_mask(mask, None, "mask")
        n_elements = mask.shape[0]
        if self._n_referenced_elements() > n_elements:
            raise IndexError(
                f"The integration points refer to elements out of the mask of {n_elements} "
                f"elements. Maximum element index found: {self._n_referenced_elements() - 1}."
            )
        return self.remove_elements(
            numpy.flatnonzero(~mask),
            renumber=renumber,
            unlocate=unlocate,
            propagate_properties=propagate_properties,
        )