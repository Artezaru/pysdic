pysdic.IntegrationPoints
========================

.. currentmodule:: pysdic

.. contents:: Table of Contents
   :local:
   :depth: 2

The :class:`pysdic.IntegrationPoints` stores :math:`N_p` points located in the elements of a mesh by their element index and their natural coordinates :math:`\Xi` (shape :math:`(N_p, K)`), with a weight and optional properties for each point. A point outside the mesh is **unlocated** (element index ``-1``).


IntegrationPoints class
-----------------------

.. autoclass:: IntegrationPoints
   :no-members:
   :show-inheritance:


Instantiation
-------------

The :class:`IntegrationPoints` class can be instantiated in three ways:

- **From natural coordinates and element indices** with the constructor (and optional weights).
- **From the Gauss points** of all the elements of a mesh using the classmethod :meth:`from_gauss_points`.
- **From a regular grid** of :math:`n^K` points in each element of a mesh using the classmethod :meth:`from_grid`.

.. autosummary::
   :toctree: ./_generated/
   :signatures: long

   IntegrationPoints.from_gauss_points
   IntegrationPoints.from_grid


Implemented methods and attributes
----------------------------------

The following sections provide an overview of the attributes and methods defined
in the :class:`pysdic.IntegrationPoints` class.


Attributes
^^^^^^^^^^

The points can carry properties stored in a property container (see :doc:`Core Tools <../core>`), accessible with ``obj.properties`` or directly with ``obj[name]``.

.. autosummary::
   :toctree: ./_generated/
   :signatures: long

   IntegrationPoints.element_indices
   IntegrationPoints.n_located
   IntegrationPoints.n_points
   IntegrationPoints.n_properties
   IntegrationPoints.n_topological_dimensions
   IntegrationPoints.natural_coordinates
   IntegrationPoints.properties
   IntegrationPoints.shape
   IntegrationPoints.weights


Structure methods
^^^^^^^^^^^^^^^^^

.. autosummary::
   :toctree: ./_generated/
   :signatures: long

   IntegrationPoints.concatenate
   IntegrationPoints.copy


Filtering methods
^^^^^^^^^^^^^^^^^

The filtering methods select points and **reject** the others. They never modify the
integration points in place: they return new integration points. The parameter
``unlocate`` sets what happens to the rejected points:

- ``unlocate=False`` (default): the rejected points are **removed**, :math:`N_p` decreases.
- ``unlocate=True``: the rejected points are **unlocated**, :math:`N_p` is unchanged
  (element index ``-1``, natural coordinates ``numpy.nan``, weights and properties kept).

**Selection by point.** The points are selected with a boolean mask of shape
:math:`(N_p,)` (:meth:`filter_points`) or with their indices (:meth:`keep_points`,
:meth:`remove_points`). The unlocated points are treated as any other point.
:meth:`remove_unlocated` removes all the unlocated points, for example after a filtering
with ``unlocate=True``.

.. autosummary::
   :toctree: ./_generated/
   :signatures: long

   IntegrationPoints.filter_points
   IntegrationPoints.keep_points
   IntegrationPoints.remove_points
   IntegrationPoints.remove_unlocated

**Selection by element.** The points are selected according to their element, with a
boolean mask of shape :math:`(N_e,)` (:meth:`filter_elements`) or with element indices
(:meth:`keep_elements`, :meth:`remove_elements`). These methods **require** the
parameter ``renumber``:

- ``renumber=False``: the element indices of the kept points are unchanged. Use it to
  select points on an unchanged mesh.
- ``renumber=True``: the element indices of the kept points are renumbered as in the
  mesh after the same operation (:meth:`pysdic.Mesh.filter_elements`,
  :meth:`pysdic.Mesh.keep_elements`, :meth:`pysdic.Mesh.remove_elements`).

When the mesh removes elements that the user did not choose (:meth:`pysdic.Mesh.filter_vertices`,
:meth:`pysdic.Mesh.remove_degenerate_elements`, ...), the mesh method returns the mask
of the kept elements with ``return_element_mask=True``: give it to :meth:`filter_elements`
with ``renumber=True``.

The unlocated points are never affected by these methods (use :meth:`remove_unlocated`
to remove them), and the element indices must be :math:`\geq 0`.

.. autosummary::
   :toctree: ./_generated/
   :signatures: long

   IntegrationPoints.filter_elements
   IntegrationPoints.keep_elements
   IntegrationPoints.remove_elements

.. code-block:: python
   :linenos:

   from pysdic import IntegrationPoints

   integration_points = IntegrationPoints([[0.2], [0.5], [0.1]], [0, 1, 2])

   # Select the points on the same mesh: remove the points of the element 1
   print(integration_points.remove_elements([1], renumber=False).element_indices)
   # [0 2]

   # The element 1 is removed from the mesh: unlocate its points, the element 2 becomes 1
   updated = integration_points.remove_elements([1], renumber=True, unlocate=True)
   print(updated.element_indices)
   # [ 0 -1  1]

   # Remove the unlocated points
   print(updated.remove_unlocated().element_indices)
   # [0 1]

   # With a mesh of these elements, when the mesh removes elements itself: use the returned mask
   new_mesh, element_mask = mesh.remove_vertices([2], return_element_mask=True)
   integration_points = integration_points.filter_elements(element_mask, renumber=True)


Checks
^^^^^^

Use :meth:`pysdic.Mesh.validate_integration_points` to check the consistency of the points with a mesh.

.. autosummary::
   :toctree: ./_generated/
   :signatures: long

   IntegrationPoints.validate
   IntegrationPoints.is_located


Serialization methods
^^^^^^^^^^^^^^^^^^^^^

The :class:`pysdic.IntegrationPoints` is converted to a flat dictionary with ``to_dict`` (and created back with
``from_dict``). It inherits the file methods of the serialization mixins
(see :doc:`Core Tools <../core>`).

.. autosummary::
   :toctree: ./_generated/
   :signatures: long

   IntegrationPoints.to_dict
   IntegrationPoints.from_dict
   IntegrationPoints.to_json_file
   IntegrationPoints.from_json_file
   IntegrationPoints.to_hdf5_file
   IntegrationPoints.from_hdf5_file
   IntegrationPoints.to_npz_file
   IntegrationPoints.from_npz_file