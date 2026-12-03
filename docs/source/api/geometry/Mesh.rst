pysdic.Mesh
===========

.. currentmodule:: pysdic

.. contents:: Table of Contents
   :local:
   :depth: 2

The :class:`pysdic.Mesh` combines :math:`N_v` vertices (a :class:`pysdic.PointCloud`) and :math:`N_e` elements (a :class:`pysdic.Connectivity`). It gives access to the finite element tools of :doc:`pysdic.fem <../fem>` directly on the mesh (interpolation, derivatives, normals, ray casting, neighborhoods, ...).


Mesh class
----------

.. autoclass:: Mesh
   :no-members:
   :show-inheritance:


Instantiation
-------------

The :class:`Mesh` class can be instantiated in several ways:

- **From the coordinates of the vertices and the elements** with the constructor (``Mesh(vertices, elements, element_type=...)``). The element type is required with an array of elements, and taken from the connectivity with a :class:`pysdic.Connectivity`.
- **From other libraries**: ``meshio`` (:meth:`from_meshio`), ``pyvista`` (:meth:`from_pyvista`) or ``vtk`` (:meth:`from_vtk`, :meth:`from_vtk_file`). The element type is inferred from the cell type, which must match an implemented element type.

The element type of a mesh is set at the creation and cannot be changed.
- **With the mesh creation functions** (see :doc:`Geometry <../geometry>`).

.. autosummary::
   :toctree: ./_generated/
   :signatures: long

   Mesh.from_meshio
   Mesh.from_pyvista
   Mesh.from_vtk
   Mesh.from_vtk_file


Implemented methods and attributes
----------------------------------

The following sections provide an overview of the attributes and methods defined
in the :class:`pysdic.Mesh` class.


Attributes
^^^^^^^^^^

.. autosummary::
   :toctree: ./_generated/
   :signatures: long

   Mesh.connectivity
   Mesh.coordinates
   Mesh.element_type
   Mesh.elements
   Mesh.is_surface
   Mesh.n_dimensions
   Mesh.n_elements
   Mesh.n_topological_dimensions
   Mesh.n_vertices
   Mesh.n_vertices_per_element
   Mesh.uvmap
   Mesh.vertices


Structure methods
^^^^^^^^^^^^^^^^^

.. autosummary::
   :toctree: ./_generated/
   :signatures: long

   Mesh.copy
   Mesh.add_elements
   Mesh.add_vertices


Filtering methods
^^^^^^^^^^^^^^^^^

The filtering methods keep some elements or vertices and **remove** the others. They
never modify the mesh in place: they return a new mesh, in which the kept elements and
vertices keep their original order.

**Filtering the elements.** The elements are selected with a boolean mask of shape
:math:`(N_e,)` (:meth:`filter_elements`) or with their indices (:meth:`keep_elements`,
:meth:`remove_elements`). :meth:`remove_degenerate_elements` removes the elements using
the same vertex at least twice.

.. note::

   The vertices are not changed. Use :meth:`remove_unused_vertices` to remove the
   vertices used by no element.

.. autosummary::
   :toctree: ./_generated/
   :signatures: long

   Mesh.filter_elements
   Mesh.keep_elements
   Mesh.remove_elements
   Mesh.remove_degenerate_elements

**Filtering the vertices.** The vertices are selected with a boolean mask of shape
:math:`(N_v,)` (:meth:`filter_vertices`) or with their indices (:meth:`keep_vertices`,
:meth:`remove_vertices`). :meth:`remove_unused_vertices` removes the vertices used by no
element, and :meth:`remove_non_finite_vertices` the vertices with NaN or infinite
coordinates.

.. important::

   The elements using at least one removed vertex are **removed too**, and the vertex
   indices of the other elements are renumbered. :meth:`remove_unused_vertices` is the
   only one that never removes an element.

.. autosummary::
   :toctree: ./_generated/
   :signatures: long

   Mesh.filter_vertices
   Mesh.keep_vertices
   Mesh.remove_vertices
   Mesh.remove_unused_vertices
   Mesh.remove_non_finite_vertices

**Integration points.** After a filtering, the elements are renumbered
:math:`0, 1, 2, \dots`. To keep integration points consistent with the new mesh, apply
the same operation to them with ``renumber=True`` (see
:meth:`pysdic.IntegrationPoints.filter_elements`). When the removed elements are not
chosen by the user (vertex methods, :meth:`remove_degenerate_elements`), use
``return_element_mask=True`` to get the mask of the kept elements.

.. code-block:: python
   :linenos:

   # Elements chosen by the user: same operation on both
   new_mesh = mesh.remove_elements([1, 4])
   new_integration_points = integration_points.remove_elements([1, 4], renumber=True)

   # Elements removed by the mesh: use the returned mask
   new_mesh, element_mask = mesh.remove_vertices([2], return_element_mask=True)
   new_integration_points = integration_points.filter_elements(element_mask, renumber=True)


Checks
^^^^^^

.. autosummary::
   :toctree: ./_generated/
   :signatures: long

   Mesh.validate
   Mesh.validate_integration_points


Operations at integration points
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Interpolate, differentiate and project the properties of the mesh at integration points (see :class:`pysdic.IntegrationPoints`).

.. autosummary::
   :toctree: ./_generated/
   :signatures: long

   Mesh.compute_shape_functions
   Mesh.compute_shape_function_matrix
   Mesh.compute_jacobian_matrix
   Mesh.compute_integration_points_coordinates
   Mesh.compute_property_interpolation
   Mesh.compute_property_derivative
   Mesh.compute_property_projection
   Mesh.compute_strains


Geometry of the elements
^^^^^^^^^^^^^^^^^^^^^^^^

.. autosummary::
   :toctree: ./_generated/
   :signatures: long

   Mesh.compute_elements_centers
   Mesh.compute_elements_lengths
   Mesh.compute_elements_areas
   Mesh.compute_elements_volumes
   Mesh.compute_elements_normals
   Mesh.compute_vertices_normals
   Mesh.compute_integration_points_normals
   Mesh.cast_rays
   Mesh.locate_points


Adjacency and neighborhoods
^^^^^^^^^^^^^^^^^^^^^^^^^^^

To build the adjacency graphs for more complex operations, see
:func:`pysdic.fem.assemble_vertices_adjacency_graph` and
:func:`pysdic.fem.assemble_elements_adjacency_graph`.

.. autosummary::
   :toctree: ./_generated/
   :signatures: long

   Mesh.compute_vertices_neighborhood
   Mesh.compute_elements_neighborhood
   Mesh.compute_integration_points_neighborhood


Conversion and visualization
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Export to other libraries (the ``meshio``, ``pyvista`` and ``vtk`` methods require the corresponding optional packages).

.. autosummary::
   :toctree: ./_generated/
   :signatures: long

   Mesh.to_meshio
   Mesh.to_pyvista
   Mesh.to_vtk
   Mesh.to_vtk_file
   Mesh.quick_visualize


Serialization methods
^^^^^^^^^^^^^^^^^^^^^

The :class:`pysdic.Mesh` is converted to a flat dictionary with ``to_dict`` (and created back with
``from_dict``). It inherits the file methods of the serialization mixins
(see :doc:`Core Tools <../core>`).

.. autosummary::
   :toctree: ./_generated/
   :signatures: long

   Mesh.to_dict
   Mesh.from_dict
   Mesh.to_json_file
   Mesh.from_json_file
   Mesh.to_hdf5_file
   Mesh.from_hdf5_file
   Mesh.to_npz_file
   Mesh.from_npz_file