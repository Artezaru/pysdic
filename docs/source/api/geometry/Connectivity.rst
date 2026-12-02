pysdic.Connectivity
===================

.. currentmodule:: pysdic

.. contents:: Table of Contents
   :local:
   :depth: 2

The :class:`pysdic.Connectivity` stores the :math:`N_e` elements of a mesh, each defined by the indices of its :math:`N_{vpe}` vertices (shape :math:`(N_e, N_{vpe})`), with an element type and optional properties for each element.

The element type (``"triangle_3"``, ``"quadrangle_4"``, ...) is **required** at the creation and **cannot be changed** afterwards: create a new connectivity to use another type.


Connectivity class
------------------

.. autoclass:: Connectivity
   :no-members:
   :show-inheritance:


Instantiation
-------------

The :class:`Connectivity` class can be instantiated:

- **From an array of elements** of shape :math:`(N_e, N_{vpe})` and an element type with the constructor (``Connectivity(elements, element_type=...)``) or the classmethod :meth:`from_array`.

.. autosummary::
   :toctree: ./_generated/
   :signatures: long

   Connectivity.from_array


Implemented methods and attributes
----------------------------------

The following sections provide an overview of the attributes and methods defined
in the :class:`pysdic.Connectivity` class.


Attributes
^^^^^^^^^^

The elements can carry properties stored in a property container (see :doc:`Core Tools <../core>`), accessible with ``obj.properties`` or directly with ``obj[name]``.

.. autosummary::
   :toctree: ./_generated/
   :signatures: long

   Connectivity.element_type
   Connectivity.elements
   Connectivity.n_elements
   Connectivity.n_properties
   Connectivity.n_topological_dimensions
   Connectivity.n_vertices_per_element
   Connectivity.properties
   Connectivity.shape


Structure methods
^^^^^^^^^^^^^^^^^

.. autosummary::
   :toctree: ./_generated/
   :signatures: long

   Connectivity.concatenate
   Connectivity.copy


Filtering methods
^^^^^^^^^^^^^^^^^

The filtering methods keep some elements and **remove** the others (:math:`N_e` decreases).
They never modify the connectivity in place: they return a new connectivity, in which the
elements keep their original order and the element type is kept. The vertex indices are
not changed.

The elements are selected with a boolean mask of shape :math:`(N_e,)` (:meth:`filter_elements`)
or with their indices (:meth:`keep_elements`, :meth:`remove_elements`).
:meth:`remove_degenerate_elements` removes the elements using the same vertex at least
twice (see :meth:`is_degenerate`).

.. autosummary::
   :toctree: ./_generated/
   :signatures: long

   Connectivity.filter_elements
   Connectivity.keep_elements
   Connectivity.remove_elements
   Connectivity.remove_degenerate_elements

.. important::

   After the filtering, the elements are renumbered :math:`0, 1, 2, \dots`. To keep
   integration points consistent with the new mesh, apply the same operation to them
   with ``renumber=True`` (see :meth:`pysdic.IntegrationPoints.remove_elements`).

.. code-block:: python
   :linenos:

   from pysdic import Connectivity, IntegrationPoints

   connectivity = Connectivity([[0, 1, 2], [1, 3, 2], [2, 3, 4]], element_type="triangle_3")
   integration_points = IntegrationPoints.from_gauss_points("triangle_3", connectivity.n_elements)

   new_connectivity = connectivity.remove_elements([1])
   print(new_connectivity.elements)  # [[0 1 2] [2 3 4]], vertex indices unchanged

   new_integration_points = integration_points.remove_elements([1], renumber=True)
   # The points of the element 2 now refer to the element 1


Checks
^^^^^^

.. autosummary::
   :toctree: ./_generated/
   :signatures: long

   Connectivity.validate
   Connectivity.all_close
   Connectivity.all_positive
   Connectivity.all_lower_than
   Connectivity.is_positive
   Connectivity.has_negative
   Connectivity.has_higher_than
   Connectivity.is_degenerate


Conversion
^^^^^^^^^^

.. autosummary::
   :toctree: ./_generated/
   :signatures: long

   Connectivity.to_array


Serialization methods
^^^^^^^^^^^^^^^^^^^^^

The :class:`pysdic.Connectivity` is converted to a flat dictionary with ``to_dict`` (and created back with
``from_dict``). It inherits the file methods of the serialization mixins
(see :doc:`Core Tools <../core>`).

.. autosummary::
   :toctree: ./_generated/
   :signatures: long

   Connectivity.to_dict
   Connectivity.from_dict
   Connectivity.to_json_file
   Connectivity.from_json_file
   Connectivity.to_hdf5_file
   Connectivity.from_hdf5_file
   Connectivity.to_npz_file
   Connectivity.from_npz_file