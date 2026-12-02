r"""
.. _example_create_2d_surface_meshes:

Creating 2D surface meshes
==========================

.. contents:: Table of Contents
   :local:
   :depth: 1
   :backlinks: top

The ``create_2d_*`` functions create 2D surface meshes (:math:`E = 2`) of rectangles and
polar grids (annuli, disks and sectors), with ``quadrangle_4`` or ``triangle_3`` elements.
The elements are counterclockwise in the plane and the meshes have a UV map.

The 2D meshes are used with the planar cameras (see
:class:`pysdic.PlanarRigidExtrinsic`). The :class:`pysdic.Plotter3D` draws them in the
plane :math:`z = 0`.

.. seealso::

    :ref:`example_create_3d_surface_meshes` for the 3D meshes (:math:`E = 3`).

"""

# %%
# Rectangles
# ----------
#
# As for the 3D height maps, the vertex ``(i_x, i_y)`` is
# ``mesh.coordinates[i_y * n_x + i_x]``, and the element between the vertices
# ``(i_x, i_y)`` and ``(i_x + 1, i_y + 1)`` is ``mesh.elements[i_y * (n_x - 1) + i_x]``.
# With ``triangle_3`` elements, this quadrangle :math:`q` gives the triangles :math:`2q`
# and :math:`2q + 1`.

import numpy
from pysdic import Plotter3D, create_2d_quadrangle_4_rectangle, create_2d_triangle_3_rectangle


def shift(mesh, dx):
    # Displacement of all the vertices along x (to display several meshes side by side)
    return numpy.tile([dx, 0.0], (mesh.n_vertices, 1))


rectangle = create_2d_quadrangle_4_rectangle(x_bounds=(0.0, 2.0), y_bounds=(0.0, 1.0), n_x=9, n_y=5)
triangles = create_2d_triangle_3_rectangle(x_bounds=(0.0, 2.0), y_bounds=(0.0, 1.0), n_x=9, n_y=5, diagonal="alternate")
print(rectangle)
print(f"Areas of the elements: {rectangle.compute_elements_areas().sum():.2f} (expected 2.00)")

plotter = Plotter3D()
plotter.add_mesh(rectangle, face_color="lightblue", edge_color="black", vertex_size=4)
plotter.add_mesh(triangles, warp_by=shift(triangles, 2.5), face_color="lightgreen", edge_color="black", show_vertices=False)
plotter.set_title("quadrangle_4 and triangle_3 rectangles")
plotter.plotter.view_xy()
plotter.show()

# %%
# Polar grids
# -----------
#
# The vertex at the radius :math:`r` and the angle :math:`\theta` is
# :math:`(r \cos\theta, r \sin\theta)`, and the vertex ``(i_r, i_t)`` is
# ``mesh.coordinates[i_t * n_r + i_r]``. The angles can take any values spanning at most
# :math:`2\pi` (here in :math:`[-\pi, \pi]`). With ``close=True``, the last and first
# angles are connected, so a uniform closed grid stops one step before :math:`\pi`.
#
# The ``quadrangle_4`` polar grid needs strictly positive radii (an annulus). For a disk,
# the ``triangle_3`` polar grid with ``stick=True`` merges the vertices at the center.

from pysdic import create_2d_quadrangle_4_polar, create_2d_triangle_3_polar

n_t = 24
closed_angles = (-numpy.pi, numpy.pi - 2 * numpy.pi / n_t)

annulus = create_2d_quadrangle_4_polar(r_bounds=(0.5, 1.0), t_bounds=closed_angles, n_r=4, n_t=n_t, close=True)
disk = create_2d_triangle_3_polar(r_bounds=(0.0, 1.0), t_bounds=closed_angles, n_r=6, n_t=n_t, close=True, stick=True)
sector = create_2d_quadrangle_4_polar(r_bounds=(0.3, 1.0), t_bounds=(0.0, numpy.pi / 2), n_r=5, n_t=7)
print(annulus)
print(disk)
print(f"Area of the disk: {disk.compute_elements_areas().sum():.3f} (pi = {numpy.pi:.3f})")

plotter = Plotter3D()
plotter.add_mesh(annulus, face_color="lightcoral", edge_color="black", show_vertices=False)
plotter.add_mesh(disk, warp_by=shift(disk, 2.5), face_color="khaki", edge_color="black", show_vertices=False)
plotter.add_mesh(sector, warp_by=shift(sector, 4.5), face_color="plum", edge_color="black", show_vertices=False)
plotter.set_title("Annulus, disk (stick=True) and sector")
plotter.plotter.view_xy()
plotter.show()