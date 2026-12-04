r"""
.. _example_mesh_projection_functions:

Projection of a mesh on a camera
================================

.. contents:: Table of Contents
   :local:
   :depth: 1
   :backlinks: top

This example presents the functions that project a surface mesh on the sensor of a camera (or
on the image of a view): bounding box, ROI, UV map, mask, map of the elements, projected areas,
visibility and material points seen by the pixels. A plate placed in front of a half cylinder
hides a part of it, to show which functions take the occlusions into account. All the lengths
are in millimeters.

The functions are either **exact** or based on a **rasterization** of the projected mesh (fast,
but approximate at the boundaries of the mesh and of the occlusions), see the summary at the end.
The approximate functions take ``n_subdivisions``: each element is split into
``n_subdivisions``:math:`^2` sub-triangles before its projection (by default, the order of the
element), so that the projected boundaries follow the perspective, the distortion and the
curved elements. The error decreases as :math:`1/n^2`.

.. important::

    Requires the optional packages ``open3d`` (ray casting: synthetic image,
    :func:`pysdic.compute_visibility` and :func:`pysdic.compute_pixel_integration_points` with
    ``method="raycast"``) and ``pyvista`` (3D displays).

"""

# %%
# The scene
# ---------
#
# A half cylinder of radius 50 mm and axis :math:`X` and a square plate of 30 mm at
# :math:`Z = 90` mm are gathered in one ``quadrangle_4`` mesh: the elements of the cylinder come
# first, then those of the plate. Both are speckled through their UV maps.

import numpy
from pysdic import Mesh, create_3d_quadrangle_4_cylindrical, create_3d_quadrangle_4_heightmap

radius = 50.0
cylinder = create_3d_quadrangle_4_cylindrical(
    lambda t, h: radius, t_bounds=(0.0, numpy.pi), h_bounds=(-40.0, 40.0), n_t=19, n_h=9
)
cylinder.coordinates = cylinder.coordinates[:, [2, 0, 1]]  # Axis of the cylinder along X
plate = create_3d_quadrangle_4_heightmap(
    lambda x, y: numpy.full_like(x, 90.0), x_bounds=(-15.0, 15.0), y_bounds=(5.0, 35.0), n_x=4, n_y=4
)

mesh = Mesh(
    numpy.vstack((cylinder.coordinates, plate.coordinates)),
    numpy.vstack((cylinder.elements, plate.elements + cylinder.n_vertices)),
    element_type="quadrangle_4",
)
mesh.uvmap = numpy.vstack((cylinder.uvmap, plate.uvmap))
n_cylinder = cylinder.n_elements  # Elements [0, n_cylinder) on the cylinder, then the plate
print(mesh)

# %%
# A camera of 400 x 400 pixels, placed at 250 mm from the axis and rotated by 10° around
# :math:`X`, renders the synthetic image of the scene (see :func:`pysdic.generate_synthetic_image`).
# The view gathers the camera and its image.

from scipy.spatial.transform import Rotation
from pysdic import (
    Camera, Image, PerspectiveExtrinsic, PinholeIntrinsic, View, compute_projected_roi, compute_wave_speckle,
    generate_synthetic_image, quantize_image,
)

texels = numpy.stack(numpy.meshgrid(numpy.arange(800.0), numpy.arange(400.0)), axis=-1)
texture = Image.from_array(compute_wave_speckle(texels, wavelength=8.0, seed=0), ku=1, kv=1)

size, distance, focal, alpha = 400, 250.0, 900.0, numpy.radians(10.0)
center = distance * numpy.array([0.0, numpy.sin(alpha), numpy.cos(alpha)])
z_axis = -center / distance
x_axis = numpy.array([1.0, 0.0, 0.0])
rotation = numpy.stack((x_axis, numpy.cross(z_axis, x_axis), z_axis))  # World -> camera
camera = Camera(
    size, size,
    extrinsic=PerspectiveExtrinsic.from_rt(rvec=Rotation.from_matrix(rotation).as_rotvec(), tvec=-rotation @ center),
    intrinsic=PinholeIntrinsic.from_matrix([[focal, 0.0, (size - 1) / 2], [0.0, focal, (size - 1) / 2], [0.0, 0.0, 1.0]]),
)

rendered = generate_synthetic_image(mesh, camera, texture, n_samples=2)[..., 0]
image = Image.from_array(quantize_image(rendered, bit_depth=8), roi=compute_projected_roi(mesh, camera, margin=5))
view = View(camera, image)
gray_levels = numpy.asarray(view.image.image, dtype=numpy.float64).reshape(size, size, -1)[..., 0]

# %%
# Bounding box and ROI
# --------------------
#
# :func:`pysdic.compute_projected_bounding_box` gives the box of the projected vertices, and
# :func:`pysdic.compute_projected_roi` the same box in integer pixels, clipped to the sensor, in the
# ROI format of :class:`pysdic.Image`. Both project points sampled on the elements (the vertices
# of their subdivision): they are exact for these points, and a larger ``n_subdivisions`` or a
# ``margin`` covers the curved edges between them.

from pysdic import compute_projected_bounding_box, display_projected_bounding_box, display_projected_roi

box = compute_projected_bounding_box(mesh, view, margin=2.0)
roi = compute_projected_roi(mesh, view, margin=2.0)
print(f"Bounding box (x_min, y_min, x_max, y_max): {numpy.round(box, 1)}")
print(f"ROI (x, y, width, height): {roi}")

display_projected_bounding_box(mesh, view, margin=2.0)
display_projected_roi(mesh, view, margin=2.0)

# %%
# UV map
# ------
#
# :func:`pysdic.compute_projected_uvmap` gives the texture coordinates of the projected vertices
# (NaN out of the image): with the image as texture, the mesh is painted with what the camera
# sees. It is exact at the vertices and linear inside the elements. The occlusions are not taken
# into account: the part of the cylinder hidden by the plate is painted with the image of the
# plate.

from pysdic import compute_projected_uvmap

projected_uvmap = compute_projected_uvmap(mesh, view)
in_image = numpy.isfinite(projected_uvmap).all(axis=1)
print(f"{int(in_image.sum())} / {mesh.n_elements} elements entirely in the image")

painted = mesh.keep_elements(numpy.flatnonzero(in_image))
painted.uvmap = projected_uvmap[in_image]
painted.quick_visualize(texture=view.image.image)

# %%
# Mask of the projected mesh
# --------------------------
#
# :func:`pysdic.compute_projected_mesh_mask` selects the pixels whose center is inside the
# projected mesh (rasterization of the subdivided elements, without the occlusions).

from pysdic import compute_projected_mesh_mask, display_projected_mesh_mask

mask = compute_projected_mesh_mask(mesh, view)
print(f"{int(mask.sum())} pixels in the projected mesh")

display_projected_mesh_mask(mesh, view)

# %%
# Map of the elements
# -------------------
#
# :func:`pysdic.compute_projected_elements_map` gives the element seen by each pixel (``-1``
# outside the mesh). With ``occlusions=True`` (default), a z-buffer keeps the closest element:
# the plate. With ``occlusions=False``, the element of smallest index is kept: the cylinder
# behind the plate. Both maps cover the same pixels as the mask.

import matplotlib.pyplot as plt
from pysdic import compute_projected_elements_map

element_map = compute_projected_elements_map(mesh, view)  # (H, W)
element_map_no_occlusions = compute_projected_elements_map(mesh, view, occlusions=False)
assert numpy.array_equal(element_map >= 0, mask)

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
for ax, emap, name in zip(axes, (element_map, element_map_no_occlusions), ("occlusions=True", "occlusions=False")):
    colors = numpy.where(emap >= 0, (emap * 7) % 20, numpy.nan)  # Mosaic of the elements
    colors[emap >= n_cylinder] = numpy.nan  # The plate is left blank
    ax.imshow(colors, cmap="tab20", interpolation="nearest")
    ax.set_title(f"{name}: {int((emap >= n_cylinder).sum())} pixels on the plate")
    ax.set_axis_off()
plt.show()

# %%
# The map gives the pixels of each element, e.g. their number and their mean gray level with
# :func:`numpy.bincount`: the basis of the statistics of the image by element.

seen = element_map >= 0
n_pixels = numpy.bincount(element_map[seen], minlength=mesh.n_elements)
mean_gray_levels = numpy.bincount(element_map[seen], weights=gray_levels[seen], minlength=mesh.n_elements)
mean_gray_levels /= numpy.maximum(n_pixels, 1)
print(f"Pixels per element: {n_pixels[n_pixels > 0].min()} to {n_pixels.max()}")
print(f"Mean gray level of the elements seen: {mean_gray_levels[n_pixels > 0].mean():.1f}")

# %%
# Projected areas
# ---------------
#
# :func:`pysdic.compute_projected_elements_areas` integrates the exact projection of each element
# with its Gauss points. It ignores the occlusions: compared with the number of pixels of the map,
# the elements of the cylinder hidden by the plate fall below the diagonal.

from pysdic import compute_projected_elements_areas, display_projected_elements_areas

areas = compute_projected_elements_areas(mesh, view)

fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(areas[:n_cylinder], n_pixels[:n_cylinder], s=10, label="cylinder")
ax.scatter(areas[n_cylinder:], n_pixels[n_cylinder:], s=10, label="plate")
ax.plot([0, areas.max()], [0, areas.max()], "k--", linewidth=1)
ax.set_xlabel("Projected area (pixels²)")
ax.set_ylabel("Pixels in the elements map")
ax.legend()
plt.show()

display_projected_elements_areas(mesh, view)

# %%
# Material points seen by the pixels
# ----------------------------------
#
# :func:`pysdic.compute_pixel_integration_points` gives one integration point per pixel seeing the
# mesh, with the occlusions:
#
# - ``method="raycast"`` (default, exact): ray casting of the pixels on the mesh;
# - ``method="raster"`` (fast, approximate): the elements map, with the natural coordinates
#   interpolated linearly in the projected sub-triangles of the subdivided elements.
#
# The material points of the raster are reprojected on the sensor: the distance to the center of
# their pixel measures the error of the approximation, which decreases with ``n_subdivisions``.

import time
from pysdic import compute_pixel_integration_points, display_pixel_integration_points

start = time.perf_counter()
points_raycast, pixels_raycast = compute_pixel_integration_points(mesh, view)
time_raycast = time.perf_counter() - start
start = time.perf_counter()
points_raster, pixels_raster = compute_pixel_integration_points(mesh, view, method="raster")
time_raster = time.perf_counter() - start
print(f"raycast: {points_raycast.n_points} points in {time_raycast:.3f} s")
print(f"raster:  {points_raster.n_points} points in {time_raster:.3f} s")

for n_subdivisions in (1, 2, 4):
    points, pixels = compute_pixel_integration_points(mesh, view, method="raster", n_subdivisions=n_subdivisions)
    world_points = mesh.compute_property_interpolation(mesh.coordinates, points)
    errors = numpy.linalg.norm(camera.project(world_points).image_points - pixels[:, ::-1], axis=1)
    print(f"Raster, n_subdivisions={n_subdivisions}: reprojection error mean {errors.mean():.4f} px, max {errors.max():.4f} px")

display_pixel_integration_points(mesh, view, stride=4)

# %%
# Visibility of integration points
# --------------------------------
#
# :func:`pysdic.compute_visibility` checks whether given integration points are seen by the
# camera: here, the Gauss points of the elements. The points of the cylinder behind the plate and
# near its silhouette are hidden. The test is exact with ``method="raycast"`` (default), and fast
# with ``method="raster"`` (z-buffer of the rasterized mesh, without ``open3d``, refined with
# ``n_subdivisions``).

from pysdic import IntegrationPoints, compute_visibility, display_visibility

gauss_points = IntegrationPoints.from_gauss_points(mesh.element_type, mesh.n_elements)
visible = compute_visibility(mesh, gauss_points, view)
print(f"{int(visible.sum())} / {gauss_points.n_points} Gauss points visible")

for n_subdivisions in (1, 4):
    visible_raster = compute_visibility(mesh, gauss_points, view, method="raster", n_subdivisions=n_subdivisions)
    print(
        f"raster, n_subdivisions={n_subdivisions}: {int(visible_raster.sum())} visible, "
        f"{int((visible_raster != visible).sum())} differences"
    )

display_visibility(mesh, gauss_points, view)

# %%
# Summary
# -------
#
# ===================================================== ======================================================
# Function                                              Accuracy
# ===================================================== ======================================================
# ``compute_projected_bounding_box``, ``_roi``          Exact for the sampled points (``n_subdivisions``)
# ``compute_projected_uvmap``                           Exact at the vertices, linear inside the elements
# ``compute_projected_elements_areas``                  Exact projection, Gauss quadrature
# ``compute_visibility``                                Exact (``"raycast"``) or raster (``"raster"``)
# ``compute_pixel_integration_points``                  Exact (``"raycast"``) or raster (``"raster"``)
# ``compute_projected_mesh_mask``, ``_elements_map``    Raster
# ===================================================== ======================================================
#
# The raster functions, and the sampling of the bounding box, are refined with ``n_subdivisions``.
# The mask, the UV map and the projected areas ignore the occlusions. The elements map (unless
# ``occlusions=False``), the pixel integration points and the visibility take them into account.