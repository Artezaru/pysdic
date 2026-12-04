r"""
.. _example_workflows_image_quality:

Checking the quality of the images
==================================

.. contents:: Table of Contents
   :local:
   :depth: 1
   :backlinks: top

Before a measure (or along a test), :mod:`pysdic.workflows` checks the images seen through the
mesh of an analysis:

- :func:`pysdic.workflows.compute_image_quality`: the metrics of the image of a view seen
  through a mesh (gray levels, contrast, saturation, quantization, entropy, mean intensity
  gradient, sharpness, size of the speckle);
- :func:`pysdic.workflows.compute_analysis_image_quality`: the same for a view of a frame of an
  analysis, with the mesh deformed by the displacement of the frame.

The same metrics are given on the whole projected mesh (floats) and per element (arrays
:math:`(N_e,)`), to find and filter the elements seen through a bad part of an image.

.. important::

    Requires the optional package ``open3d`` (ray casting of the synthetic images).

"""

# %%
# A test with a reflection and a blur
# -----------------------------------
#
# A speckled plate moves between the frames 0 and 1 in front of two cameras, with a noise of
# 1 gray level. At the frame 1, the image of the first camera has a reflection (a saturated disk
# of 15 pixels) and is out of focus on the left part of the mesh (Gaussian blur of 2 pixels).

import numpy
from scipy.ndimage import gaussian_filter
from pysdic import (
    Camera, Image, PerspectiveExtrinsic, PinholeIntrinsic, add_gaussian_noise, compute_projected_roi,
    compute_wave_speckle, create_3d_quadrangle_4_heightmap, create_bicamera_analysis, generate_synthetic_image,
    quantize_image,
)

height, width = 180, 240
cameras = [
    Camera(
        height, width,
        extrinsic=PerspectiveExtrinsic.from_rt(rvec=[numpy.pi, side * 0.15, 0.0], tvec=[side * 0.6, 0.0, 5.0]),
        intrinsic=PinholeIntrinsic.from_matrix([[300.0, 0.0, 120.0], [0.0, 300.0, 90.0], [0.0, 0.0, 1.0]]),
    )
    for side in (1, -1)
]

plate = create_3d_quadrangle_4_heightmap(x_bounds=(-2.5, 2.5), y_bounds=(-2.0, 2.0), n_x=41, n_y=33)
x, y = numpy.linspace(-2.5, 2.5, 500), numpy.linspace(2.0, -2.0, 400)
texture = compute_wave_speckle(numpy.stack(numpy.meshgrid(x, y), axis=-1), wavelength=0.15)


def true_displacement(points: numpy.ndarray) -> numpy.ndarray:
    x, y = points[:, 0], points[:, 1]
    return numpy.stack((0.04 + 0.02 * y, -0.03 + 0.01 * x, 0.05 + 0.02 * x), axis=1)


mesh = create_3d_quadrangle_4_heightmap(x_bounds=(-1.0, 1.0), y_bounds=(-0.6, 0.6), n_x=9, n_y=7)
truth = true_displacement(mesh.coordinates)
reflection = numpy.array([[0.5, 0.25, 0.0]])


def acquire(camera: Camera, frame: int, seed: int, defects: bool = False) -> Image:
    rendered = generate_synthetic_image(
        plate, camera, texture, displacement=frame * true_displacement(plate.coordinates), n_samples=2
    )[..., 0]
    if defects:
        rendered[:, :160] = gaussian_filter(rendered, 2.0)[:, :160]  # Out of focus on the left
    data = add_gaussian_noise(rendered, std=1.0, seed=seed)
    if defects:
        cx, cy = camera.project(reflection + true_displacement(reflection)).image_points[0]
        rows, columns = numpy.mgrid[0:height, 0:width]
        data[(columns - cx) ** 2 + (rows - cy) ** 2 <= 15.0**2] = 255.0
    data = quantize_image(data, bit_depth=8)
    return Image.from_array(data, roi=compute_projected_roi(mesh, camera, warp_by=frame * truth, margin=10))


images = [
    [acquire(camera, frame, seed=2 * frame + k, defects=(k == 0 and frame == 1)) for frame in range(2)]
    for k, camera in enumerate(cameras)
]
analysis = create_bicamera_analysis(mesh, cameras[0], cameras[1], images[0], images[1])
analysis.set_zero_displacement(0)
analysis.set_displacement(1, truth)  # Known here, measured (or initialized) in practice

# %%
# Quality of each view
# --------------------
#
# :func:`pysdic.workflows.compute_analysis_image_quality` uses the pixels of the map of the
# elements of the mesh deformed at the frame (see :func:`pysdic.compute_projected_elements_map`)
# inside the ROI of the image (a rasterization of the elements, whose boundaries are refined with
# ``n_subdivisions``). The metrics of the whole mesh (field ``mesh`` of the result) give
# a summary of each view: the view ``(1, 0)`` has a saturation and a lower gradient (its
# sharpness is dominated by the edges of the reflection).

from pysdic.workflows import compute_analysis_image_quality

qualities = {
    (frame, view): compute_analysis_image_quality(analysis, frame, view)
    for frame in range(2)
    for view in range(2)
}

print("view     pixels  mean   std  contrast  sat. high  levels  entropy   MIG  sharpness  speckle (x, y)")
for (frame, view), quality in qualities.items():
    m = quality.mesh
    print(
        f"{(frame, view)}  {m.n_pixels:6d}  {m.mean:5.1f}  {m.std:4.1f}  {m.contrast:8.2f}  {100 * m.saturation_high:8.2f}%"
        f"  {m.n_levels:6d}  {m.entropy:7.2f}  {m.mig:4.1f}  {m.sharpness:9.1f}  ({m.speckle_size_x:.1f}, {m.speckle_size_y:.1f})"
    )

# %%
# Quality of each element
# -----------------------
#
# The field ``elements`` gives the same metrics per element: the reflection appears in the
# saturation, the blur in the mean intensity gradient (MIG) and in the sharpness (variance of
# the Laplacian). The gradient and the Laplacian are evaluated with the interpolation function
# of the image, as seen by the correlation.

import matplotlib.pyplot as plt
from pysdic import ImagePlotter

quality = qualities[(1, 0)]
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
metrics = {
    "saturation_high": quality.elements.saturation_high,
    "mig": quality.elements.mig,
    "log10(sharpness)": numpy.log10(quality.elements.sharpness),
}
for ax, (name, values) in zip(axes, metrics.items()):
    plotter = ImagePlotter(analysis.get_view(1, 0), ax=ax)
    plotter.add_image()
    plotter.add_mesh(
        mesh, warp_by=analysis.get_displacement(1), element_property=values,
        property_cmap="viridis", face_opacity=0.7, show_vertices=False, show_bar=True,
    )
    plotter.set_title(f"{name} per element, view (1, 0)")
plt.show()

# %%
# The map of the elements of the result gives the pixels of each element, e.g. to see the
# histogram of the gray levels of the most saturated element.

element = int(numpy.nanargmax(quality.elements.saturation_high))
gray_levels = analysis.get_view(1, 0).image.image[quality.element_map == element]

fig, ax = plt.subplots(figsize=(6, 3))
ax.hist(gray_levels, bins=64, range=(0, 255))
ax.set_xlabel("Gray level")
ax.set_ylabel("Pixels")
ax.set_title(f"Element {element}: {100 * quality.elements.saturation_high[element]:.0f} % saturated")
plt.show()

# %%
# Size of the speckle
# -------------------
#
# The size of the speckle is the full width at half maximum of the autocorrelation of the gray
# levels, in pixels. It is always computed on the whole mesh, and per element with
# ``element_speckle_size=True`` (one FFT per element). The blur enlarges the speckle of the
# elements on the left, and the saturated elements have almost no speckle left.

quality = compute_analysis_image_quality(analysis, 1, 0, element_speckle_size=True)
reference = compute_analysis_image_quality(analysis, 0, 0, element_speckle_size=True)

fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(reference.elements.speckle_size_x, quality.elements.speckle_size_x, s=12)
limits = (0.0, numpy.nanmax(quality.elements.speckle_size_x) + 1.0)
ax.plot(limits, limits, "k--", linewidth=1)
ax.set_xlabel("Speckle size along x at the frame 0 (pixels)")
ax.set_ylabel("Speckle size along x at the frame 1 (pixels)")
plt.show()

# %%
# Filtering the elements
# ----------------------
#
# The arrays of the elements give a mask of the elements to keep, e.g. the elements entirely
# seen (``coverage``, the ratio of the number of pixels to the projected area), not saturated,
# and keeping at least 70 % of the gradient of the reference frame. The integration points of the
# other elements are removed.

from pysdic import IntegrationPoints

keep = (
    (quality.elements.coverage > 0.9)
    & (quality.elements.saturation_high < 0.01)
    & (quality.elements.mig > 0.7 * reference.elements.mig)
)
print(f"{int(keep.sum())} / {mesh.n_elements} elements kept, removed: {numpy.flatnonzero(~keep)}")

grid = IntegrationPoints.from_grid(mesh.element_type, mesh.n_elements, 6)
integration_points = grid.filter_elements(keep, renumber=False)
print(f"{integration_points.n_points} / {grid.n_points} integration points kept")

fig, ax = plt.subplots(figsize=(6, 4.5))
plotter = ImagePlotter(analysis.get_view(1, 0), ax=ax)
plotter.add_image()
plotter.add_mesh(
    mesh, warp_by=analysis.get_displacement(1), element_property=keep.astype(numpy.float64),
    property_cmap="RdYlGn", face_opacity=0.5, show_vertices=False,
)
plotter.set_title("Kept elements (green) and removed elements (red)")
plt.show()

# %%
# Without an analysis
# -------------------
#
# :func:`pysdic.workflows.compute_image_quality` takes a mesh and a view (and an optional
# displacement ``warp_by``): e.g. to check the images of a setup before creating the analysis.
# For a float image or a camera whose bit depth is lower than its dtype (12-bit in ``uint16``),
# give ``bit_depth``.

from pysdic import View
from pysdic.workflows import compute_image_quality

quality = compute_image_quality(mesh, View(cameras[1], images[1][0]), bit_depth=8)
print(f"MIG {quality.mesh.mig:.1f}, {quality.mesh.effective_bits:.2f} effective bits")