r"""
.. _example_workflows_camera_calibration:

Calibrating a camera from 3D - 2D correspondences
=================================================

.. contents:: Table of Contents
   :local:
   :depth: 1
   :backlinks: top

:func:`pysdic.workflows.calibrate_camera_from_correspondences` calibrates a camera
(:class:`pysdic.PinholeIntrinsic`, a distortion model and :class:`pysdic.PerspectiveExtrinsic`)
from **one** set of non coplanar 3D :math:`\leftrightarrow` 2D correspondences, without initial
guess: DLT initialization, then Levenberg-Marquardt by stages.

"""

# %%
# A non coplanar target
# ---------------------
#
# The target is a corner of a box: a floor and two orthogonal walls, with a regular grid of
# points on each face (e.g. the centers of the markers of a 3D calibration target).

import numpy
from scipy.spatial.transform import Rotation
from pysdic import BrownDistortion, PerspectiveExtrinsic, PinholeIntrinsic, project_points

floor = numpy.stack(numpy.meshgrid(numpy.linspace(-1, 1, 12), numpy.linspace(-1, 1, 12)), axis=-1).reshape(-1, 2)
u, v = numpy.meshgrid(numpy.linspace(-1, 1, 12), numpy.linspace(0, 1.6, 8))
world_points = numpy.vstack((
    numpy.column_stack((floor, numpy.zeros(len(floor)))),  # Floor z = 0
    numpy.column_stack((numpy.full(u.size, -1.0), u.ravel(), v.ravel())),  # Wall x = -1
    numpy.column_stack((u.ravel(), numpy.full(u.size, 1.0), v.ravel())),  # Wall y = 1
))
print(f"{len(world_points)} 3D points")

# %%
# The true camera and the observations
# ------------------------------------
#
# A camera of :math:`1280 \times 1024` pixels with a radial and tangential distortion
# (:class:`pysdic.BrownDistortion` with 5 parameters :math:`k_1, k_2, p_1, p_2, k_3`) looks at the
# corner. The observed image points have a noise of 0.1 pixel.

height, width = 1024, 1280
true_intrinsic = PinholeIntrinsic([1000.0, 1000.0, 640.0, 512.0])
true_distortion = BrownDistortion([-0.12, 0.08, 0.0005, -0.0008, 0.0])

center = numpy.array([1.0, -1.0, 0.9]) / numpy.linalg.norm([1.0, -1.0, 0.9]) * 3.4  # Optical center
z_axis = numpy.array([-0.1, 0.1, 0.4]) - center  # Looking at the corner
z_axis /= numpy.linalg.norm(z_axis)
x_axis = numpy.cross(z_axis, [0.0, 0.0, 1.0])
x_axis /= numpy.linalg.norm(x_axis)
R = numpy.stack((x_axis, numpy.cross(z_axis, x_axis), z_axis))  # World to camera
true_extrinsic = PerspectiveExtrinsic.from_rt(rvec=Rotation.from_matrix(R).as_rotvec(), tvec=-R @ center)

rng = numpy.random.default_rng(0)
exact_image_points = project_points(world_points, true_intrinsic, true_distortion, true_extrinsic).x
image_points = exact_image_points + rng.normal(0.0, 0.1, exact_image_points.shape)

# %%
# Calibration
# -----------
#
# The distortion is given as a model (its parameters are ignored: the calibration starts without
# distortion). Its parameters are opened by stages: :math:`k_1`, then :math:`k_1, k_2`, then all,
# to avoid a divergence of the high order terms before the intrinsic is well estimated.

from pysdic.workflows import calibrate_camera_from_correspondences

calibration = calibrate_camera_from_correspondences(
    world_points, image_points, BrownDistortion(n_parameters=5),
    distortion_stages=[[0], [0, 1], [0, 1, 2, 3, 4]],
)

print(f"RMS after the DLT: {calibration.initial_rms:.3f} px, after the optimization: {calibration.rms:.3f} px")
for name, result in calibration.stages:
    print(f"  {name}: cost {float(result.cost):.3f}")

numpy.set_printoptions(precision=4, suppress=True)
print("Intrinsic  ", calibration.intrinsic.parameters, "true", true_intrinsic.parameters)
print("Distortion ", calibration.distortion.parameters, "true", true_distortion.parameters)
print("Extrinsic  ", calibration.extrinsic.parameters, "true", true_extrinsic.parameters)

# %%
# .. note::
#
#     The distortion parameters can differ from the true ones while the reprojection is as
#     good: :math:`k_2` and :math:`k_3` are strongly correlated when the points do not reach the
#     corners of the image. Compare the distortion fields rather than the parameters.

grid = numpy.stack(numpy.meshgrid(numpy.linspace(0, width, 9), numpy.linspace(0, height, 7)), axis=-1).reshape(-1, 2)
normalized = (grid - true_intrinsic.parameters[2:4]) / true_intrinsic.parameters[0:2]  # Normalized coordinates
field_error = (true_distortion.apply(normalized).x - calibration.distortion.apply(normalized).x) * true_intrinsic.parameters[0:2]
print(f"Maximum error of the distortion field on the image: {numpy.abs(field_error).max():.3f} px")

# %%
# Reprojection residuals
# ----------------------
#
# The residuals are of the size of the noise, without structure over the image.

import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7, 5.6))
ax.scatter(*image_points.T, s=6, color="gray", label="Image points")
quiver = ax.quiver(*image_points.T, *calibration.residuals.T, numpy.linalg.norm(calibration.residuals, axis=1),
                   angles="xy", scale_units="xy", scale=0.002, cmap="viridis")
fig.colorbar(quiver, ax=ax, label="|residual| (px)")
ax.set_xlim(0, width)
ax.set_ylim(height, 0)
ax.set_aspect("equal")
ax.set_title(f"Reprojection residuals (x 500), RMS {calibration.rms:.3f} px")
ax.legend(loc="lower right")
plt.show()

# %%
# Robustness to outliers
# ----------------------
#
# With wrong correspondences (here 10 points moved by about 30 pixels), a last stage with a
# robust loss (``loss="soft_l1"``, soft threshold ``loss_scale`` in pixels) reduces their weight.
#
# .. important::
#
#     The robust stage starts from the least squares solution, biased by the outliers. With many
#     or large outliers, remove them before the calibration (e.g. from the residuals of a first
#     calibration).

outliers = image_points.copy()
outliers[:10] += rng.normal(0.0, 30.0, (10, 2))

least_squares = calibrate_camera_from_correspondences(world_points, outliers, BrownDistortion(n_parameters=5))
robust = calibrate_camera_from_correspondences(
    world_points, outliers, BrownDistortion(n_parameters=5), loss="soft_l1", loss_scale=0.5,
)
for name, calib in (("Least squares", least_squares), ("Robust", robust)):
    error = numpy.abs(calib.intrinsic.parameters - true_intrinsic.parameters).max()
    print(f"{name}: maximum error on the intrinsic {error:.2f} px, "
          f"median |residual| of the inliers {numpy.median(numpy.abs(calib.residuals[10:])):.3f} px")
