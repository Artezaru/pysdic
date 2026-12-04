"""
Generate the figures of the element types of :mod:`pysdic.fem` (``<element_type>.png``).

Each figure shows the reference element of a type, its nodes numbered from 1 (order of the
shape functions, VTK and meshio) and its Gauss points (see :func:`pysdic.fem.get_gauss_points`).

Run from any directory: ``python generate_element_figures.py``.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy

from pysdic import fem

OUTPUT_DIRECTORY = os.path.dirname(os.path.abspath(__file__))
NODE_COLOR, GAUSS_COLOR, EDGE_COLOR = "tab:blue", "tab:red", "black"


def _edges_polylines(properties):
    # Straight segments between the successive nodes of each edge (a, [mid], b)
    nodes = numpy.asarray(properties["nodes_natural_coordinates"], dtype=float)
    return [nodes[list(edge)] for edge in properties["edges"]]


def _label_offsets(nodes, center, distance):
    # Offset of each node label, away from the center of the element
    directions = nodes - center
    norms = numpy.linalg.norm(directions, axis=1, keepdims=True)
    directions = numpy.where(norms > 1e-12, directions / numpy.maximum(norms, 1e-12), 0.0)
    if directions.shape[1] > 1:
        directions[norms[:, 0] <= 1e-12, 1] = 1.0  # Center node: label above
    return distance * directions


def _figure_1d(element_type, properties, gauss_points):
    nodes = numpy.asarray(properties["nodes_natural_coordinates"], dtype=float)[:, 0]
    fig, ax = plt.subplots(figsize=(5, 1.8))
    ax.plot([-1, 1], [0, 0], color=EDGE_COLOR, linewidth=1.5)
    ax.scatter(nodes, numpy.zeros_like(nodes), s=60, color=NODE_COLOR, zorder=3, label="Nodes")
    for index, x in enumerate(nodes):
        ax.annotate(str(index + 1), (x, 0), xytext=(0, 9), textcoords="offset points", ha="center", color=NODE_COLOR)
    ax.scatter(gauss_points[:, 0], numpy.zeros(len(gauss_points)), marker="x", s=50, color=GAUSS_COLOR, zorder=4,
               label=f"Gauss points ({len(gauss_points)})")
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-0.15, 0.3)
    ax.set_yticks([])
    ax.set_xlabel(r"$\xi$")
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    return fig, ax


def _figure_2d(element_type, properties, gauss_points):
    nodes = numpy.asarray(properties["nodes_natural_coordinates"], dtype=float)
    fig, ax = plt.subplots(figsize=(4, 4))
    corners = nodes[list(properties["corner_nodes"])]
    ax.fill(corners[:, 0], corners[:, 1], color="0.93", zorder=0)
    for polyline in _edges_polylines(properties):
        ax.plot(polyline[:, 0], polyline[:, 1], color=EDGE_COLOR, linewidth=1.5, zorder=1)
    ax.scatter(nodes[:, 0], nodes[:, 1], s=60, color=NODE_COLOR, zorder=3, label="Nodes")
    offsets = _label_offsets(nodes, numpy.asarray(properties["reference_center"]), 0.12)
    for index, (point, offset) in enumerate(zip(nodes, offsets)):
        ax.text(*(point + offset), str(index + 1), ha="center", va="center", color=NODE_COLOR, fontsize=11)
    ax.scatter(gauss_points[:, 0], gauss_points[:, 1], marker="x", s=50, color=GAUSS_COLOR, zorder=4,
               label=f"Gauss points ({len(gauss_points)})")
    low, high = nodes.min(axis=0) - 0.3, nodes.max(axis=0) + 0.3
    ax.set_xlim(low[0], high[0])
    ax.set_ylim(low[1], high[1])
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\xi$")
    ax.set_ylabel(r"$\eta$")
    return fig, ax


def _figure_3d(element_type, properties, gauss_points):
    nodes = numpy.asarray(properties["nodes_natural_coordinates"], dtype=float)
    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(projection="3d")
    for polyline in _edges_polylines(properties):
        ax.plot(*polyline.T, color=EDGE_COLOR, linewidth=1.2)
    ax.scatter(*nodes.T, s=50, color=NODE_COLOR, depthshade=False, label="Nodes")
    size = numpy.ptp(nodes, axis=0).max()
    offsets = _label_offsets(nodes, numpy.asarray(properties["reference_center"]), 0.16 * size)
    for index, (point, offset) in enumerate(zip(nodes, offsets)):
        ax.text(*(point + offset), str(index + 1), ha="center", va="center", color=NODE_COLOR, fontsize=10)
    ax.scatter(*gauss_points.T, marker="x", s=25, color=GAUSS_COLOR, depthshade=False,
               label=f"Gauss points ({len(gauss_points)})")
    low, high = nodes.min(axis=0), nodes.max(axis=0)
    for set_limits, set_ticks, a, b in zip(
        (ax.set_xlim, ax.set_ylim, ax.set_zlim), (ax.set_xticks, ax.set_yticks, ax.set_zticks), low, high
    ):
        set_limits(a - 0.1 * size, b + 0.1 * size)
        set_ticks([a, (a + b) / 2, b])
    ax.view_init(elev=22, azim=-55)
    ax.set_box_aspect((1, 1, 1))
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_visible(False)
    ax.set_xlabel(r"$\xi$")
    ax.set_ylabel(r"$\eta$")
    ax.set_zlabel(r"$\zeta$")
    return fig, ax


def generate(element_type):
    properties = fem.get_element_type_properties(element_type)
    gauss_points = numpy.asarray(fem.get_gauss_points(element_type), dtype=float)
    K = properties["expected_K"]
    if K == 1:
        fig, ax = _figure_1d(element_type, properties, gauss_points)
    elif K == 2:
        fig, ax = _figure_2d(element_type, properties, gauss_points)
    elif K == 3:
        fig, ax = _figure_3d(element_type, properties, gauss_points)
    else:
        raise RuntimeError(f"[INTERNAL] No figure for the elements of dimension K={K}.")
    ax.set_title(f"{element_type} (Gauss degree {properties['gauss_degree']})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, {1: -0.55, 2: -0.12, 3: -0.02}[K]), ncol=2, frameon=False)
    path = os.path.join(OUTPUT_DIRECTORY, f"{element_type}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    for element_type in fem.list_element_types():
        print(generate(element_type))
