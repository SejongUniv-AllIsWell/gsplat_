"""Viser overlay helpers for visualizing the cuboid during training."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .region import Cuboid


def _aabb_corners(cuboid: Cuboid) -> np.ndarray:
    """Return the 8 corners of the AABB defined by ``cuboid.planes`` (room frame).

    Plane order from ``Cuboid.from_aabb``:
        [-x, +x, -y, +y, -z, +z]  with sd = ±extent.
    """
    sd = cuboid.sd.detach().cpu().numpy()
    x_min, x_max = -sd[0], sd[1]
    y_min, y_max = -sd[2], sd[3]
    z_min, z_max = -sd[4], sd[5]
    corners = np.array(
        [
            [x_min, y_min, z_min],
            [x_max, y_min, z_min],
            [x_max, y_max, z_min],
            [x_min, y_max, z_min],
            [x_min, y_min, z_max],
            [x_max, y_min, z_max],
            [x_max, y_max, z_max],
            [x_min, y_max, z_max],
        ],
        dtype=np.float32,
    )
    return corners


def _aabb_edge_segments(cuboid: Cuboid) -> np.ndarray:
    """Return [12, 2, 3] line segments for the 12 edges of the AABB."""
    c = _aabb_corners(cuboid)
    edges = [
        # bottom rectangle (z_min)
        (0, 1), (1, 2), (2, 3), (3, 0),
        # top rectangle (z_max)
        (4, 5), (5, 6), (6, 7), (7, 4),
        # verticals
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    segs = np.stack([np.stack([c[a], c[b]], axis=0) for a, b in edges], axis=0)
    return segs.astype(np.float32)


def add_cuboid_overlay(
    server,
    cuboid: Cuboid,
    *,
    name: str = "/cuboid_wireframe",
    color: Tuple[int, int, int] = (255, 80, 80),
    line_width: float = 2.0,
    initial_visible: bool = True,
):
    """Add a wireframe of the cuboid to the viser scene with a GUI toggle.

    Returns:
        (line_handle, checkbox_handle): keep references on the trainer to
        avoid garbage collection.
    """
    segs = _aabb_edge_segments(cuboid)                      # [12, 2, 3]
    colors = np.tile(np.array(color, dtype=np.uint8), (segs.shape[0], 2, 1))
    line_handle = server.scene.add_line_segments(
        name=name,
        points=segs,
        colors=colors,
        line_width=line_width,
        visible=initial_visible,
    )
    checkbox = server.gui.add_checkbox("Show cuboid", initial_value=initial_visible)

    @checkbox.on_update
    def _(_):
        line_handle.visible = checkbox.value

    return line_handle, checkbox
