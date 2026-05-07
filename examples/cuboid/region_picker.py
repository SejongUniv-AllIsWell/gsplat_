"""Interactive region picker (debug-only).

Stage workflow (assumes **y-axis is up** in the room frame):

  Stage 1 — rx / rz sliders:
      Tilt the COLMAP world so its y-axis becomes vertical (the world's "up").

  Stage 2 — floor_y / ceiling_y sliders:
      Drag two horizontal planes to mark the floor and the ceiling.

  Stage 3 — ry slider, then x_min/x_max/z_min/z_max sliders:
      Rotate around the (now vertical) y-axis to align walls with x/z, then
      drag four vertical planes to mark the walls.

  Save → cuboid.json with world_to_room and AABB (centered at origin).

Math:
      q = R · p_colmap                (rotation only)
      c = (mid_x, mid_y, mid_z)       (q-frame box center)
      world_to_room = [[R | -c], [0|1]]
      aabb in room frame: ±(half_x, half_y, half_z)

Run:
    python examples/cuboid/region_picker.py \
        --data-dir <colmap_dir> --output cuboid.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import viser

_EXAMPLES_DIR = str(Path(__file__).resolve().parent.parent)
if _EXAMPLES_DIR not in sys.path:
    sys.path.insert(0, _EXAMPLES_DIR)

from datasets.colmap import Parser  # noqa: E402


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------


def _R_axis(axis: str, deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)
    raise ValueError(axis)


def _compose_R(rx: float, ry: float, rz: float) -> np.ndarray:
    """Composition order: q = R_y(ry) · R_z(rz) · R_x(rx) · p_colmap.

    Stage 1 (rx, rz) is applied first to make y-axis vertical, then Stage 3
    (ry) rotates around the now-vertical y to align walls.
    """
    return _R_axis("y", ry) @ _R_axis("z", rz) @ _R_axis("x", rx)


def _rotmat_to_wxyz(R: np.ndarray) -> tuple:
    m00, m11, m22 = R[0, 0], R[1, 1], R[2, 2]
    trace = m00 + m11 + m22
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return (float(w), float(x), float(y), float(z))


# ---------------------------------------------------------------------------
# Picker
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="COLMAP scene directory")
    ap.add_argument(
        "--output",
        default="./cuboid.json",
        help="default output path (editable in the UI; default: ./cuboid.json)",
    )
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--data-factor", type=int, default=4)
    args = ap.parse_args()

    print(f"[region_picker] loading COLMAP scene from {args.data_dir}...")
    parser = Parser(
        data_dir=args.data_dir,
        factor=args.data_factor,
        normalize=True,
        test_every=8,
        load_exposure=False,
    )
    pts = parser.points.astype(np.float32)
    rgb = parser.points_rgb.astype(np.uint8)
    print(f"[region_picker] loaded {pts.shape[0]} points.")

    server = viser.ViserServer(port=args.port, verbose=False)

    # 5/95 percentile reference values for default ranges.
    p_lo = np.percentile(pts, 5, axis=0)
    p_hi = np.percentile(pts, 95, axis=0)
    span = float(np.linalg.norm(p_hi - p_lo))
    bound = max(span * 1.5, 5.0)   # slider range goes to ±bound

    # Show original COLMAP point cloud (in colmap world).
    server.scene.add_point_cloud(
        name="/colmap_points",
        points=pts,
        colors=rgb,
        point_size=float(span * 0.0006),
        point_shape="circle",
    )

    gui = server.gui

    # ---- Stage 1: world tilt to make y vertical --------------------------
    with gui.add_folder("Stage 1: tilt (y-axis = up)"):
        rx_s = gui.add_slider("rx (deg)", -180.0, 180.0, 0.5, 0.0)
        rz_s = gui.add_slider("rz (deg)", -180.0, 180.0, 0.5, 0.0)

    # ---- Stage 2: floor / ceiling ----------------------------------------
    with gui.add_folder("Stage 2: floor / ceiling (drag)"):
        floor_y_s = gui.add_slider("floor_y", -bound, bound, 0.005, float(p_lo[1]))
        ceil_y_s = gui.add_slider("ceiling_y", -bound, bound, 0.005, float(p_hi[1]))

    # ---- Stage 3: yaw + 4 walls ------------------------------------------
    with gui.add_folder("Stage 3: yaw + walls (drag)"):
        ry_s = gui.add_slider("ry (deg)", -180.0, 180.0, 0.5, 0.0)
        x_min_s = gui.add_slider("x_min", -bound, bound, 0.005, float(p_lo[0]))
        x_max_s = gui.add_slider("x_max", -bound, bound, 0.005, float(p_hi[0]))
        z_min_s = gui.add_slider("z_min", -bound, bound, 0.005, float(p_lo[2]))
        z_max_s = gui.add_slider("z_max", -bound, bound, 0.005, float(p_hi[2]))

    with gui.add_folder("Save"):
        output_path_input = gui.add_text(
            "output path",
            initial_value=str(Path(args.output).expanduser().resolve()),
        )
        save_btn = gui.add_button("Save cuboid.json")
        info = gui.add_text("info", initial_value="(adjust sliders, then Save)", disabled=True)

    # ---- Live visuals ----------------------------------------------------
    # 8 corner box: drawn as 12 line segments in COLMAP world.
    box_handle = server.scene.add_line_segments(
        name="/cuboid_box",
        points=np.zeros((12, 2, 3), dtype=np.float32),
        colors=np.tile(np.array([255, 80, 80], dtype=np.uint8), (12, 2, 1)),
        line_width=2.5,
    )

    # Floor / ceiling planes drawn as a rectangle outline (4 segments each).
    floor_handle = server.scene.add_line_segments(
        name="/floor",
        points=np.zeros((4, 2, 3), dtype=np.float32),
        colors=np.tile(np.array([80, 200, 80], dtype=np.uint8), (4, 2, 1)),
        line_width=3.0,
    )
    ceil_handle = server.scene.add_line_segments(
        name="/ceiling",
        points=np.zeros((4, 2, 3), dtype=np.float32),
        colors=np.tile(np.array([80, 80, 240], dtype=np.uint8), (4, 2, 1)),
        line_width=3.0,
    )

    EDGE_PAIRS = [
        (0, 1), (1, 2), (2, 3), (3, 0),  # bottom (y=floor_y)
        (4, 5), (5, 6), (6, 7), (7, 4),  # top    (y=ceiling_y)
        (0, 4), (1, 5), (2, 6), (3, 7),  # verticals
    ]

    def _q_corners() -> np.ndarray:
        x0, x1 = x_min_s.value, x_max_s.value
        y0, y1 = floor_y_s.value, ceil_y_s.value
        z0, z1 = z_min_s.value, z_max_s.value
        return np.array(
            [
                [x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1],
                [x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1],
            ],
            dtype=np.float64,
        )

    def _q_to_colmap(q_pts: np.ndarray) -> np.ndarray:
        """q = R · p_colmap  ⇒  p_colmap = R^T · q."""
        R = _compose_R(rx_s.value, ry_s.value, rz_s.value)
        return q_pts @ R  # since (R.T @ q.T).T = q @ R

    def _refresh(_=None):
        c_q = _q_corners()
        c_world = _q_to_colmap(c_q)
        # Box edges
        segs = np.stack(
            [np.stack([c_world[a], c_world[b]], axis=0) for a, b in EDGE_PAIRS],
            axis=0,
        ).astype(np.float32)
        box_handle.points = segs
        # Floor rectangle (corners 0,1,2,3)
        floor_segs = np.stack(
            [
                np.stack([c_world[0], c_world[1]], axis=0),
                np.stack([c_world[1], c_world[2]], axis=0),
                np.stack([c_world[2], c_world[3]], axis=0),
                np.stack([c_world[3], c_world[0]], axis=0),
            ],
            axis=0,
        ).astype(np.float32)
        floor_handle.points = floor_segs
        # Ceiling rectangle (corners 4,5,6,7)
        ceil_segs = np.stack(
            [
                np.stack([c_world[4], c_world[5]], axis=0),
                np.stack([c_world[5], c_world[6]], axis=0),
                np.stack([c_world[6], c_world[7]], axis=0),
                np.stack([c_world[7], c_world[4]], axis=0),
            ],
            axis=0,
        ).astype(np.float32)
        ceil_handle.points = ceil_segs

    for s in (
        rx_s, rz_s, ry_s, floor_y_s, ceil_y_s,
        x_min_s, x_max_s, z_min_s, z_max_s,
    ):
        s.on_update(_refresh)
    _refresh()

    @save_btn.on_click
    def _(_):
        # Validate ordering
        if floor_y_s.value >= ceil_y_s.value:
            info.value = "ERROR: floor_y must be < ceiling_y"
            return
        if x_min_s.value >= x_max_s.value or z_min_s.value >= z_max_s.value:
            info.value = "ERROR: min must be < max for x and z"
            return

        R = _compose_R(rx_s.value, ry_s.value, rz_s.value)
        cx = 0.5 * (x_min_s.value + x_max_s.value)
        cy = 0.5 * (floor_y_s.value + ceil_y_s.value)
        cz = 0.5 * (z_min_s.value + z_max_s.value)
        c = np.array([cx, cy, cz], dtype=np.float64)

        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = -c

        hx = 0.5 * (x_max_s.value - x_min_s.value)
        hy = 0.5 * (ceil_y_s.value - floor_y_s.value)
        hz = 0.5 * (z_max_s.value - z_min_s.value)

        data = {
            "version": 1,
            "world_to_room": T.tolist(),
            "aabb": {
                "min": [-hx, -hy, -hz],
                "max": [+hx, +hy, +hz],
            },
        }
        path_str = output_path_input.value.strip()
        if not path_str:
            info.value = "ERROR: output path is empty"
            return
        try:
            out = Path(path_str).expanduser()
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            info.value = f"ERROR: {e}"
            return
        info.value = f"saved → {out}"
        print(f"[region_picker] saved cuboid.json to {out}")

    print(f"[region_picker] viser running on port {args.port}. Ctrl+C to exit.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("[region_picker] bye.")


if __name__ == "__main__":
    main()
