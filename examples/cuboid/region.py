"""Cuboid region representation.

A cuboid is a convex region defined by N half-space planes:
    inside  ⇔  n_i · p < sd_i  for all i

where n_i is the outward unit normal and sd_i = n_i · p₀ for any point p₀
on the plane.

For v1, only AABBs (axis-aligned bounding boxes) are supported. Higher-level
construction goes through `Cuboid.from_aabb`. Loading is via the cuboid.json
schema described in the project plan.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
from torch import Tensor


@dataclass
class Cuboid:
    """N planes (n, sd) defining a convex inside region in *room frame*.

    Attributes:
        planes: float tensor of shape [N, 4] = (n_x, n_y, n_z, sd).
        T: world (COLMAP) → room frame 4×4 transform that produced this region.
    """

    planes: Tensor  # [N, 4] (n_x, n_y, n_z, sd)
    T: Tensor       # [4, 4] world_to_room

    # ---- constructors --------------------------------------------------

    @classmethod
    def from_aabb(
        cls,
        aabb_min: Tensor,
        aabb_max: Tensor,
        T: Tensor,
    ) -> "Cuboid":
        """Build the 6-plane cuboid for an axis-aligned box.

        Outward normals point in ±x/±y/±z. sd is computed from a vertex on
        each face.
        """
        x_min, y_min, z_min = aabb_min.tolist()
        x_max, y_max, z_max = aabb_max.tolist()

        # outward normal n, plane offset sd = n · p₀
        rows = [
            (-1.0, 0.0, 0.0, -x_min),  # left wall   (point (x_min, *, *), n=-x)
            (+1.0, 0.0, 0.0, +x_max),
            (0.0, -1.0, 0.0, -y_min),
            (0.0, +1.0, 0.0, +y_max),
            (0.0, 0.0, -1.0, -z_min),  # floor
            (0.0, 0.0, +1.0, +z_max),  # ceiling
        ]
        planes = torch.tensor(rows, dtype=torch.float32)
        return cls(planes=planes, T=T.to(torch.float32))

    @classmethod
    def from_dict(cls, data: dict) -> "Cuboid":
        T = torch.tensor(data["world_to_room"], dtype=torch.float32)
        aabb = data["aabb"]
        return cls.from_aabb(
            aabb_min=torch.tensor(aabb["min"], dtype=torch.float32),
            aabb_max=torch.tensor(aabb["max"], dtype=torch.float32),
            T=T,
        )

    def to(self, device, dtype=None) -> "Cuboid":
        planes = self.planes.to(device=device, dtype=dtype) if dtype else self.planes.to(device)
        T = self.T.to(device=device, dtype=dtype) if dtype else self.T.to(device)
        return Cuboid(planes=planes, T=T)

    # ---- queries -------------------------------------------------------

    @property
    def normals(self) -> Tensor:
        return self.planes[..., :3]  # [N, 3]

    @property
    def sd(self) -> Tensor:
        return self.planes[..., 3]  # [N]

    def signed_distance_per_plane(self, points: Tensor) -> Tensor:
        """Signed distance to each plane.

        Args:
            points: [P, 3]
        Returns:
            [P, N], positive ⇒ point is on the +n_i side (outside that plane).
        """
        return points @ self.normals.T - self.sd

    def signed_distance(self, points: Tensor) -> Tensor:
        """Worst-case (max over planes) signed distance.

        D(p) = max_i (n_i · p − sd_i). Negative ⇒ inside the convex region.
        """
        return self.signed_distance_per_plane(points).max(dim=-1).values

    def inside_mask(self, points: Tensor) -> Tensor:
        """Boolean mask over points: True ⇒ inside cuboid (strict <)."""
        return self.signed_distance(points) < 0

    def nearest_plane(self, points: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """For each point, the nearest plane (min |signed distance|).

        Returns:
            normals: [P, 3] outward normal of the nearest plane.
            sd: [P] sd of the nearest plane.
            dist_signed: [P] signed distance to the nearest plane (positive=outside).
        """
        d_per = self.signed_distance_per_plane(points)              # [P, N]
        idx = d_per.abs().argmin(dim=-1)                              # [P]
        n_near = self.normals[idx]                                    # [P, 3]
        sd_near = self.sd[idx]                                        # [P]
        dist_signed = d_per.gather(-1, idx[..., None]).squeeze(-1)    # [P]
        return n_near, sd_near, dist_signed

    def boundary_weight(self, points: Tensor, margin: float) -> Tensor:
        """Smooth weight that ramps from 0 (deep interior) to 1 (on plane).

        w(p) = clamp((margin − |D(p)|) / margin, 0, 1)²

        Outside the cuboid w(p) is also clamp-driven; for outside points
        |D(p)| can exceed margin so w → 0 again. This is fine for our use
        (training uses w on inside-and-near-boundary gaussians).
        """
        d = self.signed_distance(points).abs()
        w = ((margin - d) / margin).clamp(0.0, 1.0)
        return w * w

    # ---- I/O -----------------------------------------------------------

    def aabb_extent(self) -> Tensor:
        """Diagonal length of the axis-aligned box (assumes the box is AABB).

        Used to derive a default boundary margin (5% of diagonal).
        """
        # planes are ordered [-x, +x, -y, +y, -z, +z]; sd encodes the bound
        # n=(-1,0,0), sd=-x_min  →  x_min = -sd
        # n=(+1,0,0), sd=+x_max  →  x_max = +sd
        x_min = -self.planes[0, 3]
        x_max = +self.planes[1, 3]
        y_min = -self.planes[2, 3]
        y_max = +self.planes[3, 3]
        z_min = -self.planes[4, 3]
        z_max = +self.planes[5, 3]
        size = torch.tensor([x_max - x_min, y_max - y_min, z_max - z_min])
        return float(size.norm())


def load_cuboid_json(path: str) -> Cuboid:
    with open(path, "r") as f:
        data = json.load(f)
    if data.get("version", 1) != 1:
        raise ValueError(f"Unsupported cuboid.json version: {data.get('version')}")
    return Cuboid.from_dict(data)
