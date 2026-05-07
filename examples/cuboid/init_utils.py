"""Init pipeline helpers used by both soft and hard cuboid trainers.

The 8-step init pipeline:

1. COLMAP loading (handled by Parser, not in this module)
2. cuboid.json parsing            → load_cuboid_json
3. Apply T to all points/cameras  → apply_transform_to_parser
4. Filter outside points          → apply_transform_to_parser
5. Standard splat creation        → done by trainer (create_splats_with_optimizers)
6. Identify boundary band         → cuboid.signed_distance + mask
7. Set band quat (z ← n_near)     → align_band_quats
8. Set band s[2] smaller          → init_band_z_scale
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
from torch import Tensor

from .region import Cuboid


@torch.no_grad()
def apply_transform_to_parser(parser, cuboid: Cuboid) -> Tuple[int, int]:
    """Apply T to parser.points/camtoworlds (in-place) and filter outside points.

    Returns:
        (n_kept, n_total): for logging.
    """
    T = cuboid.T.cpu().numpy().astype(np.float64)
    R = T[:3, :3]
    t = T[:3, 3]

    # 3D points
    pts = parser.points.astype(np.float64)                          # [P, 3]
    pts_room = pts @ R.T + t                                         # [P, 3]
    n_total = pts_room.shape[0]

    # cuboid inside check (in room frame)
    pts_t = torch.from_numpy(pts_room).float()
    inside = cuboid.inside_mask(pts_t).cpu().numpy()
    n_kept = int(inside.sum())

    parser.points = pts_room[inside].astype(np.float32)
    parser.points_rgb = parser.points_rgb[inside]
    if hasattr(parser, "points_err") and parser.points_err is not None:
        parser.points_err = parser.points_err[inside]

    # Camera poses: camtoworlds is [N, 4, 4]
    parser.camtoworlds = (T @ parser.camtoworlds).astype(np.float32)

    return n_kept, n_total


@torch.no_grad()
def make_quat_from_z_axis(z_axis: Tensor) -> Tensor:
    """Build a wxyz quaternion whose corresponding rotation matrix has its
    third column equal to ``z_axis``.

    The other two axes are chosen to be orthonormal but otherwise arbitrary.

    Args:
        z_axis: [P, 3] unit vectors.
    Returns:
        quats: [P, 4] in wxyz order.
    """
    z = torch.nn.functional.normalize(z_axis, dim=-1)
    # Pick a reference axis not too parallel to z
    ref_x = torch.tensor([1.0, 0.0, 0.0], device=z.device, dtype=z.dtype).expand_as(z)
    ref_y = torch.tensor([0.0, 1.0, 0.0], device=z.device, dtype=z.dtype).expand_as(z)
    use_y = (z * ref_x).sum(dim=-1, keepdim=True).abs() > 0.9
    ref = torch.where(use_y, ref_y, ref_x)

    x = ref - (ref * z).sum(dim=-1, keepdim=True) * z
    x = torch.nn.functional.normalize(x, dim=-1)
    y = torch.linalg.cross(z, x, dim=-1)

    # Rotation matrix R = [x | y | z]
    R = torch.stack([x, y, z], dim=-1)                # [P, 3, 3]

    # Convert R to wxyz quaternion (Shepperd's method)
    return _rotmat_to_wxyz(R)


def _rotmat_to_wxyz(R: Tensor) -> Tensor:
    """Convert rotation matrix to wxyz quaternion.

    Args:
        R: [..., 3, 3]
    Returns:
        quat: [..., 4] in (w, x, y, z) order, unit norm.
    """
    # Stable Shepperd's method
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]

    trace = m00 + m11 + m22
    eps = 1e-8

    # Branch by which diagonal element is largest to avoid sqrt of small/negative
    cond_t = trace > 0
    cond_x = (m00 > m11) & (m00 > m22) & ~cond_t
    cond_y = (m11 > m22) & ~cond_t & ~cond_x
    cond_z = ~cond_t & ~cond_x & ~cond_y

    s_t = torch.sqrt((trace + 1.0).clamp_min(eps)) * 2.0   # 4w
    s_x = torch.sqrt((1.0 + m00 - m11 - m22).clamp_min(eps)) * 2.0  # 4x
    s_y = torch.sqrt((1.0 - m00 + m11 - m22).clamp_min(eps)) * 2.0  # 4y
    s_z = torch.sqrt((1.0 - m00 - m11 + m22).clamp_min(eps)) * 2.0  # 4z

    w_t = 0.25 * s_t
    x_t = (m21 - m12) / s_t
    y_t = (m02 - m20) / s_t
    z_t = (m10 - m01) / s_t

    w_x = (m21 - m12) / s_x
    x_x = 0.25 * s_x
    y_x = (m01 + m10) / s_x
    z_x = (m02 + m20) / s_x

    w_y = (m02 - m20) / s_y
    x_y = (m01 + m10) / s_y
    y_y = 0.25 * s_y
    z_y = (m12 + m21) / s_y

    w_z = (m10 - m01) / s_z
    x_z = (m02 + m20) / s_z
    y_z = (m12 + m21) / s_z
    z_z = 0.25 * s_z

    w = torch.where(cond_t, w_t, torch.where(cond_x, w_x, torch.where(cond_y, w_y, w_z)))
    x = torch.where(cond_t, x_t, torch.where(cond_x, x_x, torch.where(cond_y, x_y, x_z)))
    y = torch.where(cond_t, y_t, torch.where(cond_x, y_x, torch.where(cond_y, y_y, y_z)))
    z = torch.where(cond_t, z_t, torch.where(cond_x, z_x, torch.where(cond_y, z_y, z_z)))

    quat = torch.stack([w, x, y, z], dim=-1)
    return torch.nn.functional.normalize(quat, dim=-1)


@torch.no_grad()
def init_band_orientations(
    splats: torch.nn.ParameterDict,
    cuboid: Cuboid,
    margin: float,
    z_scale_ratio: float = 0.5,
) -> int:
    """Steps 6, 7, 8: identify boundary band and pre-orient those gaussians.

    For every gaussian in the band:
      - rotate quat so local z-axis points along the nearest plane normal
      - shrink log_s[2] to log(min(current, ratio · mean(s_xy)))

    Returns:
        n_band: number of band gaussians.
    """
    means = splats["means"].data                                 # [P, 3]
    sd = cuboid.signed_distance(means)                            # [P]
    band_mask = sd.abs() < margin                                  # [P]

    n_band = int(band_mask.sum().item())
    if n_band == 0:
        return 0

    band_means = means[band_mask]
    n_near, _, _ = cuboid.nearest_plane(band_means)               # [P_band, 3]

    # Step 7: align quat z-axis with nearest normal
    splats["quats"].data[band_mask] = make_quat_from_z_axis(n_near)

    # Step 8: shrink log_s[2]
    log_scales = splats["scales"].data                             # [P, 3]
    log_xy_mean = (log_scales[band_mask, 0] + log_scales[band_mask, 1]) / 2.0
    target_log_z = log_xy_mean + math.log(max(z_scale_ratio, 1e-6))
    new_log_z = torch.minimum(log_scales[band_mask, 2], target_log_z)
    splats["scales"].data[band_mask, 2] = new_log_z

    return n_band


def auto_boundary_margin(cuboid: Cuboid, fraction: float = 0.05) -> float:
    """Default boundary margin = ``fraction`` × AABB diagonal."""
    return float(cuboid.aabb_extent() * fraction)
