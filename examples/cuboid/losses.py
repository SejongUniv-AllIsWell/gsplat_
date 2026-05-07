"""Soft penalty losses for cuboid-constrained Gaussian Splatting.

All losses operate on the splat ParameterDict and return scalar tensors
suitable for adding to the photometric loss before .backward().

Conventions (matching gsplat):
    splats["means"]:     [P, 3]  world-frame xyz
    splats["scales"]:    [P, 3]  log-scale, exp() to get actual radii
    splats["quats"]:     [P, 4]  unnormalized wxyz quaternion
    splats["opacities"]: [P]     pre-sigmoid logits
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from gsplat.utils import normalized_quat_to_rotmat

from .region import Cuboid


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _quats_to_rotmat(quats: Tensor) -> Tensor:
    """Normalize wxyz quat then convert to rotation matrices."""
    return normalized_quat_to_rotmat(F.normalize(quats, dim=-1))


def _per_plane_extent(rotmats: Tensor, scales: Tensor, normals: Tensor, k_sigma: float) -> Tensor:
    """Half-extent of each gaussian along each plane normal.

    extent_i(g) = k_sigma · √( Σ_a s_a² · (Rᵀn_i)_a² )

    Args:
        rotmats: [P, 3, 3]
        scales:  [P, 3] (actual radii, post-exp)
        normals: [N, 3] outward unit normals
        k_sigma: float
    Returns:
        [P, N]
    """
    # n_local = Rᵀ n   →  shape [P, 3, N]
    n_local = torch.einsum("pij,nj->pin", rotmats, normals)
    s2 = scales.pow(2)                                               # [P, 3]
    width_sq = (s2.unsqueeze(-1) * n_local.pow(2)).sum(dim=1)        # [P, N]
    return k_sigma * width_sq.clamp_min(1e-12).sqrt()


def alignment_warmup(step: int, start: int, end: int) -> float:
    """Linear ramp from 0 (step ≤ start) to 1 (step ≥ end)."""
    if step <= start:
        return 0.0
    if step >= end:
        return 1.0
    return (step - start) / max(1, end - start)


# ---------------------------------------------------------------------------
# Penalty terms
# ---------------------------------------------------------------------------


def loss_inside(means: Tensor, cuboid: Cuboid) -> Tensor:
    """Penalty for gaussian centers outside the cuboid.

    L = mean_g( max(0, max_i (n_i·μ − sd_i)) ² )
    """
    d = cuboid.signed_distance(means)        # [P], positive=outside
    return d.clamp_min(0.0).pow(2).mean()


def loss_extent(
    means: Tensor,
    quats: Tensor,
    scales_log: Tensor,
    cuboid: Cuboid,
    k_sigma: float,
) -> Tensor:
    """Penalty for gaussian extent (k-sigma radius) crossing any plane.

    L = mean_g( max(0, max_i (n_i·μ + extent_i − sd_i)) ² )
    """
    rotmats = _quats_to_rotmat(quats)
    scales = scales_log.exp()
    extent = _per_plane_extent(rotmats, scales, cuboid.normals, k_sigma)  # [P, N]
    nmu = means @ cuboid.normals.T                                         # [P, N]
    violation = (nmu + extent - cuboid.sd).max(dim=-1).values              # [P]
    return violation.clamp_min(0.0).pow(2).mean()


def s_z_ceiling(
    means: Tensor,
    cuboid: Cuboid,
    margin: float,
    s_target: float,
    s_inf: float,
) -> Tensor:
    """Per-gaussian ceiling on the z-axis scale.

    Smoothly interpolates between s_target on the boundary and s_inf deep
    inside (effectively unconstrained).
    """
    w = cuboid.boundary_weight(means, margin)              # [P]
    return s_target * w + s_inf * (1.0 - w)


def loss_ceiling(
    means: Tensor,
    scales_log: Tensor,
    cuboid: Cuboid,
    margin: float,
    s_target: float,
    s_inf: float,
) -> Tensor:
    """Penalty when actual s[2] exceeds the position-dependent ceiling."""
    ceiling = s_z_ceiling(means, cuboid, margin, s_target, s_inf)   # [P]
    s_z = scales_log[:, 2].exp()                                     # [P]
    return (s_z - ceiling).clamp_min(0.0).pow(2).mean()


def loss_ordering(scales_log: Tensor) -> Tensor:
    """Penalty enforcing s[0], s[1] ≥ s[2] (z is the smallest axis)."""
    s = scales_log.exp()                                             # [P, 3]
    diff_x = (s[:, 2] - s[:, 0]).clamp_min(0.0).pow(2)
    diff_y = (s[:, 2] - s[:, 1]).clamp_min(0.0).pow(2)
    return (diff_x + diff_y).mean()


def loss_floor(scales_log: Tensor, s_floor: float) -> Tensor:
    """Penalty when s[2] would fall below the absolute floor."""
    s_z = scales_log[:, 2].exp()
    return (s_floor - s_z).clamp_min(0.0).pow(2).mean()


def loss_align(
    means: Tensor,
    quats: Tensor,
    cuboid: Cuboid,
    margin: float,
) -> Tensor:
    """Boundary-band alignment of local z-axis with nearest plane normal.

    L = mean_g( w(μ) · (1 − (R(q)[:, 2] · n_near(μ))²) )

    The boundary weight w(μ) restricts the loss to band gaussians.
    """
    rotmats = _quats_to_rotmat(quats)
    a_z = rotmats[..., 2]                                            # [P, 3] world-frame z-axis
    n_near, _, _ = cuboid.nearest_plane(means)                       # [P, 3]
    cos2 = (a_z * n_near).sum(dim=-1).pow(2)                         # [P]
    w = cuboid.boundary_weight(means, margin)                         # [P]
    return (w * (1.0 - cos2)).mean()


def loss_opacity_kill(
    means: Tensor,
    opacities_logit: Tensor,
    cuboid: Cuboid,
    temperature: float,
) -> Tensor:
    """Push opacities of outside gaussians toward 0 via a smooth gate.

    L = mean_g( σ(D(μ)/τ) · σ(opacity_logit) )

    σ(D/τ): ~0 deep inside, ~1 deep outside, smooth around the boundary.
    σ(opacity_logit): the actual alpha used in rendering.
    """
    d = cuboid.signed_distance(means)
    outside_score = torch.sigmoid(d / max(temperature, 1e-6))
    alpha = torch.sigmoid(opacities_logit)
    return (outside_score * alpha).mean()


# ---------------------------------------------------------------------------
# Diagnostics (no gradients)
# ---------------------------------------------------------------------------


@torch.no_grad()
def diagnostics(
    means: Tensor,
    quats: Tensor,
    scales_log: Tensor,
    cuboid: Cuboid,
    margin: float,
    k_sigma: float,
) -> dict:
    """Compute scalar diagnostics for logging.

    Returns a dict of float values:
        outside_count: # of gaussian centers strictly outside
        max_violation: max signed distance to nearest plane (>= 0 ⇒ outside)
        max_extent_violation: max (n·μ + extent − sd) across planes
        align_quality_band: mean |a_z · n_near| in the band (1 = perfect)
        flatness_band:      mean exp(s[2]) / mean(exp(s[0]),exp(s[1])) in band
    """
    d = cuboid.signed_distance(means)
    outside_mask = d > 0
    out = {
        "outside_count": float(outside_mask.sum().item()),
        "max_violation": float(d.max().item()),
    }

    rotmats = _quats_to_rotmat(quats)
    scales = scales_log.exp()
    extent = _per_plane_extent(rotmats, scales, cuboid.normals, k_sigma)
    nmu = means @ cuboid.normals.T
    ext_viol = (nmu + extent - cuboid.sd).max(dim=-1).values
    out["max_extent_violation"] = float(ext_viol.max().item())

    # band metrics
    band_mask = cuboid.signed_distance(means).abs() < margin
    if band_mask.any():
        a_z = rotmats[..., 2][band_mask]
        n_near, _, _ = cuboid.nearest_plane(means[band_mask])
        align = (a_z * n_near).sum(dim=-1).abs().mean().item()
        s_band = scales[band_mask]
        flat = (s_band[:, 2] / s_band[:, :2].mean(dim=-1).clamp_min(1e-9)).mean().item()
        out["align_quality_band"] = float(align)
        out["flatness_band"] = float(flat)
        out["band_count"] = float(band_mask.sum().item())
    else:
        out["align_quality_band"] = float("nan")
        out["flatness_band"] = float("nan")
        out["band_count"] = 0.0
    return out
