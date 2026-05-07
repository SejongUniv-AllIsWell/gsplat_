"""Hard PBD projection + scale clamps for cuboid_trainer_hard.

These operations run inside ``torch.no_grad()`` after ``optimizer.step()``.
They modify ``splats[*].data`` in place; gradients are unaffected.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from gsplat.utils import normalized_quat_to_rotmat

from .region import Cuboid


@torch.no_grad()
def project_means_pbd(
    means: Tensor,
    quats: Tensor,
    scales_log: Tensor,
    cuboid: Cuboid,
    k_sigma: float,
    iterations: int = 3,
    eps: float = 1e-6,
) -> Tensor:
    """Extent-aware Position-Based-Dynamics projection.

    Each plane's effective offset is reduced by the gaussian's k-sigma extent
    in that plane's normal direction, so the *gaussian end* must fit inside.
    Up to ``iterations`` Gauss-Seidel sweeps over the most-violated plane.

    Args:
        means: [P, 3]
        quats: [P, 4] (unnormalized wxyz)
        scales_log: [P, 3] log-scales
        cuboid: planes (n_i, sd_i) in room frame
        k_sigma: extent multiplier
        iterations: max Gauss-Seidel iterations

    Returns:
        New means tensor (updated in-place style).
    """
    rotmats = normalized_quat_to_rotmat(F.normalize(quats, dim=-1))    # [P, 3, 3]
    scales = scales_log.exp()                                           # [P, 3]
    n = cuboid.normals                                                  # [N, 3]
    sd = cuboid.sd                                                      # [N]

    # Per-gaussian per-plane extent  →  shape [P, N]
    n_local = torch.einsum("pij,nj->pin", rotmats, n)                   # [P, 3, N]
    s2 = scales.pow(2)
    extent = (s2.unsqueeze(-1) * n_local.pow(2)).sum(dim=1).clamp_min(1e-12).sqrt()
    extent = k_sigma * extent                                           # [P, N]

    sd_eff = sd.unsqueeze(0) - extent                                   # [P, N]

    new_means = means.clone()
    for _ in range(iterations):
        viol = new_means @ n.T - sd_eff                                 # [P, N]
        max_viol, worst = viol.max(dim=-1)                              # [P]
        active = max_viol > eps
        if not active.any():
            break
        # gather worst plane normal per gaussian
        n_worst = n[worst]                                              # [P, 3]
        amount = max_viol.clamp_min(0.0)                                # [P]
        delta = (amount * active.float()).unsqueeze(-1) * n_worst       # [P, 3]
        new_means = new_means - delta
    return new_means


@torch.no_grad()
def clamp_scales(
    scales_log: Tensor,
    means: Tensor,
    cuboid: Cuboid,
    margin: float,
    s_target: float,
    s_inf: float,
    s_floor: float,
) -> None:
    """In-place hard clamp on scales.

    Order matters:
      1. s[2] ceiling (boundary-weighted)
      2. s[2] floor   (absolute minimum, prevent collapse)
      3. s[0,1] floor (≥ s[2] for ordering)
    """
    P = scales_log.shape[0]
    if P == 0:
        return

    # boundary weight w(p) ∈ [0, 1]
    w = cuboid.boundary_weight(means, margin)
    ceiling = s_target * w + s_inf * (1.0 - w)                          # [P]
    log_ceiling = ceiling.clamp_min(s_floor).log()
    log_floor = math.log(max(s_floor, 1e-30))

    sl = scales_log
    sl[:, 2].clamp_(min=log_floor)
    sl[:, 2] = torch.minimum(sl[:, 2], log_ceiling)

    # Ordering: s[0], s[1] >= s[2]  ⇔  log s[0,1] >= log s[2]
    sl[:, 0] = torch.maximum(sl[:, 0], sl[:, 2])
    sl[:, 1] = torch.maximum(sl[:, 1], sl[:, 2])


@torch.no_grad()
def find_far_outside_mask(
    means: Tensor, cuboid: Cuboid, margin_threshold: float
) -> Tensor:
    """Boolean mask of gaussians whose center is more than ``margin_threshold``
    outside the cuboid. Used for periodic hard prune in the hard trainer.
    """
    return cuboid.signed_distance(means) > margin_threshold
