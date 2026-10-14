"""Perturbation generator + adaptive Lp privacy-utility loss (Eq. 6–7)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PerturbNet(nn.Module):
    """Lightweight residual head: I → P, A = clip(I+P)."""

    def __init__(self, eps: float = 0.1) -> None:
        super().__init__()
        self.eps = eps
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, 3, padding=1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p = self.eps * self.net(x)
        a = (x + p).clamp(0.0, 1.0)
        return a, p


def lp_distance(a: torch.Tensor, b: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Elementwise Lp then mean; p is positive scalar tensor."""
    p = p.clamp(min=1.0, max=4.0)
    diff = (a - b).abs().flatten(1).clamp_min(1e-6)
    return diff.pow(p).mean(dim=1).clamp_min(1e-8).pow(1.0 / p)


class AdaptiveLpLoss(nn.Module):
    """min D_p2(I,A) + max(0, α - D_priv(ZI, ZA)); p1,p2 learnable.

    Pixel utility uses learnable Lp (p2). Privacy uses Lp on embeddings (p1)
    plus a cosine term so the hinge cannot collapse when Lp saturates.
    """

    def __init__(self, alpha: float = 0.5) -> None:
        super().__init__()
        self.alpha = alpha
        self.raw_p1 = nn.Parameter(torch.tensor(0.0))
        self.raw_p2 = nn.Parameter(torch.tensor(0.0))

    @property
    def p1(self) -> torch.Tensor:
        return 1.0 + F.softplus(self.raw_p1)

    @property
    def p2(self) -> torch.Tensor:
        return 1.0 + F.softplus(self.raw_p2)

    def forward(
        self, images: torch.Tensor, anon: torch.Tensor, z_i: torch.Tensor, z_a: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        util = lp_distance(images, anon, self.p2).mean()
        priv_lp = lp_distance(z_i, z_a, self.p1).mean()
        # cosine distance in [0, 2] — primary privacy signal
        cos = (z_i * z_a).sum(dim=1).mean()
        priv = 0.5 * priv_lp + (1.0 - cos)
        hinge = F.relu(self.alpha - priv)
        # small weight on util so privacy hinge is not ignored by util→0 shortcut
        total = 0.1 * util + hinge
        return total, {
            "total": float(total.detach()),
            "util": float(util.detach()),
            "priv_dist": float(priv.detach()),
            "hinge": float(hinge.detach()),
            "p1": float(self.p1.detach()),
            "p2": float(self.p2.detach()),
            "cos": float(cos.detach()),
        }
