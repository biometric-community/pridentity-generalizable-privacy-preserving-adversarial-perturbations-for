"""Adversarial perturbation network: the perturbation stays inside its epsilon budget."""

from __future__ import annotations

import pytest
import torch

from prid.models.perturb import PerturbNet, lp_distance


def test_lp_distance_is_zero_between_identical_tensors():
    a = torch.rand(2, 3, 8, 8)
    p = torch.tensor(2.0)
    # lp_distance adds a small stabiliser, so identical inputs give ~1e-4 rather than exactly 0.
    assert float(lp_distance(a, a, p).max()) == pytest.approx(0.0, abs=1e-3)


def test_perturbation_is_bounded_by_epsilon():
    torch.manual_seed(0)
    net = PerturbNet(eps=0.1)
    x = torch.rand(2, 3, 16, 16)
    out = net(x)
    adv = out[0] if isinstance(out, tuple) else out
    assert float((adv - x).abs().max()) <= 0.1 + 1e-5
