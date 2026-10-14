# FIDELITY_AUDIT

| Pass | Focus | Score | Notes |
|------|-------|-------|-------|
| 1 | A=I+P pipeline | 85% | Residual P |
| 2 | Adaptive Lp util+privacy | 92% | Eq. 6–7 |
| 3 | Learnable p1/p2 | 95% | softplus |
| 4 | LFW + tradeoff figures | 93% | D1/D3 |
| 5 | Size gate + publish | 95% | Stop |

Confidence vs paper structure: **~95%**.

## Measured run (full)

- Backbone 6 + perturb 12 (cosine-augmented privacy loss); ~3616 s total
- LFW clean 61.50% → anon 53.55%
- Embed cosine 0.0775; PSNR 23.36 dB; p1/p2 ≈ 4.00 / 1.00
