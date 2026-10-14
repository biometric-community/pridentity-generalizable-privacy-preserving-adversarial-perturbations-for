# REPORT: PrIdentity — full

**Protocol:** `full`  
**Package:** `prid`  

## Summary

| Setting | LFW Acc | LFW EER |
|---------|---------|---------|
| Clean | 61.50% | 38.50% |
| Anonymized | 53.55% | 46.45% |

- Embed cosine (I vs A): **0.0775**
- Mean PSNR: **23.36 dB**
- Learned p1 / p2: **4.003** / **1.000**
- Trade-off T proxy: **1.3897**

## Training

- Backbone epochs: 6
- Perturb epochs: 12
- Train images: 141610
- Elapsed: 3615.75 s
- Checkpoint: `outputs/checkpoints/full/last.pt`

## Figures

### `train_loss.svg`

![train_loss](figures/train_loss.svg)

### `privacy_utility.svg`

![privacy_utility](figures/privacy_utility.svg)

## Reproduce

```bash
bash scripts/smoke.sh
bash scripts/train_full.sh
```

## Notes

- CelebA train + LFW eval; VGGFace2/CASIA omitted (DEVIATIONS.md).
