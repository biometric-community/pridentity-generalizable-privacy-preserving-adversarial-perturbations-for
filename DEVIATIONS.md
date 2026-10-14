# DEVIATIONS — PrIdentity

| ID | Item | Paper | Ours | Reason |
|----|------|-------|------|--------|
| D1 | Train data | VGGFace2 / CASIA | CelebA | Missing locally |
| D2 | Perturbation | Direct P optimization / multi-image uniform P | Residual PerturbNet | Scalable batch training |
| D3 | Cross-model transfer | Multiple FR black-box | Single ResNet-18 φ | Lab twin scope |
| D4 | Epochs | Paper schedule | Backbone 6 + perturb 10 | Full-train budget |
