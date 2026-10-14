# Implementation Plan

1. Train FR backbone φ on CelebA
2. Freeze φ; train PerturbNet + learnable p1/p2 with util + privacy hinge
3. Eval LFW clean vs anon; CelebA embed cosine + PSNR
