"""Train FR backbone then PrIdentity perturbation + learnable p1/p2."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from prid.data.celeba import CelebAIdentityDataset, resolve_celeba_root
from prid.models.backbone import FaceEncoder
from prid.models.perturb import AdaptiveLpLoss, PerturbNet


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _device(cfg: dict, override: Optional[str] = None) -> torch.device:
    name = override or cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    if str(name).startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(name)


def train(cfg: dict, device_override: Optional[str] = None) -> Dict:
    device = _device(cfg, device_override)
    root = resolve_celeba_root(cfg)
    seed = int(cfg["train"].get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)

    max_n = cfg["data"].get("max_images")
    max_n = int(max_n) if max_n is not None else None
    image_size = int(cfg["model"].get("image_size", 112))
    train_ds = CelebAIdentityDataset(
        root,
        split="train",
        image_size=image_size,
        train_ratio=float(cfg["data"].get("train_ratio", 0.7)),
        max_n=max_n,
        seed=seed,
        train=True,
    )
    loader = DataLoader(
        train_ds,
        batch_size=int(cfg["train"].get("batch_size", 64)),
        shuffle=True,
        num_workers=int(cfg["train"].get("num_workers", 4)),
        pin_memory=device.type == "cuda",
        drop_last=True,
    )

    backbone = FaceEncoder(
        train_ds.num_classes,
        embed_dim=int(cfg["model"].get("embed_dim", 512)),
        pretrained=bool(cfg["model"].get("pretrained_backbone", True)),
    ).to(device)
    perturb = PerturbNet(eps=float(cfg["model"].get("eps", 0.1))).to(device)
    crit = AdaptiveLpLoss(alpha=float(cfg["train"].get("alpha_margin", 0.5))).to(device)

    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    log_dir = Path(cfg["paths"]["log_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    history = []
    t0 = time.time()

    # Stage A: backbone CE
    opt_b = torch.optim.SGD(
        backbone.parameters(),
        lr=float(cfg["train"].get("lr_backbone", 0.05)),
        momentum=float(cfg["train"].get("momentum", 0.9)),
        weight_decay=float(cfg["train"].get("weight_decay", 5e-4)),
    )
    be = int(cfg["train"].get("backbone_epochs", 6))
    backbone.train()
    for epoch in range(1, be + 1):
        losses = []
        pbar = tqdm(loader, desc=f"backbone {epoch}/{be}", leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            loss = F.cross_entropy(backbone(images), labels)
            opt_b.zero_grad(set_to_none=True)
            loss.backward()
            opt_b.step()
            losses.append(float(loss.detach()))
            pbar.set_postfix(loss=f"{losses[-1]:.3f}")
        mean_l = float(np.mean(losses))
        history.append({"stage": "backbone", "epoch": epoch, "total": mean_l})
        print(f"[backbone] epoch={epoch} loss={mean_l:.4f}")

    for p in backbone.parameters():
        p.requires_grad = False
    backbone.eval()

    # Stage B: perturbation + p1/p2
    opt_p = torch.optim.Adam(
        list(perturb.parameters()) + list(crit.parameters()),
        lr=float(cfg["train"].get("lr_perturb", 1e-3)),
    )
    pe = int(cfg["train"].get("perturb_epochs", 10))
    perturb.train()
    for epoch in range(1, pe + 1):
        parts = []
        pbar = tqdm(loader, desc=f"perturb {epoch}/{pe}", leave=False)
        for images, _labels in pbar:
            images = images.to(device)
            anon, _p = perturb(images)
            with torch.no_grad():
                z_i = backbone.embed(images)
            z_a = backbone.embed(anon)
            loss, d = crit(images, anon, z_i, z_a)
            opt_p.zero_grad(set_to_none=True)
            loss.backward()
            opt_p.step()
            parts.append(d)
            pbar.set_postfix(loss=f"{d['total']:.3f}", p1=f"{d['p1']:.2f}", p2=f"{d['p2']:.2f}")
        mean = {k: float(np.mean([x[k] for x in parts])) for k in parts[0]}
        mean.update({"stage": "perturb", "epoch": epoch})
        history.append(mean)
        print(
            f"[perturb] epoch={epoch} total={mean['total']:.4f} util={mean['util']:.4f} "
            f"priv={mean['priv_dist']:.4f} p1={mean['p1']:.3f} p2={mean['p2']:.3f}"
        )

    elapsed = time.time() - t0
    ckpt = {
        "backbone": backbone.state_dict(),
        "perturb": perturb.state_dict(),
        "crit": crit.state_dict(),
        "num_classes": train_ds.num_classes,
        "config": cfg,
        "p1": float(crit.p1.detach()),
        "p2": float(crit.p2.detach()),
    }
    torch.save(ckpt, ckpt_dir / "last.pt")
    summary = {
        "protocol": cfg["train"].get("protocol", "full"),
        "backbone_epochs": be,
        "perturb_epochs": pe,
        "n_train": len(train_ds),
        "num_classes": train_ds.num_classes,
        "p1": float(crit.p1.detach()),
        "p2": float(crit.p2.detach()),
        "elapsed_sec": elapsed,
        "history": history,
        "checkpoint": str(ckpt_dir / "last.pt"),
    }
    with open(log_dir / "train_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print(f"Wrote {log_dir / 'train_summary.json'} elapsed={elapsed:.1f}s")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    train(load_config(args.config), device_override=args.device)


if __name__ == "__main__":
    main()
