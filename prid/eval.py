"""LFW utility/privacy after anonymization + CelebA embed distances / PSNR."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from prid.data.celeba import CelebAIdentityDataset, resolve_celeba_root
from prid.data.lfw import LFWPairsDataset, resolve_lfw_root
from prid.models.backbone import FaceEncoder
from prid.models.perturb import PerturbNet


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _device(cfg: dict, override: Optional[str] = None) -> torch.device:
    name = override or cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    if str(name).startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(name)


def best_acc_eer(scores: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    thresholds = np.linspace(scores.min(), scores.max(), 200)
    best_acc, best_eer = 0.0, 1.0
    for t in thresholds:
        pred = (scores >= t).astype(np.int32)
        best_acc = max(best_acc, float((pred == labels).mean()))
        pos, neg = labels == 1, labels == 0
        if pos.any() and neg.any():
            fpr = float((pred[neg] == 1).mean())
            fnr = float((pred[pos] == 0).mean())
            best_eer = min(best_eer, 0.5 * (fpr + fnr))
    return best_acc, best_eer


@torch.no_grad()
def lfw_protocol(backbone, perturb, loader, device, anonymize: bool) -> Dict:
    scores, labels = [], []
    for a, b, y in tqdm(loader, desc="lfw", leave=False):
        a, b = a.to(device), b.to(device)
        if anonymize:
            a, _ = perturb(a)
            b, _ = perturb(b)
        ea, eb = backbone.embed(a), backbone.embed(b)
        scores.append((ea * eb).sum(dim=1).cpu().numpy())
        labels.append(y.numpy())
    s, y = np.concatenate(scores), np.concatenate(labels)
    acc, eer = best_acc_eer(s, y)
    return {"accuracy": acc, "eer": eer, "n_pairs": int(len(y))}


@torch.no_grad()
def celeba_privacy_utility(backbone, perturb, loader, device) -> Dict:
    cos, psnr, l2 = [], [], []
    for images, _ in tqdm(loader, desc="probe", leave=False):
        images = images.to(device)
        anon, _ = perturb(images)
        zi, za = backbone.embed(images), backbone.embed(anon)
        cos.append((zi * za).sum(dim=1).cpu().numpy())
        mse = ((images - anon) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-10)
        psnr.append((10 * torch.log10(1.0 / mse)).cpu().numpy())
        l2.append((images - anon).flatten(1).norm(dim=1).cpu().numpy())
    return {
        "mean_embed_cosine": float(np.mean(np.concatenate(cos))),
        "mean_psnr": float(np.mean(np.concatenate(psnr))),
        "mean_l2": float(np.mean(np.concatenate(l2))),
    }


def evaluate(cfg: dict, device_override: Optional[str] = None) -> Dict:
    device = _device(cfg, device_override)
    celeba = resolve_celeba_root(cfg)
    lfw = resolve_lfw_root(cfg)
    seed = int(cfg["train"].get("seed", 42))
    image_size = int(cfg["model"].get("image_size", 112))
    max_n = cfg["data"].get("max_images")
    max_n = int(max_n) if max_n is not None else None

    ckpt = torch.load(
        Path(cfg["paths"]["checkpoint_dir"]) / "last.pt",
        map_location=device,
        weights_only=False,
    )
    backbone = FaceEncoder(int(ckpt["num_classes"]), pretrained=False).to(device)
    backbone.load_state_dict(ckpt["backbone"])
    backbone.eval()
    perturb = PerturbNet(eps=float(cfg["model"].get("eps", 0.1))).to(device)
    perturb.load_state_dict(ckpt["perturb"])
    perturb.eval()

    max_pairs = cfg["eval"].get("max_lfw_pairs")
    max_pairs = int(max_pairs) if max_pairs is not None else None
    lfw_ds = LFWPairsDataset(lfw, image_size=image_size, max_pairs=max_pairs)
    lfw_loader = DataLoader(
        lfw_ds,
        batch_size=int(cfg["eval"].get("batch_size", 128)),
        shuffle=False,
        num_workers=int(cfg["train"].get("num_workers", 4)),
    )
    results = {
        "p1": ckpt.get("p1"),
        "p2": ckpt.get("p2"),
        "lfw_clean": lfw_protocol(backbone, perturb, lfw_loader, device, False),
        "lfw_anon": lfw_protocol(backbone, perturb, lfw_loader, device, True),
    }
    print(
        f"[lfw] clean acc={results['lfw_clean']['accuracy']:.4f} | "
        f"anon acc={results['lfw_anon']['accuracy']:.4f}"
    )

    probe_max = cfg["eval"].get("probe_max")
    probe_max = int(probe_max) if probe_max is not None else None
    if max_n is not None and probe_max is not None:
        probe_max = min(probe_max, max_n)
    probe = CelebAIdentityDataset(
        celeba, split="val", image_size=image_size, max_n=probe_max, seed=seed, train=False
    )
    probe_loader = DataLoader(probe, batch_size=64, shuffle=False, num_workers=2)
    pu = celeba_privacy_utility(backbone, perturb, probe_loader, device)
    results["celeba_probe"] = pu
    # trade-off proxy T ~ privacy_gain - util_cost
    priv_gain = 1.0 - pu["mean_embed_cosine"]  # lower cos → more privacy
    util = pu["mean_psnr"] / 50.0  # normalize roughly
    results["tradeoff_T"] = float(priv_gain + util)
    print(
        f"[probe] cos={pu['mean_embed_cosine']:.4f} psnr={pu['mean_psnr']:.2f} "
        f"T={results['tradeoff_T']:.4f}"
    )

    log_dir = Path(cfg["paths"]["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    out = log_dir / "eval_results.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
    print(f"Wrote {out}")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    evaluate(load_config(args.config), device_override=args.device)


if __name__ == "__main__":
    main()
