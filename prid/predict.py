"""Anonymize one face image."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from prid.models.backbone import FaceEncoder
from prid.models.perturb import PerturbNet


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="outputs/predictions/anon.png")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(
        Path(cfg["paths"]["checkpoint_dir"]) / "last.pt",
        map_location=device,
        weights_only=False,
    )
    perturb = PerturbNet(eps=float(cfg["model"].get("eps", 0.1))).to(device)
    perturb.load_state_dict(ckpt["perturb"])
    perturb.eval()
    tf = transforms.Compose(
        [
            transforms.Resize((int(cfg["model"].get("image_size", 112)),) * 2),
            transforms.ToTensor(),
        ]
    )
    x = tf(Image.open(args.image).convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        anon, _ = perturb(x)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_image(anon, out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
