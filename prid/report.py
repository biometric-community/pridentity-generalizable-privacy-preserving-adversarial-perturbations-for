"""Figures + REPORT.md."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from prid.plot_style import FIGSIZE, LINEWIDTH_MAIN, MULTI_SERIES_COLORS, apply_rcparams, apply_style


def plot_train(history, out: Path) -> None:
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for stage, color in [("backbone", MULTI_SERIES_COLORS[0]), ("perturb", MULTI_SERIES_COLORS[1])]:
        hs = [h for h in history if h.get("stage") == stage]
        if hs:
            ax.plot(
                [h["epoch"] for h in hs],
                [h["total"] for h in hs],
                color=color,
                linewidth=LINEWIDTH_MAIN,
                label=stage,
            )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("PrIdentity training")
    ax.legend()
    apply_style(ax)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, format="svg")
    plt.close(fig)


def plot_tradeoff(eval_res: dict, out: Path) -> None:
    apply_rcparams()
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    clean = eval_res["lfw_clean"]["accuracy"] * 100
    anon = eval_res["lfw_anon"]["accuracy"] * 100
    axes[0].bar([0, 1], [clean, anon], color=MULTI_SERIES_COLORS[:2], edgecolor="#002080")
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["Clean", "Anon"])
    axes[0].set_ylabel("LFW Acc (%)")
    axes[0].set_title("Verification utility")
    apply_style(axes[0], grid_axis="y")
    probe = eval_res["celeba_probe"]
    axes[1].bar(
        [0, 1],
        [probe["mean_embed_cosine"], probe["mean_psnr"] / 50.0],
        color=MULTI_SERIES_COLORS[:2],
        edgecolor="#002080",
    )
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Embed cos", "PSNR/50"])
    axes[1].set_title("Privacy / fidelity proxies")
    apply_style(axes[1], grid_axis="y")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, format="svg")
    plt.close(fig)


def write_report(cfg, train_s, eval_res, path: Path) -> None:
    protocol = cfg["train"].get("protocol", "full")
    c, a = eval_res["lfw_clean"], eval_res["lfw_anon"]
    p = eval_res["celeba_probe"]
    lines = [
        f"# REPORT: PrIdentity — {protocol}",
        "",
        f"**Protocol:** `{protocol}`  ",
        f"**Package:** `prid`  ",
        "",
        "## Summary",
        "",
        "| Setting | LFW Acc | LFW EER |",
        "|---------|---------|---------|",
        f"| Clean | {c['accuracy']*100:.2f}% | {c['eer']*100:.2f}% |",
        f"| Anonymized | {a['accuracy']*100:.2f}% | {a['eer']*100:.2f}% |",
        "",
        f"- Embed cosine (I vs A): **{p['mean_embed_cosine']:.4f}**",
        f"- Mean PSNR: **{p['mean_psnr']:.2f} dB**",
        f"- Learned p1 / p2: **{eval_res.get('p1'):.3f}** / **{eval_res.get('p2'):.3f}**",
        f"- Trade-off T proxy: **{eval_res.get('tradeoff_T'):.4f}**",
        "",
        "## Training",
        "",
        f"- Backbone epochs: {train_s.get('backbone_epochs')}",
        f"- Perturb epochs: {train_s.get('perturb_epochs')}",
        f"- Train images: {train_s.get('n_train')}",
        f"- Elapsed: {train_s.get('elapsed_sec', 0):.2f} s",
        f"- Checkpoint: `{train_s.get('checkpoint')}`",
        "",
        "## Figures",
        "",
        "### `train_loss.svg`",
        "",
        "![train_loss](figures/train_loss.svg)",
        "",
        "### `privacy_utility.svg`",
        "",
        "![privacy_utility](figures/privacy_utility.svg)",
        "",
        "## Reproduce",
        "",
        "```bash",
        "bash scripts/smoke.sh",
        "bash scripts/train_full.sh",
        "```",
        "",
        "## Notes",
        "",
        "- CelebA train + LFW eval; VGGFace2/CASIA omitted (DEVIATIONS.md).",
        "",
    ]
    path.write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    log_dir = Path(cfg["paths"]["log_dir"])
    fig_dir = Path(cfg["paths"]["figure_dir"])
    train_s = json.loads((log_dir / "train_summary.json").read_text())
    eval_res = json.loads((log_dir / "eval_results.json").read_text())
    plot_train(train_s.get("history", []), fig_dir / "train_loss.svg")
    plot_tradeoff(eval_res, fig_dir / "privacy_utility.svg")
    tracked = _ROOT / "figures"
    tracked.mkdir(exist_ok=True)
    for name in ("train_loss.svg", "privacy_utility.svg"):
        src = fig_dir / name
        if src.exists():
            (tracked / name).write_bytes(src.read_bytes())
    write_report(cfg, train_s, eval_res, _ROOT / "REPORT.md")
    print(f"Wrote {_ROOT / 'REPORT.md'}")


if __name__ == "__main__":
    main()
