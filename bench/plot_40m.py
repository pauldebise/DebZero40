"""Courbes comparatives du run duo 40 M (small_res3_40m, nano_ib48_40m)
avec la référence clean_nano_ib48 (20 M).
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def pourcent(x, _):
    return f"{x * 100:.1f} %".replace(".", ",")


def charger(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/mesures/run_40m/courbes_40m.png")
    ap.add_argument("--small", default="docs/mesures/run_40m/small_res3_40m/history.jsonl")
    ap.add_argument("--nano", default="docs/mesures/run_40m/nano_ib48_40m/history.jsonl")
    ap.add_argument("--ref", default="docs/mesures/clean_nano_ib48_history.jsonl")
    args = ap.parse_args()

    runs = [
        ("small_res3_40m", args.small, "#1f6feb", "-", "small_res3_40m — 40 M pos × 16"),
        ("nano_ib48_40m", args.nano, "#d1541f", "-", "nano_ib48_40m — 40 M pos × 10 (arrêt anticipé)"),
        ("clean_nano_ib48", args.ref, "#1a7f37", "--", "clean_nano_ib48 — 20 M pos × 16 (référence)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=160)
    fig.suptitle("Duo 40 M — validation (250 k positions)", fontsize=13,
                 fontweight="bold", x=0.01, ha="left")

    panels = [
        ("top1", "Top-1 politique", "top-1", pourcent),
        ("policy_loss", "Perte politique", "perte", None),
        ("wdl_acc", "Exactitude WDL", "exactitude", pourcent),
        ("loss", "Perte totale (validation)", "perte", None),
    ]

    for ax, (cle, titre, ylabel, fmt) in zip(axes.flat, panels):
        for label, path, color, style, legend in runs:
            h = charger(path)
            xs = [r["epoch"] for r in h]
            ys = [r["val"].get(cle) if r.get("val") else None for r in h]
            ys = [float("nan") if v is None else v for v in ys]
            ax.plot(xs, ys, marker="o", ms=3.5, lw=1.6, color=color,
                    ls=style, label=legend)
        ax.set_title(titre, fontsize=10.5, fontweight="bold", loc="left")
        ax.set_xlabel("époque")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.22, ls=":")
        ax.set_xticks(range(1, 17))
        if fmt is not None:
            ax.yaxis.set_major_formatter(FuncFormatter(fmt))

    # Légende unique sous le titre.
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.945),
               ncol=3, frameon=False, fontsize=8.5)

    fig.tight_layout(rect=(0, 0, 1, 0.90))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    plt.close(fig)
    print(f"écrit : {args.out}")


if __name__ == "__main__":
    main()
