#!/usr/bin/env python3
"""Figure du criblage v3 « small » : top-1, perte politique, frontière qualité/latence.

Lit les history.jsonl rapatriés du pod et les latences mesurées sur le VPS.
Sortie : docs/mesures/screen_small.png (3 panneaux, DPI 150).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[3]          # racine du dépôt
DATA = BASE / "docs" / "mesures" / "screen_small"
OUT = BASE / "docs" / "mesures" / "screen_small.png"

# variantes : (clé, libellé, couleur)
VARIANTS = [
    ("small", "small", "#2E86AB"),
    ("small_res3", "small_res3", "#E08D1C"),
    ("small_res4", "small_res4", "#C0392B"),
]
SEEDS = (0, 1)

# latences mesurées sur le VPS : un cœur, min sur 40 passes, overhead MCTS 0,55 ms
LATENCY = {"small": 0.654, "small_res3": 0.477, "small_res4": 0.562}
MCTS_OVERHEAD_MS = 0.55
REF = {"name": "nano_ib48", "top1": 32.9, "ms": 0.46, "nps": 990}


def load(variant: str, seed: int) -> dict:
    """Dernière époque (sélection sur la perte politique de validation)."""
    path = DATA / f"sc_{variant}_s{seed}" / "history.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    last = rows[-1]
    return {
        "epochs": len(rows),
        "top1": 100.0 * last["val"]["top1"],
        "policy": last["val"]["policy_loss"],
        "wdl_acc": 100.0 * last["val"]["wdl_acc"],
        "wdl": last["val"]["wdl_loss"],
        "params": last["train"].get("samples"),
    }


def main() -> None:
    stats = {}
    for key, _, _ in VARIANTS:
        runs = [load(key, s) for s in SEEDS]
        stats[key] = {
            "runs": runs,
            "top1_mean": sum(r["top1"] for r in runs) / len(runs),
            "policy_mean": sum(r["policy"] for r in runs) / len(runs),
            "wdl_acc_mean": sum(r["wdl_acc"] for r in runs) / len(runs),
            "ms": LATENCY[key],
        }
        stats[key]["nps"] = 1000.0 / (stats[key]["ms"] + MCTS_OVERHEAD_MS)

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#555555",
        "figure.facecolor": "white",
    })
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    labels = [label for _, label, _ in VARIANTS]
    colors = [c for _, _, c in VARIANTS]
    x = range(len(VARIANTS))

    # ---- Panneau 1 : top-1 de validation -------------------------------------
    ax = axes[0]
    means = [stats[k]["top1_mean"] for k, _, _ in VARIANTS]
    ax.bar(x, means, width=0.55, color=colors, alpha=0.82, edgecolor="black", linewidth=0.6)
    for i, (k, _, _) in enumerate(VARIANTS):
        for j, s in enumerate(SEEDS):
            ax.scatter(i + (-0.12 if j == 0 else 0.12), stats[k]["runs"][j]["top1"],
                       s=55, zorder=5, color="white", edgecolor="black", linewidth=1.0)
            ax.annotate(f"g{s}", (i + (-0.12 if j == 0 else 0.12), stats[k]["runs"][j]["top1"]),
                        textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
        ax.text(i, 29.72, f"{means[i]:.2f} %", ha="center", va="bottom",
                fontsize=10, fontweight="bold", color="white")
    ax.axhline(REF["top1"], ls="--", lw=1.4, color="#666666")
    ax.text(2.42, REF["top1"] + 0.06, f"{REF['name']} (réf.) {REF['top1']:.1f} %",
            ha="right", va="bottom", fontsize=8.5, color="#666666")
    ax.set_xticks(list(x), labels)
    ax.set_ylim(29.5, 35.0)
    ax.set_ylabel("Top-1 de validation (%)")
    ax.set_title("Qualité : top-1 de validation")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    # ---- Panneau 2 : perte politique de validation ---------------------------
    ax = axes[1]
    means = [stats[k]["policy_mean"] for k, _, _ in VARIANTS]
    ax.bar(x, means, width=0.55, color=colors, alpha=0.82, edgecolor="black", linewidth=0.6)
    for i, (k, _, _) in enumerate(VARIANTS):
        for j, s in enumerate(SEEDS):
            ax.scatter(i + (-0.12 if j == 0 else 0.12), stats[k]["runs"][j]["policy"],
                       s=55, zorder=5, color="white", edgecolor="black", linewidth=1.0)
            ax.annotate(f"g{s}", (i + (-0.12 if j == 0 else 0.12), stats[k]["runs"][j]["policy"]),
                        textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
        ax.text(i, 2.4385, f"{means[i]:.4f}", ha="center", va="bottom",
                fontsize=10, fontweight="bold", color="white")
    ax.set_xticks(list(x), labels)
    ax.set_ylim(2.435, 2.500)
    ax.set_ylabel("Perte politique de validation (plus bas = mieux)")
    ax.set_title("Perte politique (sélection du meilleur point)")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    # ---- Panneau 3 : frontière qualité / latence ----------------------------
    ax = axes[2]
    offsets = {
        "small": (-10, 10, "right"),
        "small_res3": (10, -6, "left"),
        "small_res4": (10, -6, "left"),
    }
    for k, label, c in VARIANTS:
        s = stats[k]
        ax.scatter(s["ms"], s["top1_mean"], s=130, color=c, edgecolor="black",
                   linewidth=0.8, zorder=5)
        dx, dy, ha = offsets[k]
        ax.annotate(label, (s["ms"], s["top1_mean"]), textcoords="offset points",
                    xytext=(dx, dy), ha=ha, fontsize=9, fontweight="bold", color=c)
    ax.scatter(REF["ms"], REF["top1"], s=150, marker="D", color="#444444",
               edgecolor="black", linewidth=0.8, zorder=5)
    ax.annotate(REF["name"], (REF["ms"], REF["top1"]), textcoords="offset points",
                xytext=(0, -18), ha="center", fontsize=9, fontweight="bold", color="#444444")
    ax.axhline(REF["top1"], ls=":", lw=1.2, color="#777777")
    ax.axvline(REF["ms"], ls=":", lw=1.2, color="#777777")

    table = [
        ("nano_ib48", REF["top1"], REF["ms"], REF["nps"]),
        *[(k, stats[k]["top1_mean"], stats[k]["ms"], stats[k]["nps"])
          for k, _, _ in VARIANTS],
    ]
    rows = ["nano_ib48 (réf.)"]
    for name, top1, ms, nps in table[1:]:
        rows.append(f"{name:<11} {top1:5.2f} %  {ms:4.2f} ms  {nps:4.0f} nps")
    rows[0] = f"{'nano_ib48':<11} {table[0][1]:5.2f} %  {table[0][2]:4.2f} ms  {table[0][3]:4.0f} nps  (réf.)"
    ax.text(0.98, 0.03, "\n".join(rows), transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8.2, family="monospace",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#BBBBBB", alpha=0.95))

    ax.set_xlim(0.40, 0.72)
    ax.set_ylim(31.9, 33.5)
    ax.set_xlabel("Latence VPS (ms / position, plus bas = mieux)")
    ax.set_ylabel("Top-1 moyen de validation (%)")
    ax.set_title("Frontière qualité / latence")
    ax.grid(alpha=0.25)
    ax.set_axisbelow(True)

    fig.suptitle("Criblage v3 « small » — 3 variantes × 2 graines, 2 époques, 5 M positions/époque",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT, dpi=150)
    print(f"figure : {OUT}")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
