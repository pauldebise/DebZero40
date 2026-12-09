#!/usr/bin/env python3
"""Figures du run final « large » (9 décembre 2026).

Usage : MPLBACKEND=Agg PYTHONPATH=. ~/venvs/runpod/bin/python \
            docs/mesures/rapport_large_2026-12-09/figures.py

Lit history.jsonl (copié depuis l'archive du pod) et écrit trois PNG :
  1_courbes_large.png      six panneaux d'entraînement
  2_progression_cout.png   top-1 contre le temps cumulé, durée par époque
  3_paliers.png            comparaison externe small / medium / large
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

ICI = os.path.dirname(os.path.abspath(__file__))
HIST = os.path.join(ICI, "history.jsonl")

BLEU = "#1f6feb"
ORANGE = "#d1541f"
VIOLET = "#8250df"
VERT = "#1a7f37"
GRIS = "#8c959f"
ENCRE = "#24292f"

# Évaluations externes enregistrées dans docs/EXPERIENCES.md.
PALIERS = [
    ("small_res8_64", 48.94, 87.77, 0.69, 1.19, GRIS),
    ("medium_m_res12_64", 48.59, 88.15, 0.99, 1.92, "#57606a"),
    ("large_l_hyb_8res_2att_192", 53.35, 89.45, 6.42, 13.95, BLEU),
]


def charger(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def virgule(x, _pos=None):
    return f"{x:g}".replace(".", ",")


def style(ax, titre, ylabel=None, xlabel="époque"):
    ax.set_title(titre, fontsize=10.5, fontweight="bold", loc="left", color=ENCRE)
    ax.set_xlabel(xlabel, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(alpha=0.22, ls=":", color=GRIS)
    for cote in ("top", "right"):
        ax.spines[cote].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.xaxis.set_major_formatter(FuncFormatter(virgule))
    ax.yaxis.set_major_formatter(FuncFormatter(virgule))


def courbes(h):
    ep = [r["epoch"] for r in h]
    tr = [r["train"] for r in h]
    va = [r["val"] for r in h]
    lr = [r["lr"] for r in h]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.4), dpi=150)
    fig.suptitle("large_l_hyb_8res_2att_192 — 10 époques sur 40 M de positions (LC0)",
                 fontsize=14, fontweight="bold", x=0.01, ha="left", color=ENCRE)
    fig.text(0.01, 0.925,
             "6,42 M paramètres  ·  403 MMAC  ·  14,0 ms par position  ·  15 h 42 de calcul  ·  RTX 3090",
             fontsize=9, color="#57606a", ha="left")

    # 1. Perte totale
    ax = axes[0][0]
    ax.plot(ep, [t["loss"] for t in tr], "o-", color=BLEU, lw=1.8, ms=4, label="entraînement")
    ax.plot(ep, [v["loss"] for v in va], "s-", color=ORANGE, lw=1.8, ms=4, label="validation")
    style(ax, "Perte totale", "perte")
    ax.legend(frameon=False, fontsize=8)

    # 2. Perte de politique
    ax = axes[0][1]
    ax.plot(ep, [t["policy_loss"] for t in tr], "o-", color=BLEU, lw=1.8, ms=4, label="entraînement")
    ax.plot(ep, [v["policy_loss"] for v in va], "s-", color=ORANGE, lw=1.8, ms=4, label="validation")
    style(ax, "Perte de politique (KL cible → réseau)", "perte")
    ax.legend(frameon=False, fontsize=8)
    ax.annotate(f"{va[-1]['policy_loss']:.3f}".replace(".", ","),
                xy=(ep[-1], va[-1]["policy_loss"]), xytext=(7.6, 1.902),
                fontsize=8, color=ORANGE, va="bottom")

    # 3. Perte WDL
    ax = axes[0][2]
    ax.plot(ep, [t["wdl_loss"] for t in tr], "o-", color=BLEU, lw=1.8, ms=4, label="entraînement")
    ax.plot(ep, [v["wdl_loss"] for v in va], "s-", color=VIOLET, lw=1.8, ms=4, label="validation")
    style(ax, "Perte WDL (victoire / nulle / défaite)", "perte")
    ax.set_ylim(0.635, 0.745)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.annotate(f"{va[-1]['wdl_loss']:.3f}".replace(".", ","),
                xy=(ep[-1], va[-1]["wdl_loss"]), xytext=(8.6, 0.648),
                fontsize=8, color=VIOLET)

    # 4. Top-1 politique
    ax = axes[1][0]
    ax.axhspan(48.59, 48.94, color=GRIS, alpha=0.28, lw=0)
    ax.text(4.6, 48.64, "small – medium, externe : 48,6 – 48,9 %", fontsize=7.6, color="#57606a")
    ax.plot(ep, [100 * t["top1"] for t in tr], "o-", color=BLEU, lw=1.8, ms=4, label="entraînement")
    ax.plot(ep, [100 * v["top1"] for v in va], "s-", color=ORANGE, lw=1.8, ms=4, label="validation")
    ax.scatter([ep[-1] + 0.22], [53.35], marker="*", s=170, color=VERT, zorder=5,
               label="évaluation externe")
    ax.annotate("externe : 53,35 %", xy=(ep[-1] + 0.22, 53.35), xytext=(6.9, 54.55),
                fontsize=8, color=VERT, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=VERT, lw=1))
    style(ax, "Top-1 de la politique", "top-1 (%)")
    ax.set_xlim(0.4, ep[-1] + 0.8)
    ax.set_ylim(46.2, 55.1)
    ax.legend(frameon=False, fontsize=7.8, loc="lower right")

    # 5. Exactitude WDL
    ax = axes[1][1]
    ax.axhspan(87.77, 88.15, color=GRIS, alpha=0.28, lw=0)
    ax.text(4.6, 87.86, "small – medium, externe : 87,8 – 88,2 %", fontsize=7.6, color="#57606a")
    ax.plot(ep, [100 * t["wdl_acc"] for t in tr], "o-", color=BLEU, lw=1.8, ms=4, label="entraînement")
    ax.plot(ep, [100 * v["wdl_acc"] for v in va], "s-", color=VIOLET, lw=1.8, ms=4, label="validation")
    style(ax, "Exactitude WDL", "exactitude (%)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.annotate(f"{100 * va[-1]['wdl_acc']:.2f} %".replace(".", ","),
                xy=(ep[-1], 100 * va[-1]["wdl_acc"]), xytext=(8.5, 89.02),
                fontsize=8, color=VIOLET)

    # 6. Learning rate
    ax = axes[1][2]
    ax.plot(ep, lr, "o-", color="#57606a", lw=1.8, ms=4)
    ax.set_yscale("log")
    style(ax, "Learning rate (cosine)", "LR")
    ax.annotate("3·10⁻³ → 7·10⁻⁴", xy=(ep[-1], lr[-1]), xytext=(ep[-1] - 3.2, lr[-1] * 1.25),
                fontsize=8, color="#57606a")

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = os.path.join(ICI, "1_courbes_large.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("écrit :", out)


def progression(h):
    ep = [r["epoch"] for r in h]
    heures = []
    total = 0.0
    for r in h:
        total += r["elapsed_s"]
        heures.append(total / 3600)
    top1 = [100 * r["val"]["top1"] for r in h]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4), dpi=150)
    fig.suptitle("Progression et coût du run large", fontsize=13, fontweight="bold",
                 x=0.01, ha="left", color=ENCRE)

    ax = axes[0]
    ax.plot(heures, top1, "o-", color=ORANGE, lw=1.9, ms=5, label="validation")
    ax.scatter([heures[-1]], [53.35], marker="*", s=170, color=VERT, zorder=5, label="externe")
    ax.annotate("53,35 % externe", xy=(heures[-1], 53.35), xytext=(11.3, 53.72),
                fontsize=8.5, color=VERT, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=VERT, lw=1))
    ax.annotate(f"{top1[-1]:.2f} %".replace(".", ","), xy=(heures[-1], top1[-1]),
                xytext=(13.5, 52.92), fontsize=8.5, color=ORANGE, ha="right")
    style(ax, "Top-1 de validation contre le temps cumulé", "top-1 (%)", "heures de calcul")
    ax.set_ylim(46.3, 54.15)
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    ax = axes[1]
    durees = [r["elapsed_s"] / 3600 for r in h]
    couleurs = [ORANGE if d == max(durees) else BLEU for d in durees]
    ax.bar(ep, durees, color=couleurs, width=0.68)
    moyenne = sum(durees) / len(durees)
    ax.axhline(moyenne, color="#57606a", ls="--", lw=1)
    ax.text(0.55, moyenne + 0.04, f"moyenne {moyenne:.2f} h".replace(".", ","),
            fontsize=8, color="#57606a", va="bottom")
    imax = durees.index(max(durees))
    ax.annotate(f"{durees[imax]:.2f} h".replace(".", ","), xy=(ep[imax], durees[imax]),
                xytext=(ep[imax] + 0.35, durees[imax] - 0.18), fontsize=8, color=ORANGE)
    style(ax, "Durée de chaque époque", "heures")
    ax.set_ylim(0, max(durees) * 1.18)
    ax.text(0.02, 0.95, f"total {sum(durees):.1f} h".replace(".", ","), transform=ax.transAxes,
            fontsize=9, color=ENCRE, va="top")

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = os.path.join(ICI, "2_progression_cout.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("écrit :", out)


def paliers():
    noms = ["small\n0,69 M · 1,2 ms", "medium\n0,99 M · 1,9 ms", "large\n6,42 M · 14,0 ms"]
    couleurs = [p[5] for p in PALIERS]
    top1 = [p[1] for p in PALIERS]
    wdl = [p[2] for p in PALIERS]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=150)
    fig.suptitle("Les trois paliers sur l'évaluation externe", fontsize=13,
                 fontweight="bold", x=0.01, ha="left", color=ENCRE)

    ax = axes[0]
    ax.bar(range(3), top1, color=couleurs, width=0.6)
    ax.axhline(52, color=VERT, ls="--", lw=1.2)
    ax.text(-0.42, 52.2, "seuil fixé : 52 %", fontsize=7.8, color=VERT, ha="left")
    for i, v in enumerate(top1):
        ax.text(i, v + 0.18, f"{v:.2f} %".replace(".", ","), ha="center", fontsize=9,
                color=ENCRE, fontweight="bold" if i == 2 else "normal")
    ax.set_xticks(range(3))
    ax.set_xticklabels(noms, fontsize=8.5)
    ax.set_ylim(45, 55)
    style(ax, "Top-1 de la politique", "%", "")

    ax = axes[1]
    ax.bar(range(3), wdl, color=couleurs, width=0.6)
    ax.axhline(89.5, color=VERT, ls="--", lw=1.2)
    ax.text(2.56, 89.5, "seuil fixé : 89,5 %", fontsize=7.8, color=VERT, ha="left", va="center", clip_on=False)
    for i, v in enumerate(wdl):
        ax.text(i, v + 0.04, f"{v:.2f} %".replace(".", ","), ha="center", fontsize=9,
                color=ENCRE, fontweight="bold" if i == 2 else "normal")
    ax.text(2, 89.72, "à 0,05 pt du seuil", fontsize=8, color=ORANGE, ha="center")
    ax.set_xticks(range(3))
    ax.set_xticklabels(noms, fontsize=8.5)
    ax.set_ylim(87.2, 90.0)
    style(ax, "Exactitude WDL", "%", "")

    fig.text(0.01, 0.015,
             "small : 100 000 positions externes (20240405) ; medium et large : 250 000 positions (autre tar). "
             "Barres grises = paliers déjà en production ou écartés.",
             fontsize=7.6, color="#57606a", ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    out = os.path.join(ICI, "3_paliers.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("écrit :", out)


def main():
    h = charger(HIST)
    courbes(h)
    progression(h)
    paliers()


if __name__ == "__main__":
    main()
