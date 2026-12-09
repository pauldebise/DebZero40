#!/usr/bin/env python3
"""Figure de calibration WDL du réseau large, lue depuis le JSON de l'audit.

Usage : MPLBACKEND=Agg PYTHONPATH=. ~/venvs/runpod/bin/python \
            docs/mesures/rapport_large_2026-12-09/calibration_figure.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ICI = os.path.dirname(os.path.abspath(__file__))
JSON = os.path.abspath(os.path.join(ICI, "..", "..", "mesures", "calibration_wdl_large.json"))

BLEU = "#1f6feb"
VIOLET = "#8250df"
ORANGE = "#d1541f"
VERT = "#1a7f37"
GRIS = "#8c959f"
ENCRE = "#24292f"
CLASSES = ("victoire", "nulle", "défaite")
COULEURS = (BLEU, VIOLET, ORANGE)


def virgule(x, _pos=None):
    return f"{x:g}".replace(".", ",")


def main():
    d = json.load(open(JSON, encoding="utf-8"))
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6), dpi=160)
    fig.suptitle("Calibration WDL du réseau large — 100 000 positions externes",
                 fontsize=13.5, fontweight="bold", x=0.01, ha="left", color=ENCRE)

    # 1. Fiabilité
    ax = axes[0][0]
    ax.plot([0, 0.75], [0, 0.75], "--", color=GRIS, lw=1, label="calibration parfaite")
    for i, c in enumerate(CLASSES):
        rel = d["calibration"][c + "_reliability"]
        ece = 100 * d["ece"][c]
        ax.plot(rel["predit"], rel["observe"], "o-", color=COULEURS[i], lw=1.6, ms=4,
                label=f"{c} — ECE {ece:.2f} %".replace(".", ","))
    ax.set_xlim(0, 0.75)
    ax.set_ylim(0, 0.75)
    ax.set_xlabel("probabilité prédite", fontsize=9)
    ax.set_ylabel("fréquence observée", fontsize=9)
    ax.set_title("Diagramme de fiabilité", fontsize=10.5, fontweight="bold", loc="left",
                 color=ENCRE)
    ax.grid(alpha=0.25, ls=":")
    ax.legend(frameon=False, fontsize=8)
    ax.tick_params(labelsize=8)

    # 2. ECE par classe
    ax = axes[0][1]
    ece = [100 * d["ece"][c] for c in CLASSES]
    ax.bar(range(3), ece, color=COULEURS, width=0.55)
    ax.axhline(0.5, color=VERT, ls="--", lw=1.2)
    ax.text(2.45, 0.53, "seuil : 0,5 %", fontsize=8, color=VERT, ha="right")
    for i, v in enumerate(ece):
        ax.text(i, v + 0.05, f"{v:.2f} %".replace(".", ","), ha="center", fontsize=9,
                color=ENCRE, fontweight="bold")
    ax.set_xticks(range(3))
    ax.set_xticklabels(CLASSES, fontsize=9)
    ax.set_ylim(0, 2.0)
    ax.set_ylabel("ECE (%)", fontsize=9)
    ax.set_title("Écart de calibration par classe", fontsize=10.5, fontweight="bold",
                 loc="left", color=ENCRE)
    ax.grid(alpha=0.2, axis="y", ls=":")
    ax.tick_params(labelsize=8)

    # 3. Probabilité de nulle par shard
    ax = axes[1][0]
    noms = list(d["shards"])
    x = range(len(noms))
    ax.bar([i - 0.18 for i in x], [d["shards"][n]["cible_nulle"] for n in noms],
           width=0.36, color=VIOLET, label="cible nulle")
    ax.bar([i + 0.18 for i in x], [d["shards"][n]["predite_nulle"] for n in noms],
           width=0.36, color=ORANGE, label="prédite nulle")
    ax.set_xticks(list(x))
    ax.set_xticklabels(["externe 1", "externe 2"], fontsize=9)
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("probabilité de nulle", fontsize=9)
    ax.set_title("Nulles : cible et prédiction, par shard", fontsize=10.5,
                 fontweight="bold", loc="left", color=ENCRE)
    ax.grid(alpha=0.2, axis="y", ls=":")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.tick_params(labelsize=8)

    # 4. Perte par phase
    ax = axes[1][1]
    labels = list(d["par_phase"])
    vals = [d["par_phase"][k]["ce"] for k in labels]
    ax.bar(range(len(labels)), vals, color=VERT, width=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.3f}".replace(".", ","), ha="center", fontsize=8.5,
                color=ENCRE)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([k.replace("-", "–") for k in labels], fontsize=9)
    ax.set_xlabel("nombre de pièces sur l'échiquier", fontsize=9)
    ax.set_ylabel("perte WDL moyenne", fontsize=9)
    ax.set_title("Perte WDL par phase", fontsize=10.5, fontweight="bold", loc="left",
                 color=ENCRE)
    ax.grid(alpha=0.2, axis="y", ls=":")
    ax.tick_params(labelsize=8)

    fig.text(0.01, 0.015,
             "ECE mesurée sur les probabilités de la tête WDL ; le plan demandait 0,5 % par classe. "
             "La perte par phase monte avec le nombre de pièces : les positions d'ouverture sont "
             "les plus incertaines, pas les plus mal calibrées.",
             fontsize=7.6, color="#57606a", ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    out = os.path.join(ICI, "7_calibration_wdl.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("écrit :", out)


if __name__ == "__main__":
    main()
