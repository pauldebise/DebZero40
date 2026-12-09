#!/usr/bin/env python3
"""Figures du rapport « medium » (7 décembre 2026).

Usage : MPLBACKEND=Agg PYTHONPATH=. python docs/mesures/rapport_medium_2026-12-07/figures.py
Lit les historiques de criblage archivés et écrit criblage_medium.png.
"""
import glob
import json
import os

import matplotlib.pyplot as plt

ARCHIVE = os.path.expanduser("~/runpod-archive/debzero-medium-20261207-0958/runs")
OUT = os.path.dirname(os.path.abspath(__file__))

BLEU = "#1f6feb"
GRIS = "#8b949e"
VERT = "#2ea043"
ENCRE = "#24292f"


def dernier_top1(d):
    p = os.path.join(d, "history.jsonl")
    if not os.path.exists(p):
        return None
    lignes = [json.loads(l) for l in open(p) if l.strip()]
    return lignes[-1]["val"]["top1"] if lignes else None


def main():
    variantes = ["small_res8_64", "m_res8_80", "m_res9_80", "m_res12_64"]
    etiquettes = ["small (témoin, 1 graine)", "m_res8_80", "m_res9_80 (1 graine)", "m_res12_64"]
    scores = {v: [] for v in variantes}
    for v in variantes:
        for s in (0, 1):
            t = dernier_top1(os.path.join(ARCHIVE, f"sc_{v}_s{s}"))
            if t is not None:
                scores[v].append(t)

    fig, ax = plt.subplots(figsize=(8.2, 3.6), dpi=150)
    for i, (v, nom) in enumerate(zip(variantes, etiquettes)):
        pts = scores[v]
        if not pts:
            continue
        couleur = GRIS if v == "small_res8_64" else BLEU
        decalage = [-0.07, 0.07][:len(pts)]
        ax.scatter([p * 100 for p in pts], [i + d for d in decalage], s=70,
                   color=couleur, zorder=3, alpha=0.85)
        if len(pts) > 1:
            moy = sum(pts) / len(pts) * 100
            ax.plot([moy, moy], [i - 0.28, i + 0.28], color=ENCRE, lw=1.4, zorder=2)
            ax.text(moy, i + 0.34, f"{moy:.2f}", ha="center", fontsize=8, color=ENCRE)

    temoin = scores["small_res8_64"][0] * 100
    ax.axvline(temoin, color=GRIS, ls=":", lw=1)
    ax.text(temoin, -0.85, f"témoin {temoin:.2f} %", ha="center", fontsize=8, color=GRIS)

    ax.set_yticks(range(len(variantes)))
    ax.set_yticklabels(etiquettes, fontsize=9)
    ax.set_xlabel("top-1 de la politique sur 250 000 positions de validation (%)", fontsize=9)
    ax.set_title("Criblage du palier medium — 10 M de positions, 4 époques, 2 graines sur les finalistes",
                 fontsize=10.5, loc="left", color=ENCRE)
    ax.grid(axis="x", color="#d0d7de", lw=0.6)
    ax.set_axisbelow(True)
    for c in ("top", "right", "left"):
        ax.spines[c].set_visible(False)
    ax.set_ylim(-1.1, len(variantes) - 0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "criblage_medium.png"), bbox_inches="tight")
    print("écrit :", os.path.join(OUT, "criblage_medium.png"))


if __name__ == "__main__":
    main()
