#!/usr/bin/env python3
"""Figures du duel large_l_hyb_8res_2att_192 contre small_res8_64 (9 décembre 2026).

Usage : MPLBACKEND=Agg PYTHONPATH=. ~/venvs/runpod/bin/python \
            docs/mesures/rapport_large_2026-12-09/duel_figures.py

Lit docs/mesures/duel_large_vs_small.json et écrit :
  4_duel_score.png    score cumulé et bande IC95
  5_duel_bilan.png    victoires/nulles/défaites par couleur, score par couleur
  6_duel_noeuds.png   nœuds par coup, moyennes et distributions
"""
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ICI = os.path.dirname(os.path.abspath(__file__))
JSON = os.path.abspath(os.path.join(ICI, "..", "duel_large_vs_small.json"))

BLEU = "#1f6feb"
ORANGE = "#d1541f"
VERT = "#1a7f37"
ROUGE = "#cf222e"
GRIS = "#8c959f"
ENCRE = "#24292f"


def virgule(x, _pos=None):
    return f"{x:g}".replace(".", ",")


def style(ax, titre, ylabel=None, xlabel=None):
    ax.set_title(titre, fontsize=10.5, fontweight="bold", loc="left", color=ENCRE)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(alpha=0.22, ls=":", color=GRIS)
    for cote in ("top", "right"):
        ax.spines[cote].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.yaxis.set_major_formatter(FuncFormatter(virgule))


def score_cumule(g):
    pts = [x["pts"] for x in g]
    n = len(pts)
    xs, ms, los, his = [], [], [], []
    s = 0.0
    for k, p in enumerate(pts, 1):
        s += p
        m = s / k
        var = sum((q - m) ** 2 for q in pts[:k]) / max(k - 1, 1)
        se = math.sqrt(var / k)
        xs.append(k)
        ms.append(100 * m)
        los.append(100 * (m - 1.96 * se))
        his.append(100 * (m + 1.96 * se))

    fig, ax = plt.subplots(figsize=(9.6, 4.4), dpi=150)
    ax.fill_between(xs, los, his, color=BLEU, alpha=0.16, lw=0,
                    label="intervalle de confiance à 95 %")
    ax.plot(xs, ms, color=BLEU, lw=2, label="score cumulé du candidat")
    ax.axhline(50, color="#57606a", ls="--", lw=1.1)
    ax.text(2, 50.7, "égalité", fontsize=8, color="#57606a")
    ax.scatter([n], [ms[-1]], color=BLEU, s=32, zorder=5)
    ax.annotate(f"{ms[-1]:.1f} %  [IC95 : {los[-1]:.1f} – {his[-1]:.1f}]".replace(".", ","),
                xy=(n, ms[-1]), xytext=(n - 62, ms[-1] - 8.2), fontsize=9, color=ENCRE,
                fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=ENCRE, lw=1))
    ax.set_ylim(0, 100)
    ax.set_xlim(0, n + 4)
    style(ax, "Score cumulé de large contre small — 200 parties à 1 s/coup",
          "score du candidat (%)", "partie")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.text(0.01, 0.03,
            "L'intervalle recoupe 50 % dès la 7ᵉ partie et ne le quitte plus : aucune conclusion avant 200 parties.",
            transform=ax.transAxes, fontsize=7.8, color="#57606a")
    fig.tight_layout()
    out = os.path.join(ICI, "4_duel_score.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("écrit :", out)


def bilan(g):
    blancs = [x for x in g if x["b_white"]]
    noirs = [x for x in g if not x["b_white"]]

    def compte(sel):
        return (sum(1 for x in sel if x["pts"] == 1.0),
                sum(1 for x in sel if x["pts"] == 0.5),
                sum(1 for x in sel if x["pts"] == 0.0))

    lignes = [("Blancs", compte(blancs)), ("Noirs", compte(noirs)), ("Ensemble", compte(g))]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2), dpi=150,
                             gridspec_kw={"width_ratios": [2.1, 1]})
    fig.suptitle("Bilan du duel — large avec les Blancs et avec les Noirs", fontsize=13,
                 fontweight="bold", x=0.01, ha="left", color=ENCRE)

    ax = axes[0]
    y = range(len(lignes))
    v = [c[0] for _, c in lignes]
    d = [c[1] for _, c in lignes]
    p = [c[2] for _, c in lignes]
    ax.barh(y, v, color=VERT, height=0.55, label="victoires")
    ax.barh(y, d, left=v, color=GRIS, height=0.55, label="nulles")
    ax.barh(y, p, left=[a + b for a, b in zip(v, d)], color=ROUGE, height=0.55,
            label="défaites")
    for i, (nom, (w, dr, lo)) in enumerate(lignes):
        total = w + dr + lo
        ax.text(w / 2, i, str(w), ha="center", va="center", fontsize=8, color="white")
        ax.text(w + dr / 2, i, str(dr), ha="center", va="center", fontsize=8, color=ENCRE)
        ax.text(w + dr + lo / 2, i, str(lo), ha="center", va="center", fontsize=8, color="white")
        ax.text(total + 2.2, i, f"{100 * (w + dr / 2) / total:.1f} %".replace(".", ","),
                va="center", fontsize=8.5, color=ENCRE)
    ax.invert_yaxis()
    ax.set_xlim(0, 235)
    style(ax, "Victoires / nulles / défaites (candidat)", None, "parties")
    ax.set_yticks(list(y))
    ax.set_yticklabels([n for n, _ in lignes], fontsize=9)

    ax = axes[1]
    scores = [100 * sum(x["pts"] for x in blancs) / len(blancs),
              100 * sum(x["pts"] for x in noirs) / len(noirs)]
    ax.barh([0, 1], scores, color=[BLEU, ORANGE], height=0.5)
    ax.axvline(50, color="#57606a", ls="--", lw=1.1)
    for i, s in enumerate(scores):
        ax.text(s + 1.2, i, f"{s:.1f} %".replace(".", ","), va="center", fontsize=9,
                color=ENCRE, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 75)
    style(ax, "Score par couleur", None, "%")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Blancs", "Noirs"], fontsize=9)
    ax.text(0.02, -0.32, "Le score noir est le plus proche de ce que voit la production, "
            "une partie sur deux.", transform=ax.transAxes, fontsize=7.6, color="#57606a")

    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=VERT, label="victoires"),
                        Patch(color=GRIS, label="nulles"),
                        Patch(color=ROUGE, label="défaites")],
               loc="upper left", bbox_to_anchor=(0.01, 0.91), ncol=3,
               frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    out = os.path.join(ICI, "5_duel_bilan.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("écrit :", out)


def noeuds(g):
    plies = sum(x["plies"] for x in g)
    na = sum(x["nodes_a"] for x in g) / plies
    nb = sum(x["nodes_b"] for x in g) / plies
    par_partie_a = [x["nodes_a"] / max(x["plies"], 1) for x in g]
    par_partie_b = [x["nodes_b"] / max(x["plies"], 1) for x in g]

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.3), dpi=150,
                             gridspec_kw={"width_ratios": [1, 1.5]})
    fig.suptitle("Le prix payé — nœuds par coup", fontsize=13, fontweight="bold",
                 x=0.01, ha="left", color=ENCRE)

    ax = axes[0]
    ax.bar([0, 1], [na, nb], color=[GRIS, BLEU], width=0.55)
    for i, v in enumerate([na, nb]):
        ax.text(i, v + 5, f"{v:.0f}".replace(".", ","), ha="center", fontsize=10,
                color=ENCRE, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["small\nréférence", "large\ncandidat"], fontsize=9)
    ax.set_ylim(0, max(na, nb) * 1.2)
    style(ax, "Moyenne par coup", "nœuds par coup", "")
    ax.text(0.5, max(na, nb) * 1.05, f"small cherche {na / nb:.1f}× plus".replace(".", ","),
            ha="center", fontsize=8.5, color="#57606a")

    ax = axes[1]
    bornes = list(range(0, 401, 20))
    ax.hist(par_partie_a, bins=bornes, histtype="step", color=GRIS, lw=1.8,
            label="small (référence)")
    ax.hist(par_partie_b, bins=bornes, histtype="step", color=BLEU, lw=1.8,
            label="large (candidat)")
    style(ax, "Distribution des moyennes par partie", "parties", "nœuds par coup (moyenne de la partie)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.text(0.01, 0.03,
            "Chaque partie compte 114 demi-coups en moyenne ; le candidat cherche 5,8× moins à temps égal.",
            transform=ax.transAxes, fontsize=7.8, color="#57606a")

    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = os.path.join(ICI, "6_duel_noeuds.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("écrit :", out)


def main():
    g = json.load(open(JSON, encoding="utf-8"))["results"]
    score_cumule(g)
    bilan(g)
    noeuds(g)


if __name__ == "__main__":
    main()
