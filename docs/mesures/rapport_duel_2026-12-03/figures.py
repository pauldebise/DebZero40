"""Graphiques du duel small_res8_64 contre nano_ib48 (200 parties, 1 s/coup)."""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

JSON = "/home/hermes/projects/DebZero40/docs/mesures/duel_small_vs_nano.json"
OUT = "/home/hermes/projects/DebZero40/docs/mesures/rapport_duel_2026-12-03"
os.makedirs(OUT, exist_ok=True)

BLEU, ORANGE, VERT, GRIS, ROUGE = "#2f6feb", "#e8873a", "#2f9e6f", "#8a8f98", "#d1495b"
plt.rcParams.update({
    "font.size": 10.5,
    "axes.edgecolor": "#d8dbe0",
    "axes.labelcolor": "#33373d",
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlecolor": "#1f2328",
    "xtick.color": "#5a5f66",
    "ytick.color": "#5a5f66",
    "axes.grid": True,
    "grid.color": "#eceef1",
    "grid.linewidth": 0.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

d = json.load(open(JSON))
res = d["results"]
n = len(res)
pts = [r["pts"] for r in res]

# ---------------------------------------------------------------- 1. score cumulé
xs, cum, lo, hi = [], [], [], []
s = 0.0
for i, p in enumerate(pts, 1):
    s += p
    m = s / i
    se = math.sqrt(max(m * (1 - m), 1e-9) / i)
    xs.append(i)
    cum.append(m * 100)
    lo.append((m - 1.96 * se) * 100)
    hi.append((m + 1.96 * se) * 100)

sig = None
for i in range(n - 1, 5, -1):
    if lo[i] <= 50:
        sig = i + 2
        break
sig = sig or 6

fig, ax = plt.subplots(figsize=(11, 5.8))
ax.fill_between(xs, lo, hi, color=BLEU, alpha=0.13, lw=0, label="intervalle de confiance à 95 %")
ax.plot(xs, cum, color=BLEU, lw=2.3, label="score cumulé du candidat")
ax.axhline(50, color=GRIS, lw=1.2, ls="--")
ax.text(4, 51, "égalité", color=GRIS, fontsize=9)
if sig:
    ax.axvline(sig, color=VERT, lw=1, ls=":")
    ax.text(sig + 4, 39.5, f"l'intervalle ne recoupe\nplus l'égalité (partie {sig})",
            color=VERT, fontsize=9)
ax.scatter([n], [cum[-1]], color=BLEU, s=60, zorder=4)
ax.annotate(f"{cum[-1]:.1f} %  [IC95 : {lo[-1]:.1f} – {hi[-1]:.1f}]", xy=(n, cum[-1]),
            xytext=(-8, 16), textcoords="offset points", ha="right",
            color=BLEU, fontweight="bold", fontsize=10)
ax.set_xlim(0, n + 4)
ax.set_ylim(35, 90)
ax.set_xlabel("parties jouées")
ax.set_ylabel("score du candidat")
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f} %"))
ax.set_title("small_res8_64 contre nano_ib48 — 200 parties à 1 000 ms par coup")
ax.legend(frameon=False, loc="upper right")
fig.text(0.012, 0.01,
         f"Le score se stabilise autour de {cum[-1]:.0f} % et l'intervalle de confiance ne recoupe plus l'égalité après la partie {sig}.",
         fontsize=8.6, color="#6b7076")
fig.savefig(f"{OUT}/1_score_cumule.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 2. bilan par couleur
def tally(rows):
    w = sum(1 for r in rows if r["pts"] == 1.0)
    dr = sum(1 for r in rows if r["pts"] == 0.5)
    l = sum(1 for r in rows if r["pts"] == 0.0)
    sc = sum(r["pts"] for r in rows) / max(len(rows), 1) * 100
    return w, dr, l, sc

blanc = [r for r in res if r["b_white"]]
noir = [r for r in res if not r["b_white"]]
wb, db, lb, sb = tally(blanc)
wn, dn, ln, sn = tally(noir)
wt, dt, lt, st = tally(res)

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.8),
                              gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.42})
cats = ["Blancs\n(100 parties)", "Noirs\n(100 parties)", "Ensemble\n(200 parties)"]
W = [wb, wn, wt]
D = [db, dn, dt]
L = [lb, ln, lt]
x = range(3)
ax.bar(x, W, color=VERT, width=0.55, label="victoires")
ax.bar(x, D, bottom=W, color="#c9cfd6", width=0.55, label="nulles")
ax.bar(x, L, bottom=[a + b for a, b in zip(W, D)], color=ROUGE, width=0.55, label="défaites")
for i in x:
    for val, base, col in ((W[i], 0, "white"), (D[i], W[i], "#3a3f45"), (L[i], W[i] + D[i], "white")):
        if val >= 8:
            ax.text(i, base + val / 2, str(val), ha="center", va="center",
                    color=col, fontsize=10, fontweight="bold")
ax.set_xticks(list(x))
ax.set_xticklabels(cats, fontsize=9)
ax.set_ylabel("parties")
ax.set_ylim(0, 232)
ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=9)
ax.set_title("Bilan des 200 parties", pad=22)

bars = ax2.barh([1, 0], [sb, sn], height=0.42, color=[BLEU, "#9fc0f5"])
ax2.axvline(50, color=GRIS, ls="--", lw=1.2)
for y, v in ((1, sb), (0, sn)):
    ax2.text(v + 1.2, y, f"{v:.1f} %", va="center", fontweight="bold", color="#1f2328", fontsize=10.5)
ax2.set_yticks([1, 0])
ax2.set_yticklabels(["Blancs", "Noirs"])
ax2.set_ylim(-0.6, 1.6)
ax2.set_xlim(40, 88)
ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f} %"))
ax2.set_title("Score du candidat\nselon la couleur")
fig.savefig(f"{OUT}/2_bilan.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 3. nœuds et profondeur
na = sum(r["nodes_a"] for r in res) / sum(r["plies"] for r in res)
nb = sum(r["nodes_b"] for r in res) / sum(r["plies"] for r in res)
games_with = [r for r in res if r["plies"] > 0]
na_g = [r["nodes_a"] / r["plies"] for r in games_with]
nb_g = [r["nodes_b"] / r["plies"] for r in games_with]

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1, 1.2]})
ax.bar([0, 1], [na, nb], color=[GRIS, BLEU], width=0.55)
for i, v in enumerate([na, nb]):
    ax.text(i, v + 8, f"{v:.0f}", ha="center", fontweight="bold", fontsize=11, color="#1f2328")
ax.set_xticks([0, 1])
ax.set_xticklabels(["nano_ib48\n(0,43 ms/pos)", "small_res8_64\n(1,26 ms/pos)"], fontsize=9.5)
ax.set_ylabel("nœuds par coup")
ax.set_ylim(0, 380)
ax.set_title(f"Même temps, moins de nœuds pour le candidat\n({na/nb:.2f}× moins)")

bins = range(60, 460, 20)
ax2.hist(na_g, bins=bins, histtype="step", lw=2, color=GRIS, label=f"nano_ib48 (médiane {sorted(na_g)[len(na_g)//2]:.0f})")
ax2.hist(nb_g, bins=bins, histtype="stepfilled", alpha=0.28, color=BLEU, label=f"small_res8_64 (médiane {sorted(nb_g)[len(nb_g)//2]:.0f})")
ax2.hist(nb_g, bins=bins, histtype="step", lw=2, color=BLEU)
ax2.axvline(na, color=GRIS, lw=1, ls="--")
ax2.axvline(nb, color=BLEU, lw=1, ls="--")
ax2.set_xlabel("nœuds par coup (moyenne de chaque partie)")
ax2.set_ylabel("parties")
ax2.legend(frameon=False, loc="upper right", fontsize=9.5)
ax2.set_title("Profondeur atteinte à temps égal")
fig.savefig(f"{OUT}/3_noeuds.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print("score", f"{d['score']*100:.1f}", "elo", d["elo"], "| blancs", f"{sb:.1f}", "noirs", f"{sn:.1f}",
      "| noeuds", f"{na:.0f}", f"{nb:.0f}", "| parties décisives", f"{(wt+lt)/n*100:.0f} %")
print("\n".join(sorted(os.listdir(OUT))))
