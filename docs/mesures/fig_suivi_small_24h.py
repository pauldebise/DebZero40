"""Figure du suivi 24 h de small_res8_64 en production (04/12/2026)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

SRC = os.path.expanduser("~/.hermes/state/small-prod-watch/report_24h.json")
OUT = os.path.expanduser("~/projects/DebZero40/docs/mesures/suivi_small_24h_2026-12-03.png")

BLEU, ORANGE, VERT, GRIS = "#2f6feb", "#e8873a", "#2f9e6f", "#8a8f98"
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

d = json.load(open(SRC))


def sc(v, l, n):
    return (v + n / 2) / (v + l + n) * 100


def bloc(sec):
    s = sec["summary"]
    return {
        "global": (sc(s["wins"], s["losses"], s["draws"]), s["wins"] + s["losses"] + s["draws"]),
        "white": (sc(s["by_color"]["white"]["V"], s["by_color"]["white"]["D"], s["by_color"]["white"]["N"]),
                  sum(s["by_color"]["white"].values())),
        "black": (sc(s["by_color"]["black"]["V"], s["by_color"]["black"]["D"], s["by_color"]["black"]["N"]),
                  sum(s["by_color"]["black"].values())),
    }


small, nano = bloc(d["small"]), bloc(d["nano"])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9), gridspec_kw={"width_ratios": [1.05, 1]})

# --- panneau 1 : score par couleur -----------------------------------------
cats = ["Global", "Blancs", "Noirs"]
keys = ["global", "white", "black"]
x = range(len(cats))
w = 0.36
v1 = [small[k][0] for k in keys]
v2 = [nano[k][0] for k in keys]
b1 = ax1.bar([i - w / 2 for i in x], v2, w, color=GRIS, label="nano_ib48 (référence)")
b2 = ax1.bar([i + w / 2 for i in x], v1, w, color=BLEU, label="small_res8_64 (24 h)")
for bars, vals, ns in ((b1, v2, [nano[k][1] for k in keys]), (b2, v1, [small[k][1] for k in keys])):
    for b, v, n in zip(bars, vals, ns):
        ax1.text(b.get_x() + b.get_width() / 2, 3, f"{v:.1f} %", ha="center", va="bottom",
                 color="white", fontsize=10.5, fontweight="bold")
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"n={n}", ha="center", va="bottom",
                 color="#5a5f66", fontsize=8.6)
ax1.set_xticks(list(x))
ax1.set_xticklabels(cats)
ax1.set_ylim(0, 100)
ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f} %"))
ax1.set_title("Score en production, par couleur")
ax1.legend(frameon=False, loc="upper left", fontsize=9.5, ncol=2)
ax1.grid(axis="x", visible=False)

# --- panneau 2 : Elo avant / après ----------------------------------------
cad = ["bullet", "blitz", "rapid", "classical"]
before = [d["baseline_ratings"][c]["rating"] for c in cad]
after = [d["ratings_now"][c]["rating"] for c in cad]
delta = [d["ratings_now"][c]["delta"] for c in cad]
y = list(range(len(cad)))[::-1]
for yi, b, a, dl in zip(y, before, after, delta):
    ax2.plot([b, a], [yi, yi], color="#d8dbe0", lw=6, solid_capstyle="round", zorder=1)
    ax2.plot([b], [yi], "o", ms=8, color=GRIS, zorder=3)
    ax2.plot([a], [yi], "o", ms=9, color=VERT if dl > 0 else GRIS, zorder=4)
    ax2.text(max(a, b) + 8, yi, f"+{dl}" if dl > 0 else "0", va="center", ha="left",
             fontsize=10.5, fontweight="bold", color=VERT if dl > 0 else GRIS)
    ax2.text(b, yi + 0.26, f"{b}", va="bottom", ha="center", fontsize=9.2, color="#5a5f66")
ax2.set_yticks(y)
ax2.set_yticklabels([c.capitalize() for c in cad])
ax2.set_xlim(1880, 2135)
ax2.set_xlabel("Elo Lichess (point gauche = t=0, point droit = 24 h)")
ax2.set_title("Évolution de l'Elo sur 24 h")
ax2.grid(axis="y", visible=False)
ax2.text(0.99, 0.04, "classical : aucune partie classée sur la période",
         transform=ax2.transAxes, ha="right", fontsize=8.6, color="#8a8f98")

fig.suptitle("small_res8_64 en production — bilan des 24 premières heures (3–4 décembre 2026)",
             fontsize=13.5, fontweight="bold", color="#1f2328", y=1.02)
fig.tight_layout()
fig.savefig(OUT, dpi=160, bbox_inches="tight")
print(OUT)
print("scores:", {k: round(v[0], 1) for k, v in small.items()}, {k: round(v[0], 1) for k, v in nano.items()})
