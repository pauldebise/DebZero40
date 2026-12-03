"""Génère les graphiques du rapport small (03/12)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

OUT = os.path.expanduser("~/projects/DebZero40/docs/mesures/rapport_small_2026-12-03")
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


def pct(ax):
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f} %"))


# ---------------------------------------------------------------- 1. run final
rows = [json.loads(l) for l in
        open(os.path.expanduser("~/projects/DebZero40/docs/mesures/run_small_res8_64/history.jsonl"))
        if l.strip()]
ep = [r["epoch"] for r in rows]
tr = [r["train"]["top1"] * 100 for r in rows]
va = [r["val"]["top1"] * 100 for r in rows]
wdl = [r["val"]["wdl_acc"] * 100 for r in rows]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.2), sharex=True,
                               gridspec_kw={"height_ratios": [2, 1], "hspace": 0.12})
ax1.plot(ep, tr, color=BLEU, lw=2.2, label="entraînement")
ax1.plot(ep, va, color=ORANGE, lw=2.4, label="validation")
ax1.fill_between(ep, tr, va, color=ORANGE, alpha=0.07)
ax1.set_ylabel("top-1 politique")
pct(ax1)
ax1.set_ylim(32, 50)
ax1.legend(frameon=False, loc="lower right", ncol=2)
ax1.set_title("small_res8_64 — 20 M positions, 24 époques, 480 M passages")
ax1.annotate(f"{va[-1]:.2f} %", xy=(ep[-1], va[-1]), xytext=(6, -2),
             textcoords="offset points", color=ORANGE, fontweight="bold", va="center")
ax1.annotate(f"{tr[-1]:.2f} %", xy=(ep[-1], tr[-1]), xytext=(6, 2),
             textcoords="offset points", color=BLEU, fontweight="bold", va="center")
ax1.axvline(16, color=GRIS, lw=1, ls=":")
ax1.text(16.4, 49.1, "budget du nano de référence", color=GRIS, fontsize=8.8, va="top")

ax2.plot(ep, wdl, color=VERT, lw=2, marker="o", ms=3.2)
ax2.set_ylabel("exactitude WDL")
ax2.set_xlabel("époque")
pct(ax2)
ax2.set_ylim(60, 92)
ax2.set_xticks(range(2, 25, 2))
fig.text(0.012, 0.008,
         "Entraînement et validation restent confondus : aucun surapprentissage, le modèle est limité par le budget de calcul, pas par les données.",
         fontsize=8.6, color="#6b7076")
fig.savefig(f"{OUT}/1_run_final.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 2. tuning
tuning = [
    ("T6 · wdl 1,0 + warmup + AdamW propre", 40.29, 83.60),
    ("T3 · idem mais wdl 1,5", 39.10, 84.49),
    ("T5 · lr 4,5e-3", 39.31, 83.84),
    ("T4 · lr 2e-3", 38.76, 83.33),
    ("T1 · témoin v1 (1 canal, sans warmup)", 38.28, 77.75),
    ("T2 · archi v2 sans warmup", 37.29, 77.50),
]
labels = [t[0] for t in tuning]
top1 = [t[1] for t in tuning]
w = [t[2] for t in tuning]
y = range(len(tuning))

fig, ax = plt.subplots(figsize=(11, 5.4))
ax.barh([i + 0.19 for i in y], top1, height=0.34, color=BLEU, label="top-1 politique")
ax.barh([i - 0.19 for i in y], w, height=0.34, color="#9fc0f5", label="exactitude WDL")
for i, (a, b) in enumerate(zip(top1, w)):
    ax.text(a + 0.25, i + 0.19, f"{a:.2f} %", va="center", fontsize=9.5, color="#1f2328")
    ax.text(b + 0.25, i - 0.19, f"{b:.2f} %", va="center", fontsize=9.5, color="#4a5568")
ax.set_yticks(list(y))
ax.set_yticklabels(labels)
ax.invert_yaxis()
ax.set_xlim(0, 96)
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f} %"))
ax.legend(frameon=False, loc="lower right", ncol=2)
ax.set_title("Tuning des hyperparamètres — 5 M positions, 4 époques, graine 42")
ax.axhspan(-0.5, 0.5, color=VERT, alpha=0.07)
ax.text(95, 0, "retenu", ha="right", va="center", color=VERT, fontsize=9, fontweight="bold")
fig.text(0.012, -0.02,
         "La tête de valeur à 8 canaux et le contexte au milieu du tronc valent +2,0 points de top-1 et +6,0 points de WDL (T1 → T6).",
         fontsize=8.6, color="#6b7076")
fig.savefig(f"{OUT}/2_tuning.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 3. criblage
crib = [
    ("small_res8_64", 43.69, 42.42, 85.02),
    ("small_res6_64", 43.03, 42.02, 84.82),
    ("small_res6_56", 42.43, None, 85.53),
    ("small_res5_64", 42.39, None, 85.48),
    ("small_ib6_64", 40.64, None, 84.95),
    ("nano_ib48", 38.71, None, 83.84),
]
fig, ax = plt.subplots(figsize=(11, 5.2))
names = [c[0] for c in crib]
vals = [c[1] for c in crib]
cols = [BLEU if n.startswith("small") else GRIS for n in names]
cols[0] = "#1d4ed8"
yy = list(range(len(crib)))
ax.barh(yy, vals, height=0.55, color=cols)
for i, (n, v, s2, wd) in enumerate(crib):
    ax.text(v + 0.15, i, f"{v:.2f} %", va="center", fontsize=10, fontweight="bold", color="#1f2328")
    if s2 is not None:
        ax.plot([s2], [i], marker="o", ms=7, mfc="white", mec=ORANGE, mew=2, zorder=4)
        ax.text(v + 1.15, i, f"● graine 101 : {s2:.2f} %", va="center", fontsize=8.8, color="#9a5b1b")
ax.axvline(38.71, color=GRIS, lw=1, ls="--")
ax.set_yticks(yy)
ax.set_yticklabels(names)
ax.invert_yaxis()
ax.set_xlim(36, 46)
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f} %"))
ax.set_title("Criblage des architectures — 10 M positions, 4 époques")
ax.set_xlabel("top-1 politique (validation)")
fig.text(0.012, -0.03,
         "Cercles : deuxième graine. L'écart res8 / res6 (0,53 pt) reste sous le bruit de graine (1,0 à 1,3 pt).",
         fontsize=8.6, color="#6b7076")
fig.savefig(f"{OUT}/3_criblage.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 4. compromis
pts = [
    ("nano_ib48", 0.43, 38.71, GRIS, (0, -18)),
    ("small_ib6_64", 0.60, 40.64, "#b9bec6", (0, -18)),
    ("small_res5_64", 0.77, 42.39, "#9fc0f5", (-14, -18)),
    ("small_res6_56", 0.76, 42.43, "#7aa6f0", (10, 13)),
    ("small_res6_64", 0.92, 43.03, "#4f86ea", (18, -16)),
    ("small_res8_64", 1.26, 43.69, BLEU, (0, -19)),
]
fig, ax = plt.subplots(figsize=(11, 5.6))
for name, ms, t1, c, off in pts:
    ax.scatter(ms, t1, s=150, color=c, edgecolor="white", linewidth=1.5, zorder=3)
    ax.annotate(name, (ms, t1), xytext=off, textcoords="offset points",
                ha="center", fontsize=9, color="#3a3f45")
ax.scatter(1.26, 47.53, marker="*", s=520, color=ORANGE, edgecolor="white", linewidth=1.2, zorder=4)
ax.annotate("run final 24 époques\n47,53 % — même latence", (1.22, 47.53), xytext=(-10, 14),
            textcoords="offset points", ha="center", fontsize=9.2, color=ORANGE, fontweight="bold")
ax.annotate("", xy=(1.26, 47.2), xytext=(1.26, 43.95),
            arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.6))
ax.set_xlabel("latence par position sur le VPS (ms)")
ax.set_ylabel("top-1 politique")
pct(ax)
ax.set_ylim(37, 49.5)
ax.set_xlim(0.35, 1.5)
ax.set_title("Force et vitesse — ce que coûte chaque variante")
fig.text(0.012, -0.02,
         "Criblage : 10 M × 4 époques. Étoile : même architecture poussée à 20 M × 24 époques, à latence identique.",
         fontsize=8.6, color="#6b7076")
fig.savefig(f"{OUT}/4_compromis.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print("\n".join(sorted(os.listdir(OUT))))
