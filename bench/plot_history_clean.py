"""Trace l'historique du run « clean » (MLH, sélection combinée)."""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def virgule(x, _):
    return f"{x:.3f}".replace(".", ",")


def pourcent(x, _):
    return f"{x:.1f} %".replace(".", ",")


def charger(path):
    lignes = []
    with open(path, encoding="utf-8") as fh:
        for ligne in fh:
            ligne = ligne.strip()
            if ligne:
                lignes.append(json.loads(ligne))
    return lignes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", required=True)
    ap.add_argument("--out", default="docs/mesures/courbes_clean_nano_ib48.png")
    ap.add_argument("--title", default="Run clean nano_ib48 — MLH 0,02, sélection combinée")
    args = ap.parse_args()

    h = charger(args.history)
    epochs = [r["epoch"] for r in h]
    tr = [r["train"] for r in h]
    if all(r.get("val") is None for r in h):
        raise SystemExit("historique sans validation")
    va = [r["val"] for r in h]

    def serie(section, cle):
        return [s.get(cle) for s in section]

    top1_tr, top1_va = serie(tr, "top1"), serie(va, "top1")
    pol_tr, pol_va = serie(tr, "policy_loss"), serie(va, "policy_loss")
    wdl_tr, wdl_va = serie(tr, "wdl_loss"), serie(va, "wdl_loss")
    acc_tr, acc_va = serie(tr, "wdl_acc"), serie(va, "wdl_acc")
    mlh_tr, mlh_va = serie(tr, "mlh_mae"), serie(va, "mlh_mae")
    loss_tr, loss_va = serie(tr, "loss"), serie(va, "loss")
    lr = [r.get("lr", 0.0) for r in h]

    fig, axes = plt.subplots(2, 4, figsize=(17, 8.5), dpi=160)
    fig.suptitle(args.title, fontsize=13, fontweight="bold", x=0.01, ha="left")

    def style(ax, titre, ylabel, formatter=None):
        ax.set_title(titre, fontsize=10.5, fontweight="bold", loc="left")
        ax.set_xlabel("époque")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.22, ls=":")
        ax.set_xticks(epochs)
        if formatter is not None:
            ax.yaxis.set_major_formatter(FuncFormatter(formatter))

    ax = axes[0][0]
    ax.plot(epochs, top1_tr, "o-", ms=3, color="#8c959f", label="train")
    ax.plot(epochs, top1_va, "o-", ms=4, color="#1a7f37", label="validation")
    style(ax, "Top-1 politique", "top-1", pourcent)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[0][1]
    ax.plot(epochs, pol_tr, "o-", ms=3, color="#8c959f", label="train")
    ax.plot(epochs, pol_va, "o-", ms=4, color="#1f6feb", label="validation")
    style(ax, "Perte politique", "perte")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[0][2]
    ax.plot(epochs, wdl_tr, "o-", ms=3, color="#8c959f", label="train")
    ax.plot(epochs, wdl_va, "o-", ms=4, color="#d1541f", label="validation")
    style(ax, "Perte WDL", "perte")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[0][3]
    ax.plot(epochs, acc_tr, "o-", ms=3, color="#8c959f", label="train")
    ax.plot(epochs, acc_va, "o-", ms=4, color="#bf8700", label="validation")
    style(ax, "Exactitude WDL", "exactitude", pourcent)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1][0]
    if any(v is not None for v in mlh_va):
        ax.plot(epochs, [v if v is not None else float("nan") for v in mlh_tr],
                "o-", ms=3, color="#8c959f", label="train")
        ax.plot(epochs, [v if v is not None else float("nan") for v in mlh_va],
                "o-", ms=4, color="#8250df", label="validation")
        style(ax, "Erreur MLH (demi-coups)", "MAE (plies)")
        ax.legend(frameon=False, fontsize=8)
    else:
        ax.text(0.5, 0.5, "cible MLH absente", ha="center", va="center",
                transform=ax.transAxes, fontsize=9, color="#57606a")
        ax.set_title("Erreur MLH", fontsize=10.5, fontweight="bold", loc="left")
        ax.set_xticks(epochs)

    ax = axes[1][1]
    ax.plot(epochs, lr, "o-", ms=3, color="#0969da")
    style(ax, "Taux d'apprentissage", "lr")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    ax = axes[1][2]
    ax.plot(epochs, loss_tr, "o-", ms=3, color="#8c959f", label="train")
    ax.plot(epochs, loss_va, "o-", ms=4, color="#6e7781", label="validation")
    style(ax, "Perte totale (p + 1,5·wdl + 0,02·mlh)", "perte")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1][3]
    ax.plot([100 * v for v in acc_va], [100 * v for v in top1_va],
            "o-", ms=3, color="#1f6feb", lw=1)
    for e, x, y in zip(epochs, [100 * v for v in acc_va], [100 * v for v in top1_va]):
        if e in (1, epochs[-1]):
            ax.annotate(f"ép. {e}", (x, y), textcoords="offset points",
                        xytext=(5, 4), fontsize=7, color="#57606a")
    style(ax, "Top-1 vs exactitude WDL (validation)", "top-1", pourcent)
    ax.set_xlabel("exactitude WDL")
    ax.xaxis.set_major_formatter(FuncFormatter(pourcent))

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    plt.close(fig)
    print(f"écrit : {args.out}")


if __name__ == "__main__":
    main()
