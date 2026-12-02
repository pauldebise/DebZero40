"""Évalue une liste de checkpoints (et éventuellement leur moyenne) sur des shards."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import onnxruntime as ort
import torch

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "bench"))

from soup_nano_v3 import evaluer_modele  # noqa: E402
from src.train.export_onnx import export_onnx  # noqa: E402


def charger(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def moyenne(paths):
    ckpts = [charger(p) for p in paths]
    sds = [c["state_dict"] for c in ckpts]
    avg = {}
    for cle in sds[0]:
        if sds[0][cle].is_floating_point():
            avg[cle] = sum(sd[cle].float() for sd in sds) / len(sds)
        else:
            avg[cle] = sds[-1][cle].clone()
    return {
        "variant": ckpts[0].get("variant", "nano_ib48"),
        "arch": ckpts[0].get("arch", "v3"),
        "planes": ckpts[0].get("planes", 17),
        "state_dict": avg,
        "epoch": f"moyenne de {len(paths)} époques",
        "metrics": {},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", required=True, help="liste séparée par des virgules")
    ap.add_argument("--shards", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-dir", default="runs/clean_sync/onnx")
    ap.add_argument("--soup", default="", help="liste de checkpoints à moyenner")
    ap.add_argument("--soup-name", default="soup")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    shards = sorted(glob.glob(os.path.join(args.shards, "*.npz")))
    if not shards:
        raise SystemExit(f"aucun shard dans {args.shards}")

    modeles = {}
    for chemin in [p.strip() for p in args.checkpoints.split(",") if p.strip()]:
        nom = os.path.splitext(os.path.basename(chemin))[0]
        onnx_path = os.path.join(args.out_dir, nom + ".onnx")
        export_onnx(chemin, onnx_path)
        modeles[nom] = onnx_path

    if args.soup:
        chemins = [p.strip() for p in args.soup.split(",") if p.strip()]
        ckpt = moyenne(chemins)
        ckpt_path = os.path.join(args.out_dir, args.soup_name + ".pt")
        torch.save(ckpt, ckpt_path)
        onnx_path = os.path.join(args.out_dir, args.soup_name + ".onnx")
        export_onnx(ckpt_path, onnx_path)
        modeles[args.soup_name] = onnx_path

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    resultats = {}
    for nom, chemin in modeles.items():
        print(f"\n=== {nom} ===", flush=True)
        sess = ort.InferenceSession(
            chemin, sess_options=so, providers=["CPUExecutionProvider"]
        )
        resultats[nom] = evaluer_modele(sess, shards)

    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump({"resultats": resultats}, fh, ensure_ascii=False, indent=2)

    print("\n=== Récapitulatif ===")
    print(f"{'modèle':<22} {'policy':>8} {'wdl':>8} {'total':>8} "
          f"{'top1':>7} {'wdl_acc':>8} {'brier':>7}")
    for nom, r in resultats.items():
        print(f"{nom:<22} {r['policy_loss']:8.4f} {r['wdl_loss']:8.4f} "
              f"{r['total']:8.4f} {100 * r['top1']:6.2f}% "
              f"{100 * r['wdl_acc']:7.2f}% {r['brier']:7.4f}")


if __name__ == "__main__":
    main()
