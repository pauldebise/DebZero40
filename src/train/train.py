"""Boucle d'entraînement PyTorch pour les shards DebZero.

Exemple :

    python -m src.train.train --shards /chemin/shards --variant nano \\
        --epochs 10 --batch 1024 --lr 3e-3 --amp --out runs/nano --workers 4
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import time
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.model.nets import POLICY_SIZE, VARIANT_SPECS, build_net
from src.train.dataset import (
    ShardBatchSampler,
    ShardDataset,
    collate_shard_batch,
    find_shards,
)


# --------------------------------------------------------------------------- utils
def _autocast(device: torch.device, enabled: bool):
    """Contexte autocast compatible torch 2.x (CPU/CUDA)."""
    if not enabled:
        return contextlib.nullcontext()
    try:
        return torch.amp.autocast(device_type=device.type, dtype=torch.float16)
    except (AttributeError, TypeError):  # anciennes versions
        return torch.cuda.amp.autocast(dtype=torch.float16)


def make_grad_scaler(device: torch.device, enabled: bool):
    """GradScaler compatible torch 2.x ; ``None`` si l'AMP est indisponible."""
    if not enabled:
        return None
    try:
        return torch.amp.GradScaler(device.type, enabled=True)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=True)


def load_checkpoint(path: str, map_location="cpu"):
    """``torch.load`` compatible avec ``weights_only`` récent."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _split_shards(
    shards: list[str], val_shards: int
) -> Tuple[list[str], list[str]]:
    """Sépare train/validation **par fichier**."""
    if val_shards <= 0:
        return shards, []
    if len(shards) > val_shards:
        return shards[:-val_shards], shards[-val_shards:]
    # Pas assez de shards pour isoler une validation : on réutilise les mêmes
    # fichiers. Cela évite de rendre l'entraînement impossible sur un petit jeu.
    return shards, shards[-1:]


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_loader(
    dataset: ShardDataset,
    batch_size: int,
    shuffle: bool,
    workers: int,
    seed: int,
    device: torch.device,
    shard_local: bool = False,
) -> DataLoader:
    """Construit le ``DataLoader`` d'entraînement.

    ``shard_local=True`` regroupe les indices par shard : les shards sont mélangés
    entre eux et les lignes mélangées à l'intérieur de chacun. La mémoire ne garde
    alors qu'un shard (65 Mo) au lieu du jeu de données complet — indispensable dès
    que les shards dépassent la RAM du pod, et le disque lit en séquence.
    """
    generator = torch.Generator()
    generator.manual_seed(seed)
    if shard_local:
        sampler = ShardBatchSampler(
            dataset.shard_lengths, batch_size, shuffle=shuffle, seed=seed
        )
        return DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=max(0, workers),
            collate_fn=collate_shard_batch,
            pin_memory=device.type == "cuda",
            persistent_workers=False,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=max(0, workers),
        collate_fn=collate_shard_batch,
        pin_memory=device.type == "cuda",
        drop_last=False,
        generator=generator,
        persistent_workers=workers > 0,
    )
def compute_losses(
    model: torch.nn.Module,
    x: torch.Tensor,
    mask: torch.Tensor,
    target: torch.Tensor,
    wdl: torch.Tensor,
    wdl_weight: float,
    mlh_weight: float = 0.0,
    mlh_scale: float = 100.0,
    plies_left: Optional[torch.Tensor] = None,
    has_mlh: Optional[torch.Tensor] = None,
) -> Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, Optional[torch.Tensor],
]:
    """Pertes policy (KL cible/probs) + WDL pondérée + MLH auxiliaire.

    Le MLH est la 4e sortie de la tête de valeur (``softplus``). Sa cible est
    ``plies_left`` normalisée par ``mlh_scale`` ; les positions dont le shard n'a
    pas la cible sont exclues via ``has_mlh``. Un réseau à deux sorties (v2) est
    toléré : le terme MLH est alors nul.
    """
    out = model(x, mask)
    policy, value = out[0], out[1]
    mlh = out[2] if len(out) > 2 else None
    policy_loss = -(target * torch.log(policy + 1e-9)).sum(dim=1).mean()
    wdl_loss = -(wdl * torch.log(value + 1e-9)).sum(dim=1).mean()

    if mlh is not None and mlh_weight > 0.0 and plies_left is not None:
        mlh_flat = mlh.reshape(-1).float()
        cible_mlh = (plies_left.float() / mlh_scale).reshape(-1)
        par_position = F.smooth_l1_loss(mlh_flat, cible_mlh, reduction="none")
        if has_mlh is not None:
            poids = has_mlh.float().reshape(-1)
            mlh_loss = (par_position * poids).sum() / poids.sum().clamp_min(1.0)
        else:
            mlh_loss = par_position.mean()
    else:
        mlh_loss = torch.zeros((), device=policy.device, dtype=policy.dtype)

    loss = policy_loss + wdl_weight * wdl_loss + mlh_weight * mlh_loss
    return loss, policy_loss, wdl_loss, mlh_loss, policy, value, mlh


def _new_metrics() -> Dict[str, float]:
    return {
        "loss": 0.0,
        "policy_loss": 0.0,
        "wdl_loss": 0.0,
        "mlh_loss": 0.0,
        "top1": 0.0,
        "wdl_acc": 0.0,
        "mlh_mae": 0.0,
        "mlh_samples": 0.0,
        "samples": 0.0,
        "batches": 0.0,
    }


def _finalize_metrics(metrics: Dict[str, float]) -> Dict[str, Any]:
    n = max(metrics["samples"], 1.0)
    mlh_samples = metrics["mlh_samples"]
    out = {
        "loss": metrics["loss"] / n,
        "policy_loss": metrics["policy_loss"] / n,
        "wdl_loss": metrics["wdl_loss"] / n,
        "mlh_loss": metrics["mlh_loss"] / n,
        "top1": metrics["top1"] / n,
        "wdl_acc": metrics["wdl_acc"] / n,
        "mlh_mae": (
            metrics["mlh_mae"] / mlh_samples if mlh_samples > 0 else None
        ),
        "samples": int(metrics["samples"]),
        "batches": int(metrics["batches"]),
    }
    return out


def train_epoch(
    model: torch.nn.Module,
    loader: Iterable,
    optimizer: torch.optim.Optimizer,
    scaler,
    device: torch.device,
    wdl_weight: float = 1.5,
    mlh_weight: float = 0.0,
    mlh_scale: float = 100.0,
    amp: bool = False,
    max_batches: Optional[int] = None,
    step_scheduler=None,
) -> Dict[str, Any]:
    """Une époque d'entraînement. Retourne les métriques moyennées."""
    model.train()
    metrics = _new_metrics()
    amp = bool(amp and device.type == "cuda")

    for step, (x, mask, target, wdl, plies_left, has_mlh) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        wdl = wdl.to(device, non_blocking=True)
        plies_left = plies_left.to(device, non_blocking=True)
        has_mlh = has_mlh.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, amp):
            loss, p_loss, v_loss, m_loss, policy, value, mlh = compute_losses(
                model, x, mask, target, wdl, wdl_weight,
                mlh_weight=mlh_weight, mlh_scale=mlh_scale,
                plies_left=plies_left, has_mlh=has_mlh,
            )

        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if step_scheduler is not None:
            step_scheduler.step()

        n = int(x.shape[0])
        metrics["loss"] += float(loss.detach()) * n
        metrics["policy_loss"] += float(p_loss.detach()) * n
        metrics["wdl_loss"] += float(v_loss.detach()) * n
        metrics["mlh_loss"] += float(m_loss.detach()) * n
        metrics["top1"] += float(
            (policy.detach().argmax(dim=1) == target.argmax(dim=1)).sum()
        )
        metrics["wdl_acc"] += float(
            (value.detach().argmax(dim=1) == wdl.argmax(dim=1)).sum()
        )
        if mlh is not None:
            valides = has_mlh > 0
            if bool(valides.any()):
                erreur = (
                    mlh.detach().reshape(-1)[valides] * mlh_scale
                    - plies_left[valides]
                ).abs()
                metrics["mlh_mae"] += float(erreur.sum())
                metrics["mlh_samples"] += int(valides.sum())
        metrics["samples"] += n
        metrics["batches"] += 1

    return _finalize_metrics(metrics)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: Iterable,
    device: torch.device,
    wdl_weight: float = 1.5,
    mlh_weight: float = 0.0,
    mlh_scale: float = 100.0,
    amp: bool = False,
    max_batches: Optional[int] = None,
) -> Dict[str, Any]:
    """Évaluation sans gradient."""
    model.eval()
    metrics = _new_metrics()
    amp = bool(amp and device.type == "cuda")

    for step, (x, mask, target, wdl, plies_left, has_mlh) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        wdl = wdl.to(device, non_blocking=True)
        plies_left = plies_left.to(device, non_blocking=True)
        has_mlh = has_mlh.to(device, non_blocking=True)

        with _autocast(device, amp):
            loss, p_loss, v_loss, m_loss, policy, value, mlh = compute_losses(
                model, x, mask, target, wdl, wdl_weight,
                mlh_weight=mlh_weight, mlh_scale=mlh_scale,
                plies_left=plies_left, has_mlh=has_mlh,
            )

        n = int(x.shape[0])
        metrics["loss"] += float(loss) * n
        metrics["policy_loss"] += float(p_loss) * n
        metrics["wdl_loss"] += float(v_loss) * n
        metrics["mlh_loss"] += float(m_loss) * n
        metrics["top1"] += float(
            (policy.argmax(dim=1) == target.argmax(dim=1)).sum()
        )
        metrics["wdl_acc"] += float(
            (value.argmax(dim=1) == wdl.argmax(dim=1)).sum()
        )
        if mlh is not None:
            valides = has_mlh > 0
            if bool(valides.any()):
                erreur = (
                    mlh.reshape(-1)[valides] * mlh_scale - plies_left[valides]
                ).abs()
                metrics["mlh_mae"] += float(erreur.sum())
                metrics["mlh_samples"] += int(valides.sum())
        metrics["samples"] += n
        metrics["batches"] += 1

    return _finalize_metrics(metrics)


# --------------------------------------------------------------------------- CLI
def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entraînement PyTorch DebZero sur des shards .npz"
    )
    parser.add_argument("--shards", required=True, help="répertoire (ou fichier) des shards .npz")
    parser.add_argument(
        "--arch", default="v2", choices=("v2", "v3"),
        help="famille d'architecture : v2 = CNN classique, v3 = gamme à budget d'opérations",
    )
    parser.add_argument(
        "--variant", default="base",
        help="taille du réseau (v2 : nano/small/base/large ; v3 : voir arch_v3.PRESETS)",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument(
        "--no-decay-bias-bn",
        action="store_true",
        help="exclut les paramètres 1D (biais, BatchNorm) du weight decay AdamW",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=float,
        default=0.0,
        help="durée du warmup linéaire en époques (si > 0, active un cosine par pas)",
    )
    parser.add_argument("--amp", action="store_true", help="précision mixte (CUDA uniquement)")
    parser.add_argument("--out", default=os.path.join("runs", "base"), help="répertoire de sortie")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--wdl-weight", type=float, default=1.5)
    parser.add_argument(
        "--mlh-weight",
        type=float,
        default=0.0,
        help="poids de la perte MLH auxiliaire (0 = désactivée ; 0,02 conseillé)",
    )
    parser.add_argument(
        "--mlh-scale",
        type=float,
        default=100.0,
        help="diviseur de la cible plies_left (le réseau sort des plies / mlh_scale)",
    )
    parser.add_argument("--val-shards", type=int, default=1, help="nombre de shards de validation")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "cuda"], help="périphérique"
    )
    parser.add_argument("--resume", default=None, help="checkpoint last.pt à reprendre")
    parser.add_argument(
        "--smoke", action="store_true", help="20 lots seulement, pour valider la mécanique"
    )
    parser.add_argument(
        "--select-metric",
        default="loss",
        choices=("loss", "policy", "top1", "wdl", "combined"),
        help=(
            "critère de sélection du meilleur modèle : loss totale (politique + valeur), "
            "policy seule (utile quand la tête de valeur oscille), top-1, wdl (perte WDL) "
            "ou combined = top-1 + poids × exactitude WDL"
        ),
    )
    parser.add_argument(
        "--combined-wdl-weight",
        type=float,
        default=0.25,
        help="poids de l'exactitude WDL dans le score combined (défaut 0,25)",
    )
    parser.add_argument(
        "--save-every-epoch",
        action="store_true",
        help="écrit epoch_XX.pt à chaque époque (pour un model soup / SWA)",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="arrêt anticipé si la validation ne s'améliore plus pendant N époques (0 = jamais)",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=1e-4,
        help="amélioration minimale de la validation pour compter comme un progrès",
    )
    parser.add_argument(
        "--history",
        default="",
        help="fichier JSONL d'historique (défaut : <out>/history.jsonl)",
    )
    parser.add_argument(
        "--shard-local",
        action="store_true",
        help="lecture groupée par shard : mémoire bornée, disque séquentiel (gros jeux de données)",
    )
    return parser.parse_args(argv)


def _describe(m: Dict[str, Any]) -> str:
    mlh_txt = ""
    if m.get("mlh_mae") is not None:
        mlh_txt = f" mlh {m['mlh_mae']:.1f}"
    return (
        f"loss {m['loss']:.4f} (p {m['policy_loss']:.4f}, v {m['wdl_loss']:.4f}) "
        f"top1 {m['top1']:.4f} wdl {m['wdl_acc']:.4f}{mlh_txt}"
    )


def main(argv=None) -> int:
    args = parse_args(argv)
    _seed_everything(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    amp = bool(args.amp and device.type == "cuda")

    shards = find_shards(args.shards)
    train_shards, val_shards = _split_shards(shards, args.val_shards)
    print(
        f"shards: {len(shards)} (train {len(train_shards)}, val {len(val_shards)}) | "
        f"variante {args.variant} | device {device} | amp {amp}",
        flush=True,
    )

    train_dataset = ShardDataset(
        train_shards, planes=17, max_cached_shards=2 if args.shard_local else None
    )
    train_loader = build_loader(
        train_dataset, args.batch, shuffle=True, workers=args.workers,
        seed=args.seed, device=device, shard_local=args.shard_local,
    )

    val_loader = None
    if val_shards:
        val_dataset = ShardDataset(
            val_shards, planes=17, shuffle=False, max_cached_shards=1
        )
        val_loader = build_loader(
            val_dataset, args.batch, shuffle=False, workers=args.workers,
            seed=args.seed + 1, device=device,
        )

    if args.arch == "v3":
        from src.model.arch_v3 import PRESETS, build_v3

        if args.variant not in PRESETS:
            raise SystemExit(
                f"variante v3 inconnue : {args.variant!r} (connues : {sorted(PRESETS)})"
            )
        model = build_v3(args.variant).to(device)
    else:
        if args.variant not in VARIANT_SPECS:
            raise SystemExit(
                f"variante v2 inconnue : {args.variant!r} (connues : {sorted(VARIANT_SPECS)})"
            )
        model = build_net(args.variant, planes=17).to(device)
    if args.no_decay_bias_bn:
        decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
        no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
        param_groups = [
            {"params": decay, "weight_decay": args.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
    else:
        param_groups = model.parameters()
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)

    use_step_scheduler = args.warmup_epochs > 0.0
    if use_step_scheduler:
        steps_per_epoch = max(1, len(train_loader))
        total_steps = max(1, int(args.epochs * steps_per_epoch))
        warmup_steps = max(1, int(args.warmup_epochs * steps_per_epoch))
        min_ratio = 0.01

        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return 0.05 + 0.95 * (step / warmup_steps)
            progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
            return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.epochs)
        )
    scaler = make_grad_scaler(device, amp)

    start_epoch = 0
    best_val = math.inf
    best_policy = math.inf
    best_wdl = math.inf
    best_combined = math.inf
    if args.resume:
        ckpt = load_checkpoint(args.resume, map_location=device)
        state = ckpt.get("state_dict", ckpt)
        model.load_state_dict(state)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt.get("epoch", 0))
        best_val = float(ckpt.get("best_val", ckpt.get("val_loss", math.inf)))
        print(
            f"repris depuis {args.resume} (époque {start_epoch}, best {best_val:.4f})",
            flush=True,
        )

    os.makedirs(args.out, exist_ok=True)
    history_path = args.history or os.path.join(args.out, "history.jsonl")
    if not args.resume and os.path.exists(history_path):
        os.remove(history_path)
    bad_epochs = 0
    max_batches = 20 if args.smoke else None
    n_params = sum(p.numel() for p in model.parameters())
    print(f"paramètres: {n_params:,}", flush=True)

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        train_metrics = train_epoch(
            model, train_loader, optimizer, scaler, device,
            wdl_weight=args.wdl_weight, mlh_weight=args.mlh_weight,
            mlh_scale=args.mlh_scale, amp=amp, max_batches=max_batches,
            step_scheduler=scheduler if use_step_scheduler else None,
        )

        if val_loader is not None:
            val_metrics = evaluate(
                model, val_loader, device, wdl_weight=args.wdl_weight,
                mlh_weight=args.mlh_weight, mlh_scale=args.mlh_scale,
                amp=amp, max_batches=max_batches,
            )
            if args.select_metric == "policy":
                selection_loss = val_metrics["policy_loss"]
            elif args.select_metric == "top1":
                selection_loss = -val_metrics["top1"]
            elif args.select_metric == "wdl":
                selection_loss = val_metrics["wdl_loss"]
            elif args.select_metric == "combined":
                selection_loss = -(
                    val_metrics["top1"]
                    + args.combined_wdl_weight * val_metrics["wdl_acc"]
                )
            else:
                selection_loss = val_metrics["loss"]
            val_txt = f" | val {_describe(val_metrics)}"
        else:
            val_metrics = None
            selection_loss = train_metrics["loss"]
            val_txt = ""

        if not use_step_scheduler:
            scheduler.step()
        lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0
        print(
            f"époque {epoch + 1:>3}/{args.epochs} | train {_describe(train_metrics)}"
            f"{val_txt} | lr {lr:.2e} | {elapsed:.1f}s",
            flush=True,
        )

        checkpoint = {
            "variant": args.variant,
            "arch": args.arch,
            "planes": 17,
            "state_dict": model.state_dict(),
            "epoch": epoch + 1,
            "val_loss": selection_loss,
            "best_val": min(best_val, selection_loss),
            "select_metric": args.select_metric,
            "combined_wdl_weight": args.combined_wdl_weight,
            "metrics": {"train": train_metrics, "val": val_metrics},
        }

        # Historique exploitable (courbes) : une ligne JSON par époque.
        with open(history_path, "a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "epoch": epoch + 1,
                        "lr": lr,
                        "elapsed_s": round(elapsed, 1),
                        "train": train_metrics,
                        "val": val_metrics,
                    }
                )
                + "\n"
            )

        if selection_loss < best_val - args.min_delta:
            improved = True
        else:
            improved = False

        if improved:
            bad_epochs = 0
        elif args.patience:
            bad_epochs += 1
            print(
                f"  -> pas d'amélioration ({bad_epochs}/{args.patience})", flush=True
            )

        if selection_loss < best_val:
            best_val = selection_loss
            checkpoint["best_val"] = best_val
            torch.save(checkpoint, os.path.join(args.out, "best.pt"))
            print(f"  -> nouveau best.pt (val loss {best_val:.4f})", flush=True)

        if args.save_every_epoch:
            torch.save(
                checkpoint, os.path.join(args.out, f"epoch_{epoch + 1:02d}.pt")
            )

        # Checkpoints annexes : politique seule, valeur seule et score combiné.
        # Ils permettent de choisir après coup sur une validation externe, sans
        # confier la sélection à la perte totale dominée par le WDL.
        if val_metrics is not None:
            policy_score = float(val_metrics["policy_loss"])
            wdl_score = float(val_metrics["wdl_loss"])
            combined_score = -(
                float(val_metrics["top1"])
                + args.combined_wdl_weight * float(val_metrics["wdl_acc"])
            )
            if policy_score < best_policy:
                best_policy = policy_score
                extra = dict(checkpoint)
                extra["best_val"] = policy_score
                extra["selection"] = "policy"
                torch.save(extra, os.path.join(args.out, "best_policy.pt"))
            if wdl_score < best_wdl:
                best_wdl = wdl_score
                extra = dict(checkpoint)
                extra["best_val"] = wdl_score
                extra["selection"] = "wdl"
                torch.save(extra, os.path.join(args.out, "best_wdl.pt"))
            if combined_score < best_combined:
                best_combined = combined_score
                extra = dict(checkpoint)
                extra["best_val"] = combined_score
                extra["selection"] = "combined"
                torch.save(extra, os.path.join(args.out, "best_combined.pt"))

        # ``last.pt`` doit permettre de reprendre : on y ajoute l'optimiseur,
        # le scheduler et l'époque.
        last = dict(checkpoint)
        last["best_val"] = best_val
        last["optimizer"] = optimizer.state_dict()
        last["scheduler"] = scheduler.state_dict()
        last["args"] = vars(args)
        torch.save(last, os.path.join(args.out, "last.pt"))

        if args.patience and bad_epochs >= args.patience:
            print(
                f"arrêt anticipé : validation sans progrès depuis {bad_epochs} époques "
                f"(meilleure perte {best_val:.4f})",
                flush=True,
            )
            break

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
