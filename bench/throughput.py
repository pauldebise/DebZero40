"""Mesure le débit réel d'entraînement (positions/s) sur un pod donné."""
import argparse
import time

import torch

from src.model.arch_v3 import build_v3
from src.train.dataset import ShardDataset, find_shards
from src.train.train import build_loader, make_grad_scaler, train_epoch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default="/workspace/shards/clean")
    ap.add_argument("--variant", default="small_res8_64")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--batches", type=int, default=60)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shards = find_shards(args.shards)
    ds = ShardDataset(shards[:-5], planes=17, max_cached_shards=2)
    loader = build_loader(ds, args.batch, shuffle=True, workers=args.workers,
                          seed=42, device=device, shard_local=True)
    model = build_v3(args.variant).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    scaler = make_grad_scaler(device, True)

    # échauffement (cuDNN autotune, cache disque)
    train_epoch(model, loader, opt, scaler, device, wdl_weight=1.0, amp=True, max_batches=5)

    t0 = time.time()
    m = train_epoch(model, loader, opt, scaler, device, wdl_weight=1.0, amp=True,
                    max_batches=args.batches)
    dt = time.time() - t0
    pos = args.batches * args.batch
    print(f"{args.variant}: {pos} positions en {dt:.1f} s -> {pos/dt:,.0f} pos/s")
    print(f"320 M passages -> {320e6/(pos/dt)/3600:.2f} h")
    print(f"640 M passages -> {640e6/(pos/dt)/3600:.2f} h")


if __name__ == "__main__":
    main()
