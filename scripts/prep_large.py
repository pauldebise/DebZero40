#!/usr/bin/env python3
"""Prépare les shards du palier large : télécharge les tars LC0 et les convertit en .npz.

Le téléchargement et la conversion se recouvrent : dès qu'un tar est complet, sa conversion
démarre pendant que les autres continuent de descendre. Chaque tar est converti dans son propre
dossier temporaire, puis ses shards sont renommés avec le nom du tar (les noms `shard_00000.npz`
se répéteraient sinon) et déplacés dans `--out/<split>/`. Le tar est supprimé après conversion,
sauf `--keep-tars`.

Exemple, sur le pod :

    python scripts/prep_large.py --tars-file scripts/large_tars.txt --out /workspace/shards

Le fichier de tars contient une ligne par tar, « split nom.tar » avec split ∈ train, sel, val, externe.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE_URL = "https://storage.lczero.org/files/training_data/test80"
REPO = Path(__file__).resolve().parent.parent
SPLITS = ("train", "sel", "val", "externe")

_lock = threading.Lock()
_state = {"done": 0, "failed": 0, "positions": {s: 0 for s in SPLITS}, "shards": {s: 0 for s in SPLITS}}
_slots: dict[str, threading.Semaphore] = {}


def log(message: str) -> None:
    with _lock:
        print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def read_plan(path: Path) -> list[tuple[str, str]]:
    entries = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2 or parts[0] not in SPLITS:
            raise ValueError(f"ligne invalide : {raw!r} (attendu « train|sel|val nom.tar »)")
        entries.append((parts[0], parts[1]))
    if not entries:
        raise ValueError(f"{path} est vide")
    return entries


def shard_positions(path: Path) -> int:
    import numpy as np

    with np.load(path) as data:
        return int(data["planes"].shape[0])


def remote_size(url: str) -> int | None:
    out = subprocess.run(["curl", "-sIL", "--http1.1", url], capture_output=True, text=True)
    for line in out.stdout.splitlines():
        if line.lower().startswith("content-length:"):
            return int(line.split(":", 1)[1].strip())
    return None


def download(url: str, target: Path, retries: int = 4) -> None:
    part = target.with_suffix(target.suffix + ".part")
    expected = remote_size(url)
    for attempt in range(1, retries + 1):
        if expected and part.exists() and part.stat().st_size == expected:
            part.rename(target)
            return
        # HTTP/2 abandonne des flux sur ce serveur (code 92) et il renvoie des 5xx quand on
        # ouvre trop de connexions d'un coup : HTTP/1.1, quatre flux, et des reprises.
        # Il coupe aussi le débit au milieu d'un tar (figé à 1,1 Go) : -C - reprend le
        # fichier partiel et --speed-limit déclenche la reprise d'un transfert figé.
        code = subprocess.call([
            "curl", "-sfL", "--http1.1", "-C", "-",
            "--speed-limit", "50000", "--speed-time", "60",
            "--retry", "10", "--retry-delay", "10", "--retry-max-time", "3600",
            "--max-time", "7200", "-o", str(part), url,
        ])
        if code == 0 and part.exists() and part.stat().st_size > 0:
            part.rename(target)
            return
        log(f"téléchargement interrompu ({code}), tentative {attempt}/{retries} : {target.name}")
        time.sleep(10 * attempt)
    raise RuntimeError(f"téléchargement impossible : {url}")


def convert(tar: Path, split: str, out_root: Path, shard_size: int, max_positions: int) -> None:
    tmp = out_root / "_tmp" / tar.stem
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    cmd = [
        sys.executable, str(REPO / "tools" / "lc0_to_shards.py"),
        "--tar", str(tar), "--out", str(tmp), "--shard-size", str(shard_size),
    ]
    if max_positions:
        cmd += ["--max-positions", str(max_positions)]
    env = dict(os.environ, PYTHONPATH=str(REPO))
    code = subprocess.call(cmd, cwd=str(REPO), env=env)
    if code != 0:
        raise RuntimeError(f"conversion échouée ({code}) : {tar.name}")

    target = out_root / split
    target.mkdir(parents=True, exist_ok=True)
    positions = 0
    shards = sorted(tmp.glob("*.npz"))
    for shard in shards:
        positions += shard_positions(shard)
        shard.rename(target / f"{tar.stem}_{shard.name}")
    shutil.rmtree(tmp)
    with _lock:
        _state["positions"][split] += positions
        _state["shards"][split] += len(shards)
    log(f"{tar.name} → {split} : {len(shards)} shards, {positions:,} positions".replace(",", " "))


def process(entry: tuple[str, str], args: argparse.Namespace) -> bool:
    split, name = entry
    tar = Path(args.tars_dir) / name
    marker = Path(args.out) / f".{Path(name).stem}.done"
    if marker.exists():
        log(f"{name} déjà converti, ignoré")
        return True
    try:
        if not tar.exists() or tar.stat().st_size == 0:
            log(f"téléchargement de {name}")
            with _slots["download"]:
                download(f"{args.base_url}/{name}", tar)
        with _slots["convert"]:
            convert(tar, split, Path(args.out), args.shard_size, args.max_positions)
        if not args.keep_tars:
            tar.unlink()
        marker.write_text("ok\n", encoding="utf-8")
        with _lock:
            _state["done"] += 1
        return True
    except Exception as exc:  # noqa: BLE001 - on continue les autres tars
        log(f"ÉCHEC {name} : {exc}")
        with _lock:
            _state["failed"] += 1
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tars-file", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("/workspace/shards"))
    ap.add_argument("--tars-dir", type=Path, default=Path("/workspace/tars"))
    ap.add_argument("--base-url", default=BASE_URL)
    ap.add_argument("--downloads", type=int, default=4, help="téléchargements simultanés")
    ap.add_argument("--conversions", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--shard-size", type=int, default=100_000)
    ap.add_argument("--max-positions", type=int, default=0, help="par tar, 0 = tout")
    ap.add_argument("--keep-tars", action="store_true")
    args = ap.parse_args()

    entries = read_plan(args.tars_file)
    args.out.mkdir(parents=True, exist_ok=True)
    args.tars_dir.mkdir(parents=True, exist_ok=True)
    total = len(entries)
    log(f"{total} tars à préparer → {args.out} "
        f"({args.downloads} téléchargements, {args.conversions} conversions)")

    _slots["download"] = threading.Semaphore(max(1, args.downloads))
    _slots["convert"] = threading.Semaphore(max(1, args.conversions))
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.downloads + args.conversions) as pool:
        results = list(pool.map(lambda e: process(e, args), entries))
    elapsed = time.time() - started

    # Répertoire d'entraînement : train + sel, ces derniers triant en dernier (noms de tars
    # postérieurs) pour que `--val-shards` les prenne comme jeu de sélection. Le jeu `val` reste
    # à part : il ne sert qu'à l'évaluation finale, jamais au choix du checkpoint.
    fit = args.out / "fit"
    if fit.exists():
        shutil.rmtree(fit)
    fit.mkdir()
    for split in ("train", "sel"):
        for shard in sorted((args.out / split).glob("*.npz")):
            (fit / shard.name).symlink_to(shard.resolve())

    # Compté sur le disque, pas en mémoire : une reprise après interruption doit donner le
    # même manifeste qu'un run complet.
    counts = {}
    for split in SPLITS:
        shards = sorted((args.out / split).glob("*.npz"))
        counts[split] = {
            "shards": len(shards),
            "positions": sum(shard_positions(s) for s in shards),
        }

    manifest = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "tars": total,
        "elapsed_s": round(elapsed, 1),
        "splits": counts,
        "fit": {"dir": str(fit), "val_shards": counts["sel"]["shards"]},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    log(f"terminé en {elapsed / 60:.0f} min : {_state['done']}/{total} tars, "
        f"{_state['failed']} échec(s)")
    for split in SPLITS:
        log(f"  {split:5s} {counts[split]['shards']:3d} shards, "
            f"{counts[split]['positions']:,} positions".replace(",", " "))
    log(f"  entraînement : {args.out / 'fit'} (--val-shards {counts['sel']['shards']})")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
