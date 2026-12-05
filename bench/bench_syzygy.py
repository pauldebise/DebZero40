"""Benchmark d'intégration des tables Syzygy 3-4-5 (cold vs warm et MCTS).

Usage: ./py bench/bench_syzygy.py [--syzygy CHEMIN]
"""
from __future__ import annotations

import argparse
import os
import sys
from time import perf_counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess
import numpy as np

from src.engine.mcts_core import MCTS
from src.engine.syzygy import SyzygyProbe


POSITIONS_345 = [
    ("KQvK", "7k/8/5K2/8/8/8/8/6Q1 w - - 0 1"),
    ("KRvK", "7k/8/5K2/8/8/8/8/6R1 w - - 0 1"),
    ("KPvK", "8/8/8/4k3/8/4P3/4K3/8 w - - 0 1"),
    ("KQvKR", "7k/8/8/3Q4/8/8/1r6/K7 w - - 0 1"),
    ("KBBvK", "8/8/8/8/8/3B4/2B5/K6k w - - 0 1"),
    ("KQPvKR", "8/2P5/8/8/8/4K3/1Q6/4k2r w - - 0 1"),
    ("KBNvK", "8/2K5/4B3/3N4/8/8/4k3/8 b - - 0 1"),
    ("KBBvKN", "8/8/8/8/8/3B4/2B5/K2n3k w - - 0 1"),
    ("KRPvKR", "8/5k2/8/5P2/5K2/8/4R3/7r w - - 0 1"),
    ("KQRvKN", "8/8/8/Q7/8/3k4/1K6/4R2n w - - 0 1"),
]

ROOT_POSITIONS = [
    ("KQPvKR", "8/2P5/8/8/8/4K3/1Q6/4k2r w - - 0 1"),
    ("KQvKR", "7k/8/8/3Q4/8/8/1r6/K7 w - - 0 1"),
    ("KQRvKN", "8/8/8/Q7/8/3k4/1K6/4R2n w - - 0 1"),
]

MCTS_FEN_6P = "6k1/5p2/8/8/8/8/5P2/3Q1RK1 w - - 0 1"


def fmt(val: float, decimals: int = 2) -> str:
    return f"{val:.{decimals}f}".replace(".", ",")


def bench_probes(syzygy_path: str, warm_calls: int = 1000) -> None:
    boards = [(name, chess.Board(fen)) for name, fen in POSITIONS_345]

    probe = SyzygyProbe(syzygy_path)
    try:
        print(f"Tables : {probe.describe()} ({probe.path})")

        # Cold WDL (1 appel par position)
        t0 = perf_counter()
        for _, b in boards:
            probe.probe_wdl(b)
        cold_wdl_ms = (perf_counter() - t0) * 1000.0 / len(boards)

        # Cold DTZ (1 appel par position)
        t0 = perf_counter()
        for _, b in boards:
            probe.probe_dtz(b)
        cold_dtz_ms = (perf_counter() - t0) * 1000.0 / len(boards)

        # Cache vidé entre cold et warm, puis warm_calls appels warm
        probe._wdl_cache.clear()
        probe._dtz_cache.clear()
        for _, b in boards:
            probe.probe_wdl(b)
            probe.probe_dtz(b)

        t0 = perf_counter()
        for i in range(warm_calls):
            probe.probe_wdl(boards[i % len(boards)][1])
        warm_wdl_us = (perf_counter() - t0) * 1_000_000.0 / warm_calls

        t0 = perf_counter()
        for i in range(warm_calls):
            probe.probe_dtz(boards[i % len(boards)][1])
        warm_dtz_us = (perf_counter() - t0) * 1_000_000.0 / warm_calls

        print("\n=== Sondage unitaire (10 positions 3-4-5) ===")
        print(f"probe_wdl : cold {fmt(cold_wdl_ms)} ms/pos | warm ({warm_calls} appels) {fmt(warm_wdl_us)} µs/appel")
        print(f"probe_dtz : cold {fmt(cold_dtz_ms)} ms/pos | warm ({warm_calls} appels) {fmt(warm_dtz_us)} µs/appel")
    finally:
        probe.close()


def bench_best_move(syzygy_path: str, warm_iters: int = 20) -> None:
    print("\n=== Coût best_move à la racine ===")
    for label, fen in ROOT_POSITIONS:
        board = chess.Board(fen)
        cold_probe = SyzygyProbe(syzygy_path)
        try:
            t0 = perf_counter()
            mv = cold_probe.best_move(board)
            cold_ms = (perf_counter() - t0) * 1000.0

            # Warm (cache rempli par l'appel cold)
            t0 = perf_counter()
            for _ in range(warm_iters):
                cold_probe.best_move(board)
            warm_ms = (perf_counter() - t0) * 1000.0 / warm_iters

            mv_str = mv.uci() if mv else "None"
            print(
                f"{label:10s} ({board.legal_moves.count():2d} coups) : "
                f"coup={mv_str} | cold {fmt(cold_ms)} ms | warm {fmt(warm_ms)} ms"
            )
        finally:
            cold_probe.close()


def _make_dummy_eval():
    def evaluate(board: chess.Board):
        legal = list(board.legal_moves)
        weights = {m: (10.0 if board.is_capture(m) else 1.0) for m in legal}
        total = sum(weights.values())
        pol = {m: w / total for m, w in weights.items()}
        return pol, np.array([0.4, 0.2, 0.4], dtype=np.float64)

    return evaluate


def bench_mcts(syzygy_path: str, max_nodes: int = 200) -> None:
    board = chess.Board(MCTS_FEN_6P)
    eval_fn = _make_dummy_eval()

    # Sans Syzygy
    mcts_off = MCTS(eval_fn, dirichlet_epsilon=0.0, terminal_probe=None)
    t0 = perf_counter()
    mcts_off.run(board, max_nodes=max_nodes, should_stop=lambda: False)
    dt_off = perf_counter() - t0
    nps_off = mcts_off.nodes_visited / max(dt_off, 1e-9)

    # Avec Syzygy
    probe = SyzygyProbe(syzygy_path)
    try:
        tb_hits = 0

        def term_probe(b: chess.Board):
            nonlocal tb_hits
            val = probe.value(b)
            if val is not None:
                tb_hits += 1
            return val

        def run_tb() -> tuple[MCTS, float]:
            mcts = MCTS(eval_fn, dirichlet_epsilon=0.0, terminal_probe=term_probe)
            t0 = perf_counter()
            mcts.run(board, max_nodes=max_nodes, should_stop=lambda: False)
            return mcts, perf_counter() - t0

        # Premier passage : les tables sont chargées à la demande (mmap froid).
        mcts_cold, dt_cold = run_tb()
        # Second passage : mêmes positions, cache et mmap chauds.
        mcts_warm, dt_warm = run_tb()

        print(f"\n=== MCTS {max_nodes} nœuds (position 6 pièces, évaluateur factice) ===")
        print(f"Sans Syzygy      : {fmt(dt_off * 1000.0)} ms | {fmt(nps_off, 1)} nps")
        print(
            f"Avec Syzygy froid: {fmt(dt_cold * 1000.0)} ms | "
            f"{fmt(mcts_cold.nodes_visited / max(dt_cold, 1e-9), 1)} nps"
        )
        print(
            f"Avec Syzygy chaud: {fmt(dt_warm * 1000.0)} ms | "
            f"{fmt(mcts_warm.nodes_visited / max(dt_warm, 1e-9), 1)} nps | "
            f"probes={probe.probes} | tb_hits={tb_hits}"
        )
    finally:
        probe.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Syzygy 3-4-5 DebZero40")
    parser.add_argument(
        "--syzygy",
        default=os.environ.get("DEBZERO_SYZYGY_PATH"),
        help="Dossier des tables Syzygy (défaut : DEBZERO_SYZYGY_PATH)",
    )
    args = parser.parse_args()

    if not args.syzygy or not os.path.isdir(args.syzygy):
        print(f"Erreur : dossier Syzygy introuvable ({args.syzygy!r})", file=sys.stderr)
        return 1

    cwd = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(cwd)

    bench_probes(args.syzygy)
    bench_best_move(args.syzygy)
    bench_mcts(args.syzygy)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
