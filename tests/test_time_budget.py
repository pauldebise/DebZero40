"""Contrôle du temps : le budget doit suivre l'horloge réelle, jamais une horloge en dur.

Le bug corrigé : après un `ponderhit`, le budget était recalculé avec `wtime 60000`
en dur. En bullet, le moteur réfléchissait donc 2,4 s même avec 2 s au compteur, et
perdait à la pendule (17 défaites sur 20 en bullet après le déploiement du 27/11).
"""
import os
import subprocess
import sys
import threading
import time

import chess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.engine.search import Search, TimeBudget  # noqa: E402


def test_allocate_follows_clock():
    """1/25 du temps restant, avec plancher et plafond."""
    b = TimeBudget()
    full = {"wtime": 60000, "btime": 60000, "winc": 0, "binc": 0}
    low = {"wtime": 4000, "btime": 4000, "winc": 0, "binc": 0}
    assert 2.3 <= b.allocate(full, chess.WHITE) <= 2.5
    assert 0.14 <= b.allocate(low, chess.WHITE) <= 0.17
    assert b.allocate(low, chess.BLACK) <= 0.17
    print(f"  60 s -> {b.allocate(full, chess.WHITE):.3f} s ; 4 s -> {b.allocate(low, chess.WHITE):.3f} s")


def test_zero_clock_plays_immediately():
    """Horloge épuisée : un coup tout de suite, pas une seconde de réflexion."""
    b = TimeBudget()
    assert b.allocate({"wtime": 0, "btime": 0}, chess.WHITE) == TimeBudget.EMERGENCY_TIME
    assert b.allocate({"wtime": 0, "btime": 0}, chess.BLACK) == TimeBudget.EMERGENCY_TIME
    print(f"  0 s -> {TimeBudget.EMERGENCY_TIME:.2f} s")


def test_ponderhit_uses_stored_clock():
    """Après ponderhit, le budget vient du `go ponder`, pas d'une horloge en dur."""
    s = Search(None)
    s.board = chess.Board()
    s.budget.is_pondering = True
    s._go_params = {"wtime": 4000, "btime": 4000, "winc": 0, "binc": 0, "ponder": True}
    s.ponderhit()
    assert s.budget.is_pondering is False
    assert s.budget.allocated_time <= 0.2, s.budget.allocated_time
    print(f"  4 s au compteur -> budget {s.budget.allocated_time:.3f} s")


def test_ponderhit_keeps_full_clock():
    """Non-régression : avec 60 s, le budget reste celui d'une partie normale."""
    s = Search(None)
    s.board = chess.Board()
    s.budget.is_pondering = True
    s._go_params = {"wtime": 60000, "btime": 60000, "winc": 0, "binc": 0, "ponder": True}
    s.ponderhit()
    assert 2.2 <= s.budget.allocated_time <= 2.5, s.budget.allocated_time
    print(f"  60 s au compteur -> budget {s.budget.allocated_time:.3f} s")


def test_ponderhit_without_clock_is_safe():
    """`go ponder` sans horloge : budget par défaut, jamais une exception."""
    s = Search(None)
    s.board = chess.Board()
    s.budget.is_pondering = True
    s._go_params = {"ponder": True}
    s.ponderhit()
    assert s.budget.allocated_time > 0
    print(f"  sans horloge -> budget {s.budget.allocated_time:.3f} s")


def _ponderhit_probe(wtime_ms, ponder_s=0.5, timeout=60):
    """Lance le vrai moteur, ponderhit, et renvoie le délai jusqu'au bestmove."""
    p = subprocess.Popen(
        [sys.executable, "-m", "src.engine.uci"],
        cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, bufsize=1, env={**os.environ, "PYTHONPATH": ROOT},
    )
    lines = []

    def reader():
        for line in p.stdout:
            lines.append((time.perf_counter(), line.rstrip()))

    threading.Thread(target=reader, daemon=True).start()

    def wait(pred, limit):
        end = time.perf_counter() + limit
        while time.perf_counter() < end:
            for ts, line in lines:
                if pred(line):
                    return ts, line
            time.sleep(0.005)
        return None, None

    def send(cmd):
        p.stdin.write(cmd + "\n")
        p.stdin.flush()

    try:
        send("uci")
        assert wait(lambda l: l == "uciok", timeout)[0] is not None, "pas de uciok"
        send("isready")
        assert wait(lambda l: l == "readyok", timeout)[0] is not None, "pas de readyok"
        send("position startpos")
        send(f"go ponder wtime {wtime_ms} btime {wtime_ms} winc 0 binc 0")
        time.sleep(ponder_s)
        t0 = time.perf_counter()
        send("ponderhit")
        ts, bm = wait(lambda l: l.startswith("bestmove"), 15)
        assert ts is not None, "pas de bestmove après ponderhit"
        return ts - t0, bm
    finally:
        try:
            send("quit")
            p.wait(5)
        except (subprocess.TimeoutExpired, BrokenPipeError):
            p.kill()


def test_ponderhit_returns_fast_in_bullet():
    """Bout en bout : 4 s au compteur -> réponse en ~0,16 s, pas 2,4 s."""
    dt, bm = _ponderhit_probe(4000)
    assert dt < 0.8, f"réponse en {dt:.2f}s, budget non recalculé ({bm})"
    print(f"  moteur réel, 4 s -> bestmove en {dt:.3f} s ({bm})")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            print(f"\n--- {name}")
            fn()
    print("\nTOUT OK")
