"""Tests unitaires et d'intégration pour les tables Syzygy 3-4-5."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import chess
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.engine.mcts_core import MCTS  # noqa: E402
from src.engine.search import Search  # noqa: E402
from src.engine.syzygy import Draw, Loss, SyzygyProbe, Win, wdl_from_dtz  # noqa: E402
from src.engine.uci import parse_go_params  # noqa: E402

SYZYGY_DIR = "/home/hermes/syzygy"
HAS_SYZYGY = os.path.isdir(SYZYGY_DIR) and any(
    f.endswith(".rtbw") for f in os.listdir(SYZYGY_DIR)
)
skip_no_syzygy = pytest.mark.skipif(
    not HAS_SYZYGY, reason=f"Tables Syzygy absentes dans {SYZYGY_DIR}"
)


@pytest.fixture
def probe():
    if not HAS_SYZYGY:
        pytest.skip(f"Tables Syzygy absentes dans {SYZYGY_DIR}")
    p = SyzygyProbe(SYZYGY_DIR)
    yield p
    p.close()


# ------------------------------------------------------------------ sondages
@skip_no_syzygy
def test_known_positions_wdl_dtz_value(probe: SyzygyProbe):
    # KQPvKR : gain net
    b_win = chess.Board("8/2P5/8/8/8/4K3/1Q6/4k2r w - - 0 1")
    assert probe.probe_wdl(b_win) == 2
    assert probe.probe_dtz(b_win) == 1
    assert np.array_equal(probe.value(b_win), Win)

    # KBNvK : défaite nette
    b_loss = chess.Board("8/2K5/4B3/3N4/8/8/4k3/8 b - - 0 1")
    assert probe.probe_wdl(b_loss) == -2
    assert probe.probe_dtz(b_loss) == -53
    assert np.array_equal(probe.value(b_loss), Loss)

    # KBBvKN : nulle théorique
    b_draw = chess.Board("8/8/8/8/8/3B4/2B5/K2n3k w - - 0 1")
    assert probe.probe_wdl(b_draw) == 0
    assert probe.probe_dtz(b_draw) == 0
    assert np.array_equal(probe.value(b_draw), Draw)


@skip_no_syzygy
def test_fifty_move_rule_and_cursed_blessed(probe: SyzygyProbe):
    # Victoire maudite (dtz 107 > 100) -> Draw
    b_cursed = chess.Board("3n4/6B1/8/3k4/8/1K5B/8/8 w - - 0 1")
    assert probe.probe_wdl(b_cursed) == 1
    assert probe.probe_dtz(b_cursed) == 107
    assert np.array_equal(probe.value(b_cursed), Draw)

    # Défaite bénie (dtz -108 < -100) -> Draw
    b_blessed = chess.Board("B7/8/8/8/7K/8/1B2k3/6n1 b - - 0 1")
    assert probe.probe_wdl(b_blessed) == -1
    assert probe.probe_dtz(b_blessed) == -108
    assert np.array_equal(probe.value(b_blessed), Draw)

    # KBNvK avec halfmove_clock=60 : 60 + 53 = 113 >= 100 -> Draw
    b_clock = chess.Board("8/2K5/4B3/3N4/8/8/4k3/8 b - - 60 1")
    assert probe.probe_dtz(b_clock) == -53
    assert np.array_equal(probe.value(b_clock), Draw)


def test_wdl_from_dtz_boundary_100():
    # Prudence sur l'arrondi ±1 ply : somme == 100 traitée comme nulle
    assert wdl_from_dtz(100, 0) == 0
    assert wdl_from_dtz(-100, 0) == 0
    assert wdl_from_dtz(50, 50) == 0
    assert wdl_from_dtz(-53, 47) == 0
    assert wdl_from_dtz(50, 49) == 2
    assert wdl_from_dtz(-53, 46) == -2


@skip_no_syzygy
def test_en_passant_and_castling(probe: SyzygyProbe):
    # En passant légale : gagnant ; sans ep : nulle
    b_ep = chess.Board("7k/8/8/3pP3/8/8/8/K7 w - d6 0 1")
    assert probe.probe_wdl(b_ep) == 2
    assert probe.probe_dtz(b_ep) == 1

    b_no_ep = chess.Board("7k/8/8/3pP3/8/8/8/K7 w - - 0 1")
    assert probe.probe_wdl(b_no_ep) == 0

    # Droits de roque : non couvert par Syzygy
    b_castle = chess.Board("4k3/8/8/8/8/8/8/4K2R w K - 0 1")
    assert probe.probe_wdl(b_castle) is None
    assert probe.probe_dtz(b_castle) is None
    assert probe.best_move(b_castle) is None


@skip_no_syzygy
def test_describe_counts_files(probe: SyzygyProbe):
    desc = probe.describe()
    assert "145 tables WDL" in desc
    assert "145 tables DTZ" in desc
    assert "5 pièces" in desc


@skip_no_syzygy
def test_best_move_kqp_kr(probe: SyzygyProbe):
    board = chess.Board("8/2P5/8/8/8/4K3/1Q6/4k2r w - - 0 1")
    move = probe.best_move(board)
    assert move is not None
    assert move in board.legal_moves
    board.push(move)
    assert probe.probe_wdl(board) == -2


@skip_no_syzygy
def test_best_move_avoids_repetition(probe: SyzygyProbe):
    # Position KQPvKR après un aller-retour : un coup qui revient à la position
    # précédente doit être pénalisé par rapport à un coup qui progresse.
    board = chess.Board("8/2P5/8/8/8/4K3/1Q6/4k2r w - - 0 1")
    # Coup de roi aller-retour vers d3 puis retour en e3
    board.push(chess.Move.from_uci("e3d3"))
    board.push(chess.Move.from_uci("h1h2"))
    board.push(chess.Move.from_uci("d3e3"))
    board.push(chess.Move.from_uci("h2h1"))
    # Rejouer e3d3 (avec h1h2 ensuite) ou revenir à la position précédente :
    # testons sur une finale KQvK où un échec répète la position déjà vue
    b2 = chess.Board("7k/8/5K2/8/8/8/8/6Q1 w - - 0 1")
    b2.push(chess.Move.from_uci("g1g5"))
    b2.push(chess.Move.from_uci("h8h7"))
    # Revenir g5g1 puis h7h8 remettrait sur la position initiale -> is_repetition(2) après g5g1+...
    b2.push(chess.Move.from_uci("g5g1"))
    b2.push(chess.Move.from_uci("h7h8"))
    # Ici g1g5 répète exactement b2 après le 1er coup !
    move = probe.best_move(b2)
    assert move is not None
    assert move != chess.Move.from_uci("g1g5")
    b2.push(move)
    assert not b2.is_repetition(2)
    assert probe.probe_wdl(b2) == -2


@skip_no_syzygy
def test_best_move_cursed_win_over_draw_and_blessed_over_loss(probe: SyzygyProbe):
    # Vérifie que best_move sur victoire maudite retourne un coup qui garde la
    # pression (dtz < -100 côté adverse, plutôt qu'un pat/nulle immédiat à dtz 0).
    b_cursed = chess.Board("3n4/6B1/8/3k4/8/1K5B/8/8 w - - 0 1")
    mv = probe.best_move(b_cursed)
    assert mv is not None
    b_cursed.push(mv)
    assert not b_cursed.is_stalemate()
    assert probe.probe_dtz(b_cursed) < -100


@skip_no_syzygy
def test_best_move_prend_la_remise_a_zero_quand_elle_gagne(probe: SyzygyProbe):
    cas = [
        ("8/3K1P2/8/8/8/8/5k2/8 w - - 88 148", "f7f8q"),
        ("8/8/8/1p3Q2/2q5/1k4K1/8/8 b - - 29 62", "b5b4"),
    ]
    for fen, attendu in cas:
        board = chess.Board(fen)
        mv = probe.best_move(board)
        assert mv is not None
        assert mv in board.legal_moves
        assert mv.uci() == attendu
        board.push(mv)
        assert board.is_checkmate() or board.halfmove_clock == 0
        if not board.is_checkmate():
            dtz = probe.probe_dtz(board)
            assert dtz is not None
            assert -wdl_from_dtz(dtz, board.halfmove_clock) == 2


@skip_no_syzygy
def test_best_move_garde_le_mat_immediat(probe: SyzygyProbe):
    board = chess.Board("7k/4P3/5K2/8/8/8/6Q1/8 w - - 0 1")
    mv = probe.best_move(board)
    assert mv is not None
    assert mv.uci() == "g2g7"
    board.push(mv)
    assert board.is_checkmate()


@skip_no_syzygy
def test_best_move_sans_remise_a_zero_disponible(probe: SyzygyProbe):
    board = chess.Board("8/8/8/1p6/2q5/6K1/8/k2Q4 b - - 49 72")
    mv = probe.best_move(board)
    assert mv is not None
    assert mv in board.legal_moves
    assert mv.uci() == "a1b2"
    board.push(mv)
    dtz = probe.probe_dtz(board)
    assert dtz is not None
    assert -wdl_from_dtz(dtz, board.halfmove_clock) == 2


@skip_no_syzygy
def test_best_move_ne_degrade_pas_le_wdl(probe: SyzygyProbe):
    fens = [
        "8/2P5/8/8/8/4K3/1Q6/4k2r w - - 0 1",          # KQPvKR
        "7k/8/8/3pP3/8/8/8/K7 w - d6 0 1",              # en passant
        "7k/8/5K2/8/8/8/8/6Q1 w - - 0 1",               # KQvK
        "7k/8/8/3Q4/8/8/1r6/K7 w - - 0 1",              # KQvKR
        "8/3K1P2/8/8/8/8/5k2/8 w - - 88 148",           # promotion f7
        "8/8/8/1p3Q2/2q5/1k4K1/8/8 b - - 29 62",        # poussée b5b4
        "8/8/8/1p6/2q5/6K1/8/k2Q4 b - - 49 72",         # échec sans remise à zéro
        "7k/4P3/5K2/8/8/8/6Q1/8 w - - 0 1",             # mat en 1 + promotion
    ]
    for fen in fens:
        board = chess.Board(fen)
        wdl_avant = probe.probe_wdl(board)
        dtz_avant = probe.probe_dtz(board)
        assert wdl_avant == 2
        assert dtz_avant is not None
        assert wdl_from_dtz(dtz_avant, board.halfmove_clock) == 2

        mv = probe.best_move(board)
        assert mv is not None
        assert mv in board.legal_moves
        board.push(mv)
        if board.is_checkmate():
            continue

        wdl_apres = probe.probe_wdl(board)
        dtz_apres = probe.probe_dtz(board)
        assert wdl_apres is not None and -wdl_apres >= wdl_avant
        assert dtz_apres is not None
        assert -wdl_from_dtz(dtz_apres, board.halfmove_clock) >= 2


@skip_no_syzygy
def test_best_move_takes_threefold_repetition_in_losing_position(probe: SyzygyProbe):
    board = chess.Board("5k2/8/4K3/8/8/8/Q7/8 b - - 0 1")
    for uci in ("f8e8", "a2b2", "e8f8", "b2a2") * 2:
        board.push_uci(uci)
    mv = probe.best_move(board)
    assert mv is not None
    assert mv.uci() == "f8e8"
    board.push(mv)
    assert board.is_repetition(3)


@skip_no_syzygy
def test_best_move_avoids_threefold_repetition_in_winning_position(probe: SyzygyProbe):
    board = chess.Board("7k/8/8/5K2/8/8/1R6/8 w - - 87 50")
    for uci in ("f5g6", "h8g8", "g6f5", "g8h8") * 2:
        board.push_uci(uci)
    assert board.fen() == "7k/8/8/5K2/8/8/1R6/8 w - - 95 54"
    mv = probe.best_move(board)
    assert mv is not None
    assert mv.uci() != "f5g6"
    board.push(mv)
    assert not board.is_repetition(3)


@skip_no_syzygy
def test_best_move_prefers_immediate_draw_over_continuing(probe: SyzygyProbe):
    # Matériel insuffisant immédiat par capture
    b_insuff = chess.Board("7k/8/8/8/8/2n5/1K6/7B w - - 0 1")
    mv = probe.best_move(b_insuff)
    assert mv is not None
    assert mv.uci() == "b2c3"
    b_insuff.push(mv)
    assert b_insuff.is_insufficient_material()

    # Règle des 50 coups en position perdante à hc=99 (évite la poussée perdante)
    b_fifty = chess.Board("8/8/8/2q5/8/5k2/P7/1K6 w - - 99 100")
    mv_fifty = probe.best_move(b_fifty)
    assert mv_fifty is not None
    assert mv_fifty in b_fifty.legal_moves
    b_fifty.push(mv_fifty)
    assert b_fifty.halfmove_clock >= 100


@skip_no_syzygy
def test_cold_heavy_separates_wdl_and_dtz(probe: SyzygyProbe):
    # KQPvKR sans pion en 7e : WDL seul ne chauffe pas DTZ
    board = chess.Board("8/8/2P5/8/8/4K3/1Q6/4k2r w - - 0 1")
    assert probe.is_cold_heavy(board, need_dtz=False) is True
    assert probe.is_cold_heavy(board, need_dtz=True) is True

    assert probe.probe_wdl(board) is not None
    assert probe.is_cold_heavy(board, need_dtz=False) is False
    assert probe.is_cold_heavy(board, need_dtz=True) is True

    assert probe.probe_dtz(board) is not None
    assert probe.is_cold_heavy(board, need_dtz=True) is False

    # <= 4 pièces et > 5 pièces restent toujours False
    assert probe.is_cold_heavy(chess.Board("7k/8/8/3Q4/8/8/1r6/K7 w - - 0 1"), need_dtz=True) is False
    assert probe.is_cold_heavy(chess.Board(), need_dtz=True) is False


@skip_no_syzygy
def test_cold_heavy_requires_warm_promotion_tables(probe: SyzygyProbe):
    b_white = chess.Board("8/2P5/8/8/8/4K3/1Q6/4k2r w - - 0 1")
    assert probe.probe_dtz(b_white) is not None
    assert probe.is_cold_heavy(b_white, need_dtz=True) is True
    assert probe.best_move(b_white) is not None
    assert probe.is_cold_heavy(b_white, need_dtz=True) is False

    # Vérification symétrique sur pion noir en 2e avec un SyzygyProbe frais
    fresh = SyzygyProbe(SYZYGY_DIR)
    try:
        b_black = chess.Board("4K2R/1q6/4k3/8/8/8/2p5/8 b - - 0 1")
        assert fresh.probe_dtz(b_black) is not None
        assert fresh.is_cold_heavy(b_black, need_dtz=True) is True
        assert fresh.best_move(b_black) is not None
        assert fresh.is_cold_heavy(b_black, need_dtz=True) is False
    finally:
        fresh.close()


# ------------------------------------------------------- WDL seules / absent
@skip_no_syzygy
def test_wdl_only_symlinks(tmp_path: Path):
    for entry in Path(SYZYGY_DIR).iterdir():
        if entry.suffix == ".rtbw":
            (tmp_path / entry.name).symlink_to(entry)

    p = SyzygyProbe(str(tmp_path))
    try:
        assert p.usable
        b_win = chess.Board("8/2P5/8/8/8/4K3/1Q6/4k2r w - - 0 1")
        b_loss = chess.Board("8/2K5/4B3/3N4/8/8/4k3/8 b - - 0 1")
        b_draw = chess.Board("8/8/8/8/8/3B4/2B5/K2n3k w - - 0 1")

        assert p.probe_dtz(b_win) is None
        assert p.best_move(b_win) is None
        assert np.array_equal(p.value(b_win), Win)
        assert np.array_equal(p.value(b_loss), Loss)
        assert np.array_equal(p.value(b_draw), Draw)
    finally:
        p.close()


@skip_no_syzygy
def test_partial_dtz_caches_missing_none(tmp_path: Path):
    # Toutes les WDL, mais DTZ seulement pour KQvK (pas KBNvK, qui n'a pas de
    # coup zéroïque immédiat et doit donc ouvrir KBNvK.rtbz).
    for entry in Path(SYZYGY_DIR).iterdir():
        if entry.suffix == ".rtbw" or entry.name == "KQvK.rtbz":
            (tmp_path / entry.name).symlink_to(entry)

    p = SyzygyProbe(str(tmp_path))
    try:
        b = chess.Board("8/2K5/4B3/3N4/8/8/4k3/8 b - - 0 1")
        assert p.probe_dtz(b) is None
        assert b._transposition_key() in p._dtz_cache
        assert p._dtz_cache[b._transposition_key()] is None
        assert p.best_move(b) is None
    finally:
        p.close()


def test_missing_directory_is_safe(tmp_path: Path):
    missing = str(tmp_path / "does_not_exist")
    try:
        p = SyzygyProbe(missing)
    except OSError:
        pass
    else:
        assert not p.usable
        p.close()

    # Search ne doit jamais propager d'exception
    s = Search(None, syzygy_path=missing)
    assert s.probe is None
    s.close()


# ---------------------------------------------------------------------- MCTS
@skip_no_syzygy
def test_mcts_terminal_probe_skips_nn_on_syzygy_leaves(probe: SyzygyProbe):
    wrong_eval_calls = 0

    def eval_counter(board: chess.Board):
        nonlocal wrong_eval_calls
        if board.occupied.bit_count() <= 5 and not board.castling_rights:
            wrong_eval_calls += 1
        legal = list(board.legal_moves)
        prior = 1.0 / len(legal)
        # Favoriser les captures pour atteindre rapidement <= 5 pièces
        weights = {m: (10.0 if board.is_capture(m) else 1.0) for m in legal}
        total = sum(weights.values())
        pol = {m: w / total for m, w in weights.items()}
        return pol, np.array([0.4, 0.2, 0.4], dtype=np.float64)

    mcts = MCTS(eval_counter, dirichlet_epsilon=0.0, terminal_probe=probe.value)
    board = chess.Board("6k1/5p2/8/8/8/8/5P2/3Q1RK1 w - - 0 1")
    mcts.run(board, max_nodes=200, should_stop=lambda: False)

    assert probe.probes > 0
    assert wrong_eval_calls == 0


# -------------------------------------------------------------------- Search
def test_parse_go_params_infinite():
    p = parse_go_params(["go", "infinite"])
    assert p["infinite"] is True
    assert p["ponder"] is False


@skip_no_syzygy
def test_search_cold_time_guard(capsys):
    # Avec movetime 100 ms (allocated_time = 0.085 < 0.20), ne doit pas
    # sonder la racine ; tb_hits reste à 0 quand mcts est None.
    s = Search(None, syzygy_path=SYZYGY_DIR)
    try:
        board = chess.Board("8/2P5/8/8/8/4K3/1Q6/4k2r w - - 0 1")
        s.start(board, {"movetime": 100})
        if s.thread is not None:
            s.thread.join(timeout=2)
        out = capsys.readouterr().out
        assert "info depth 0 nodes 0 nps 0 tbhits 1" not in out
        assert "bestmove" in out
    finally:
        s.close()


# --------------------------------------------------------------- UCI bout en bout
def _spawn_uci(syzygy_env: str | None = None) -> tuple[subprocess.Popen, list[str]]:
    env = dict(os.environ)
    env["PYTHONPATH"] = ROOT
    if syzygy_env is not None:
        env["DEBZERO_SYZYGY_PATH"] = syzygy_env
    else:
        env.pop("DEBZERO_SYZYGY_PATH", None)

    proc = subprocess.Popen(
        [sys.executable, "-m", "src.engine.uci"],
        cwd=ROOT,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    lines: list[str] = []

    def _reader():
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.append(line.rstrip("\r\n"))

    threading.Thread(target=_reader, daemon=True).start()
    return proc, lines


def _wait_for(lines: list[str], predicate, timeout: float = 15.0) -> str | None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for line in list(lines):
            if predicate(line):
                return line
        time.sleep(0.01)
    return None


@skip_no_syzygy
def test_uci_end_to_end_syzygy():
    kqp_fen = "8/2P5/8/8/8/4K3/1Q6/4k2r w - - 0 1"
    board = chess.Board(kqp_fen)

    proc, lines = _spawn_uci(SYZYGY_DIR)
    try:
        def send(cmd: str):
            assert proc.stdin is not None
            proc.stdin.write(cmd + "\n")
            proc.stdin.flush()

        send("uci")
        assert _wait_for(lines, lambda l: l == "uciok") is not None
        send("isready")
        assert _wait_for(lines, lambda l: l == "readyok") is not None

        # 1a) position KQvKR + go movetime 200 -> garde temps froid laisse le MCTS
        # jouer avec terminal_probe sur les feuilles -> bestmove légal, tbhits >= 1
        kqvkr_fen = "7k/8/8/3Q4/8/8/1r6/K7 w - - 0 1"
        kqvkr_board = chess.Board(kqvkr_fen)
        lines.clear()
        send(f"position fen {kqvkr_fen}")
        send("go movetime 200")
        bm_line = _wait_for(lines, lambda l: l.startswith("bestmove"))
        assert bm_line is not None
        mv = chess.Move.from_uci(bm_line.split()[1])
        assert mv in kqvkr_board.legal_moves
        assert any("tbhits " in l and int(l.split("tbhits ")[1].split()[0]) >= 1 for l in lines)

        # 1b) position KQPvKR + go movetime 300 (>= 0,20 s effectifs) -> coup racine
        lines.clear()
        send(f"position fen {kqp_fen}")
        send("go movetime 300")
        bm_line = _wait_for(lines, lambda l: l.startswith("bestmove"))
        assert bm_line is not None
        mv = chess.Move.from_uci(bm_line.split()[1])
        assert mv in board.legal_moves
        assert any("tbhits 1" in l for l in lines)

        # 2) go ponder sur KQPvKR -> pas de bestmove pendant 300 ms, puis ponderhit -> bestmove
        lines.clear()
        send(f"position fen {kqp_fen}")
        send("go ponder wtime 60000 btime 60000")
        time.sleep(0.3)
        assert not any(l.startswith("bestmove") for l in lines), f"bestmove prématuré: {lines}"
        send("ponderhit")
        bm_line = _wait_for(lines, lambda l: l.startswith("bestmove"))
        assert bm_line is not None
        assert chess.Move.from_uci(bm_line.split()[1]) in board.legal_moves

        # 3) go ponder + stop -> bestmove
        lines.clear()
        send(f"position fen {kqp_fen}")
        send("go ponder wtime 60000 btime 60000")
        time.sleep(0.3)
        assert not any(l.startswith("bestmove") for l in lines), f"bestmove prématuré: {lines}"
        send("stop")
        bm_line = _wait_for(lines, lambda l: l.startswith("bestmove"))
        assert bm_line is not None
        assert chess.Move.from_uci(bm_line.split()[1]) in board.legal_moves

        # 4) setoption SyzygyPath invalide puis valide -> moteur fonctionnel
        lines.clear()
        send("setoption name SyzygyPath value /inexistant_syzygy_xyz")
        send("isready")
        assert _wait_for(lines, lambda l: l == "readyok") is not None
        send(f"setoption name SyzygyPath value {SYZYGY_DIR}")
        send("isready")
        assert _wait_for(lines, lambda l: l == "readyok") is not None

        lines.clear()
        send(f"position fen {kqp_fen}")
        send("go wtime 60000 btime 60000")
        bm_line = _wait_for(lines, lambda l: l.startswith("bestmove"))
        assert bm_line is not None
        assert chess.Move.from_uci(bm_line.split()[1]) in board.legal_moves
        assert any("tbhits 1" in l for l in lines)

        # 5) setoption NetPath invalide -> moteur toujours fonctionnel
        lines.clear()
        send("setoption name NetPath value /inexistant_net.onnx")
        send("isready")
        assert _wait_for(lines, lambda l: l == "readyok") is not None
        send("position startpos")
        send("go nodes 20")
        bm_line = _wait_for(lines, lambda l: l.startswith("bestmove"))
        assert bm_line is not None

        # 6) quit propre
        send("quit")
        rc = proc.wait(timeout=10)
        assert rc == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
