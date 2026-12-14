"""
Adaptateur entre le protocole UCI et le moteur MCTS (`mcts_core`).

Conçu pour tourner sur 1 vCPU (VPS). Un booléen d'arrêt est vérifié à chaque simulation,
donc `stop`/`ponderhit` sont pris en compte sans délai.

Points importants :
  * état de répétition : la position reçue par `position ... moves` est conservée avec son
    historique, pour que `is_repetition` du MCTS soit fiable ;
  * un évaluateur met en cache les inférences d'une même position (le réseau est déterministe) ;
  * le temps alloué suit un profil prudent : jamais plus de ~10 % du temps restant.
"""
from __future__ import annotations

import threading
from time import perf_counter
from typing import Dict, List, Optional

import chess
import numpy as np

from src.engine.mcts_core import MCTS, wdl_to_cp
from src.engine.syzygy import SyzygyProbe
from src.utils.net_wrapper import NetWrapper


class NetEvaluator:
    """Évaluateur réseau sans température, avec cache par clé de position."""

    def __init__(self, net: NetWrapper, max_cache: int = 400_000):
        self.net = net
        self.cache: Dict[int, tuple] = {}
        self.max_cache = max_cache
        self.inferences = 0
        self.inference_time = 0.0

    def __call__(self, board: chess.Board):
        # `_transposition_key()` coûte 1,2 µs contre 31 µs pour le hash Zobrist polyglot,
        # pour exactement la même information. Sur 400 nœuds par coup, c'est 12 ms.
        key = board._transposition_key()
        hit = self.cache.get(key)
        if hit is not None:
            # Le tuple est renvoyé tel quel : le copier coûtait un dictionnaire complet
            # par nœud, sur 30 à 40 coups. Aucun appelant ne modifie la policy.
            return hit

        t0 = perf_counter()
        proba_moves, raw_wdl, _ = self.net.inference(board)
        self.inference_time += perf_counter() - t0
        self.inferences += 1

        policy = {m: float(p) for p, m in proba_moves}
        wdl = np.array(raw_wdl, dtype=np.float64)

        if len(self.cache) >= self.max_cache:
            self.cache.clear()
        self.cache[key] = (policy, wdl)
        return policy, wdl

    def clear(self):
        self.cache.clear()


class TimeBudget:
    """Répartition prudente du temps : ~1/25 du temps restant + moitié de l'incrément."""

    MIN_MOVE_TIME = 0.03      # jamais moins de 30 ms de recherche
    EMERGENCY_TIME = 0.05     # horloge à zéro : un coup légal, tout de suite
    SAFETY = 0.85             # marge pour la latence réseau/lichess

    def __init__(self):
        self.allocated_time = 1.0
        self.is_pondering = False
        self.timer_start = perf_counter()

    def allocate(self, params: dict, turn: bool) -> float:
        movetime = params.get("movetime")
        if movetime:
            return max(movetime / 1000.0 * self.SAFETY, 0.001)

        if turn == chess.WHITE:
            our_time = params.get("wtime")
            our_inc = params.get("winc") or 0
        else:
            our_time = params.get("btime")
            our_inc = params.get("binc") or 0

        # Pas d'horloge dans le `go` : budget par défaut.
        if our_time is None:
            return 1.0
        # Horloge épuisée : jouer immédiatement, jamais une seconde pleine.
        if our_time <= 0:
            return self.EMERGENCY_TIME

        rest = our_time / 1000.0
        inc = our_inc / 1000.0
        movestogo = params.get("movestogo") or 0

        if movestogo > 0:
            share = rest / max(movestogo, 1)
        else:
            share = rest / 25.0

        target = share + 0.5 * inc
        # Ne jamais dépasser 10 % du temps restant, même en fin de partie.
        target = min(target, 0.10 * rest)
        # Et toujours garder une réserve : au moins 3 coups d'avance en bulles.
        target = min(target, max(rest - 0.05, rest * 0.5))
        return max(min(target, rest * 0.95), self.MIN_MOVE_TIME)


class Search:
    """Pilote une recherche MCTS mono-thread avec arrêt externe (UCI)."""

    PONDERHIT_LATENCY_MS = 100   # latence entre le coup adverse et le ponderhit

    def __init__(self, net: Optional[NetWrapper], threads: int = 1, syzygy_path: Optional[str] = None):
        self.probe: Optional[SyzygyProbe] = None
        if syzygy_path:
            try:
                probe = SyzygyProbe(syzygy_path)
                if probe.usable:
                    self.probe = probe
                    print(f"info string Syzygy: {probe.describe()} ({probe.path})", flush=True)
                else:
                    probe.close()
                    print(f"info string Syzygy: aucune table exploitable dans {syzygy_path}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"info string Syzygy path invalide ({syzygy_path}): {e}", flush=True)

        self.evaluator = NetEvaluator(net) if net is not None else None
        self.mcts = (
            MCTS(
                self.evaluator,
                dirichlet_epsilon=0.0,
                terminal_probe=self._tb_value if self.probe is not None else None,
            )
            if self.evaluator
            else None
        )
        self.stop_event = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self.budget = TimeBudget()
        self._go_params: dict = {}
        self.board: Optional[chess.Board] = None
        self.threads = threads
        self.tb_hits = 0
        self.syzygy_path = syzygy_path
        self._pending_ponder_move: Optional[chess.Move] = None
        self._pending_is_tb: bool = False
        self._root_turn: Optional[bool] = None
        self._deferred: bool = False
        self._state_lock = threading.Lock()

    # ---------------------------------------------------------------- syzygy
    def _tb_value(self, board: chess.Board):
        """Sonde exacte pour les feuilles du MCTS (None hors tables)."""
        if self.probe is None:
            return None
        # Même garde que pour la racine : un premier mmap de table 5 pièces
        # coûte 136–173 ms, à éviter quand le budget du coup est déjà serré.
        if (
            not self.budget.is_pondering
            and self.budget.allocated_time < 0.20
            and self.probe.is_cold_heavy(board, need_dtz=board.halfmove_clock > 0)
        ):
            return None
        value = self.probe.value(board)
        if value is not None:
            self.tb_hits += 1
        return value

    def syzygy_move(self, board: chess.Board) -> Optional[chess.Move]:
        """Coup exact à la racine, ou None si la position n'est pas couverte."""
        if self.probe is None:
            return None
        try:
            move = self.probe.best_move(board)
        except Exception as e:  # noqa: BLE001
            print(f"info string syzygy error: {type(e).__name__}: {e}", flush=True)
            return None
        if move is not None:
            self.tb_hits += 1
        return move

    def close(self):
        self.stop_search()
        with self._state_lock:
            self._pending_ponder_move = None
            self._pending_is_tb = False
            self._deferred = False
        if self.probe is not None:
            self.probe.close()
            self.probe = None

    # ---------------------------------------------------------------- recherche
    def _should_stop(self) -> bool:
        if self.stop_event.is_set():
            return True
        if self.budget.is_pondering:
            return False
        return perf_counter() - self.budget.timer_start >= self.budget.allocated_time

    def _report(self, board: chess.Board):
        m = self.mcts
        nodes = m.root_nodes()
        dt = max(perf_counter() - self.budget.timer_start, 1e-6)
        pv = " ".join(x.uci() for x in m.principal_variation())
        q = m.root_value()
        depth = 0
        if nodes > 1:
            depth = max(int(np.log(nodes) / np.log(max(board.legal_moves.count(), 2))), 1)
        print(
            f"info depth {depth} seldepth {len(m.principal_variation())} score cp {wdl_to_cp(q)} "
            f"nodes {nodes} nps {int(nodes / dt)} tbhits {self.tb_hits} time {int(dt * 1000)} pv {pv}",
            flush=True,
        )

    def _run(self, board: chess.Board, max_nodes: Optional[int]):
        """Recherche avec garde-fou : on doit TOUJOURS répondre un bestmove.

        Un moteur qui ne répond pas à un `go` perd la partie au temps. Position sans coup
        légal, réseau absent, branche imprévue : on répond `bestmove 0000` (nulle UCI)
        plutôt que de laisser le fil mourir en silence.
        """
        try:
            if self.mcts is None:
                self._emit(chess.Move.null(), None)
                return

            # Aucun coup légal (mat ou pat) : `bestmove 0000` est la réponse UCI attendue.
            if board.is_game_over(claim_draw=False) and board.legal_moves.count() == 0:
                self._emit(chess.Move.null(), None)
                return

            # Mate immédiat : inutile de lancer un arbre.
            local_board = board.copy(stack=False)
            for move in local_board.legal_moves:
                local_board.push(move)
                is_mate = local_board.is_checkmate()
                local_board.pop()
                if is_mate:
                    with self._state_lock:
                        if self._deferred:
                            self._pending_ponder_move = move
                            self._pending_is_tb = False
                            return
                    self._emit(move, None)
                    return

            if max_nodes is None:
                def stop():
                    self._should_stop_run += 1
                    if self._should_stop_run % 200 == 0:
                        self._report(board)
                    return self._should_stop()
            else:
                def stop():
                    # `>=` et non `>` : on veut EXACTEMENT max_nodes simulations, et
                    # l'arrêt ne doit pas se déclencher avant la première.
                    if self._should_stop_run >= max_nodes:
                        return True
                    self._should_stop_run += 1
                    return self.stop_event.is_set()

            self._should_stop_run = 0
            self.mcts.run(board, max_nodes=max_nodes if max_nodes else 1_000_000_000, should_stop=stop)

            self._report(board)

            if self.mcts.root is None or not self.mcts.root.children:
                self._emit(chess.Move.null(), None)
                return

            best = self.mcts.best_move()
            pv = self.mcts.principal_variation()
            self._emit(best, pv[1] if len(pv) > 1 else None)

        except Exception as e:  # noqa: BLE001
            # On ne laisse jamais lichess-bot sans réponse.
            print(f"info string search error: {type(e).__name__}: {e}", flush=True)
            fallback = next(iter(board.legal_moves), chess.Move.null())
            self._emit(fallback, None)

    def _emit(self, move: chess.Move, ponder: Optional[chess.Move]):
        out = f"bestmove {move.uci()}"
        if ponder is not None:
            out += f" ponder {ponder.uci()}"
        print(out, flush=True)

    def _emit_tb_root(self, move: chess.Move):
        dt_ms = int(max(perf_counter() - self.budget.timer_start, 0.0) * 1000)
        print(
            f"info depth 0 nodes 0 nps 0 tbhits 1 time {dt_ms} pv {move.uci()}",
            flush=True,
        )
        self._emit(move, None)

    def start(self, board: chess.Board, params: dict):
        self.stop_search()
        self.stop_event.clear()
        self.tb_hits = 0
        self.board = board.copy(stack=True)
        is_ponder = bool(params.get("ponder"))
        is_infinite = bool(params.get("infinite"))
        deferred = is_ponder or is_infinite
        with self._state_lock:
            self._root_turn = board.turn
            self._deferred = deferred
            self._pending_ponder_move = None
            self._pending_is_tb = False
        self.budget.is_pondering = is_ponder
        self.budget.timer_start = perf_counter()
        # Horloge du dernier `go` : indispensable au ponderhit, où le `go` d'origine
        # n'est plus disponible.
        self._go_params = dict(params)
        self.budget.allocated_time = (
            float("inf") if deferred
            else self.budget.allocate(params, board.turn)
        )

        # Garde temps froid : le premier mmap d'une table 5 pièces coûte
        # 136–173 ms ; sous 200 ms de budget, on laisse le MCTS jouer. Les
        # tables 3-4 pièces sont assez petites pour être sondées à froid, et
        # une table déjà chargée coûte ~1 ms même en zeitnot.
        heavy = self.probe is not None and self.probe.is_cold_heavy(self.board, need_dtz=True)
        if deferred or not heavy or self.budget.allocated_time >= 0.20:
            tb = self.syzygy_move(self.board)
            if tb is not None:
                if deferred:
                    with self._state_lock:
                        self._pending_ponder_move = tb
                        self._pending_is_tb = True
                    return
                self._emit_tb_root(tb)
                return

        max_nodes = params.get("nodes")
        self.thread = threading.Thread(target=self._run, args=(self.board, max_nodes), daemon=True)
        self.thread.start()

    def stop_search(self, emit_pending: bool = False):
        if self.thread is not None and self.thread.is_alive():
            self.stop_event.set()
            self.thread.join()
        with self._state_lock:
            pending = self._pending_ponder_move
            is_tb = self._pending_is_tb
            self._pending_ponder_move = None
            self._pending_is_tb = False
            self._deferred = False
        if pending is not None and emit_pending:
            self.budget.is_pondering = False
            if is_tb:
                self._emit_tb_root(pending)
            else:
                self._emit(pending, None)

    def ponderhit(self):
        with self._state_lock:
            move = self._pending_ponder_move
            is_tb = self._pending_is_tb
            if move is not None:
                self._pending_ponder_move = None
                self._pending_is_tb = False
                self._deferred = False
            else:
                if not self.budget.is_pondering:
                    return
                self._deferred = False
        if move is not None:
            self.budget.is_pondering = False
            self.budget.timer_start = perf_counter()
            if is_tb:
                self._emit_tb_root(move)
            else:
                self._emit(move, None)
            return
        self.budget.is_pondering = False
        self.budget.timer_start = perf_counter()
        # Pendant le ponder, c'est l'horloge de l'adversaire qui tourne : notre temps
        # restant est celui du `go ponder`, moins la latence du coup adverse. Utiliser
        # une horloge en dur (60 s) faisait réfléchir 2,4 s même avec 2 s au compteur.
        params = dict(self._go_params)
        for key in ("wtime", "btime"):
            if params.get(key) is not None:
                params[key] = max(params[key] - self.PONDERHIT_LATENCY_MS, 1)
        turn = self._root_turn
        if turn is None and self.board is not None:
            turn = self.board.turn
        if turn is None:
            self.budget.allocated_time = self.budget.MIN_MOVE_TIME
            return
        self.budget.allocated_time = max(
            self.budget.allocate(params, turn), self.budget.MIN_MOVE_TIME
        )
