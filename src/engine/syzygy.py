"""Sondage des tables de finales Syzygy (WDL + DTZ) en pur Python.

Le module s'appuie sur `chess.syzygy` de python-chess : aucune dépendance
native, ce qui respecte la contrainte « tout reste en Python » du projet.

Deux usages :

  * `best_move()` — à la racine, quand la position tient dans les tables :
    choisit le coup exact (mat immédiat, victoire la plus rapide, nulle,
    ou défaite la plus lente) sans lancer le MCTS ;
  * `value()` — dans la recherche, sur les feuilles qui tiennent dans les
    tables : renvoie une distribution WDL exacte au lieu de l'avis du réseau.

Les valeurs DTZ de Syzygy supposent un compteur de 50 coups à zéro. Le
module applique donc la règle des 50 coups avec le `halfmove_clock` réel :
une victoire qui demanderait plus de plies que le compteur restant est une
nulle, et une défaite qui peut être repoussée jusqu'à la nulle l'est aussi.
"""
from __future__ import annotations

import os
from typing import Dict, Optional

import chess
import chess.syzygy
import numpy as np

Draw = np.array([0.0, 1.0, 0.0])
Win = np.array([1.0, 0.0, 0.0])
Loss = np.array([0.0, 0.0, 1.0])

# Au-delà de 100 plies sans coup de pion ni capture, la nulle est acquise.
FIFTY_MOVE_PLIES = 100

# Garde-fou mémoire : un arbre MCTS fait quelques milliers de nœuds, une
# racine quelques dizaines de coups. 50 000 entrées par cache bornent
# l'empreinte mémoire tout en couvrant largement les positions chaudes.
MAX_CACHE = 50_000


def _table_pieces(name: str) -> int:
    """Nombre de pièces d'un nom de table : KQPvKR -> 5."""
    return len(name.replace("v", ""))


_PIECE_ORDER = "KQRBNP"
_PIECE_INDEX = {c: i for i, c in enumerate(_PIECE_ORDER)}


def _canonical_key(w_side: str, b_side: str) -> str:
    """Clé symétrique d'un matériel (KQPvKR == KRvKQP)."""
    return min(f"{w_side}v{b_side}", f"{b_side}v{w_side}")


def _material_key(board: chess.Board) -> str:
    """Clé canonique de matériel de la position."""
    w_side, b_side = chess.syzygy.calc_key(board).split("v")
    return _canonical_key(w_side, b_side)


def _promo_side(side: str, promo_char: str) -> str:
    """Remplace un pion de `side` par `promo_char` en préservant l'ordre KQRBNP."""
    base = side[:-1] if side.endswith("P") else side.replace("P", "", 1)
    pieces = list(base) + [promo_char]
    pieces.sort(key=_PIECE_INDEX.__getitem__)
    return "".join(pieces)


def wdl_from_dtz(dtz: int, halfmove_clock: int) -> int:
    """WDL (-2, 0, 2) réel compte tenu du compteur de 50 coups.

    `dtz` est la valeur brute de `probe_dtz`, du point de vue du joueur au
    trait. Les valeurs > 100 (ou < -100) sont des victoires/défaites
    « maudites » : nulle avec la règle des 50 coups.

    Par prudence, l'égalité `halfmove_clock + abs(dtz) == 100` est aussi
    considérée comme nulle (`>=`), car les tables DTZ Syzygy peuvent arrondir
    la distance réelle de ±1 demi-coup (DTZ50'') : à 100 exact, le gain
    effectif peut exiger 101 demi-coups et échouer sur la règle des 50 coups.
    """
    if dtz == 0:
        return 0
    if dtz > 0:
        if dtz > FIFTY_MOVE_PLIES or halfmove_clock + dtz >= FIFTY_MOVE_PLIES:
            return 0
        return 2
    if -dtz > FIFTY_MOVE_PLIES or halfmove_clock - dtz >= FIFTY_MOVE_PLIES:
        return 0
    return -2


class SyzygyProbe:
    """Accès en lecture seule à un dossier de tables Syzygy.

    Le dossier peut contenir uniquement les WDL (`.rtbw`) : `probe_dtz` et
    `best_move` renvoient alors None, tandis que `value()` reste utilisable sur
    les feuilles du MCTS. Les tables sont mmapées par python-chess ; les
    sondages répétés sont mis en cache par clé de transposition.
    """

    def __init__(self, path: str, max_pieces: Optional[int] = None):
        self.path = os.path.abspath(path)
        self.tablebase = chess.syzygy.open_tablebase(self.path)
        available = max((_table_pieces(n) for n in self.tablebase.wdl), default=0)
        self.installed_pieces = available
        self.max_pieces = min(max_pieces, available) if max_pieces else available
        self._wdl_cache: Dict[tuple, Optional[int]] = {}
        self._dtz_cache: Dict[tuple, Optional[int]] = {}
        self._warm_wdl: set[str] = set()
        self._warm_dtz: set[str] = set()
        self.probes = 0
        self.hits = 0
        self._missing_dtz = not self.tablebase.dtz

    # ------------------------------------------------------------------ état
    @property
    def usable(self) -> bool:
        return self.max_pieces >= 3

    def describe(self) -> str:
        try:
            entries = os.listdir(self.path)
        except OSError:
            entries = []
        n_wdl = sum(1 for f in entries if f.endswith(".rtbw"))
        n_dtz = sum(1 for f in entries if f.endswith(".rtbz"))
        return (
            f"{n_wdl} tables WDL, "
            f"{n_dtz} tables DTZ, "
            f"jusqu'à {self.max_pieces} pièces"
        )

    def is_warm(self, board: chess.Board, need_dtz: bool = False) -> bool:
        """Vrai si la table WDL (ou DTZ si `need_dtz`) du matériel est déjà ouverte."""
        warm = self._warm_dtz if need_dtz else self._warm_wdl
        try:
            return _material_key(board) in warm
        except Exception:  # noqa: BLE001
            return False

    def is_cold_heavy(self, board: chess.Board, need_dtz: bool = False) -> bool:
        """Vrai si la position exige une table 5 pièces pas encore chargée.

        Les tables 3-4 pièces sont petites (mmap de quelques ms) ; seules les
        tables 5 pièces coûtent 100 ms et plus au premier accès. Quand `need_dtz`
        est vrai et qu'un pion du camp au trait est sur la 7e/2e rangée, vérifie
        aussi que les 4 tables DTZ de promotion sont déjà chaudes.
        """
        n = board.occupied.bit_count()
        if n > self.max_pieces or n < 5:
            return False
        warm = self._warm_dtz if need_dtz else self._warm_wdl
        try:
            key = chess.syzygy.calc_key(board)
        except Exception:  # noqa: BLE001
            return False
        w_side, b_side = key.split("v")
        if _canonical_key(w_side, b_side) not in warm:
            return True
        if need_dtz:
            promo_rank = chess.BB_RANK_7 if board.turn == chess.WHITE else chess.BB_RANK_2
            if board.pawns & board.occupied_co[board.turn] & promo_rank:
                for promo_char in ("Q", "R", "B", "N"):
                    if board.turn == chess.WHITE:
                        pk = _canonical_key(_promo_side(w_side, promo_char), b_side)
                    else:
                        pk = _canonical_key(w_side, _promo_side(b_side, promo_char))
                    if pk not in self._warm_dtz:
                        return True
        return False

    def close(self) -> None:
        try:
            self.tablebase.close()
        except Exception:  # noqa: BLE001
            pass

    # --------------------------------------------------------------- sondage
    def probe_wdl(self, board: chess.Board) -> Optional[int]:
        """WDL brut (-2..2) du point de vue du joueur au trait, ou None."""
        if board.occupied.bit_count() > self.max_pieces:
            return None
        # Les tables supposent l'absence de droits de roque.
        if board.castling_rights:
            return None
        key = board._transposition_key()
        if key in self._wdl_cache:
            return self._wdl_cache[key]
        try:
            value = self.tablebase.probe_wdl(board)
        except chess.syzygy.MissingTableError:
            if len(self._wdl_cache) >= MAX_CACHE:
                self._wdl_cache.clear()
            self._wdl_cache[key] = None
            return None
        except (KeyError, OSError, ValueError):
            return None
        self.probes += 1
        self._warm_wdl.add(_material_key(board))
        if len(self._wdl_cache) >= MAX_CACHE:
            self._wdl_cache.clear()
        self._wdl_cache[key] = value
        return value

    def probe_dtz(self, board: chess.Board) -> Optional[int]:
        """DTZ brut, ou None si les tables DTZ manquent."""
        if self._missing_dtz:
            return None
        if board.occupied.bit_count() > self.max_pieces:
            return None
        if board.castling_rights:
            return None
        key = board._transposition_key()
        if key in self._dtz_cache:
            return self._dtz_cache[key]
        try:
            value = self.tablebase.probe_dtz(board)
        except chess.syzygy.MissingTableError:
            if len(self._dtz_cache) >= MAX_CACHE:
                self._dtz_cache.clear()
            self._dtz_cache[key] = None
            return None
        except (KeyError, OSError, ValueError):
            return None
        self.probes += 1
        self._warm_dtz.add(_material_key(board))
        if len(self._dtz_cache) >= MAX_CACHE:
            self._dtz_cache.clear()
        self._dtz_cache[key] = value
        return value

    # ---------------------------------------------------------------- valeurs
    def value(self, board: chess.Board) -> Optional[np.ndarray]:
        """Distribution WDL exacte pour une feuille MCTS, ou None.

        Une victoire « maudite » (WDL 1 / DTZ > 100) et une défaite
        « bénie » valent une nulle : c'est le résultat avec jeu parfait
        sous la règle des 50 coups.
        """
        wdl = self.probe_wdl(board)
        if wdl is None:
            return None
        if wdl == 0 or wdl in (1, -1):
            return Draw
        # WDL ±2 : vérifier que le compteur de 50 coups laisse le temps.
        if board.halfmove_clock:
            dtz = self.probe_dtz(board)
            if dtz is None:
                # Sans DTZ, impossible de trancher : le WDL fait foi.
                return Win if wdl > 0 else Loss
            if wdl_from_dtz(dtz, board.halfmove_clock) == 0:
                return Draw
        return Win if wdl > 0 else Loss

    # ------------------------------------------------------------ coup racine
    def best_move(self, board: chess.Board) -> Optional[chess.Move]:
        """Meilleur coup exact si la position tient dans les tables DTZ.

        Classement pratique :
          * rang 3 : victoire franche (mat immédiat prioritaire, puis distance
            minimale au prochain coup de remise à zéro du compteur des 50 coups) ;
          * rang 2 : victoire maudite (`dtz < -100` côté adverse, ou gain bloqué
            par les 50 coups) — préférable à une nulle en pratique ;
          * rang 1 : nulle (pat/matériel insuffisant `(1, 1, 3, 0)`, nulle
            immédiate par triple répétition `is_repetition(3)` ou règle des
            50 coups `(1, 1, 2, 0)`, puis nulle théorique qui continue `(1, non_rep, 1, 0)`) ;
          * rang 0.5 : défaite bénie (`dtz > 100` côté adverse) ;
          * rang 0 : défaite (DTZ maximal pour résister le plus longtemps).

        Classer sur `-abs(dtz)` seul est faux car un coup de remise à zéro
        (pion, capture, promotion) repart d'un compteur nul avec une nouvelle
        DTZ plus grande en valeur absolue, ce qui pénalise la conversion au
        profit de coups d'attente.

        Un coup qui répète (`is_repetition(2)`) est pénalisé dans les positions
        gagnantes et les nulles qui continuent (sans appel à
        `can_claim_threefold_repetition()`). Renvoie None si les tables DTZ
        manquent (le MCTS prend alors le relais via `value()`).
        """
        if not self.usable or self._missing_dtz or board.occupied.bit_count() > self.max_pieces:
            return None
        if board.castling_rights:
            return None
        if board.is_game_over(claim_draw=False):
            return None
        if self.probe_dtz(board) is None:
            return None

        best_move: Optional[chess.Move] = None
        best_score = None

        for move in board.legal_moves:
            board.push(move)
            try:
                if board.is_checkmate():
                    score = (3, 1, 0, 1, 0)
                elif board.is_stalemate() or board.is_insufficient_material():
                    score = (1, 1, 3, 0)
                elif (
                    (board.halfmove_clock >= 4 and len(board.move_stack) >= 4 and board.is_repetition(3))
                    or board.halfmove_clock >= FIFTY_MOVE_PLIES
                ):
                    score = (1, 1, 2, 0)
                else:
                    dtz = self.probe_dtz(board)
                    if dtz is None:
                        return None
                    is_rep = (
                        board.halfmove_clock >= 2
                        and len(board.move_stack) >= 2
                        and board.is_repetition(2)
                    )
                    non_rep = 0 if is_rep else 1
                    # `dtz` est du point de vue de l'adversaire.
                    our_wdl = -wdl_from_dtz(dtz, board.halfmove_clock)
                    reset_clock = 1 if board.halfmove_clock == 0 else 0
                    # Distance au prochain coup de remise à zéro : 1 si le coup remet le compteur
                    # à zéro, sinon 1 + |DTZ| adverse.
                    dist = 1 + (0 if reset_clock else abs(dtz))
                    if our_wdl > 0:
                        score = (3, non_rep, -dist, reset_clock, -abs(dtz))
                    elif our_wdl == 0:
                        if dtz < 0:
                            score = (2, non_rep, -dist, reset_clock, -abs(dtz))
                        elif dtz == 0:
                            score = (1, non_rep, 1, 0)
                        else:
                            score = (0.5, 0, dtz, 0)
                    else:
                        score = (0, 0, abs(dtz), 0)
            finally:
                board.pop()

            if best_score is None or score > best_score:
                best_score = score
                best_move = move

        if best_move is not None:
            self.hits += 1
        return best_move
