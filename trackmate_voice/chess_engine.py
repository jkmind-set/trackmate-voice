"""Local offline Stockfish UCI engine wrapper for TrackMate Chess Opponent mode.

Design constraints:
- Single lazy opponent process: starts only on the first opponent game,
  configured with Threads=1 and small Hash (32 MB) so ROS 2 and voice stay smooth.
- Clean shutdown on game end / service stop; restart-once on engine crash.
- Missing binary or crash raises EngineUnavailableError cleanly — never takes
  down arbitrator mode or the voice service.
- Rating emulation:
    * Elo >= effective UCI_Elo floor (max(1320, engine's UCI_Elo min; 1350 on
      Debian Stockfish 15.1)): uses calibrated UCI_LimitStrength=True + UCI_Elo.
    * Elo < effective UCI_Elo floor: NEVER sets a sub-floor UCI_Elo. Uses
      Skill Level + depth cap + human-like MultiPV blunder mix (labeled as
      approximate below the floor).
- Hints, draw evaluation, and post-game blunder review run in a SEPARATE
  short-lived full-strength engine instance so hint/review strength can never
  contaminate opponent engine options.
"""

from __future__ import annotations

import logging
import os
import random
import shutil
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

import chess
import chess.engine

log = logging.getLogger('trackmate-voice.chess.engine')

MIN_ELO = 400
MAX_ELO = 2850
DEFAULT_ELO = 1400
UCI_ELO_FLOOR_SPEC = 1320
DEFAULT_THREADS = 1
DEFAULT_HASH_MB = 32
DEFAULT_HINT_HASH_MB = 16
DEFAULT_MOVETIME_SEC = 0.6

_DEFAULT_STOCKFISH_CANDIDATES = (
    '/usr/games/stockfish',
    '/usr/local/bin/stockfish',
    '/usr/bin/stockfish',
)


class EngineUnavailableError(RuntimeError):
    """Raised when the local Stockfish binary is missing or cannot stay running."""


def clamp_elo(elo: int) -> int:
    return max(MIN_ELO, min(MAX_ELO, int(elo)))


def find_stockfish_binary(configured_path: str = '') -> str | None:
    """Locate the local Stockfish binary (checking Debian /usr/games too)."""
    if configured_path:
        expanded = os.path.expanduser(configured_path.strip())
        if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
            return expanded
    found = shutil.which('stockfish')
    if found:
        return found
    for cand in _DEFAULT_STOCKFISH_CANDIDATES:
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


@dataclass(frozen=True)
class SubFloorProfile:
    """Approximate human-like parameters for Elo below Stockfish's UCI_Elo floor."""

    skill_level: int
    depth: int
    blunder_prob: float
    max_blunder_drop_cp: int
    near_equal_window_cp: int


def sub_floor_profile_for_elo(elo: int) -> SubFloorProfile:
    """Map Elo < 1320 (or < engine UCI_Elo min) to Skill Level + depth + human blunder mix."""
    e = clamp_elo(elo)
    if e < 650:
        return SubFloorProfile(skill_level=0, depth=1, blunder_prob=0.40, max_blunder_drop_cp=420, near_equal_window_cp=80)
    if e < 850:
        return SubFloorProfile(skill_level=1, depth=2, blunder_prob=0.30, max_blunder_drop_cp=320, near_equal_window_cp=60)
    if e < 1050:
        return SubFloorProfile(skill_level=3, depth=3, blunder_prob=0.22, max_blunder_drop_cp=250, near_equal_window_cp=45)
    if e < 1200:
        return SubFloorProfile(skill_level=5, depth=4, blunder_prob=0.14, max_blunder_drop_cp=190, near_equal_window_cp=35)
    return SubFloorProfile(skill_level=7, depth=5, blunder_prob=0.08, max_blunder_drop_cp=140, near_equal_window_cp=25)


def _score_cp_pov(info: dict[str, Any], color: chess.Color) -> int:
    """Return centipawn score from `color`'s perspective (mates mapped to +/-10000)."""
    score = info.get('score')
    if score is None:
        return 0
    pov = score.pov(color)
    cp = pov.score(mate_score=10000)
    return int(cp) if cp is not None else 0


def describe_move_dictation(board_before: chess.Board, move: chess.Move) -> str:
    """Unambiguous slow-dictation phrasing with explicit from- and to-squares for a physical board."""
    piece_names = {
        chess.PAWN: 'pawn',
        chess.KNIGHT: 'knight',
        chess.BISHOP: 'bishop',
        chess.ROOK: 'rook',
        chess.QUEEN: 'queen',
        chess.KING: 'king',
    }
    from_sq = chess.square_name(move.from_square)
    to_sq = chess.square_name(move.to_square)

    if board_before.is_castling(move):
        if board_before.is_kingside_castling(move):
            rook_from = 'h1' if board_before.turn == chess.WHITE else 'h8'
            rook_to = 'f1' if board_before.turn == chess.WHITE else 'f8'
            text = f'castle kingside, king from {from_sq} to {to_sq} and rook from {rook_from} to {rook_to}'
        else:
            rook_from = 'a1' if board_before.turn == chess.WHITE else 'a8'
            rook_to = 'd1' if board_before.turn == chess.WHITE else 'd8'
            text = f'castle queenside, king from {from_sq} to {to_sq} and rook from {rook_from} to {rook_to}'
    else:
        piece = board_before.piece_at(move.from_square)
        pname = piece_names.get(piece.piece_type if piece else chess.PAWN, 'piece')
        is_cap = board_before.is_capture(move)
        is_ep = board_before.is_en_passant(move)
        if is_cap:
            text = f'{pname} from {from_sq} takes {to_sq}'
        else:
            text = f'{pname} from {from_sq} to {to_sq}'
        if is_ep:
            text += ', en passant'
        if move.promotion is not None:
            text += f', promoting to {piece_names[move.promotion]}'

    after = board_before.copy(stack=False)
    after.push(move)
    if after.is_checkmate():
        text += ', checkmate'
    elif after.is_check():
        text += ', check'
    return text


def _short_hint_reason(board: chess.Board, move: chess.Move, cp_pov: int, mate_in: int | None) -> str:
    """Build one concise plain-English reason for a hint move from deterministic eval + board facts."""
    after = board.copy(stack=False)
    after.push(move)
    if after.is_checkmate():
        return 'That delivers checkmate.'
    if mate_in is not None and mate_in > 0:
        return f'That forces checkmate in {mate_in}.'
    if board.is_castling(move):
        return 'That gets your king to safety and activates your rook.'
    if board.is_capture(move):
        if after.is_check():
            return 'That wins material with check.'
        return 'That captures a key target cleanly.'
    if after.is_check():
        return 'That gives check and keeps the initiative.'
    if cp_pov >= 200:
        return 'That keeps a clear winning advantage.'
    if cp_pov >= 60:
        return 'That improves your position with a slight edge.'
    if cp_pov <= -200:
        return 'That is the best defensive resource here.'
    return 'That keeps the position solid and balanced.'


class StockfishOpponentEngine:
    """Manages one lazy Stockfish opponent process + separate short-lived hint/review passes."""

    def __init__(
        self,
        *,
        binary_path: str = '',
        threads: int = DEFAULT_THREADS,
        hash_mb: int = DEFAULT_HASH_MB,
        movetime_sec: float = DEFAULT_MOVETIME_SEC,
        engine_factory: Callable[[str], Any] | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self._configured_path = binary_path
        self.threads = max(1, int(threads))
        self.hash_mb = max(16, min(64, int(hash_mb)))
        self.movetime_sec = max(0.1, float(movetime_sec))
        self._engine_factory = engine_factory or chess.engine.SimpleEngine.popen_uci
        self._rng = rng or random.Random()

        self._lock = threading.Lock()
        self._engine: Any | None = None
        self._resolved_path: str | None = None
        self._uci_elo_floor: int = UCI_ELO_FLOOR_SPEC
        self._uci_elo_max: int = MAX_ELO
        self._last_elo_configured: int | None = None
        self._engine_name: str = ''

    @property
    def uci_elo_floor(self) -> int:
        return self._uci_elo_floor

    @property
    def is_running(self) -> bool:
        return self._engine is not None

    @property
    def engine_name(self) -> str:
        return self._engine_name

    def _spawn_engine(self, *, hash_mb: int) -> Any:
        path = find_stockfish_binary(self._configured_path)
        if not path:
            raise EngineUnavailableError(
                'Stockfish binary was not found on this Pi (install `stockfish` or set TRACKMATE_STOCKFISH_PATH).'
            )
        try:
            eng = self._engine_factory(path)
        except Exception as exc:
            raise EngineUnavailableError(f'Failed to start Stockfish at {path}: {exc}') from exc

        self._resolved_path = path
        self._engine_name = str(getattr(eng, 'id', {}).get('name', 'Stockfish'))
        base_opts: dict[str, Any] = {}
        options = getattr(eng, 'options', {}) or {}
        if 'Threads' in options:
            base_opts['Threads'] = self.threads
        if 'Hash' in options:
            base_opts['Hash'] = hash_mb
        if base_opts:
            eng.configure(base_opts)

        elo_opt = options.get('UCI_Elo')
        if elo_opt is not None:
            opt_min = getattr(elo_opt, 'min', None)
            opt_max = getattr(elo_opt, 'max', None)
            if isinstance(opt_min, int):
                self._uci_elo_floor = max(UCI_ELO_FLOOR_SPEC, opt_min)
            if isinstance(opt_max, int):
                self._uci_elo_max = opt_max
        return eng

    def _ensure_opponent_engine(self) -> Any:
        if self._engine is None:
            self._engine = self._spawn_engine(hash_mb=self.hash_mb)
            self._last_elo_configured = None
            log.info(
                '[CHESS-ENGINE] Started %s (%s, Threads=%d, Hash=%dMB, UCI_Elo_floor=%d)',
                self._engine_name,
                self._resolved_path,
                self.threads,
                self.hash_mb,
                self._uci_elo_floor,
            )
        return self._engine

    def ensure_available(self) -> dict[str, Any]:
        """Lazily start the opponent engine and return metadata (raises EngineUnavailableError on failure)."""
        with self._lock:
            self._ensure_opponent_engine()
            return {
                'name': self._engine_name,
                'path': self._resolved_path,
                'uci_elo_floor': self._uci_elo_floor,
                'uci_elo_max': self._uci_elo_max,
            }

    def close(self) -> None:
        """Cleanly shut down the opponent Stockfish process."""
        with self._lock:
            self._close_locked()

    def _close_locked(self) -> None:
        if self._engine is not None:
            try:
                self._engine.quit()
            except Exception:
                try:
                    self._engine.close()
                except Exception:
                    pass
            self._engine = None
            self._last_elo_configured = None
            log.info('[CHESS-ENGINE] Opponent Stockfish process stopped cleanly')

    def _configure_opponent_strength(self, eng: Any, elo: int) -> bool:
        """Configure opponent engine for `elo`. Returns True if calibrated UCI_Elo was used."""
        target = clamp_elo(elo)
        options = getattr(eng, 'options', {}) or {}
        if target >= self._uci_elo_floor:
            cfg: dict[str, Any] = {}
            if 'UCI_LimitStrength' in options:
                cfg['UCI_LimitStrength'] = True
            if 'UCI_Elo' in options:
                cfg['UCI_Elo'] = min(target, self._uci_elo_max)
            if cfg:
                eng.configure(cfg)
            self._last_elo_configured = target
            return True

        # Below UCI_Elo floor: NEVER set UCI_Elo — use Skill Level + depth + MultiPV blunder mix.
        profile = sub_floor_profile_for_elo(target)
        cfg = {}
        if 'UCI_LimitStrength' in options:
            cfg['UCI_LimitStrength'] = False
        if 'Skill Level' in options:
            cfg['Skill Level'] = profile.skill_level
        if cfg:
            eng.configure(cfg)
        self._last_elo_configured = target
        return False

    def _pick_move_calibrated(self, eng: Any, board: chess.Board, elo: int) -> chess.Move:
        # Optional light variety in the opening / near-equal positions (within 15 cp)
        # without ever weakening below the calibrated UCI_Elo band.
        if len(board.move_stack) < 4 and board.legal_moves.count() >= 2:
            try:
                infos = eng.analyse(
                    board,
                    chess.engine.Limit(time=min(0.45, self.movetime_sec)),
                    multipv=3,
                )
                if isinstance(infos, dict):
                    infos = [infos]
                candidates: list[tuple[chess.Move, int]] = []
                for info in infos:
                    pv = info.get('pv')
                    if pv and pv[0] in board.legal_moves:
                        candidates.append((pv[0], _score_cp_pov(info, board.turn)))
                if len(candidates) >= 2:
                    best_cp = candidates[0][1]
                    near_equal = [m for m, cp in candidates if (best_cp - cp) <= 15]
                    if len(near_equal) >= 2:
                        return self._rng.choice(near_equal)
            except chess.engine.EngineTerminatedError:
                raise
            except Exception:
                pass

        res = eng.play(board, chess.engine.Limit(time=self.movetime_sec))
        if res.move is None or res.move not in board.legal_moves:
            raise EngineUnavailableError('Stockfish returned no legal move.')
        return res.move

    def _pick_move_sub_floor(self, eng: Any, board: chess.Board, elo: int) -> chess.Move:
        profile = sub_floor_profile_for_elo(elo)
        legal_count = board.legal_moves.count()
        k = min(5, legal_count)
        infos = eng.analyse(
            board,
            chess.engine.Limit(depth=profile.depth, time=min(0.45, self.movetime_sec)),
            multipv=k,
        )
        if isinstance(infos, dict):
            infos = [infos]

        ranked: list[tuple[chess.Move, int]] = []
        for info in infos:
            pv = info.get('pv')
            if pv and pv[0] in board.legal_moves:
                ranked.append((pv[0], _score_cp_pov(info, board.turn)))

        if not ranked:
            res = eng.play(board, chess.engine.Limit(depth=profile.depth, time=0.3))
            if res.move is None:
                raise EngineUnavailableError('Stockfish returned no legal move.')
            return res.move

        best_move, best_cp = ranked[0]
        if len(ranked) == 1:
            return best_move

        # Human-like blunder mix: occasionally choose a plausible-but-worse MultiPV move
        # (never pure random-legal, avoiding hanging immediate mate unless already lost).
        if self._rng.random() < profile.blunder_prob:
            plausible_worse = [
                m
                for m, cp in ranked[1:]
                if 25 <= (best_cp - cp) <= profile.max_blunder_drop_cp and cp > -9000
            ]
            if plausible_worse:
                return self._rng.choice(plausible_worse)

        # Otherwise choose among near-equal top moves for natural variety
        near_equal = [m for m, cp in ranked if (best_cp - cp) <= profile.near_equal_window_cp]
        return self._rng.choice(near_equal) if near_equal else best_move

    def choose_move(self, board: chess.Board, elo: int) -> tuple[chess.Move, dict[str, Any]]:
        """Pick TrackMate's move at target `elo`, restarting the engine once on crash."""
        target = clamp_elo(elo)
        with self._lock:
            last_exc: Exception | None = None
            for attempt in range(2):
                try:
                    eng = self._ensure_opponent_engine()
                    t0 = time.monotonic()
                    used_uci_elo = self._configure_opponent_strength(eng, target)
                    if used_uci_elo:
                        move = self._pick_move_calibrated(eng, board, target)
                    else:
                        move = self._pick_move_sub_floor(eng, board, target)
                    dt_ms = (time.monotonic() - t0) * 1000.0
                    log.info(
                        '[CHESS-ENGINE] Chose %s (elo=%d, uci_elo=%s, %.0fms)',
                        move.uci(),
                        target,
                        used_uci_elo,
                        dt_ms,
                    )
                    return move, {
                        'elo': target,
                        'used_uci_elo': used_uci_elo,
                        'approximate': not used_uci_elo,
                        'latency_ms': round(dt_ms),
                    }
                except EngineUnavailableError:
                    raise
                except Exception as exc:
                    last_exc = exc
                    log.warning(
                        '[CHESS-ENGINE] Opponent engine failed (attempt %d/2): %r — restarting once',
                        attempt + 1,
                        exc,
                    )
                    self._close_locked()
            raise EngineUnavailableError(f'Stockfish crashed and could not restart: {last_exc}')

    def _run_full_strength(self, fn: Callable[[Any], Any]) -> Any:
        """Run a short-lived full-strength pass in a SEPARATE engine instance.

        Never touches or mutates the opponent engine's options.
        """
        eng = self._spawn_engine(hash_mb=DEFAULT_HINT_HASH_MB)
        try:
            options = getattr(eng, 'options', {}) or {}
            cfg: dict[str, Any] = {}
            if 'UCI_LimitStrength' in options:
                cfg['UCI_LimitStrength'] = False
            if 'Skill Level' in options:
                cfg['Skill Level'] = 20
            if cfg:
                eng.configure(cfg)
            return fn(eng)
        finally:
            try:
                eng.quit()
            except Exception:
                try:
                    eng.close()
                except Exception:
                    pass

    def get_hint(self, board: chess.Board, time_sec: float = 0.7) -> dict[str, Any]:
        """Analyze at full strength in a separate engine instance and return a labelled hint."""
        if board.is_game_over():
            return {'ok': False, 'announcement': 'The game is already over.'}

        def _analyze(eng: Any) -> dict[str, Any]:
            info = eng.analyse(board, chess.engine.Limit(time=time_sec))
            if isinstance(info, list):
                info = info[0]
            pv = info.get('pv') or []
            if not pv or pv[0] not in board.legal_moves:
                raise EngineUnavailableError('Hint engine returned no legal move.')
            best_move = pv[0]
            score = info.get('score')
            pov = score.pov(board.turn) if score is not None else None
            mate_in = pov.mate() if pov is not None else None
            cp_pov = _score_cp_pov(info, board.turn)
            dictation = describe_move_dictation(board, best_move)
            reason = _short_hint_reason(board, best_move, cp_pov, mate_in)
            return {
                'ok': True,
                'is_hint': True,
                'move_uci': best_move.uci(),
                'move_san': board.san(best_move),
                'dictation': dictation,
                'eval_cp': cp_pov,
                'reason': reason,
                'announcement': f'Hint: {dictation}. {reason}',
            }

        return self._run_full_strength(_analyze)

    def evaluate_draw_offer(self, board: chess.Board, engine_color: chess.Color) -> dict[str, Any]:
        """Evaluate whether TrackMate should accept or decline a draw offer (separate full-strength pass)."""

        def _eval(eng: Any) -> dict[str, Any]:
            info = eng.analyse(board, chess.engine.Limit(time=0.45))
            if isinstance(info, list):
                info = info[0]
            cp = _score_cp_pov(info, engine_color)
            accept = cp <= 30  # Accept if equal or worse for TrackMate; decline if clearly better
            return {'accept': accept, 'eval_cp': cp}

        return self._run_full_strength(_eval)

    def analyze_blunders(
        self,
        moves: list[chess.Move],
        white_player: str,
        black_player: str,
        max_points: int = 3,
    ) -> list[dict[str, Any]]:
        """Full-strength post-game review returning top 2-3 turning points by eval swing."""
        if not moves:
            return []

        def _review(eng: Any) -> list[dict[str, Any]]:
            b = chess.Board()
            evals: list[tuple[int, chess.Move | None]] = []
            # Cap per-ply time so even long games finish in a few seconds
            per_ply_time = min(0.15, 3.5 / max(1, len(moves)))
            limit = chess.engine.Limit(depth=10, time=per_ply_time)

            info0 = eng.analyse(b, limit)
            if isinstance(info0, list):
                info0 = info0[0]
            best0 = (info0.get('pv') or [None])[0]
            evals.append((_score_cp_pov(info0, chess.WHITE), best0))

            swings: list[dict[str, Any]] = []
            for idx, mv in enumerate(moves):
                mover_color = b.turn
                mover_name = white_player if mover_color == chess.WHITE else black_player
                move_num = (idx // 2) + 1
                played_plain = describe_move_dictation(b, mv)
                prev_white_cp, best_mv = evals[-1]
                best_plain = describe_move_dictation(b, best_mv) if (best_mv and best_mv in b.legal_moves) else ''

                b.push(mv)
                if b.is_checkmate():
                    cur_white_cp = 10000 if mover_color == chess.WHITE else -10000
                    next_best = None
                elif b.is_game_over():
                    cur_white_cp = 0
                    next_best = None
                else:
                    info = eng.analyse(b, limit)
                    if isinstance(info, list):
                        info = info[0]
                    cur_white_cp = _score_cp_pov(info, chess.WHITE)
                    next_best = (info.get('pv') or [None])[0]
                evals.append((cur_white_cp, next_best))

                # Drop from the mover's perspective (positive = mover got worse)
                if mover_color == chess.WHITE:
                    loss_cp = prev_white_cp - cur_white_cp
                else:
                    loss_cp = cur_white_cp - prev_white_cp

                if loss_cp >= 150 and best_mv != mv:
                    pawns = round(min(loss_cp, 1500) / 100.0, 1)
                    note = f'Move {move_num} ({mover_name} played {played_plain}): dropped about {pawns:.1f} pawns'
                    if best_plain:
                        note += f'; {best_plain} was stronger.'
                    else:
                        note += '.'
                    swings.append(
                        {
                            'ply': idx + 1,
                            'move_number': move_num,
                            'player': mover_name,
                            'loss_cp': loss_cp,
                            'summary': note,
                        }
                    )

            swings.sort(key=lambda s: s['loss_cp'], reverse=True)
            top = swings[:max_points]
            top.sort(key=lambda s: s['ply'])
            return top

        return self._run_full_strength(_review)
