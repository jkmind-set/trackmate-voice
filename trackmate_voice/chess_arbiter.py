"""Deterministic chess arbitrator backend for TrackMate Voice (v1, voice moves).

Tracks physical-board games via `python-chess` completely offline:
- Parses spoken moves ("e four", "knight f3", "bishop takes c6", "castle kingside",
  disambiguations, promotions).
- Validates legality deterministically and gives plain-English reasons for illegal moves.
- Detects check, checkmate, stalemate, insufficient material, threefold repetition,
  and the fifty-move rule.
- Supports undo (including reopening after checkmate), mid-game queries, resignation,
  agreed draw, and PGN logging on game end (move list only — never logs side-talk).
- Session-scoped only in v1 (does not persist across service restarts).
"""

from __future__ import annotations

import datetime
import logging
import re
from typing import Any

import chess
import chess.pgn

from .chess_engine import (
    DEFAULT_ELO,
    EngineUnavailableError,
    StockfishOpponentEngine,
    clamp_elo,
    describe_move_dictation,
)

log = logging.getLogger('trackmate-voice.chess')

PIECE_NAMES: dict[int, str] = {
    chess.PAWN: 'Pawn',
    chess.KNIGHT: 'Knight',
    chess.BISHOP: 'Bishop',
    chess.ROOK: 'Rook',
    chess.QUEEN: 'Queen',
    chess.KING: 'King',
}

_SPOKEN_PIECES: dict[str, int] = {
    'pawn': chess.PAWN,
    'knight': chess.KNIGHT,
    'night': chess.KNIGHT,
    'horse': chess.KNIGHT,
    'bishop': chess.BISHOP,
    'rook': chess.ROOK,
    'tower': chess.ROOK,
    'queen': chess.QUEEN,
    'king': chess.KING,
}

_PROMO_PIECES: dict[str, int] = {
    'queen': chess.QUEEN,
    'q': chess.QUEEN,
    'rook': chess.ROOK,
    'r': chess.ROOK,
    'bishop': chess.BISHOP,
    'b': chess.BISHOP,
    'knight': chess.KNIGHT,
    'night': chess.KNIGHT,
    'n': chess.KNIGHT,
}

_RANK_WORDS: dict[str, str] = {
    '1': '1',
    'one': '1',
    'won': '1',
    '2': '2',
    'two': '2',
    'too': '2',
    '3': '3',
    'three': '3',
    '4': '4',
    'four': '4',
    'for': '4',
    '5': '5',
    'five': '5',
    '6': '6',
    'six': '6',
    '7': '7',
    'seven': '7',
    '8': '8',
    'eight': '8',
    'ate': '8',
}

_FILES = set('abcdefgh')
_RANKS = set('12345678')

# Spoken single-word letters ASR sometimes produces for chess files
_FILE_ALIASES: dict[str, str] = {
    'a': 'a',
    'b': 'b',
    'bee': 'b',
    'be': 'b',
    'c': 'c',
    'see': 'c',
    'sea': 'c',
    'd': 'd',
    'dee': 'd',
    'e': 'e',
    'f': 'f',
    'g': 'g',
    'gee': 'g',
    'h': 'h',
    'aitch': 'h',
}

MAX_SPOKEN_MOVE_LIST = 16


def _normalize_utterance(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9\-\=\s]", ' ', (text or ''))
    return ' '.join(cleaned.split())


def _tokenize_spoken(text: str) -> list[str]:
    cleaned = re.sub(r"[^a-z0-9\s]", ' ', (text or '').lower())
    return cleaned.split()


def _extract_squares(tokens: list[str]) -> list[tuple[int, int, str]]:
    """Extract board squares from spoken tokens as (start_idx, end_idx, 'e4').

    Handles compact ('e4'), split ('e', '4'), and spoken-rank ('e', 'four') forms.
    Avoids converting preposition 'to' in 'pawn to e4' unless immediately preceded by a file.
    """
    out: list[tuple[int, int, str]] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if len(tok) == 2 and tok[0] in _FILES and tok[1] in _RANKS:
            out.append((i, i + 1, tok))
            i += 1
            continue
        file_ch = _FILE_ALIASES.get(tok)
        if file_ch and (i + 1) < n:
            nxt = tokens[i + 1]
            # Handle 'e 4' / 'e four' / 'e two' (but don't turn 'knight b to d7' into 'b2'!)
            if nxt in _RANK_WORDS:
                out.append((i, i + 2, f'{file_ch}{_RANK_WORDS[nxt]}'))
                i += 2
                continue
        i += 1
    return out


def _detect_castle(tokens: list[str]) -> str:
    """Return 'kingside' | 'queenside' | 'any' | ''."""
    joined = ' '.join(tokens)
    if re.search(r'\b(o o o|0 0 0|zero zero zero)\b', joined):
        return 'queenside'
    if re.search(r'\b(o o|0 0|zero zero)\b', joined):
        return 'kingside'
    if 'castle' in tokens or 'castles' in tokens or 'castling' in tokens:
        if any(w in tokens for w in ('queenside', 'queen', 'long')):
            return 'queenside'
        if any(w in tokens for w in ('kingside', 'king', 'short')):
            return 'kingside'
        return 'any'
    if 'kingside' in tokens:
        return 'kingside'
    if 'queenside' in tokens:
        return 'queenside'
    return ''


def describe_move_plain(board_before: chess.Board, move: chess.Move) -> str:
    """Render a chess.Move in compact plain English (e.g., 'Knight takes c6, check')."""
    if board_before.is_castling(move):
        text = 'Castles kingside' if board_before.is_kingside_castling(move) else 'Castles queenside'
    else:
        piece = board_before.piece_at(move.from_square)
        piece_name = PIECE_NAMES.get(piece.piece_type if piece else chess.PAWN, 'Piece')
        to_sq = chess.square_name(move.to_square)
        is_cap = board_before.is_capture(move)
        is_ep = board_before.is_en_passant(move)
        verb = 'takes' if is_cap else 'to'
        text = f'{piece_name} {verb} {to_sq}'
        if is_ep:
            text += ', en passant'
        if move.promotion is not None:
            promo_name = PIECE_NAMES[move.promotion].lower()
            text += f', promotes to {promo_name}'

    board_after = board_before.copy(stack=False)
    board_after.push(move)
    if board_after.is_check() and not board_after.is_checkmate():
        text += ', check'
    return text


def _explain_illegal_castle(board: chess.Board, side: str) -> str:
    if board.is_check():
        return 'You cannot castle while in check.'
    king_sq = board.king(board.turn)
    if king_sq is None:
        return 'Castling is not legal from here.'

    want_ks = side in ('kingside', 'any')
    want_qs = side in ('queenside', 'any')
    has_ks_right = board.has_kingside_castling_rights(board.turn)
    has_qs_right = board.has_queenside_castling_rights(board.turn)

    if want_ks and not want_qs and not has_ks_right:
        return 'You no longer have kingside castling rights.'
    if want_qs and not want_ks and not has_qs_right:
        return 'You no longer have queenside castling rights.'
    if not has_ks_right and not has_qs_right:
        return 'You no longer have castling rights.'

    rank = chess.square_rank(king_sq)
    enemy = not board.turn
    checks: list[tuple[str, list[int], list[int]]] = []
    if want_ks and has_ks_right:
        checks.append(
            (
                'kingside',
                [chess.square(5, rank), chess.square(6, rank)],
                [chess.square(5, rank), chess.square(6, rank)],
            )
        )
    if want_qs and has_qs_right:
        checks.append(
            (
                'queenside',
                [chess.square(3, rank), chess.square(2, rank), chess.square(1, rank)],
                [chess.square(3, rank), chess.square(2, rank)],
            )
        )

    for label, empty_sqs, safe_sqs in checks:
        if any(board.piece_at(sq) is not None for sq in empty_sqs):
            return f'Pieces are in the way of {label} castling.'
        if any(board.is_attacked_by(enemy, sq) for sq in safe_sqs):
            return f'You cannot castle {label} through or into check.'

    return 'Castling is not legal in this position.'


def _explain_illegal_move(
    board: chess.Board,
    piece_type: int | None,
    to_sq: int,
    from_sq: int | None,
    from_file: int | None,
    from_rank: int | None,
) -> str:
    """Return a concise, accurate deterministic explanation for why a move is illegal."""
    # 1. Check if a matching move is pseudo-legal (geometrically valid, illegal only due to check)
    for m in board.pseudo_legal_moves:
        if m.to_square != to_sq:
            continue
        if from_sq is not None and m.from_square != from_sq:
            continue
        if from_file is not None and chess.square_file(m.from_square) != from_file:
            continue
        if from_rank is not None and chess.square_rank(m.from_square) != from_rank:
            continue
        pt = board.piece_type_at(m.from_square)
        if piece_type is not None and pt != piece_type:
            continue
        if piece_type is None and from_sq is None and pt != chess.PAWN:
            continue
        return 'That leaves your king in check.'

    sq_name = chess.square_name(to_sq)
    occ = board.piece_at(to_sq)
    if occ is not None and occ.color == board.turn:
        return f'Your own {PIECE_NAMES[occ.piece_type].lower()} is already on {sq_name}.'

    effective_pt = piece_type if piece_type is not None else (
        board.piece_type_at(from_sq) if from_sq is not None else chess.PAWN
    )
    if effective_pt == chess.PAWN:
        # Check if user tried moving a pawn 3+ squares on the same file
        to_file = chess.square_file(to_sq)
        to_rank = chess.square_rank(to_sq)
        own_pawns = [
            sq for sq in board.pieces(chess.PAWN, board.turn)
            if chess.square_file(sq) == (from_file if from_file is not None else to_file)
        ]
        if own_pawns:
            direction = 1 if board.turn == chess.WHITE else -1
            for psq in own_pawns:
                delta = (to_rank - chess.square_rank(psq)) * direction
                if delta >= 3:
                    return f'A pawn cannot move that far to {sq_name}.'
        return f'No pawn can legally move to {sq_name} from here.'

    pname = PIECE_NAMES.get(effective_pt or chess.PAWN, 'piece').lower()
    if from_sq is not None and board.piece_at(from_sq) is None:
        return f'There is no piece on {chess.square_name(from_sq)}.'
    return f'The {pname} cannot reach {sq_name} from here.'


class ChessArbiterManager:
    """Session-scoped deterministic chess arbitrator & Stockfish opponent for physical-board play."""

    def __init__(
        self,
        *,
        default_elo: int = DEFAULT_ELO,
        stockfish_path: str = '',
        engine: StockfishOpponentEngine | None = None,
    ) -> None:
        self.active: bool = False
        self.mode: str = 'arbitrator'  # 'arbitrator' | 'opponent'
        self.awaiting_players: bool = False
        self.white_player: str = 'White'
        self.black_player: str = 'Black'
        self.human_color: chess.Color = chess.WHITE
        self.engine_color: chess.Color = chess.BLACK
        self.default_elo: int = clamp_elo(default_elo)
        self.elo: int = self.default_elo
        self.board: chess.Board = chess.Board()
        self.plain_history: list[str] = []
        self.san_history: list[str] = []
        self.game_over: bool = False
        self.result: str | None = None
        self.termination: str | None = None
        self.pgn_logged: bool = False
        self.pending_disambiguation: list[chess.Move] = []
        self.pending_promotion: tuple[int, int] | None = None
        self.pending_engine_move: dict[str, Any] | None = None
        self._last_game_moves: list[chess.Move] = []
        self.engine: StockfishOpponentEngine = engine or StockfishOpponentEngine(
            binary_path=stockfish_path
        )

    def _side_name(self, color: chess.Color) -> str:
        return self.white_player if color == chess.WHITE else self.black_player

    def _color_word(self, color: chess.Color) -> str:
        return 'White' if color == chess.WHITE else 'Black'

    def close_engine(self) -> None:
        """Cleanly terminate the lazy Stockfish process if running."""
        self.engine.close()

    def reset(self, *, close_engine: bool = False) -> None:
        """Clear all session state cleanly so nothing leaks into normal conversation."""
        self.active = False
        self.mode = 'arbitrator'
        self.awaiting_players = False
        self.white_player = 'White'
        self.black_player = 'Black'
        self.human_color = chess.WHITE
        self.engine_color = chess.BLACK
        self.elo = self.default_elo
        self.board = chess.Board()
        self.plain_history.clear()
        self.san_history.clear()
        self.game_over = False
        self.result = None
        self.termination = None
        self.pgn_logged = False
        self.pending_disambiguation.clear()
        self.pending_promotion = None
        self.pending_engine_move = None
        self._last_game_moves.clear()
        if close_engine:
            self.close_engine()

    def resume_summary(self) -> dict[str, Any] | None:
        """Return compact deterministic state for re-seeding after a cloud WebSocket drop."""
        if not self.active or self.game_over:
            return None
        if self.mode == 'opponent':
            if self.pending_engine_move is not None:
                dictation = self.pending_engine_move['dictation']
                return {
                    'active': True,
                    'announcement': f'Back — my move is still {dictation}. Say done when played.',
                    'context': (
                        f'Chess Opponent mode is ALREADY ACTIVE in local memory (you are playing at Elo {self.elo}): '
                        f'White={self.white_player}, Black={self.black_player}, '
                        f'half_moves={len(self.board.move_stack)}, FEN="{self.board.fen()}". '
                        f'TrackMate has a PENDING dictated move waiting for confirmation: "{dictation}". '
                        'Wait for "done" (confirm_chess_move) or "repeat" before accepting a new move.'
                    ),
                    'player_to_move': self._side_name(self.human_color),
                    'half_moves_played': len(self.board.move_stack),
                }
            in_check = self.board.is_check()
            last_move = self.plain_history[-1] if self.plain_history else 'none'
            ann = 'Back — your move, in check.' if in_check else 'Back — your move.'
            return {
                'active': True,
                'announcement': ann,
                'context': (
                    f'Chess Opponent mode is ALREADY ACTIVE in local memory (TrackMate Elo={self.elo}): '
                    f'White={self.white_player}, Black={self.black_player}, '
                    f'half_moves={len(self.board.move_stack)}, last_move="{last_move}", '
                    f'in_check={in_check}, FEN="{self.board.fen()}". '
                    'It is the human player\'s turn. Continue calling the chess tools normally.'
                ),
                'player_to_move': self._side_name(self.human_color),
                'half_moves_played': len(self.board.move_stack),
            }
        if self.awaiting_players:
            return {
                'active': True,
                'announcement': 'Back — who is playing White and who is playing Black?',
                'context': (
                    'Chess Arbitrator mode is active and awaiting player names (White and Black). '
                    'No moves have been played yet.'
                ),
            }
        player = self._side_name(self.board.turn)
        side = self._color_word(self.board.turn)
        in_check = self.board.is_check()
        last_move = self.plain_history[-1] if self.plain_history else 'none'
        if self.pending_promotion is not None:
            ann = 'Back — promote to queen?'
            pending_note = ' Pending promotion confirmation ("Promote to queen?").'
        elif self.pending_disambiguation:
            opts = [chess.square_name(m.from_square) for m in self.pending_disambiguation]
            ann = f'Back — which piece: {" or ".join(opts)}?'
            pending_note = f' Pending disambiguation between {", ".join(opts)}.'
        else:
            ann = f'Back — {player} to move, in check.' if in_check else f'Back — {player} to move.'
            pending_note = ''
        ctx = (
            f'Chess Arbitrator mode is ALREADY ACTIVE in local memory: '
            f'White={self.white_player}, Black={self.black_player}, '
            f'half_moves={len(self.board.move_stack)}, last_move="{last_move}", '
            f'to_move={player} ({side}), in_check={in_check}, FEN="{self.board.fen()}".'
            f'{pending_note} Continue calling the chess tools normally.'
        )
        return {
            'active': True,
            'announcement': ann,
            'context': ctx,
            'player_to_move': player,
            'half_moves_played': len(self.board.move_stack),
        }

    def export_pgn(self) -> str:
        """Render clean PGN string containing headers and move list only (no side-talk)."""
        game = chess.pgn.Game.from_board(self.board)
        game.headers['Event'] = 'TrackMate Physical Board'
        game.headers['Site'] = 'Home'
        game.headers['Date'] = datetime.date.today().strftime('%Y.%m.%d')
        game.headers['White'] = self.white_player
        game.headers['Black'] = self.black_player
        game.headers['Result'] = self.result or self.board.result(claim_draw=True) if self.game_over else '*'
        exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
        return game.accept(exporter).strip()

    def _log_pgn_once(self) -> str:
        pgn = self.export_pgn()
        if not self.pgn_logged and self.board.move_stack:
            self.pgn_logged = True
            log.info('[CHESS] Game PGN:\n%s', pgn)
        return pgn

    def start_opponent_game(
        self,
        human_color: str = 'white',
        elo: int | None = None,
        human_name: str = 'John',
    ) -> dict[str, Any]:
        """Enter solo opponent mode against local Stockfish (defaults: John=White, Elo from config)."""
        try:
            meta = self.engine.ensure_available()
        except EngineUnavailableError as exc:
            log.warning('[CHESS] Opponent mode unavailable: %s', exc)
            return {
                'ok': False,
                'active': self.active,
                'engine_unavailable': True,
                'announcement': (
                    'Stockfish is unavailable right now, so I cannot play as an opponent. '
                    'Arbitrator mode still works normally.'
                ),
                'error': str(exc),
            }

        self.reset(close_engine=False)
        self.active = True
        self.mode = 'opponent'
        col_raw = (human_color or 'white').strip().lower()
        if col_raw in ('black', 'b'):
            self.human_color = chess.BLACK
            self.engine_color = chess.WHITE
            self.white_player = 'TrackMate'
            self.black_player = (human_name or 'John').strip().title()
        else:
            self.human_color = chess.WHITE
            self.engine_color = chess.BLACK
            self.white_player = (human_name or 'John').strip().title()
            self.black_player = 'TrackMate'

        try:
            chosen_elo = clamp_elo(int(elo)) if elo is not None and str(elo).strip() != '' else self.default_elo
        except (TypeError, ValueError):
            chosen_elo = self.default_elo
        self.elo = chosen_elo

        approx = self.elo < self.engine.uci_elo_floor
        approx_note = f' (approximate below {self.engine.uci_elo_floor})' if approx else ''
        dial_note = 'Treat the rating as a dial we can tune stronger or weaker anytime.'

        log.info(
            '[CHESS] Opponent game started: White=%s Black=%s Elo=%d (approx=%s, engine=%s)',
            self.white_player,
            self.black_player,
            self.elo,
            approx,
            meta.get('name', 'Stockfish'),
        )

        if self.human_color == chess.WHITE:
            ann = f'You are White, I am Black at {self.elo}{approx_note}. {dial_note} Your move.'
            return {
                'ok': True,
                'active': True,
                'mode': 'opponent',
                'human_color': 'white',
                'engine_color': 'black',
                'white_player': self.white_player,
                'black_player': self.black_player,
                'elo': self.elo,
                'approximate': approx,
                'pending_engine_confirmation': False,
                'announcement': ann,
            }

        # Human is Black -> TrackMate (White) dictates opening move and WAITS for "Done"
        intro = f'You are Black, I am White at {self.elo}{approx_note}. {dial_note}'
        reply = self._compute_pending_engine_move(prefix=intro)
        reply.update(
            {
                'active': True,
                'mode': 'opponent',
                'human_color': 'black',
                'engine_color': 'white',
                'white_player': self.white_player,
                'black_player': self.black_player,
                'elo': self.elo,
                'approximate': approx,
            }
        )
        return reply

    def _compute_pending_engine_move(self, prefix: str = '') -> dict[str, Any]:
        """Compute Stockfish's reply and hold it pending until John confirms 'Done' on the board."""
        if self.pending_engine_move is not None:
            p = self.pending_engine_move
            return {
                'ok': True,
                'accepted': True,
                'pending_engine_confirmation': True,
                'engine_move_uci': p['uci'],
                'engine_move_san': p['san'],
                'engine_move_dictation': p['dictation'],
                'announcement': f'My move: {p["dictation"]}. Say done when played.',
            }
        try:
            eng_move, meta = self.engine.choose_move(self.board, elo=self.elo)
        except EngineUnavailableError as exc:
            log.error('[CHESS] Stockfish failed mid-game: %s', exc)
            # Roll back the human move if the board is stranded on the engine's turn
            rolled_back = False
            if self.board.turn == self.engine_color and len(self.board.move_stack) > 0:
                self.board.pop()
                rolled_back = True
            return {
                'ok': False,
                'accepted': False,
                'rolled_back': rolled_back,
                'engine_unavailable': True,
                'error': str(exc),
                'announcement': (
                    'Stockfish stopped responding, so I rolled back your last move — '
                    'you can try again or switch to arbitrator mode.'
                    if rolled_back
                    else 'Stockfish stopped responding, so I cannot make a reply right now. Arbitrator mode still works.'
                ),
            }

        dictation = describe_move_dictation(self.board, eng_move)
        san = self.board.san(eng_move)
        plain = describe_move_plain(self.board, eng_move)
        self.pending_engine_move = {
            'move': eng_move,
            'uci': eng_move.uci(),
            'san': san,
            'plain': plain,
            'dictation': dictation,
            'meta': meta,
        }
        head = f'{prefix}. ' if prefix else ''
        ann = f'{head}My move: {dictation}. Say done when played.'
        log.info(
            '[CHESS] Engine pending move: %s (%s) — awaiting "done" confirmation',
            san,
            eng_move.uci(),
        )
        return {
            'ok': True,
            'accepted': True,
            'pending_engine_confirmation': True,
            'engine_move_uci': eng_move.uci(),
            'engine_move_san': san,
            'engine_move_plain': plain,
            'engine_move_dictation': dictation,
            'engine_meta': meta,
            'announcement': ann,
        }

    def confirm_engine_move(self, action: str = 'done') -> dict[str, Any]:
        """Handle 'Done'/'Played'/'Okay' or 'Repeat' for TrackMate's pending dictated move."""
        if not self.active or self.mode != 'opponent':
            return {
                'ok': False,
                'announcement': 'No opponent chess game is active right now.',
            }
        if self.pending_engine_move is None:
            return {
                'ok': False,
                'pending_engine_confirmation': False,
                'announcement': 'No move is waiting for confirmation. Your move.',
            }

        act = (action or 'done').strip().lower()
        p = self.pending_engine_move
        if 'repeat' in act or 'again' in act:
            return {
                'ok': True,
                'pending_engine_confirmation': True,
                'engine_move_uci': p['uci'],
                'engine_move_san': p['san'],
                'engine_move_dictation': p['dictation'],
                'announcement': f'My move: {p["dictation"]}. Say done when played.',
            }

        # Confirm: commit the dictated move onto the authoritative board!
        move = p['move']
        if move not in self.board.legal_moves:
            self.pending_engine_move = None
            return {
                'ok': False,
                'announcement': 'That pending move is no longer legal. Say undo or check the board.',
            }
        self.pending_engine_move = None
        self.board.push(move)
        self.plain_history.append(p['plain'])
        self.san_history.append(p['san'])
        log.info(
            '[CHESS] Confirmed engine move #%d: %s (%s) -> human to move',
            len(self.board.move_stack),
            p['san'],
            p['uci'],
        )

        if self.board.is_checkmate():
            self.game_over = True
            self.result = '1-0' if self.engine_color == chess.WHITE else '0-1'
            self.termination = 'checkmate'
            self._last_game_moves = list(self.board.move_stack)
            pgn = self._log_pgn_once()
            return {
                'ok': True,
                'confirmed': True,
                'checkmate': True,
                'game_over': True,
                'result': self.result,
                'winner': 'TrackMate',
                'pgn': pgn,
                'announcement': 'Checkmate. TrackMate wins. Would you like a short blunder review?',
            }

        draw_reason, draw_ann = self._check_board_draw(p['plain'])
        if draw_reason:
            self.game_over = True
            self.result = '1/2-1/2'
            self.termination = draw_reason
            self._last_game_moves = list(self.board.move_stack)
            pgn = self._log_pgn_once()
            return {
                'ok': True,
                'confirmed': True,
                'draw': True,
                'game_over': True,
                'result': self.result,
                'termination': draw_reason,
                'pgn': pgn,
                'announcement': f'{draw_ann} Would you like a short blunder review?',
            }

        in_check = self.board.is_check()
        ann = 'Confirmed. You are in check. Your move.' if in_check else 'Confirmed. Your move.'
        return {
            'ok': True,
            'confirmed': True,
            'pending_engine_confirmation': False,
            'in_check': in_check,
            'game_over': False,
            'side_to_move': self._color_word(self.board.turn).lower(),
            'player_to_move': self._side_name(self.board.turn),
            'announcement': ann,
        }

    def adjust_rating(self, direction: str = '', elo: int | None = None) -> dict[str, Any]:
        """Adjust opponent strength mid-game ('stronger' +100, 'weaker' -100, or explicit Elo)."""
        if not self.active or self.mode != 'opponent':
            return {
                'ok': False,
                'announcement': 'Strength adjustment is only available while playing against TrackMate.',
            }
        d = (direction or '').strip().lower()
        if elo is not None and str(elo).strip() != '':
            try:
                new_elo = clamp_elo(int(elo))
            except (TypeError, ValueError):
                return {'ok': False, 'announcement': 'Please give a numeric rating between 400 and 2850.'}
        elif any(w in d for w in ('strong', 'hard', 'up', 'high', 'plus', 'increase')):
            new_elo = clamp_elo(self.elo + 100)
        elif any(w in d for w in ('weak', 'eas', 'down', 'low', 'minus', 'decrease')):
            new_elo = clamp_elo(self.elo - 100)
        else:
            return {
                'ok': False,
                'elo': self.elo,
                'announcement': f'Currently set to {self.elo}. Say stronger, weaker, or a specific rating.',
            }

        old_elo = self.elo
        self.elo = new_elo
        approx = self.elo < self.engine.uci_elo_floor
        approx_note = f' (approximate below {self.engine.uci_elo_floor})' if approx else ''
        log.info('[CHESS] Opponent rating changed: %d -> %d (approx=%s)', old_elo, new_elo, approx)
        return {
            'ok': True,
            'old_elo': old_elo,
            'elo': new_elo,
            'approximate': approx,
            'announcement': f'Strength adjusted to {new_elo}{approx_note}. Treat it as a dial we can tune anytime.',
        }

    def get_hint(self) -> dict[str, Any]:
        """Return a full-strength hint from a separate engine instance without altering opponent options."""
        if not self.active:
            return {'ok': False, 'announcement': 'No chess game is active right now.'}
        if self.game_over:
            return {'ok': False, 'announcement': 'The game is already over.'}
        if self.mode == 'opponent' and self.pending_engine_move is not None:
            return {
                'ok': False,
                'pending_engine_confirmation': True,
                'announcement': (
                    f'First confirm my move — {self.pending_engine_move["dictation"]}. '
                    'Say done, then ask for a hint.'
                ),
            }
        try:
            return self.engine.get_hint(self.board)
        except EngineUnavailableError as exc:
            return {
                'ok': False,
                'engine_unavailable': True,
                'error': str(exc),
                'announcement': 'Stockfish is unavailable right now, so I cannot compute a hint.',
            }

    def review_game(self) -> dict[str, Any]:
        """Run an optional full-strength post-game blunder review (top 2-3 turning points)."""
        moves = list(self._last_game_moves) if self._last_game_moves else list(self.board.move_stack)
        if not moves:
            return {'ok': False, 'announcement': 'There are no moves to review yet.'}
        try:
            points = self.engine.analyze_blunders(
                moves,
                white_player=self.white_player,
                black_player=self.black_player,
                max_points=3,
            )
        except EngineUnavailableError as exc:
            return {
                'ok': False,
                'engine_unavailable': True,
                'error': str(exc),
                'announcement': 'Stockfish is unavailable right now, so I cannot run a blunder review.',
            }
        if not points:
            return {
                'ok': True,
                'turning_points': [],
                'announcement': 'Clean game — no major blunders stood out.',
            }
        summary = ' '.join(p['summary'] for p in points)
        return {
            'ok': True,
            'turning_points': points,
            'announcement': f'Here are the key turning points: {summary}',
        }

    def _check_board_draw(self, plain: str) -> tuple[str, str]:
        if self.board.is_stalemate():
            return 'stalemate', f'{plain}. Stalemate. The game is a draw.'
        if self.board.is_insufficient_material():
            return 'insufficient_material', f'{plain}. Draw by insufficient material.'
        if self.board.is_repetition(3):
            return 'threefold_repetition', f'{plain}. Draw by threefold repetition.'
        if self.board.is_fifty_moves():
            return 'fifty_move_rule', f'{plain}. Draw by the fifty-move rule.'
        return '', ''

    def start_game(self, white_player: str = '', black_player: str = '') -> dict[str, Any]:
        """Enter chess arbitrator mode. Asks player names if unspecified."""
        self.reset()
        self.active = True
        w = white_player.strip()
        b = black_player.strip()

        if not w and not b:
            self.awaiting_players = True
            log.info('[CHESS] Arbitrator started (awaiting player assignment)')
            return {
                'ok': True,
                'active': True,
                'ask_players': True,
                'announcement': 'Chess arbitrator ready. Who is playing White and who is playing Black?',
            }

        self.white_player = w.title() if w else 'White'
        self.black_player = b.title() if b else 'Black'
        self.awaiting_players = False
        log.info('[CHESS] New game started: White=%s Black=%s', self.white_player, self.black_player)
        return {
            'ok': True,
            'active': True,
            'ask_players': False,
            'white_player': self.white_player,
            'black_player': self.black_player,
            'side_to_move': 'white',
            'player_to_move': self.white_player,
            'announcement': self._format_players_announcement(opening=True),
        }

    def _format_players_announcement(self, opening: bool = False) -> str:
        if self.white_player != 'White' and self.black_player != 'Black':
            header = f'{self.white_player} White, {self.black_player} Black.'
        elif self.white_player != 'White':
            header = f'{self.white_player} is White.'
        elif self.black_player != 'Black':
            header = f'{self.black_player} is Black.'
        else:
            header = 'New game started.'
        if opening:
            return f'{header} White to move.'
        return f'{header} {self._side_name(self.board.turn)} to move.'

    def set_players(self, white_player: str = '', black_player: str = '') -> dict[str, Any]:
        """Assign or update White/Black player names on the active game."""
        if not self.active:
            return self.start_game(white_player=white_player, black_player=black_player)
        if white_player.strip():
            self.white_player = white_player.strip().title()
        if black_player.strip():
            self.black_player = black_player.strip().title()
        self.awaiting_players = False
        next_player = self._side_name(self.board.turn)
        ann = self._format_players_announcement(opening=(len(self.board.move_stack) == 0))
        log.info('[CHESS] Players assigned: White=%s Black=%s', self.white_player, self.black_player)
        return {
            'ok': True,
            'active': True,
            'ask_players': False,
            'white_player': self.white_player,
            'black_player': self.black_player,
            'side_to_move': self._color_word(self.board.turn).lower(),
            'player_to_move': next_player,
            'announcement': ann,
        }

    def _apply_move(self, move: chess.Move) -> dict[str, Any]:
        mover_color = self.board.turn
        mover_name = self._side_name(mover_color)
        plain = describe_move_plain(self.board, move)
        san = self.board.san(move)

        self.board.push(move)
        self.plain_history.append(plain)
        self.san_history.append(san)
        self.pending_disambiguation.clear()
        self.pending_promotion = None
        self.awaiting_players = False

        in_check = self.board.is_check()
        next_color = self.board.turn
        next_player = self._side_name(next_color)

        # Check all deterministic endings
        if self.board.is_checkmate():
            self.game_over = True
            self.result = '1-0' if mover_color == chess.WHITE else '0-1'
            self.termination = 'checkmate'
            self._last_game_moves = list(self.board.move_stack)
            pgn = self._log_pgn_once()
            ann = f'{plain}. Checkmate. {mover_name} wins.'
            if self.mode == 'opponent':
                ann += ' Would you like a short blunder review?'
            return {
                'ok': True,
                'accepted': True,
                'move_uci': move.uci(),
                'move_san': san,
                'move_plain': plain,
                'in_check': True,
                'checkmate': True,
                'game_over': True,
                'result': self.result,
                'termination': self.termination,
                'winner': mover_name,
                'pgn': pgn,
                'announcement': ann,
            }

        draw_reason, draw_ann = self._check_board_draw(plain)
        if draw_reason:
            self.game_over = True
            self.result = '1/2-1/2'
            self.termination = draw_reason
            self._last_game_moves = list(self.board.move_stack)
            pgn = self._log_pgn_once()
            if self.mode == 'opponent':
                draw_ann += ' Would you like a short blunder review?'
            return {
                'ok': True,
                'accepted': True,
                'move_uci': move.uci(),
                'move_san': san,
                'move_plain': plain,
                'in_check': False,
                'checkmate': False,
                'draw': True,
                'game_over': True,
                'result': self.result,
                'termination': self.termination,
                'pgn': pgn,
                'announcement': draw_ann,
            }

        log.info('[CHESS] Move #%d: %s (%s) -> next=%s', len(self.board.move_stack), san, move.uci(), next_player)

        # In opponent mode, compute Stockfish's reply and wait for John to confirm "Done" on the physical board.
        if self.mode == 'opponent' and self.board.turn == self.engine_color:
            reply = self._compute_pending_engine_move(prefix=plain)
            reply.update(
                {
                    'move_uci': move.uci(),
                    'move_san': san,
                    'move_plain': plain,
                    'in_check': in_check,
                    'checkmate': False,
                    'draw': False,
                    'game_over': False,
                }
            )
            return reply

        ann = f'{plain}. {next_player} to move.'
        return {
            'ok': True,
            'accepted': True,
            'move_uci': move.uci(),
            'move_san': san,
            'move_plain': plain,
            'in_check': in_check,
            'checkmate': False,
            'draw': False,
            'game_over': False,
            'side_to_move': self._color_word(next_color).lower(),
            'player_to_move': next_player,
            'announcement': ann,
        }

    def _resolve_pending_promotion(self, utterance: str) -> dict[str, Any]:
        assert self.pending_promotion is not None
        from_sq, to_sq = self.pending_promotion
        tokens = _tokenize_spoken(utterance)
        if any(w in tokens for w in ('cancel', 'nevermind', 'stop')):
            self.pending_promotion = None
            return {
                'ok': True,
                'accepted': False,
                'announcement': f'Promotion cancelled. {self._side_name(self.board.turn)} to move.',
            }

        promo_pt: int | None = None
        # Check explicit underpromotion piece first so "no, not queen, knight" works cleanly
        for tok in tokens:
            if tok in ('rook', 'bishop', 'knight', 'night'):
                promo_pt = _PROMO_PIECES[tok]
                break
        if promo_pt is None and any(w in tokens for w in ('yes', 'yeah', 'yep', 'sure', 'ok', 'okay', 'queen')):
            promo_pt = chess.QUEEN
        if promo_pt is None:
            for tok in tokens:
                if tok in _PROMO_PIECES:
                    promo_pt = _PROMO_PIECES[tok]
                    break

        if promo_pt is None:
            return {
                'ok': False,
                'accepted': False,
                'needs_promotion': True,
                'announcement': 'Promote to queen, rook, bishop, or knight?',
            }

        move = chess.Move(from_sq, to_sq, promotion=promo_pt)
        if move not in self.board.legal_moves:
            self.pending_promotion = None
            return {
                'ok': False,
                'accepted': False,
                'announcement': 'That promotion move is no longer legal.',
            }
        return self._apply_move(move)

    def _resolve_pending_disambiguation(self, utterance: str) -> dict[str, Any]:
        tokens = _tokenize_spoken(utterance)
        if any(w in tokens for w in ('cancel', 'nevermind', 'stop')):
            self.pending_disambiguation.clear()
            return {
                'ok': True,
                'accepted': False,
                'announcement': f'Move cancelled. {self._side_name(self.board.turn)} to move.',
            }

        # Check castling disambiguation
        castle_dir = _detect_castle(tokens)
        if castle_dir in ('kingside', 'queenside'):
            cands = [
                m for m in self.pending_disambiguation
                if (castle_dir == 'kingside' and self.board.is_kingside_castling(m))
                or (castle_dir == 'queenside' and self.board.is_queenside_castling(m))
            ]
            if len(cands) == 1:
                return self._apply_move(cands[0])

        squares = _extract_squares(tokens)
        if squares:
            # Match by from_square
            sq_names = {s for _, _, s in squares}
            cands = [m for m in self.pending_disambiguation if chess.square_name(m.from_square) in sq_names]
            if len(cands) == 1:
                return self._apply_move(cands[0])

        # Match by single file letter or rank digit
        files = {_FILE_ALIASES[t] for t in tokens if t in _FILE_ALIASES}
        if files:
            cands = [m for m in self.pending_disambiguation if chess.FILE_NAMES[chess.square_file(m.from_square)] in files]
            if len(cands) == 1:
                return self._apply_move(cands[0])

        ranks = {_RANK_WORDS[t] for t in tokens if t in _RANK_WORDS}
        if ranks:
            cands = [m for m in self.pending_disambiguation if chess.RANK_NAMES[chess.square_rank(m.from_square)] in ranks]
            if len(cands) == 1:
                return self._apply_move(cands[0])

        opts = [chess.square_name(m.from_square) for m in self.pending_disambiguation]
        return {
            'ok': False,
            'accepted': False,
            'needs_disambiguation': True,
            'candidates': opts,
            'announcement': f'Which square: {" or ".join(opts)}?',
        }

    def make_move(self, move_text: str) -> dict[str, Any]:
        """Parse, validate, and apply a voice-announced chess move deterministically."""
        if not self.active:
            return {
                'ok': False,
                'accepted': False,
                'error': 'No active chess game. Say "Start chess" first.',
                'announcement': 'There is no active chess game right now. Say "Start chess" to begin.',
            }
        if self.game_over:
            return {
                'ok': False,
                'accepted': False,
                'game_over': True,
                'announcement': 'The game is already over. Say "Undo" to take back the last move, or "Start chess" for a new game.',
            }

        raw = (move_text or '').strip()
        if not raw:
            return {
                'ok': False,
                'accepted': False,
                'announcement': f'I did not catch the move. {self._side_name(self.board.turn)} to move.',
            }

        # Dictate-then-WAIT guard in opponent mode: never apply John's move while an engine move is unconfirmed!
        if self.mode == 'opponent' and self.pending_engine_move is not None:
            low_toks = set(_tokenize_spoken(raw))
            if low_toks & {'done', 'played', 'okay', 'ok', 'moved', 'ready'}:
                return self.confirm_engine_move('done')
            if low_toks & {'repeat', 'again'}:
                return self.confirm_engine_move('repeat')
            p = self.pending_engine_move
            return {
                'ok': False,
                'accepted': False,
                'pending_engine_confirmation': True,
                'engine_move_dictation': p['dictation'],
                'announcement': (
                    f'First please confirm you played my move: {p["dictation"]}. '
                    'Say done when played, or repeat to hear it again.'
                ),
            }

        # Opponent turn-mismatch guard: never silently validate John's move as TrackMate's colour!
        if self.mode == 'opponent' and self.board.turn != self.human_color:
            return {
                'ok': False,
                'accepted': False,
                'turn_mismatch': True,
                'side_to_move': self._color_word(self.board.turn).lower(),
                'player_to_move': self._side_name(self.board.turn),
                'announcement': (
                    'Hold on — the board is currently on my turn, not yours. '
                    'Say undo once to return to your turn, or ask me to check the board.'
                ),
            }

        if self.pending_promotion is not None:
            return self._resolve_pending_promotion(raw)

        if self.pending_disambiguation:
            return self._resolve_pending_disambiguation(raw)

        tokens = _tokenize_spoken(raw)
        if not tokens:
            return {
                'ok': False,
                'accepted': False,
                'announcement': f'I did not catch a chess move. {self._side_name(self.board.turn)} to move.',
            }

        # 1. Castling
        castle_dir = _detect_castle(tokens)
        if castle_dir:
            ks_moves = [m for m in self.board.legal_moves if self.board.is_kingside_castling(m)]
            qs_moves = [m for m in self.board.legal_moves if self.board.is_queenside_castling(m)]
            if castle_dir == 'kingside':
                if ks_moves:
                    return self._apply_move(ks_moves[0])
                reason = _explain_illegal_castle(self.board, 'kingside')
                return {
                    'ok': False,
                    'accepted': False,
                    'illegal': True,
                    'reason': reason,
                    'side_to_move': self._color_word(self.board.turn).lower(),
                    'player_to_move': self._side_name(self.board.turn),
                    'announcement': f'{reason} {self._side_name(self.board.turn)} to move.',
                }
            if castle_dir == 'queenside':
                if qs_moves:
                    return self._apply_move(qs_moves[0])
                reason = _explain_illegal_castle(self.board, 'queenside')
                return {
                    'ok': False,
                    'accepted': False,
                    'illegal': True,
                    'reason': reason,
                    'side_to_move': self._color_word(self.board.turn).lower(),
                    'player_to_move': self._side_name(self.board.turn),
                    'announcement': f'{reason} {self._side_name(self.board.turn)} to move.',
                }
            # castle_dir == 'any'
            if ks_moves and qs_moves:
                self.pending_disambiguation = [ks_moves[0], qs_moves[0]]
                return {
                    'ok': False,
                    'accepted': False,
                    'needs_disambiguation': True,
                    'candidates': ['kingside', 'queenside'],
                    'announcement': 'Castle kingside or queenside?',
                }
            if ks_moves:
                return self._apply_move(ks_moves[0])
            if qs_moves:
                return self._apply_move(qs_moves[0])
            reason = _explain_illegal_castle(self.board, 'any')
            return {
                'ok': False,
                'accepted': False,
                'illegal': True,
                'reason': reason,
                'side_to_move': self._color_word(self.board.turn).lower(),
                'player_to_move': self._side_name(self.board.turn),
                'announcement': f'{reason} {self._side_name(self.board.turn)} to move.',
            }

        # 2. Try direct SAN (e.g., "Nf3", "Bxc6", "Bb4 check", "Nbd7", "e8=Q")
        san_words = [w for w in _normalize_utterance(raw).split() if w.lower() not in ('check', 'checkmate', 'mate')]
        san_match = (
            re.fullmatch(r'([KQRBN])?([a-h])?([1-8])?x?([a-h][1-8])(?:=([QRBN]))?', san_words[0])
            if len(san_words) == 1
            else None
        )
        if san_match is not None:
            compact_san = san_words[0]
            try:
                san_move = self.board.parse_san(compact_san)
                return self._apply_move(san_move)
            except (chess.AmbiguousMoveError, chess.IllegalMoveError, chess.InvalidMoveError):
                # Expand compact SAN into structured tokens so disambiguation, promotion-ask,
                # and deterministic illegal-move reasons all work identically.
                san_piece_map = {'K': 'king', 'Q': 'queen', 'R': 'rook', 'B': 'bishop', 'N': 'knight'}
                expanded: list[str] = []
                if san_match.group(1):
                    expanded.append(san_piece_map[san_match.group(1)])
                if san_match.group(2):
                    expanded.append(san_match.group(2))
                if san_match.group(3):
                    expanded.append(san_match.group(3))
                if 'x' in compact_san:
                    expanded.append('takes')
                expanded.append(san_match.group(4))
                if san_match.group(5):
                    expanded.append(san_piece_map[san_match.group(5)])
                tokens = expanded

        # 3. Structured spoken move parsing
        squares = _extract_squares(tokens)
        if not squares:
            return {
                'ok': False,
                'accepted': False,
                'unclear': True,
                'announcement': f'I did not hear a valid board square. {self._side_name(self.board.turn)} to move.',
            }

        # Destination square is the last square mentioned; if 2 squares mentioned, first is from_square
        to_start, to_end, to_sq_name = squares[-1]
        to_sq = chess.parse_square(to_sq_name)
        from_sq: int | None = None
        if len(squares) >= 2:
            from_sq = chess.parse_square(squares[0][2])

        # Extract promotion piece if explicitly spoken after destination square (or after "promote")
        promo_pt: int | None = None
        after_to = tokens[to_end:]
        for tok in after_to:
            if tok in _PROMO_PIECES and len(tok) > 1:
                promo_pt = _PROMO_PIECES[tok]
                break
        if promo_pt is None and after_to and after_to[-1] in _PROMO_PIECES:
            promo_pt = _PROMO_PIECES[after_to[-1]]

        # Extract moving piece type from tokens BEFORE destination square
        before_to = tokens[:to_start]
        piece_type: int | None = None
        piece_tok_idx: int | None = None
        for idx, tok in enumerate(before_to):
            if tok in _SPOKEN_PIECES:
                piece_type = _SPOKEN_PIECES[tok]
                piece_tok_idx = idx
                break

        # Extract optional disambiguation file/rank before destination square (when no full from_sq)
        from_file: int | None = None
        from_rank: int | None = None
        if from_sq is None:
            noise = {'to', 'takes', 'take', 'captures', 'capture', 'x', 'on', 'from', 'the', 'my', 'move', 'moves', 'goes', 'at', 'with'}
            for idx, tok in enumerate(before_to):
                if idx == piece_tok_idx or tok in noise:
                    continue
                if len(tok) == 1 and tok in _FILES:
                    from_file = chess.FILE_NAMES.index(tok)
                elif tok in _FILE_ALIASES and piece_type is None and any(w in before_to for w in ('takes', 'take', 'captures', 'capture', 'x')):
                    from_file = chess.FILE_NAMES.index(_FILE_ALIASES[tok])
                elif tok in _RANKS:
                    from_rank = chess.RANK_NAMES.index(tok)

        # Match legal moves
        def _matches(m: chess.Move, effective_piece: int | None) -> bool:
            if m.to_square != to_sq:
                return False
            if from_sq is not None and m.from_square != from_sq:
                return False
            if from_file is not None and chess.square_file(m.from_square) != from_file:
                return False
            if from_rank is not None and chess.square_rank(m.from_square) != from_rank:
                return False
            if effective_piece is not None and board_pt(m.from_square) != effective_piece:
                return False
            return True

        board_pt = self.board.piece_type_at
        if piece_type is not None:
            legal = [m for m in self.board.legal_moves if _matches(m, piece_type)]
        elif from_sq is not None:
            # Explicit from-square to to-square (e.g. "g1 to f3")
            legal = [m for m in self.board.legal_moves if _matches(m, None)]
        else:
            # No piece named (e.g., "e4", "d takes e5") -> standard algebraic means pawn
            legal = [m for m in self.board.legal_moves if _matches(m, chess.PAWN)]

        if not legal:
            reason = _explain_illegal_move(
                self.board,
                piece_type=piece_type,
                to_sq=to_sq,
                from_sq=from_sq,
                from_file=from_file,
                from_rank=from_rank,
            )
            return {
                'ok': False,
                'accepted': False,
                'illegal': True,
                'reason': reason,
                'side_to_move': self._color_word(self.board.turn).lower(),
                'player_to_move': self._side_name(self.board.turn),
                'announcement': f'{reason} {self._side_name(self.board.turn)} to move.',
            }

        # Group by (from_square, to_square) to separate disambiguation from promotion
        unique_pairs: list[tuple[int, int]] = []
        for m in legal:
            pair = (m.from_square, m.to_square)
            if pair not in unique_pairs:
                unique_pairs.append(pair)
        unique_pairs.sort(key=lambda p: chess.square_name(p[0]))

        if len(unique_pairs) > 1:
            # Ambiguous: multiple pieces can legally reach to_sq — ask, never guess!
            rep_moves = [next(m for m in legal if (m.from_square, m.to_square) == pair) for pair in unique_pairs]
            self.pending_disambiguation = rep_moves
            pt = self.board.piece_type_at(rep_moves[0].from_square)
            pname = PIECE_NAMES.get(pt or chess.PAWN, 'Piece')
            from_names = [chess.square_name(m.from_square) for m in rep_moves]
            prompt = f'{pname} from {" or ".join(from_names)}?'
            return {
                'ok': False,
                'accepted': False,
                'needs_disambiguation': True,
                'candidates': from_names,
                'announcement': prompt,
            }

        # Single (from_sq, to_sq) pair — check promotion!
        only_from, only_to = unique_pairs[0]
        promo_moves = [m for m in legal if m.promotion is not None]
        if promo_moves:
            if promo_pt is not None:
                chosen = next((m for m in promo_moves if m.promotion == promo_pt), None)
                if chosen is not None:
                    return self._apply_move(chosen)
            self.pending_promotion = (only_from, only_to)
            return {
                'ok': False,
                'accepted': False,
                'needs_promotion': True,
                'from_square': chess.square_name(only_from),
                'to_square': chess.square_name(only_to),
                'announcement': 'Promote to queen?',
            }

        return self._apply_move(legal[0])

    def undo_move(self, count: int | None = None, single: bool = False) -> dict[str, Any]:
        """Revert half-moves (opponent mode defaults to a full round unless single=True / explicit count)."""
        if not self.active:
            return {
                'ok': False,
                'error': 'No active chess game.',
                'announcement': 'There is no active chess game to undo.',
            }

        self.pending_disambiguation.clear()
        self.pending_promotion = None

        cleared_pending = False
        if self.mode == 'opponent' and self.pending_engine_move is not None:
            self.pending_engine_move = None
            cleared_pending = True

        if self.mode == 'opponent' and count is None and not single:
            if cleared_pending:
                # Discarded pending engine move; pop John's move (1 half-move) to complete the round undo
                n = 1
            elif self.game_over and self.termination in ('resignation', 'agreed_draw'):
                n = 1
            elif self.board.turn == self.human_color and len(self.board.move_stack) >= 2:
                # Standard opponent round undo: revert both TrackMate's move and John's move
                n = 2
            else:
                n = 1
        else:
            try:
                n = 1 if (single or count is None) else max(1, int(count))
            except (TypeError, ValueError):
                n = 1
            if self.mode == 'opponent' and cleared_pending and not single and n >= 2:
                # Pending engine move was unpushed and already discarded above; count it as 1 of
                # the requested half-moves so undo(count=2) lands cleanly back on the human's turn.
                n -= 1

        reopened = self.game_over
        if reopened and self.termination in ('resignation', 'agreed_draw') and n == 1:
            self.game_over = False
            self.result = None
            self.termination = None
            self.pgn_logged = False
            nxt = self._side_name(self.board.turn)
            return {
                'ok': True,
                'undone': 0,
                'reopened': True,
                'game_over': False,
                'player_to_move': nxt,
                'announcement': f'Game reopened. {nxt} to move.',
            }

        available = len(self.board.move_stack)
        if available == 0:
            if cleared_pending:
                return {
                    'ok': True,
                    'undone': 1,
                    'reopened': False,
                    'game_over': False,
                    'player_to_move': self._side_name(self.board.turn),
                    'announcement': f'Cancelled my pending move. {self._side_name(self.board.turn)} to move.',
                }
            return {
                'ok': False,
                'undone': 0,
                'announcement': f'No moves to take back yet. {self._side_name(self.board.turn)} to move.',
            }

        to_pop = min(n, available)
        popped_plain: list[str] = []
        for _ in range(to_pop):
            self.board.pop()
            if self.plain_history:
                popped_plain.append(self.plain_history.pop())
            if self.san_history:
                self.san_history.pop()

        self.game_over = False
        self.result = None
        self.termination = None
        self.pgn_logged = False

        nxt = self._side_name(self.board.turn)
        if cleared_pending:
            ann = f'Cancelled my pending move and took back {popped_plain[0]}.'
        elif to_pop == 1:
            ann = f'Taken back {popped_plain[0]}.'
        elif self.mode == 'opponent' and to_pop == 2:
            ann = 'Taken back the last round.'
        else:
            ann = f'Taken back {to_pop} half-moves.'
        if reopened:
            ann += ' Game reopened.'
        if self.mode == 'opponent' and self.board.turn == self.human_color:
            ann += ' Your move.'
        else:
            ann += f' {nxt} to move.'
        log.info('[CHESS] Undid %d half-move(s) (reopened=%s, pending_cleared=%s) -> next=%s', to_pop, reopened, cleared_pending, nxt)
        return {
            'ok': True,
            'undone': to_pop + (1 if cleared_pending else 0),
            'reopened': reopened,
            'game_over': False,
            'side_to_move': self._color_word(self.board.turn).lower(),
            'player_to_move': nxt,
            'announcement': ann,
        }

    def get_status(self, query: str = 'summary') -> dict[str, Any]:
        """Answer mid-game queries: whose turn, last move, in check, move list, or desync recovery."""
        if not self.active:
            return {
                'ok': False,
                'active': False,
                'announcement': 'No chess game is currently active.',
            }

        side = self._color_word(self.board.turn).lower()
        player = self._side_name(self.board.turn)
        in_check = self.board.is_check()
        last_move = self.plain_history[-1] if self.plain_history else None
        total = len(self.plain_history)
        shown = self.plain_history[-MAX_SPOKEN_MOVE_LIST:]
        truncated = total > MAX_SPOKEN_MOVE_LIST

        q = (query or 'summary').strip().lower()
        if any(w in q for w in ('desync', 'wrong', 'board', 'sync', 'piece')):
            recent = self.plain_history[-6:]
            recent_str = '; '.join(recent) if recent else 'no confirmed moves yet'
            pending_note = (
                f' My unconfirmed pending move is {self.pending_engine_move["dictation"]}.'
                if self.pending_engine_move is not None
                else ''
            )
            ann = (
                f'Last confirmed moves: {recent_str}. {player} to move.{pending_note} '
                'Say undo to step back to the last confirmed position.'
            )
        elif 'last' in q:
            if self.mode == 'opponent' and self.pending_engine_move is not None:
                ann = f'My pending move is {self.pending_engine_move["dictation"]}. Say done when played.'
            else:
                ann = f'Last move was {last_move}. {player} to move.' if last_move else f'No moves played yet. {player} to move.'
        elif 'check' in q:
            ann = f'Yes, {player} is in check.' if in_check else f'No, {player} is not in check.'
        elif 'move' in q or 'list' in q or 'read' in q or 'history' in q:
            if not shown:
                ann = f'No moves played yet. {player} to move.'
            else:
                prefix = f'Showing the last {len(shown)} of {total} half-moves: ' if truncated else ''
                ann = prefix + '; '.join(shown) + f'. {player} to move.'
        elif 'turn' in q or 'whose' in q:
            if self.mode == 'opponent' and self.pending_engine_move is not None:
                ann = f'Waiting for you to confirm my move: {self.pending_engine_move["dictation"]}.'
            else:
                ann = f'{player} ({self._color_word(self.board.turn)}) to move.' if player not in ('White', 'Black') else f'{player} to move.'
                if in_check:
                    ann += ' Currently in check.'
        else:
            ann = f'{player} to move'
            if in_check:
                ann += ' (in check)'
            if last_move:
                ann += f', last move was {last_move}'
            if self.mode == 'opponent' and self.pending_engine_move is not None:
                ann += f'; pending confirmation for {self.pending_engine_move["dictation"]}'
            ann += '.'

        return {
            'ok': True,
            'active': True,
            'mode': self.mode,
            'elo': self.elo if self.mode == 'opponent' else None,
            'white_player': self.white_player,
            'black_player': self.black_player,
            'side_to_move': side,
            'player_to_move': player,
            'in_check': in_check,
            'last_move_plain': last_move,
            'pending_engine_confirmation': self.pending_engine_move is not None,
            'half_moves_played': total,
            'moves_plain': shown,
            'moves_truncated': truncated,
            'game_over': self.game_over,
            'result': self.result,
            'termination': self.termination,
            'announcement': ann,
        }

    def end_game(
        self,
        action: str = 'stop',
        resigned_by: str = '',
        confirmed: bool = False,
    ) -> dict[str, Any]:
        """Handle resignation, agreed/offered draw, or stopping chess mode."""
        if not self.active:
            return {
                'ok': True,
                'active': False,
                'announcement': 'Chess mode is already off.',
            }

        act = (action or 'stop').strip().lower()

        if 'resign' in act:
            who_raw = resigned_by.strip().lower()
            resigner_color: chess.Color | None = None
            if who_raw in ('white', self.white_player.lower()):
                resigner_color = chess.WHITE
            elif who_raw in ('black', self.black_player.lower()):
                resigner_color = chess.BLACK
            elif self.mode == 'opponent' and who_raw in ('me', 'i', 'human', ''):
                resigner_color = self.human_color

            if resigner_color is None or not confirmed:
                return {
                    'ok': False,
                    'active': True,
                    'needs_confirmation': True,
                    'announcement': (
                        f'Please confirm who is resigning — {self.white_player} (White) or {self.black_player} (Black)?'
                    ),
                }

            resigner = self._side_name(resigner_color)
            winner = self._side_name(not resigner_color)
            self.pending_engine_move = None
            self.game_over = True
            self.result = '0-1' if resigner_color == chess.WHITE else '1-0'
            self.termination = 'resignation'
            self._last_game_moves = list(self.board.move_stack)
            pgn = self._log_pgn_once()
            ann = f'{resigner} resigns. {winner} wins.'
            if self.mode == 'opponent':
                ann += ' Would you like a short blunder review?'
            return {
                'ok': True,
                'active': True,
                'game_over': True,
                'result': self.result,
                'termination': self.termination,
                'winner': winner,
                'pgn': pgn,
                'announcement': ann,
            }

        if 'draw' in act:
            if self.mode == 'opponent':
                try:
                    verdict = self.engine.evaluate_draw_offer(self.board, self.engine_color)
                except EngineUnavailableError as exc:
                    log.error('[CHESS] Stockfish draw evaluation failed: %s', exc)
                    return {
                        'ok': False,
                        'active': True,
                        'draw_accepted': False,
                        'game_over': False,
                        'engine_unavailable': True,
                        'error': str(exc),
                        'announcement': 'Stockfish could not evaluate your draw offer right now, so the game continues.',
                    }
                if not verdict['accept']:
                    return {
                        'ok': True,
                        'active': True,
                        'draw_accepted': False,
                        'game_over': False,
                        'eval_cp': verdict['eval_cp'],
                        'announcement': 'I decline the draw — I like my position here. Your move.',
                    }
                self.pending_engine_move = None
                self.game_over = True
                self.result = '1/2-1/2'
                self.termination = 'agreed_draw'
                self._last_game_moves = list(self.board.move_stack)
                pgn = self._log_pgn_once()
                return {
                    'ok': True,
                    'active': True,
                    'draw_accepted': True,
                    'game_over': True,
                    'result': self.result,
                    'termination': self.termination,
                    'pgn': pgn,
                    'announcement': 'I accept the draw. The game is a draw. Would you like a short blunder review?',
                }

            if not confirmed:
                return {
                    'ok': False,
                    'active': True,
                    'needs_confirmation': True,
                    'announcement': 'Please confirm that both players agree to a draw.',
                }
            self.game_over = True
            self.result = '1/2-1/2'
            self.termination = 'agreed_draw'
            self._last_game_moves = list(self.board.move_stack)
            pgn = self._log_pgn_once()
            return {
                'ok': True,
                'active': True,
                'game_over': True,
                'result': self.result,
                'termination': self.termination,
                'pgn': pgn,
                'announcement': 'Agreed draw. The game is a draw.',
            }

        # Stop / exit chess mode cleanly (also stops Stockfish if running)
        pgn = self._log_pgn_once() if self.board.move_stack else ''
        moves_played = len(self.board.move_stack)
        was_mode = self.mode
        self.reset(close_engine=True)
        log.info('[CHESS] %s stopped cleanly (moves_played=%d)', was_mode.title(), moves_played)
        return {
            'ok': True,
            'active': False,
            'moves_played': moves_played,
            'pgn': pgn,
            'announcement': 'Chess mode ended. Back to normal conversation.',
        }
