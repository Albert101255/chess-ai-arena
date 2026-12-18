"""Match arena for running games between two ChessAI agents and logging telemetry."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import chess
import chess.pgn

from agents import ChessAI
from features import extract_features, game_phase


@dataclass
class PlyRecord:
    ply: int
    move_number: int
    color: str  # "white" or "black"
    player_name: str
    uci: str
    san: str
    fen_before: str
    fen_after: str
    eval_white: float
    nodes: int
    is_capture: bool
    is_check: bool
    is_castling: bool
    is_promotion: bool
    phase: float
    features_after: List[float]


@dataclass
class GameRecord:
    game_id: int
    white_name: str
    black_name: str
    result: str  # "1-0", "0-1", "1/2-1/2"
    winner_name: Optional[str]
    loser_name: Optional[str]
    termination: str
    total_plies: int
    duration_sec: float
    pgn: str
    plies: List[PlyRecord] = field(default_factory=list)

    def to_dict(self, include_plies: bool = True) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "game_id": self.game_id,
            "white_name": self.white_name,
            "black_name": self.black_name,
            "result": self.result,
            "winner_name": self.winner_name,
            "loser_name": self.loser_name,
            "termination": self.termination,
            "total_plies": self.total_plies,
            "duration_sec": round(self.duration_sec, 3),
            "pgn": self.pgn,
        }
        if include_plies:
            d["plies"] = [
                {
                    "ply": p.ply,
                    "move_number": p.move_number,
                    "color": p.color,
                    "player_name": p.player_name,
                    "uci": p.uci,
                    "san": p.san,
                    "fen_before": p.fen_before,
                    "fen_after": p.fen_after,
                    "eval_white": round(p.eval_white, 4),
                    "nodes": p.nodes,
                    "is_capture": p.is_capture,
                    "is_check": p.is_check,
                    "is_castling": p.is_castling,
                    "is_promotion": p.is_promotion,
                    "phase": round(p.phase, 3),
                    "features_after": [round(float(x), 4) for x in p.features_after],
                }
                for p in self.plies
            ]
        return d


def play_game(
    white_ai: ChessAI,
    black_ai: ChessAI,
    game_id: int = 1,
    max_plies: int = 180,
) -> GameRecord:
    """Play a single full chess game between white_ai and black_ai."""
    board = chess.Board()
    game = chess.pgn.Game()
    game.headers["Event"] = "Chess AI Arena"
    game.headers["Round"] = str(game_id)
    game.headers["White"] = white_ai.name
    game.headers["Black"] = black_ai.name
    node = game

    plies: List[PlyRecord] = []
    t0 = time.perf_counter()
    termination = "unknown"
    result = "1/2-1/2"

    for ply in range(1, max_plies + 1):
        if board.is_game_over(claim_draw=True):
            break

        active_ai = white_ai if board.turn == chess.WHITE else black_ai
        color_str = "white" if board.turn == chess.WHITE else "black"
        fen_before = board.fen()
        move_num = board.fullmove_number

        move, eval_white, nodes = active_ai.select_move(board, ply=ply - 1)
        san = board.san(move)
        is_cap = board.is_capture(move)
        is_cast = board.is_castling(move)
        is_promo = move.promotion is not None

        board.push(move)
        is_chk = board.is_check()
        fen_after = board.fen()
        node = node.add_variation(move)

        feats = extract_features(board)
        phase = game_phase(board)

        plies.append(
            PlyRecord(
                ply=ply,
                move_number=move_num,
                color=color_str,
                player_name=active_ai.name,
                uci=move.uci(),
                san=san,
                fen_before=fen_before,
                fen_after=fen_after,
                eval_white=eval_white,
                nodes=nodes,
                is_capture=is_cap,
                is_check=is_chk,
                is_castling=is_cast,
                is_promotion=is_promo,
                phase=phase,
                features_after=feats.tolist(),
            )
        )

    duration = time.perf_counter() - t0

    outcome = board.outcome(claim_draw=True)
    if outcome is not None:
        result = outcome.result()
        termination = outcome.termination.name.lower()
    else:
        # Max plies reached: adjudicate by clear material advantage (>= 3 pawns)
        feats = extract_features(board)
        mat_diff = float(sum(feats[:5]))
        if mat_diff >= 3.0:
            result = "1-0"
            termination = "adjudication_material"
        elif mat_diff <= -3.0:
            result = "0-1"
            termination = "adjudication_material"
        else:
            result = "1/2-1/2"
            termination = "adjudication_draw_max_plies"

    game.headers["Result"] = result
    game.headers["Termination"] = termination
    pgn_buf = io.StringIO()
    print(game, file=pgn_buf)

    if result == "1-0":
        winner, loser = white_ai.name, black_ai.name
    elif result == "0-1":
        winner, loser = black_ai.name, white_ai.name
    else:
        winner, loser = None, None

    return GameRecord(
        game_id=game_id,
        white_name=white_ai.name,
        black_name=black_ai.name,
        result=result,
        winner_name=winner,
        loser_name=loser,
        termination=termination,
        total_plies=len(plies),
        duration_sec=duration,
        pgn=pgn_buf.getvalue(),
        plies=plies,
    )


def play_match(
    ai1: ChessAI,
    ai2: ChessAI,
    num_games: int = 10,
    max_plies: int = 180,
    verbose: bool = True,
) -> List[GameRecord]:
    """Play num_games alternating colors between ai1 and ai2."""
    records: List[GameRecord] = []
    for i in range(1, num_games + 1):
        if i % 2 == 1:
            white, black = ai1, ai2
        else:
            white, black = ai2, ai1
        rec = play_game(white, black, game_id=i, max_plies=max_plies)
        records.append(rec)
        if verbose:
            print(
                f"  Game {i:2d}/{num_games}: {rec.white_name} (W) vs {rec.black_name} (B) -> "
                f"{rec.result} ({rec.termination}, {rec.total_plies} plies, {rec.duration_sec:.2f}s)"
            )
    return records
