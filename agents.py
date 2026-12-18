"""Trainable Chess AI agents using Alpha-Beta + Quiescence search and feature weights."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chess
import numpy as np

from features import FEATURE_NAMES, NUM_FEATURES, extract_features, game_phase

MATE_SCORE = 1000.0
PIECE_VALUES = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.2,
    chess.BISHOP: 3.3,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 100.0,
}


def default_talbot_weights() -> np.ndarray:
    """AI-1 ('TalBot'): Aggressive, tactical, values mobility, king attacks, center & passed pawns."""
    return np.array(
        [
            1.00,  # material_pawn
            1.00,  # material_knight
            1.05,  # material_bishop
            1.00,  # material_rook
            1.02,  # material_queen
            0.90,  # pst_mg
            0.80,  # pst_eg
            1.20,  # bishop_pair
            1.40,  # center_control
            1.60,  # mobility
            0.70,  # king_shield (less cautious)
            1.80,  # king_attack (loves attacking enemy king)
            -0.50, # doubled_pawns (tolerates some pawn weaknesses)
            -0.50, # isolated_pawns
            1.30,  # passed_pawns
            1.10,  # rook_open_file
            1.20,  # tempo
        ],
        dtype=np.float64,
    )


def default_petrosian_weights() -> np.ndarray:
    """AI-2 ('PetrosianBot'): Positional, solid, values pawn structure, king safety & endgame."""
    return np.array(
        [
            1.05,  # material_pawn
            1.02,  # material_knight
            1.02,  # material_bishop
            1.04,  # material_rook
            1.00,  # material_queen
            1.10,  # pst_mg
            1.25,  # pst_eg
            1.00,  # bishop_pair
            1.10,  # center_control
            0.90,  # mobility
            1.60,  # king_shield (very safety-conscious)
            0.90,  # king_attack
            -1.40, # doubled_pawns (hates structural weaknesses)
            -1.40, # isolated_pawns
            1.10,  # passed_pawns
            1.20,  # rook_open_file
            0.90,  # tempo
        ],
        dtype=np.float64,
    )


@dataclass
class ChessAI:
    name: str
    style: str
    weights: np.ndarray
    depth: int = 2
    quiescence_depth: int = 2
    opening_noise: float = 0.12
    middlegame_noise: float = 0.03
    rng: random.Random = field(default_factory=lambda: random.Random(42))
    nodes_searched: int = 0
    mlp_params: Optional[Dict[str, Any]] = None

    def clone(self, suffix: str = "") -> "ChessAI":
        return ChessAI(
            name=f"{self.name}{suffix}",
            style=self.style,
            weights=self.weights.copy(),
            depth=self.depth,
            quiescence_depth=self.quiescence_depth,
            opening_noise=self.opening_noise,
            middlegame_noise=self.middlegame_noise,
            rng=random.Random(self.rng.randint(0, 1_000_000)),
            mlp_params=self.mlp_params,
        )

    def evaluate_white(self, board: chess.Board) -> float:
        """Static evaluation in pawn units from White's perspective."""
        if board.is_checkmate():
            return -MATE_SCORE if board.turn == chess.WHITE else MATE_SCORE
        if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_fifty_moves():
            return 0.0

        feats = extract_features(board)
        phase = game_phase(board)
        if self.mlp_params is not None:
            x = feats.copy()
            x[5] *= phase
            x[6] *= (1.0 - phase)
            x = (x - self.mlp_params["mean"]) / self.mlp_params["scale"]
            h = x
            for W, b in zip(self.mlp_params["coefs"][:-1], self.mlp_params["intercepts"][:-1]):
                h = np.maximum(0.0, h @ W + b)
            out = float((h @ self.mlp_params["coefs"][-1] + self.mlp_params["intercepts"][-1])[0])
            # Blend 70% MLP + 30% linear material safety anchor
            w = self.weights.copy()
            w[5] *= phase
            w[6] *= (1.0 - phase)
            return 0.7 * out + 0.3 * float(np.dot(w, feats))

        w = self.weights.copy()
        w[5] *= phase
        w[6] *= (1.0 - phase)
        return float(np.dot(w, feats))

    def _order_moves(self, board: chess.Board, moves: List[chess.Move]) -> List[chess.Move]:
        """Order moves by MVV-LVA captures, promotions, and checks."""
        def score_move(m: chess.Move) -> float:
            s = 0.0
            if board.is_capture(m):
                victim = board.piece_at(m.to_square)
                attacker = board.piece_at(m.from_square)
                v_val = PIECE_VALUES.get(victim.piece_type, 1.0) if victim else 1.0
                a_val = PIECE_VALUES.get(attacker.piece_type, 1.0) if attacker else 1.0
                s += 10.0 * v_val - a_val
            if m.promotion:
                s += 8.0 + PIECE_VALUES.get(m.promotion, 0.0)
            if board.gives_check(m):
                s += 2.5
            return s

        return sorted(moves, key=score_move, reverse=True)

    def _quiescence(self, board: chess.Board, alpha: float, beta: float, qdepth: int, maximizing: bool) -> float:
        self.nodes_searched += 1
        stand_pat = self.evaluate_white(board)
        if qdepth <= 0 or board.is_game_over(claim_draw=False):
            return stand_pat

        if maximizing:
            if stand_pat >= beta:
                return beta
            if alpha < stand_pat:
                alpha = stand_pat
            captures = [m for m in board.legal_moves if board.is_capture(m) or m.promotion]
            for move in self._order_moves(board, captures):
                board.push(move)
                score = self._quiescence(board, alpha, beta, qdepth - 1, False)
                board.pop()
                if score >= beta:
                    return beta
                if score > alpha:
                    alpha = score
            return alpha
        else:
            if stand_pat <= alpha:
                return alpha
            if beta > stand_pat:
                beta = stand_pat
            captures = [m for m in board.legal_moves if board.is_capture(m) or m.promotion]
            for move in self._order_moves(board, captures):
                board.push(move)
                score = self._quiescence(board, alpha, beta, qdepth - 1, True)
                board.pop()
                if score <= alpha:
                    return alpha
                if score < beta:
                    beta = score
            return beta

    def _alphabeta(self, board: chess.Board, depth: int, alpha: float, beta: float, maximizing: bool) -> float:
        self.nodes_searched += 1
        if board.is_game_over(claim_draw=False):
            if board.is_checkmate():
                # Prefer faster mates
                return (-MATE_SCORE - depth) if board.turn == chess.WHITE else (MATE_SCORE + depth)
            return 0.0
        if board.is_repetition(2):
            return 0.0
        if depth <= 0:
            return self._quiescence(board, alpha, beta, self.quiescence_depth, maximizing)

        moves = self._order_moves(board, list(board.legal_moves))
        if maximizing:
            value = -MATE_SCORE * 2
            for move in moves:
                board.push(move)
                value = max(value, self._alphabeta(board, depth - 1, alpha, beta, False))
                board.pop()
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
            return value
        else:
            value = MATE_SCORE * 2
            for move in moves:
                board.push(move)
                value = min(value, self._alphabeta(board, depth - 1, alpha, beta, True))
                board.pop()
                beta = min(beta, value)
                if alpha >= beta:
                    break
            return value

    def select_move(self, board: chess.Board, ply: int = 0) -> Tuple[chess.Move, float, int]:
        """Select best move using Alpha-Beta search with controlled exploration noise.

        Returns:
            (chosen_move, white_perspective_eval, nodes_searched)
        """
        self.nodes_searched = 0
        maximizing = board.turn == chess.WHITE
        moves = self._order_moves(board, list(board.legal_moves))
        if not moves:
            raise ValueError("No legal moves available")

        noise_std = self.opening_noise if ply < 8 else self.middlegame_noise

        scored_moves: List[Tuple[chess.Move, float, float]] = []
        alpha = -MATE_SCORE * 2
        beta = MATE_SCORE * 2

        for move in moves:
            board.push(move)
            val = self._alphabeta(board, self.depth - 1, alpha, beta, not maximizing)
            board.pop()
            # Keep deterministic ordering/alpha-beta tight, apply small tie-break noise only for move choice
            jitter = self.rng.gauss(0.0, noise_std) if noise_std > 0 else 0.0
            scored_moves.append((move, val, val + jitter))
            if maximizing:
                alpha = max(alpha, val)
            else:
                beta = min(beta, val)

        if maximizing:
            best = max(scored_moves, key=lambda x: x[2])
        else:
            best = min(scored_moves, key=lambda x: x[2])

        return best[0], float(best[1]), self.nodes_searched

    def weight_summary(self) -> Dict[str, float]:
        return {name: round(float(w), 4) for name, w in zip(FEATURE_NAMES, self.weights)}

    def save(self, path: Path) -> None:
        data: Dict[str, Any] = {
            "name": self.name,
            "style": self.style,
            "depth": self.depth,
            "quiescence_depth": self.quiescence_depth,
            "weights": self.weights.tolist(),
            "feature_names": FEATURE_NAMES,
        }
        if self.mlp_params is not None:
            data["mlp_params"] = {
                "mean": self.mlp_params["mean"].tolist(),
                "scale": self.mlp_params["scale"].tolist(),
                "coefs": [c.tolist() for c in self.mlp_params["coefs"]],
                "intercepts": [b.tolist() for b in self.mlp_params["intercepts"]],
            }
        path.write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: Path) -> "ChessAI":
        data = json.loads(path.read_text())
        mlp_raw = data.get("mlp_params")
        mlp_params = None
        if mlp_raw is not None:
            mlp_params = {
                "mean": np.array(mlp_raw["mean"], dtype=np.float64),
                "scale": np.array(mlp_raw["scale"], dtype=np.float64),
                "coefs": [np.array(c, dtype=np.float64) for c in mlp_raw["coefs"]],
                "intercepts": [np.array(b, dtype=np.float64) for b in mlp_raw["intercepts"]],
            }
        return cls(
            name=data["name"],
            style=data["style"],
            weights=np.array(data["weights"], dtype=np.float64),
            depth=data.get("depth", 2),
            quiescence_depth=data.get("quiescence_depth", 2),
            mlp_params=mlp_params,
        )
