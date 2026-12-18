"""Train both ChessAI agents from self-play / match telemetry using TD(lambda) + Ridge."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from agents import ChessAI
from arena import GameRecord
from features import FEATURE_NAMES, NUM_FEATURES


def build_training_dataset(
    games: List[GameRecord],
    td_lambda: float = 0.85,
    outcome_scale: float = 8.0,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Build (X, y_td, game_winners) from match GameRecords using TD(lambda) returns."""
    X_list: List[np.ndarray] = []
    y_list: List[float] = []
    winners: List[str] = []

    for g in games:
        if not g.plies:
            continue
        if g.result == "1-0":
            z = 1.0
        elif g.result == "0-1":
            z = -1.0
        else:
            z = 0.0

        T = len(g.plies)
        targets = np.zeros(T, dtype=np.float64)
        G = outcome_scale * z
        for t in range(T - 1, -1, -1):
            targets[t] = G
            v_t = float(np.clip(g.plies[t].eval_white, -12.0, 12.0))
            G = (1.0 - td_lambda) * v_t + td_lambda * G

        for t, p in enumerate(g.plies):
            feats = np.array(p.features_after, dtype=np.float64)
            # Match evaluate_white's phase-blending of pst_mg (idx 5) and pst_eg (idx 6)
            feats[5] *= p.phase
            feats[6] *= (1.0 - p.phase)
            X_list.append(feats)
            y_list.append(float(targets[t]))
            winners.append(g.winner_name or "draw")

    return np.vstack(X_list), np.array(y_list, dtype=np.float64), winners


def train_ai_from_games(
    ai: ChessAI,
    games: List[GameRecord],
    prior_strength: float = 250.0,
    lr_blend: float = 0.65,
    td_lambda: float = 0.85,
) -> Dict[str, Any]:
    """Update an AI's evaluation weights using regularized TD(lambda) regression.

    Solves: min_w ||S^(1/2)(Xw - y)||^2 + prior_strength * ||w - w_old||^2
    and blends with w_old by lr_blend.
    """
    X, y, winners = build_training_dataset(games, td_lambda=td_lambda)
    w_old = ai.weights.copy()

    # Sample weights: emphasize positions where the AI lost (to fix blind spots) and decisive games
    sample_w = np.ones(len(y), dtype=np.float64)
    for i, w_name in enumerate(winners):
        if w_name == "draw":
            sample_w[i] = 0.6
        elif w_name != ai.name:
            sample_w[i] = 1.5  # learn extra from games lost
        else:
            sample_w[i] = 1.1  # reinforce winning patterns

    preds_before = X @ w_old
    mse_before = float(np.mean((preds_before - y) ** 2))

    # Weighted Ridge toward w_old: (X^T W X + alpha I) w = X^T W y + alpha w_old
    WX = X * sample_w[:, None]
    A = WX.T @ X + prior_strength * np.eye(NUM_FEATURES)
    b = WX.T @ y + prior_strength * w_old
    w_fit = np.linalg.solve(A, b)

    w_new = (1.0 - lr_blend) * w_old + lr_blend * w_fit
    # Keep core material weights in sensible positive range [0.6, 1.8]
    w_new[:5] = np.clip(w_new[:5], 0.6, 1.8)

    ai.weights = w_new
    preds_after = X @ w_new
    mse_after = float(np.mean((preds_after - y) ** 2))

    weight_deltas = {
        name: round(float(w_new[i] - w_old[i]), 4)
        for i, name in enumerate(FEATURE_NAMES)
    }

    return {
        "ai_name": ai.name,
        "num_positions": len(y),
        "mse_before": round(mse_before, 4),
        "mse_after": round(mse_after, 4),
        "weights_before": {n: round(float(v), 4) for n, v in zip(FEATURE_NAMES, w_old)},
        "weights_after": {n: round(float(v), 4) for n, v in zip(FEATURE_NAMES, w_new)},
        "weight_deltas": weight_deltas,
    }
