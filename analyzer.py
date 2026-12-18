"""Deep behavioral and win-attribution analysis of chess AI matches."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List

import numpy as np

from arena import GameRecord
from features import FEATURE_NAMES

IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}


def _safe_mean(vals: List[float]) -> float:
    return round(float(np.mean(vals)), 4) if vals else 0.0


def analyze_match(games: List[GameRecord], ai1_name: str, ai2_name: str) -> Dict[str, Any]:
    """Analyze how both AIs play and how decisive games are won."""
    standings: Dict[str, Dict[str, int]] = {
        ai1_name: {"wins": 0, "draws": 0, "losses": 0, "wins_white": 0, "wins_black": 0},
        ai2_name: {"wins": 0, "draws": 0, "losses": 0, "wins_white": 0, "wins_black": 0},
    }
    terminations = Counter()

    # Per-AI behavioral accumulators
    behavior: Dict[str, Dict[str, Any]] = {
        name: {
            "total_moves": 0,
            "captures": 0,
            "checks": 0,
            "promotions": 0,
            "castled_games": 0,
            "castle_moves": [],
            "nodes": [],
            "openings": Counter(),
            # Feature averages from the AI's own perspective (positive = favorable to this AI)
            "mobility_adv": [],
            "center_adv": [],
            "king_shield_adv": [],
            "king_attack_adv": [],
            "pawn_weakness_adv": [],  # negative = fewer doubled/isolated pawns than opponent
            "passed_pawn_adv": [],
            "material_adv": [],
        }
        for name in (ai1_name, ai2_name)
    }

    decisive_analyses: List[Dict[str, Any]] = []
    win_mechanisms = Counter()

    for g in games:
        terminations[g.termination] += 1
        if g.result == "1-0":
            standings[g.white_name]["wins"] += 1
            standings[g.white_name]["wins_white"] += 1
            standings[g.black_name]["losses"] += 1
        elif g.result == "0-1":
            standings[g.black_name]["wins"] += 1
            standings[g.black_name]["wins_black"] += 1
            standings[g.white_name]["losses"] += 1
        else:
            standings[g.white_name]["draws"] += 1
            standings[g.black_name]["draws"] += 1

        castled_in_game = {g.white_name: False, g.black_name: False}
        first_two_moves = {g.white_name: [], g.black_name: []}

        for p in g.plies:
            b = behavior[p.player_name]
            sign = 1.0 if p.color == "white" else -1.0
            b["total_moves"] += 1
            if p.is_capture:
                b["captures"] += 1
            if p.is_check:
                b["checks"] += 1
            if p.is_promotion:
                b["promotions"] += 1
            if p.is_castling and not castled_in_game[p.player_name]:
                castled_in_game[p.player_name] = True
                b["castled_games"] += 1
                b["castle_moves"].append(p.move_number)
            b["nodes"].append(p.nodes)

            if len(first_two_moves[p.player_name]) < 2:
                first_two_moves[p.player_name].append(p.san)

            f = p.features_after
            b["mobility_adv"].append(sign * f[IDX["mobility"]])
            b["center_adv"].append(sign * f[IDX["center_control"]])
            b["king_shield_adv"].append(sign * f[IDX["king_shield"]])
            b["king_attack_adv"].append(sign * f[IDX["king_attack"]])
            b["pawn_weakness_adv"].append(sign * (f[IDX["doubled_pawns"]] + f[IDX["isolated_pawns"]]))
            b["passed_pawn_adv"].append(sign * f[IDX["passed_pawns"]])
            mat_sum = sum(f[IDX[k]] for k in ("material_pawn", "material_knight", "material_bishop", "material_rook", "material_queen"))
            b["material_adv"].append(sign * mat_sum)

        for pname, seq in first_two_moves.items():
            if seq:
                behavior[pname]["openings"][" ".join(seq)] += 1

        # Analyze decisive game: how did the winner win?
        if g.winner_name is not None and g.plies:
            w_sign = 1.0 if g.winner_name == g.white_name else -1.0
            evals_winner = [w_sign * p.eval_white for p in g.plies]

            # Biggest single-ply swing toward the winner
            swings = [0.0] + [evals_winner[i] - evals_winner[i - 1] for i in range(1, len(evals_winner))]
            tp_idx = int(np.argmax(swings))
            tp_ply = g.plies[tp_idx]

            # First ply where winner holds >= +2.0 pawns for rest of game
            decisive_idx = len(g.plies) - 1
            for i in range(len(evals_winner)):
                if all(v >= 2.0 for v in evals_winner[i:]):
                    decisive_idx = i
                    break
            decisive_ply = g.plies[decisive_idx]

            # Feature snapshot at decisive moment (or 75% through game)
            snap_ply = g.plies[min(decisive_idx, len(g.plies) - 1)]
            sf = snap_ply.features_after
            mat_adv = w_sign * sum(sf[IDX[k]] for k in ("material_pawn", "material_knight", "material_bishop", "material_rook", "material_queen"))
            mob_adv = w_sign * sf[IDX["mobility"]]
            king_att_adv = w_sign * sf[IDX["king_attack"]]
            passed_adv = w_sign * sf[IDX["passed_pawns"]]
            center_adv = w_sign * sf[IDX["center_control"]]

            # Classify winning mechanism
            max_swing = float(swings[tp_idx])
            if g.termination == "checkmate" and tp_ply.ply < 60 and king_att_adv > 0.3 and mat_adv < 4.0:
                mechanism = "King Attack / Direct Checkmate"
            elif max_swing >= 2.5 or mat_adv >= 3.0:
                mechanism = "Tactical Blunder / Material Advantage"
            elif passed_adv >= 0.8 or snap_ply.phase < 0.35:
                mechanism = "Endgame / Passed Pawn Conversion"
            else:
                mechanism = "Positional Squeeze & Cumulative Pressure"

            win_mechanisms[mechanism] += 1
            decisive_analyses.append(
                {
                    "game_id": g.game_id,
                    "winner": g.winner_name,
                    "winner_color": "white" if g.winner_name == g.white_name else "black",
                    "loser": g.loser_name,
                    "termination": g.termination,
                    "total_plies": g.total_plies,
                    "mechanism": mechanism,
                    "turning_point_ply": tp_ply.ply,
                    "turning_point_move": f"{tp_ply.move_number}. {tp_ply.san} ({tp_ply.player_name})",
                    "turning_point_swing": round(max_swing, 2),
                    "decisive_advantage_ply": decisive_ply.ply,
                    "winner_feature_advantages_at_decisive": {
                        "material": round(mat_adv, 2),
                        "mobility": round(mob_adv, 2),
                        "center_control": round(center_adv, 2),
                        "king_attack": round(king_att_adv, 2),
                        "passed_pawns": round(passed_adv, 2),
                    },
                }
            )

    num_games = len(games)
    play_styles: Dict[str, Dict[str, Any]] = {}
    for name, b in behavior.items():
        tm = max(1, b["total_moves"])
        play_styles[name] = {
            "total_moves": b["total_moves"],
            "capture_rate_pct": round(100.0 * b["captures"] / tm, 2),
            "check_rate_pct": round(100.0 * b["checks"] / tm, 2),
            "promotions": b["promotions"],
            "castling_rate_pct": round(100.0 * b["castled_games"] / max(1, num_games), 1),
            "avg_castling_move": _safe_mean(b["castle_moves"]),
            "avg_nodes_per_move": round(float(np.mean(b["nodes"])), 1) if b["nodes"] else 0.0,
            "top_openings": b["openings"].most_common(3),
            "avg_feature_profile": {
                "material_adv": _safe_mean(b["material_adv"]),
                "mobility_adv": _safe_mean(b["mobility_adv"]),
                "center_adv": _safe_mean(b["center_adv"]),
                "king_shield_adv": _safe_mean(b["king_shield_adv"]),
                "king_attack_adv": _safe_mean(b["king_attack_adv"]),
                "pawn_weakness_adv": _safe_mean(b["pawn_weakness_adv"]),
                "passed_pawn_adv": _safe_mean(b["passed_pawn_adv"]),
            },
        }

    return {
        "num_games": num_games,
        "avg_game_plies": _safe_mean([g.total_plies for g in games]),
        "standings": standings,
        "terminations": dict(terminations),
        "play_styles": play_styles,
        "win_mechanisms": dict(win_mechanisms),
        "decisive_games": decisive_analyses,
    }
