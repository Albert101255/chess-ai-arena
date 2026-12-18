"""Train TalBot and PetrosianBot using 3 distinct ML/RL algorithms and benchmark them."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import chess
import chess.pgn
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from agents import ChessAI, default_petrosian_weights, default_talbot_weights
from analyzer import analyze_match
from arena import GameRecord, PlyRecord, play_match
from features import FEATURE_NAMES, NUM_FEATURES, extract_features, game_phase
from trainer import build_training_dataset, train_ai_from_games

OUT_DIR = Path(__file__).parent / "output"
ALGO_DIR = OUT_DIR / "algos"


def load_games_from_pgns(pgn_paths: List[Path]) -> List[GameRecord]:
    """Reconstruct GameRecord + features from saved PGN files."""
    records: List[GameRecord] = []
    gid = 1
    for path in pgn_paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            while True:
                game = chess.pgn.read_game(f)
                if game is None:
                    break
                board = game.board()
                white_name = game.headers.get("White", "TalBot")
                black_name = game.headers.get("Black", "PetrosianBot")
                result = game.headers.get("Result", "1/2-1/2")
                termination = game.headers.get("Termination", "unknown")
                plies: List[PlyRecord] = []
                for ply_idx, move in enumerate(game.mainline_moves(), start=1):
                    active_name = white_name if board.turn == chess.WHITE else black_name
                    color_str = "white" if board.turn == chess.WHITE else "black"
                    fen_before = board.fen()
                    move_num = board.fullmove_number
                    san = board.san(move)
                    is_cap = board.is_capture(move)
                    is_cast = board.is_castling(move)
                    is_promo = move.promotion is not None
                    board.push(move)
                    feats = extract_features(board)
                    phase = game_phase(board)
                    # Approximate static eval for TD target bootstrapping
                    eval_w = float(np.dot(default_petrosian_weights(), feats))
                    plies.append(
                        PlyRecord(
                            ply=ply_idx,
                            move_number=move_num,
                            color=color_str,
                            player_name=active_name,
                            uci=move.uci(),
                            san=san,
                            fen_before=fen_before,
                            fen_after=board.fen(),
                            eval_white=eval_w,
                            nodes=0,
                            is_capture=is_cap,
                            is_check=board.is_check(),
                            is_castling=is_cast,
                            is_promotion=is_promo,
                            phase=phase,
                            features_after=feats.tolist(),
                        )
                    )
                winner = white_name if result == "1-0" else (black_name if result == "0-1" else None)
                loser = black_name if result == "1-0" else (white_name if result == "0-1" else None)
                records.append(
                    GameRecord(
                        game_id=gid,
                        white_name=white_name,
                        black_name=black_name,
                        result=result,
                        winner_name=winner,
                        loser_name=loser,
                        termination=termination,
                        total_plies=len(plies),
                        duration_sec=0.0,
                        pgn="",
                        plies=plies,
                    )
                )
                gid += 1
    return records


def train_mlp(ai: ChessAI, X: np.ndarray, y: np.ndarray, seed: int = 42) -> Dict[str, Any]:
    """Algorithm 2: 2-Layer Neural Network (MLPRegressor) exported to pure NumPy."""
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    mlp = MLPRegressor(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="adam",
        alpha=0.05,
        max_iter=350,
        random_state=seed,
        early_stopping=True,
        validation_fraction=0.15,
    )
    mlp.fit(Xs, y)
    preds = mlp.predict(Xs)
    mse = float(np.mean((preds - y) ** 2))
    ai.mlp_params = {
        "mean": scaler.mean_.copy(),
        "scale": scaler.scale_.copy(),
        "coefs": [c.copy() for c in mlp.coefs_],
        "intercepts": [b.copy() for b in mlp.intercepts_],
    }
    return {"algo": "NeuralNet-MLP", "mse": round(mse, 4), "iters": int(mlp.n_iter_)}


def train_td_sgd_momentum(
    ai: ChessAI,
    X: np.ndarray,
    y: np.ndarray,
    winners: List[str],
    epochs: int = 35,
    lr: float = 0.004,
    momentum: float = 0.85,
    l2_prior: float = 0.02,
) -> Dict[str, Any]:
    """Algorithm 3: Online Momentum TD-Error Gradient Descent with loss-emphasis."""
    w_prior = ai.weights.copy()
    w = ai.weights.copy()
    v = np.zeros_like(w)
    mse_before = float(np.mean((X @ w - y) ** 2))

    n = len(y)
    rng = np.random.default_rng(77)
    sample_w = np.array(
        [0.6 if wn == "draw" else (1.6 if wn != ai.name else 1.1) for wn in winners],
        dtype=np.float64,
    )

    batch_size = 64
    for _ in range(epochs):
        idx = rng.permutation(n)
        for start in range(0, n, batch_size):
            b = idx[start : start + batch_size]
            xb = X[b]
            yb = y[b]
            sw = sample_w[b]
            err = (xb @ w - yb) * sw
            grad = (xb.T @ err) / len(b) + l2_prior * (w - w_prior)
            v = momentum * v - lr * grad
            w = w + v
            w[:5] = np.clip(w[:5], 0.6, 1.8)

    ai.weights = w
    mse_after = float(np.mean((X @ w - y) ** 2))
    return {
        "algo": "TD-MomentumSGD",
        "mse_before": round(mse_before, 4),
        "mse_after": round(mse_after, 4),
    }


def score_record(standings: Dict[str, Dict[str, int]], name: str) -> float:
    s = standings[name]
    return s["wins"] + 0.5 * s["draws"]


def main() -> None:
    ALGO_DIR.mkdir(parents=True, exist_ok=True)
    games = load_games_from_pgns(
        [OUT_DIR / "phase1_baseline_games.pgn", OUT_DIR / "phase2_trained_games.pgn"]
    )
    print(f"Loaded {len(games)} games ({sum(g.total_plies for g in games)} positions) from PGNs.")

    X, y, winners = build_training_dataset(games, td_lambda=0.85)

    tal_base = ChessAI("TalBot", "Aggressive/Tactical", default_talbot_weights(), depth=2, quiescence_depth=2, rng=random.Random(101))
    pet_base = ChessAI("PetrosianBot", "Positional/Solid", default_petrosian_weights(), depth=2, quiescence_depth=2, rng=random.Random(202))

    # Build 3 algorithmic variants for each AI
    variants: Dict[str, Dict[str, Tuple[ChessAI, Dict[str, Any]]]] = {"TalBot": {}, "PetrosianBot": {}}

    for base, seed in ((tal_base, 11), (pet_base, 22)):
        # 1. TD-Ridge
        a_ridge = base.clone()
        info_ridge = train_ai_from_games(a_ridge, games)
        a_ridge.save(ALGO_DIR / f"{base.name.lower()}_ridge.json")
        variants[base.name]["TD-Ridge"] = (a_ridge, info_ridge)

        # 2. NeuralNet-MLP
        a_mlp = base.clone()
        info_mlp = train_mlp(a_mlp, X, y, seed=seed)
        a_mlp.save(ALGO_DIR / f"{base.name.lower()}_mlp.json")
        variants[base.name]["NeuralNet-MLP"] = (a_mlp, info_mlp)

        # 3. TD-MomentumSGD
        a_sgd = base.clone()
        info_sgd = train_td_sgd_momentum(a_sgd, X, y, winners)
        a_sgd.save(ALGO_DIR / f"{base.name.lower()}_sgd.json")
        variants[base.name]["TD-MomentumSGD"] = (a_sgd, info_sgd)

    print("\n=== Benchmarking All 3 Algorithms vs Untrained Baseline (4 games each) ===")
    bench_results: Dict[str, Dict[str, Any]] = {"TalBot": {}, "PetrosianBot": {}}
    best_models: Dict[str, Tuple[str, ChessAI, float]] = {}

    for base in (tal_base, pet_base):
        best_algo = ""
        best_ai = base
        best_pts = -1.0
        for algo_name, (trained_ai, train_info) in variants[base.name].items():
            tr = trained_ai.clone(f"_{algo_name}")
            bl = base.clone("_Baseline")
            print(f"\n--- {tr.name} vs {bl.name} ---")
            b_games = play_match(tr, bl, num_games=4, max_plies=160, verbose=True)
            b_ana = analyze_match(b_games, tr.name, bl.name)
            st = b_ana["standings"][tr.name]
            pts = score_record(b_ana["standings"], tr.name)
            bench_results[base.name][algo_name] = {
                "train_info": train_info,
                "vs_baseline": st,
                "points_out_of_4": pts,
            }
            if pts > best_pts:
                best_pts = pts
                best_algo = algo_name
                best_ai = trained_ai
        best_models[base.name] = (best_algo, best_ai, best_pts)
        print(f"\n>> Best algorithm for {base.name}: {best_algo} ({best_pts}/4.0 pts vs baseline)")

    # Save best models as active trained models for the live viewer
    best_tal_algo, best_tal_ai, _ = best_models["TalBot"]
    best_pet_algo, best_pet_ai, _ = best_models["PetrosianBot"]
    best_tal_ai.save(OUT_DIR / "talbot_trained.json")
    best_pet_ai.save(OUT_DIR / "petrosian_trained.json")

    print(f"\n=== Championship Match: Best TalBot ({best_tal_algo}) vs Best PetrosianBot ({best_pet_algo}) (4 games) ===")
    champ_games = play_match(best_tal_ai.clone(), best_pet_ai.clone(), num_games=4, max_plies=160, verbose=True)
    champ_ana = analyze_match(champ_games, "TalBot", "PetrosianBot")

    summary = {
        "dataset_games": len(games),
        "dataset_positions": len(y),
        "benchmarks": bench_results,
        "best_algorithms": {
            "TalBot": best_tal_algo,
            "PetrosianBot": best_pet_algo,
        },
        "championship_standings": champ_ana["standings"],
    }
    (OUT_DIR / "algo_comparison.json").write_text(json.dumps(summary, indent=2))

    # Write Markdown report
    md = ["# Algorithm Training & Benchmark Comparison\n"]
    md.append(f"Trained both AIs on **{len(games)} games ({len(y)} positions)** using 3 algorithms:\n")
    for name in ("TalBot", "PetrosianBot"):
        md.append(f"## {name} (Best: **{best_models[name][0]}**)")
        for algo_name, res in bench_results[name].items():
            st = res["vs_baseline"]
            ti = res["train_info"]
            mse_str = f"MSE={ti['mse']}" if "mse" in ti else f"MSE={ti['mse_before']}->{ti['mse_after']}"
            md.append(f"- **{algo_name}** ({mse_str}): **{st['wins']}W - {st['draws']}D - {st['losses']}L** ({res['points_out_of_4']}/4.0 pts vs Baseline)")
        md.append("")
    cs = champ_ana["standings"]
    md.append(f"## Championship: TalBot ({best_tal_algo}) vs PetrosianBot ({best_pet_algo})")
    md.append(f"- **TalBot:** {cs['TalBot']['wins']}W - {cs['TalBot']['draws']}D - {cs['TalBot']['losses']}L")
    md.append(f"- **PetrosianBot:** {cs['PetrosianBot']['wins']}W - {cs['PetrosianBot']['draws']}D - {cs['PetrosianBot']['losses']}L")
    (OUT_DIR / "algo_comparison.md").write_text("\n".join(md))
    print(f"\nSaved comparison to {OUT_DIR / 'algo_comparison.md'}")


if __name__ == "__main__":
    main()
