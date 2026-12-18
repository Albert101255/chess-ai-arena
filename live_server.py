"""Live web server for watching TalBot vs PetrosianBot play chess in real time."""

from __future__ import annotations

import json
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

import chess

from agents import ChessAI, default_petrosian_weights, default_talbot_weights
from analyzer import analyze_match
from arena import GameRecord, PlyRecord
from features import extract_features, game_phase
from train_algorithms import load_games_from_pgns, train_mlp, train_td_sgd_momentum
from trainer import build_training_dataset, train_ai_from_games

BASE_DIR = Path(__file__).parent
OUT_DIR = BASE_DIR / "output"
WEB_DIR = BASE_DIR / "web"


class LiveArenaState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.talbot_base = ChessAI("TalBot", "Aggressive/Tactical", default_talbot_weights(), depth=2, quiescence_depth=2, rng=random.Random(101))
        self.petrosian_base = ChessAI("PetrosianBot", "Positional/Solid", default_petrosian_weights(), depth=2, quiescence_depth=2, rng=random.Random(202))

        self.talbot = self._load_or_clone(OUT_DIR / "talbot_trained.json", self.talbot_base)
        self.petrosian = self._load_or_clone(OUT_DIR / "petrosian_trained.json", self.petrosian_base)

        self.mode = "trained" if (OUT_DIR / "talbot_trained.json").exists() else "baseline"
        self.white_is_talbot = True
        self.delay_ms = 450
        self.running = False
        self.step_once = False

        self.board = chess.Board()
        self.plies: List[PlyRecord] = []
        self.last_move_from: Optional[str] = None
        self.last_move_to: Optional[str] = None
        self.current_eval: float = 0.0
        self.thinking_ai: Optional[str] = None
        self.game_id = 1
        self.max_plies = 160
        self.completed_games: List[GameRecord] = []
        self.last_training_info: Optional[Dict[str, Any]] = None
        self.game_start_ts = time.perf_counter()

        # Load training metrics if available
        tm_path = OUT_DIR / "training_metrics.json"
        if tm_path.exists():
            try:
                self.last_training_info = json.loads(tm_path.read_text())
            except Exception:
                pass

    @staticmethod
    def _load_or_clone(path: Path, fallback: ChessAI) -> ChessAI:
        if path.exists():
            try:
                return ChessAI.load(path)
            except Exception:
                pass
        return fallback.clone()

    def _active_pair(self) -> tuple[ChessAI, ChessAI]:
        if self.mode == "baseline":
            t, p = self.talbot_base, self.petrosian_base
        else:
            t, p = self.talbot, self.petrosian
        return (t, p) if self.white_is_talbot else (p, t)

    def reset_board(self, swap: bool = False) -> None:
        if swap:
            self.white_is_talbot = not self.white_is_talbot
        self.board = chess.Board()
        self.plies = []
        self.last_move_from = None
        self.last_move_to = None
        self.current_eval = 0.0
        self.thinking_ai = None
        self.game_start_ts = time.perf_counter()

    def _finalize_game(self) -> None:
        white_ai, black_ai = self._active_pair()
        outcome = self.board.outcome(claim_draw=True)
        if outcome is not None:
            result = outcome.result()
            termination = outcome.termination.name.lower()
        else:
            feats = extract_features(self.board)
            mat_diff = float(sum(feats[:5]))
            if mat_diff >= 3.0:
                result, termination = "1-0", "adjudication_material"
            elif mat_diff <= -3.0:
                result, termination = "0-1", "adjudication_material"
            else:
                result, termination = "1/2-1/2", "adjudication_draw_max_plies"

        if result == "1-0":
            winner, loser = white_ai.name, black_ai.name
        elif result == "0-1":
            winner, loser = black_ai.name, white_ai.name
        else:
            winner, loser = None, None

        rec = GameRecord(
            game_id=self.game_id,
            white_name=white_ai.name,
            black_name=black_ai.name,
            result=result,
            winner_name=winner,
            loser_name=loser,
            termination=termination,
            total_plies=len(self.plies),
            duration_sec=time.perf_counter() - self.game_start_ts,
            pgn="",
            plies=list(self.plies),
        )
        self.completed_games.append(rec)
        self.game_id += 1

    def play_one_ply(self) -> bool:
        """Advance the live game by one ply. Returns True if game just ended."""
        with self.lock:
            if self.board.is_game_over(claim_draw=True) or len(self.plies) >= self.max_plies:
                return True
            white_ai, black_ai = self._active_pair()
            active_ai = white_ai if self.board.turn == chess.WHITE else black_ai
            color_str = "white" if self.board.turn == chess.WHITE else "black"
            self.thinking_ai = active_ai.name
            board_copy = self.board.copy()
            ply_num = len(self.plies) + 1

        # Run search outside lock so /api/state stays responsive
        move, eval_white, nodes = active_ai.select_move(board_copy, ply=ply_num - 1)

        with self.lock:
            self.thinking_ai = None
            fen_before = self.board.fen()
            move_num = self.board.fullmove_number
            san = self.board.san(move)
            is_cap = self.board.is_capture(move)
            is_cast = self.board.is_castling(move)
            is_promo = move.promotion is not None

            self.board.push(move)
            is_chk = self.board.is_check()
            fen_after = self.board.fen()
            feats = extract_features(self.board)
            phase = game_phase(self.board)

            self.last_move_from = chess.square_name(move.from_square)
            self.last_move_to = chess.square_name(move.to_square)
            self.current_eval = eval_white

            self.plies.append(
                PlyRecord(
                    ply=ply_num,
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

            ended = self.board.is_game_over(claim_draw=True) or len(self.plies) >= self.max_plies
            if ended:
                self._finalize_game()
            return ended

    def train_now(self, algo: str = "TD-Ridge") -> Dict[str, Any]:
        with self.lock:
            games = list(self.completed_games)
            if not games:
                games = load_games_from_pgns(
                    [OUT_DIR / "phase1_baseline_games.pgn", OUT_DIR / "phase2_trained_games.pgn"]
                )
            if not games:
                return {"error": "No games available to train on."}

            if algo == "NeuralNet-MLP":
                X, y, _ = build_training_dataset(games, td_lambda=0.85)
                t_info = train_mlp(self.talbot, X, y, seed=11)
                p_info = train_mlp(self.petrosian, X, y, seed=22)
                t_info["num_positions"] = len(y)
                p_info["num_positions"] = len(y)
            elif algo == "TD-MomentumSGD":
                X, y, winners = build_training_dataset(games, td_lambda=0.85)
                self.talbot.mlp_params = None
                self.petrosian.mlp_params = None
                t_info = train_td_sgd_momentum(self.talbot, X, y, winners)
                p_info = train_td_sgd_momentum(self.petrosian, X, y, winners)
                t_info["num_positions"] = len(y)
                p_info["num_positions"] = len(y)
            else:
                self.talbot.mlp_params = None
                self.petrosian.mlp_params = None
                t_info = train_ai_from_games(self.talbot, games)
                p_info = train_ai_from_games(self.petrosian, games)
                t_info["algo"] = "TD-Ridge"
                p_info["algo"] = "TD-Ridge"

            self.mode = "trained"
            self.last_training_info = {"algo": algo, "TalBot": t_info, "PetrosianBot": p_info}
            return self.last_training_info

    def get_state(self) -> Dict[str, Any]:
        with self.lock:
            white_ai, black_ai = self._active_pair()
            check_sq = None
            if self.board.is_check():
                ksq = self.board.king(self.board.turn)
                if ksq is not None:
                    check_sq = chess.square_name(ksq)

            analysis = None
            if self.completed_games:
                analysis = analyze_match(self.completed_games, "TalBot", "PetrosianBot")

            return {
                "fen": self.board.fen(),
                "turn": "white" if self.board.turn == chess.WHITE else "black",
                "white_ai": {"name": white_ai.name, "style": white_ai.style},
                "black_ai": {"name": black_ai.name, "style": black_ai.style},
                "mode": self.mode,
                "running": self.running,
                "delay_ms": self.delay_ms,
                "thinking_ai": self.thinking_ai,
                "eval_white": round(self.current_eval, 2),
                "last_move": {"from": self.last_move_from, "to": self.last_move_to},
                "check_square": check_sq,
                "game_id": self.game_id,
                "ply_count": len(self.plies),
                "game_over": self.board.is_game_over(claim_draw=True) or len(self.plies) >= self.max_plies,
                "moves": [
                    {
                        "ply": p.ply,
                        "move_number": p.move_number,
                        "color": p.color,
                        "san": p.san,
                        "eval": round(p.eval_white, 2),
                    }
                    for p in self.plies
                ],
                "completed_games_count": len(self.completed_games),
                "analysis": analysis,
                "training_info": self.last_training_info,
            }


STATE = LiveArenaState()


def game_loop() -> None:
    while True:
        should_play = False
        is_step = False
        delay = 0.45
        with STATE.lock:
            if STATE.running or STATE.step_once:
                should_play = True
                is_step = STATE.step_once
                STATE.step_once = False
            delay = STATE.delay_ms / 1000.0

        if should_play:
            ended = STATE.play_one_ply()
            if ended and not is_step:
                time.sleep(1.5)
                with STATE.lock:
                    if STATE.running:
                        STATE.reset_board(swap=True)
            elif not is_step:
                time.sleep(max(0.02, delay))
        else:
            time.sleep(0.08)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return  # suppress noisy per-poll logs

    def _send_json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/" or self.path == "/index.html":
            html = (WEB_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        elif self.path == "/api/state":
            self._send_json(STATE.get_state())
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        if self.path != "/api/control":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
        action = payload.get("action")

        if action == "start":
            with STATE.lock:
                if STATE.board.is_game_over(claim_draw=True) or len(STATE.plies) >= STATE.max_plies:
                    STATE.reset_board(swap=True)
                STATE.running = True
        elif action == "pause":
            with STATE.lock:
                STATE.running = False
        elif action == "step":
            with STATE.lock:
                STATE.running = False
                STATE.step_once = True
        elif action == "new_game":
            with STATE.lock:
                STATE.running = False
                STATE.reset_board(swap=False)
        elif action == "swap_colors":
            with STATE.lock:
                STATE.running = False
                STATE.reset_board(swap=True)
        elif action == "set_speed":
            with STATE.lock:
                STATE.delay_ms = int(payload.get("delay_ms", 450))
        elif action == "set_mode":
            with STATE.lock:
                STATE.mode = payload.get("mode", "trained")
        elif action == "train_now":
            algo = payload.get("algo", "TD-Ridge")
            res = STATE.train_now(algo=algo)
            self._send_json({"ok": True, "training": res, "state": STATE.get_state()})
            return

        self._send_json({"ok": True, "state": STATE.get_state()})


def main() -> None:
    t = threading.Thread(target=game_loop, daemon=True)
    t.start()
    server = ThreadingHTTPServer(("0.0.0.0", 8765), Handler)
    print("Live Chess AI Arena running at http://localhost:8765")
    server.serve_forever()


if __name__ == "__main__":
    main()
