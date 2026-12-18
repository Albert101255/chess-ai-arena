# Chess AI Arena — Self-Play, Win Analysis, Multi-Algorithm Training & Live Viewer

An end-to-end chess AI experimentation platform where two distinct Alpha-Beta + Quiescence search agents (**TalBot** and **PetrosianBot**) play against each other, get analyzed for play style and win attribution, are trained via multiple ML/RL algorithms on their match telemetry, and can be watched live in a Chess.com-style web UI.

---

## What We Built

- **`features.py`** — Fast bitboard-based extraction of 17 chess features (`material_pawn/knight/bishop/rook/queen`, middlegame/endgame piece-square tables, bishop pair, center control, mobility, king shield, king attack, doubled/isolated/passed pawns, rooks on open files, tempo).
- **`agents.py`** — `ChessAI` using Alpha-Beta + Quiescence search with MVV-LVA move ordering, controlled opening/middlegame exploration noise, and support for both linear feature weights and pure-NumPy 2-layer MLP evaluation:
  - **TalBot** (*Aggressive/Tactical*): higher initial weights on king attacks (`1.80`), mobility (`1.60`), center control (`1.40`), and passed pawns (`1.30`).
  - **PetrosianBot** (*Positional/Solid*): higher initial weights on material, king shield (`1.60`), pawn structure (`-1.40` doubled/isolated), and endgame PST (`1.25`).
- **`arena.py`** — Match runner logging per-ply FENs, evaluations, captures, checks, castling, game phase, and PGNs.
- **`analyzer.py`** — Behavioral profiler (capture %, check %, castling %, openings, average feature edges) and win-attribution analyzer (turning points, evaluation swings, winning mechanisms).
- **`trainer.py`** — TD($\lambda$) return builder + regularized Ridge regression trainer.
- **`train_algorithms.py`** — Multi-algorithm trainer & benchmark comparing **TD-Ridge**, **NeuralNet-MLP** (`[17 -> 32 -> 16 -> 1]` ReLU network exported to pure NumPy), and **TD-MomentumSGD** (online momentum TD-error gradient descent).
- **`run_experiment.py`** — Full baseline match → analysis → training → post-training match → baseline benchmark pipeline.
- **`live_server.py` & `web/index.html`** — Live Chess.com-style (`#769656` / `#eeeed2`) web viewer with Staunton SVG pieces, live evaluation bar, move list, play-style stats, win attribution log, and on-demand live training across all 3 algorithms.
- **`record_linkedin_video.py`** — Playwright + FFmpeg script that recorded `output/chess_ai_live_linkedin.mp4` (`1280×760`, H.264, 30 fps).

---

## What We Tried & Experiment Summary

### 1. Baseline Match & Win Analysis (10 games)
- **PetrosianBot:** **5W – 2D – 3L** (3W as White, 2W as Black)
- **TalBot:** **3W – 2D – 5L** (1W as White, 2W as Black)
- **Why PetrosianBot Won:** `TalBot`'s aggressive `king_attack` (`1.80`) and `mobility` (`1.60`) weights caused it to overextend and lose material (`-0.40` avg material edge), whereas `PetrosianBot` maintained material and center discipline (`+0.74` avg material edge, `+0.12` center). All 8 decisive games were decided by **Tactical Blunder / Material Advantage** (`+3.7` to `+13.3` pawn swings).

### 2. Initial TD($\lambda$) + Ridge Training (1,600 positions)
- **TalBot** value MSE dropped from `21.6291 → 9.3858` (largest updates: `king_attack -0.8366`, `mobility -0.8219`), and `TalBot_Trained` beat `TalBot_Baseline` **4W – 0D – 2L**.
- **PetrosianBot** value MSE dropped from `18.5382 → 9.0645` (`PetrosianBot_Trained` vs `PetrosianBot_Baseline`: **1W – 3D – 2L**).
- Post-training 10-game match: **PetrosianBot 6W – 2D – 2L** vs **TalBot 2W – 2D – 6L** (including a 67-ply checkmate).

### 3. Multi-Algorithm Training & Benchmark (20 games / 3,107 positions)
Each AI was trained with 3 distinct algorithms and tested in 4-game matches against its untrained baseline:

| AI | Algorithm | Value MSE | vs Baseline | Points |
| :--- | :--- | :--- | :--- | :--- |
| **TalBot** | **TD-Ridge** *(Best)* | `14.6443 → 7.6917` | **2W – 1D – 1L** | **2.5 / 4.0** |
| **TalBot** | **NeuralNet-MLP** | `1.2405` | **2W – 1D – 1L** | **2.5 / 4.0** |
| **TalBot** | **TD-MomentumSGD** | `14.6443 → 6.4489` | **1W – 1D – 2L** | **1.5 / 4.0** |
| **PetrosianBot** | **NeuralNet-MLP** *(Best)* | `1.3133` | **3W – 1D – 0L** | **3.5 / 4.0** |
| **PetrosianBot** | **TD-Ridge** | `12.0559 → 7.4775` | **2W – 2D – 0L** | **3.0 / 4.0** |
| **PetrosianBot** | **TD-MomentumSGD** | `12.0559 → 6.4812` | **1W – 2D – 1L** | **2.0 / 4.0** |

**Championship (Best vs Best, 4 games):**
- **PetrosianBot (`NeuralNet-MLP`)** defeated **TalBot (`TD-Ridge`)** **3W – 0D – 1L**.

---

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Run the full experiment
.venv/bin/python run_experiment.py

# Train & benchmark all 3 algorithms
.venv/bin/python train_algorithms.py

# Launch the live Chess.com-style viewer
.venv/bin/python live_server.py
# Open http://localhost:8765
```
