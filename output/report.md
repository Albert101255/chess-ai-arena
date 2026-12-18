# Chess AI Arena: Self-Play, Win Analysis & Training Report

## 1. Baseline Match (Untrained TalBot vs PetrosianBot)
- **Games played:** 10 (avg 160.0 plies)
- **TalBot (Aggressive/Tactical):** 3W - 2D - 5L (W as White: 1, Black: 2)
- **PetrosianBot (Positional/Solid):** 5W - 2D - 3L (W as White: 3, Black: 2)
- **Terminations:** {'adjudication_material': 8, 'adjudication_draw_max_plies': 2}

### How Both AIs Play (Baseline Behavioral Profile)
#### TalBot
- Moves: 800 | Captures: 11.25% | Checks: 4.12% | Castling: 10.0% (avg move 37.0) | Avg nodes/move: 361.0
- Top openings (first 2 moves): [('a4 a5', 1), ('h6 b5', 1), ('c4 d4', 1)]
- Avg positional edge: material=-0.40, mobility=-0.03, center=-0.09, king_shield=-0.03, king_attack=+0.03, passed_pawns=+0.02

#### PetrosianBot
- Moves: 800 | Captures: 12.12% | Checks: 4.0% | Castling: 0.0% (avg move 0.0) | Avg nodes/move: 361.4
- Top openings (first 2 moves): [('c6 e6', 1), ('h4 e3', 1), ('c5 h6', 1)]
- Avg positional edge: material=+0.74, mobility=+0.07, center=+0.12, king_shield=+0.02, king_attack=-0.02, passed_pawns=+0.01

### How Games Were Won (Win Attribution)
- **Win mechanisms:** {'Tactical Blunder / Material Advantage': 8}
- **Game 1**: **PetrosianBot** (black) beat TalBot via `adjudication_material` in 160 plies — **Tactical Blunder / Material Advantage**. Turning point: ply 104 (`52. Rg7 (PetrosianBot)`, swing +1006.44). Decisive edge: mat=+3.70, mob=-0.08, center=+0.80, king_att=-0.15, passed=+0.36
- **Game 2**: **PetrosianBot** (white) beat TalBot via `adjudication_material` in 160 plies — **Tactical Blunder / Material Advantage**. Turning point: ply 90 (`45. Ka8 (TalBot)`, swing +981.21). Decisive edge: mat=+11.60, mob=+0.32, center=+0.35, king_att=+0.45, passed=+0.00
- **Game 3**: **TalBot** (white) beat PetrosianBot via `adjudication_material` in 160 plies — **Tactical Blunder / Material Advantage**. Turning point: ply 159 (`80. Rg1 (TalBot)`, swing +19.91). Decisive edge: mat=+6.30, mob=+0.52, center=+0.80, king_att=-0.15, passed=-1.84
- **Game 4**: **PetrosianBot** (white) beat TalBot via `adjudication_material` in 160 plies — **Tactical Blunder / Material Advantage**. Turning point: ply 143 (`72. Na3 (PetrosianBot)`, swing +14.98). Decisive edge: mat=+6.30, mob=+0.72, center=+0.65, king_att=-0.45, passed=-1.00
- **Game 6**: **TalBot** (black) beat PetrosianBot via `adjudication_material` in 160 plies — **Tactical Blunder / Material Advantage**. Turning point: ply 154 (`77. Rh7 (TalBot)`, swing +14.22). Decisive edge: mat=+6.00, mob=-0.08, center=+0.35, king_att=-0.00, passed=+0.08
- **Game 8**: **PetrosianBot** (white) beat TalBot via `adjudication_material` in 160 plies — **Tactical Blunder / Material Advantage**. Turning point: ply 143 (`72. Rh4 (PetrosianBot)`, swing +1002.23). Decisive edge: mat=+5.70, mob=+0.56, center=+0.40, king_att=-0.15, passed=-0.00
- **Game 9**: **PetrosianBot** (black) beat TalBot via `adjudication_material` in 160 plies — **Tactical Blunder / Material Advantage**. Turning point: ply 156 (`78. Rd3+ (PetrosianBot)`, swing +981.72). Decisive edge: mat=+13.30, mob=+0.96, center=+1.35, king_att=+0.30, passed=-0.24
- **Game 10**: **TalBot** (black) beat PetrosianBot via `adjudication_material` in 160 plies — **Tactical Blunder / Material Advantage**. Turning point: ply 26 (`13. Qxc4 (TalBot)`, swing +1020.47). Decisive edge: mat=+6.00, mob=+0.72, center=+0.80, king_att=+0.15, passed=-2.04

## 2. Training Results on Match Data (TD(λ) + Regularized Ridge)
### TalBot
- Positions trained on: 1600 | Value MSE: `21.6291` -> `9.3858`
- Largest weight updates: `king_attack: -0.8366`, `mobility: -0.8219`, `passed_pawns: -0.4905`, `center_control: -0.4843`, `pst_eg: -0.4496`, `doubled_pawns: +0.4492`
### PetrosianBot
- Positions trained on: 1600 | Value MSE: `18.5382` -> `9.0645`
- Largest weight updates: `mobility: -0.6150`, `king_attack: -0.5758`, `doubled_pawns: +0.5090`, `passed_pawns: -0.4645`, `material_knight: -0.4200`, `pst_eg: -0.4168`

## 3. Post-Training Match & Benchmark
### Trained TalBot vs Trained PetrosianBot (10 games, avg 150.7 plies)
- **TalBot:** 2W - 2D - 6L
- **PetrosianBot:** 6W - 2D - 2L
- **Win mechanisms:** {'Tactical Blunder / Material Advantage': 8}

### Trained vs Untrained Baseline Benchmarks (6 games each)
- **TalBot_Trained vs TalBot_Baseline:** 4W - 0D - 2L
- **PetrosianBot_Trained vs PetrosianBot_Baseline:** 1W - 3D - 2L