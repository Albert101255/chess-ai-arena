"""End-to-end experiment: Two Chess AIs play, analyze, train on match data, and re-benchmark."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List

from agents import ChessAI, default_petrosian_weights, default_talbot_weights
from analyzer import analyze_match
from arena import GameRecord, play_match
from trainer import train_ai_from_games

OUT_DIR = Path(__file__).parent / "output"


def save_pgns(games: List[GameRecord], path: Path) -> None:
    path.write_text("\n\n".join(g.pgn for g in games))


def format_report(
    p1_analysis: Dict[str, Any],
    train_tal: Dict[str, Any],
    train_pet: Dict[str, Any],
    p2_analysis: Dict[str, Any],
    bench_tal: Dict[str, Any],
    bench_pet: Dict[str, Any],
) -> str:
    lines: List[str] = []
    lines.append("# Chess AI Arena: Self-Play, Win Analysis & Training Report\n")

    lines.append("## 1. Baseline Match (Untrained TalBot vs PetrosianBot)")
    s1 = p1_analysis["standings"]
    lines.append(f"- **Games played:** {p1_analysis['num_games']} (avg {p1_analysis['avg_game_plies']} plies)")
    lines.append(f"- **TalBot (Aggressive/Tactical):** {s1['TalBot']['wins']}W - {s1['TalBot']['draws']}D - {s1['TalBot']['losses']}L (W as White: {s1['TalBot']['wins_white']}, Black: {s1['TalBot']['wins_black']})")
    lines.append(f"- **PetrosianBot (Positional/Solid):** {s1['PetrosianBot']['wins']}W - {s1['PetrosianBot']['draws']}D - {s1['PetrosianBot']['losses']}L (W as White: {s1['PetrosianBot']['wins_white']}, Black: {s1['PetrosianBot']['wins_black']})")
    lines.append(f"- **Terminations:** {p1_analysis['terminations']}\n")

    lines.append("### How Both AIs Play (Baseline Behavioral Profile)")
    for name in ("TalBot", "PetrosianBot"):
        ps = p1_analysis["play_styles"][name]
        fp = ps["avg_feature_profile"]
        lines.append(f"#### {name}")
        lines.append(
            f"- Moves: {ps['total_moves']} | Captures: {ps['capture_rate_pct']}% | Checks: {ps['check_rate_pct']}% | "
            f"Castling: {ps['castling_rate_pct']}% (avg move {ps['avg_castling_move']}) | Avg nodes/move: {ps['avg_nodes_per_move']}"
        )
        lines.append(f"- Top openings (first 2 moves): {ps['top_openings']}")
        lines.append(
            f"- Avg positional edge: material={fp['material_adv']:+.2f}, mobility={fp['mobility_adv']:+.2f}, "
            f"center={fp['center_adv']:+.2f}, king_shield={fp['king_shield_adv']:+.2f}, "
            f"king_attack={fp['king_attack_adv']:+.2f}, passed_pawns={fp['passed_pawn_adv']:+.2f}\n"
        )

    lines.append("### How Games Were Won (Win Attribution)")
    lines.append(f"- **Win mechanisms:** {p1_analysis['win_mechanisms']}")
    for dg in p1_analysis["decisive_games"]:
        adv = dg["winner_feature_advantages_at_decisive"]
        lines.append(
            f"- **Game {dg['game_id']}**: **{dg['winner']}** ({dg['winner_color']}) beat {dg['loser']} "
            f"via `{dg['termination']}` in {dg['total_plies']} plies — **{dg['mechanism']}**. "
            f"Turning point: ply {dg['turning_point_ply']} (`{dg['turning_point_move']}`, swing {dg['turning_point_swing']:+.2f}). "
            f"Decisive edge: mat={adv['material']:+.2f}, mob={adv['mobility']:+.2f}, center={adv['center_control']:+.2f}, "
            f"king_att={adv['king_attack']:+.2f}, passed={adv['passed_pawns']:+.2f}"
        )
    lines.append("")

    lines.append("## 2. Training Results on Match Data (TD(λ) + Regularized Ridge)")
    for tr in (train_tal, train_pet):
        lines.append(f"### {tr['ai_name']}")
        lines.append(f"- Positions trained on: {tr['num_positions']} | Value MSE: `{tr['mse_before']}` -> `{tr['mse_after']}`")
        top_changes = sorted(tr["weight_deltas"].items(), key=lambda kv: abs(kv[1]), reverse=True)[:6]
        lines.append("- Largest weight updates: " + ", ".join(f"`{k}: {v:+.4f}`" for k, v in top_changes))
    lines.append("")

    lines.append("## 3. Post-Training Match & Benchmark")
    s2 = p2_analysis["standings"]
    lines.append(f"### Trained TalBot vs Trained PetrosianBot ({p2_analysis['num_games']} games, avg {p2_analysis['avg_game_plies']} plies)")
    lines.append(f"- **TalBot:** {s2['TalBot']['wins']}W - {s2['TalBot']['draws']}D - {s2['TalBot']['losses']}L")
    lines.append(f"- **PetrosianBot:** {s2['PetrosianBot']['wins']}W - {s2['PetrosianBot']['draws']}D - {s2['PetrosianBot']['losses']}L")
    lines.append(f"- **Win mechanisms:** {p2_analysis['win_mechanisms']}\n")

    lines.append("### Trained vs Untrained Baseline Benchmarks (6 games each)")
    bt = bench_tal["standings"]["TalBot_Trained"]
    bp = bench_pet["standings"]["PetrosianBot_Trained"]
    lines.append(f"- **TalBot_Trained vs TalBot_Baseline:** {bt['wins']}W - {bt['draws']}D - {bt['losses']}L")
    lines.append(f"- **PetrosianBot_Trained vs PetrosianBot_Baseline:** {bp['wins']}W - {bp['draws']}D - {bp['losses']}L")
    return "\n".join(lines)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    talbot_base = ChessAI(
        name="TalBot",
        style="Aggressive/Tactical",
        weights=default_talbot_weights(),
        depth=2,
        quiescence_depth=2,
        rng=random.Random(101),
    )
    petrosian_base = ChessAI(
        name="PetrosianBot",
        style="Positional/Solid",
        weights=default_petrosian_weights(),
        depth=2,
        quiescence_depth=2,
        rng=random.Random(202),
    )

    talbot = talbot_base.clone()
    petrosian = petrosian_base.clone()
    talbot_base.save(OUT_DIR / "talbot_baseline.json")
    petrosian_base.save(OUT_DIR / "petrosian_baseline.json")

    print("=== Phase 1: Baseline Match (TalBot vs PetrosianBot, 10 games) ===")
    p1_games = play_match(talbot, petrosian, num_games=10, max_plies=160, verbose=True)
    save_pgns(p1_games, OUT_DIR / "phase1_baseline_games.pgn")
    (OUT_DIR / "phase1_games.json").write_text(json.dumps([g.to_dict(include_plies=False) for g in p1_games], indent=2))

    print("\n=== Phase 2: Analyzing Play Styles & Win Reasons ===")
    p1_analysis = analyze_match(p1_games, talbot.name, petrosian.name)
    (OUT_DIR / "phase1_analysis.json").write_text(json.dumps(p1_analysis, indent=2))
    print("Standings:", p1_analysis["standings"])
    print("Win mechanisms:", p1_analysis["win_mechanisms"])

    print("\n=== Phase 3: Training Both AIs on Match Data ===")
    train_tal = train_ai_from_games(talbot, p1_games)
    train_pet = train_ai_from_games(petrosian, p1_games)
    talbot.save(OUT_DIR / "talbot_trained.json")
    petrosian.save(OUT_DIR / "petrosian_trained.json")
    (OUT_DIR / "training_metrics.json").write_text(json.dumps({"TalBot": train_tal, "PetrosianBot": train_pet}, indent=2))
    print(f"TalBot MSE: {train_tal['mse_before']} -> {train_tal['mse_after']}")
    print(f"PetrosianBot MSE: {train_pet['mse_before']} -> {train_pet['mse_after']}")

    print("\n=== Phase 4a: Post-Training Match (Trained TalBot vs Trained PetrosianBot, 10 games) ===")
    p2_games = play_match(talbot, petrosian, num_games=10, max_plies=160, verbose=True)
    save_pgns(p2_games, OUT_DIR / "phase2_trained_games.pgn")
    p2_analysis = analyze_match(p2_games, talbot.name, petrosian.name)
    (OUT_DIR / "phase2_analysis.json").write_text(json.dumps(p2_analysis, indent=2))

    print("\n=== Phase 4b: Benchmark Trained vs Untrained Baselines (6 games each) ===")
    tal_tr = talbot.clone("_Trained")
    tal_bl = talbot_base.clone("_Baseline")
    bench_tal_games = play_match(tal_tr, tal_bl, num_games=6, max_plies=160, verbose=True)
    bench_tal = analyze_match(bench_tal_games, tal_tr.name, tal_bl.name)

    pet_tr = petrosian.clone("_Trained")
    pet_bl = petrosian_base.clone("_Baseline")
    bench_pet_games = play_match(pet_tr, pet_bl, num_games=6, max_plies=160, verbose=True)
    bench_pet = analyze_match(bench_pet_games, pet_tr.name, pet_bl.name)

    report = format_report(p1_analysis, train_tal, train_pet, p2_analysis, bench_tal, bench_pet)
    (OUT_DIR / "report.md").write_text(report)
    print(f"\nDone! Full report written to {OUT_DIR / 'report.md'}")


if __name__ == "__main__":
    main()
