"""Collect every robot-game run into one summary: .runtime/test_results/RESULTS.md + results.csv.

Run from the repository root:  python software/chess_robot/tools/collect_game_results.py
Each run folder (.runtime/robot_game_<date>_<time>/) keeps its full evidence: events.jsonl, game.pgn,
game_video.mp4, snapshots/ and every motion program (prog_*.json) with its verified result (exec_*/).
"""
import csv, json
from pathlib import Path

RT = Path(".runtime"); OUT = RT / "test_results"; OUT.mkdir(exist_ok=True)
rows = []
for run in sorted(RT.glob("robot_game_*")):
    ev = run / "events.jsonl"
    if not ev.exists():
        continue
    events = [json.loads(l) for l in ev.read_text(encoding="utf-8").splitlines() if l.strip()]
    kinds = [e["event"] for e in events]
    start = next((e for e in events if e["event"] == "start"), {})
    moves = [e for e in events if e["event"] in ("move_verified", "human_move")]
    offs = [e["placement_offset_mm"] for e in events if e["event"] == "move_verified" and e.get("placement_offset_mm") is not None]
    secs = [e["seconds"] for e in events if e["event"] == "move_verified" and e.get("seconds")]
    if start.get("plan_only"):
        outcome = "rehearsal (no motion)"
    elif "game_over" in kinds:
        outcome = next(e for e in events if e["event"] == "game_over")["result"]
    elif "calibration_done" in kinds:
        outcome = "calibration"
    elif "operator_end" in kinds:
        outcome = "ended by operator"
    elif "fault_paused" in kinds:
        outcome = "paused after a problem"
    else:
        outcome = "stopped"
    rows.append({
        "run": run.name, "mode": start.get("mode", "?"), "outcome": outcome,
        "robot_moves": sum(1 for e in moves if e["event"] == "move_verified"),
        "human_moves": sum(1 for e in moves if e["event"] == "human_move"),
        "illegal_attempts": kinds.count("illegal_move"),
        "avg_placement_mm": round(sum(offs) / len(offs), 1) if offs else "",
        "avg_seconds_per_move": round(sum(secs) / len(secs), 1) if secs else "",
        "pgn": (run / "game.pgn").read_text(encoding="utf-8").strip().splitlines()[-1] if (run / "game.pgn").exists() else "",
        "video": str(run / "game_video.mp4") if (run / "game_video.mp4").exists() else "",
    })
with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["run"]); w.writeheader(); w.writerows(rows)
lines = ["# Robot chess test results", "", "| Run | Mode | Outcome | Robot moves | Human moves | Illegal | Avg placement mm | Avg s/move |",
         "|---|---|---|---|---|---|---|---|"]
for r in rows:
    lines.append(f"| {r['run']} | {r['mode']} | {r['outcome']} | {r['robot_moves']} | {r['human_moves']} | {r['illegal_attempts']} | "
                 f"{r['avg_placement_mm']} | {r['avg_seconds_per_move']} |")
(OUT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"{len(rows)} runs -> {OUT / 'RESULTS.md'} and results.csv")
