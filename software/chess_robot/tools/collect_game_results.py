"""Collect every robot-game run into one summary: .runtime/test_results/RESULTS.md + results.csv.

Runs automatically at the end of every robot game; can also be run by hand:
    python software/chess_robot/tools/collect_game_results.py
Each run folder (.runtime/robot_game_<date>_<time>/) keeps its full evidence: events.jsonl, game.pgn,
game_video*.mp4, snapshots/ and every motion program (prog_*.json) with its verified result (exec_*/).
"""
import csv, json
from pathlib import Path

RT = Path(__file__).resolve().parents[3] / ".runtime"


def read_events(path):
    """Events of one run; a line cut off by a hard stop is skipped, not fatal."""
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return [e for e in out if isinstance(e, dict) and "event" in e]


def summarize(run):
    events = read_events(run / "events.jsonl")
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
    pgn = run / "game.pgn"
    pgn_lines = pgn.read_text(encoding="utf-8").strip().splitlines() if pgn.exists() else []
    videos = sorted(run.glob("game_video*.mp4"))
    return {
        "run": run.name, "mode": start.get("mode", "?"), "outcome": outcome,
        "robot_moves": sum(1 for e in moves if e["event"] == "move_verified"),
        "human_moves": sum(1 for e in moves if e["event"] == "human_move"),
        "illegal_attempts": kinds.count("illegal_move"),
        "pauses": kinds.count("fault_paused"),
        "avg_placement_mm": round(sum(offs) / len(offs), 1) if offs else "",
        "avg_seconds_per_move": round(sum(secs) / len(secs), 1) if secs else "",
        "pgn": pgn_lines[-1] if pgn_lines else "",
        "video": ";".join(str(v) for v in videos),
    }


def collect(rt=RT):
    out = rt / "test_results"; out.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in sorted(rt.glob("robot_game_*")):
        if (run / "events.jsonl").exists():
            try:
                rows.append(summarize(run))
            except Exception as exc:          # one broken run never blocks the summary
                rows.append({"run": run.name, "mode": "?", "outcome": f"unreadable ({exc})"})
    fields = ["run", "mode", "outcome", "robot_moves", "human_moves", "illegal_attempts", "pauses",
              "avg_placement_mm", "avg_seconds_per_move", "pgn", "video"]
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval=""); w.writeheader(); w.writerows(rows)
    lines = ["# Robot chess test results", "",
             "| Run | Mode | Outcome | Robot moves | Human moves | Illegal | Pauses | Avg placement mm | Avg s/move |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(" | ".join(["", *(str(r.get(k, "")) for k in fields[:9])]).strip() + " |")
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(rows)


if __name__ == "__main__":
    n = collect()
    print(f"{n} runs -> {RT / 'test_results' / 'RESULTS.md'} and results.csv")
