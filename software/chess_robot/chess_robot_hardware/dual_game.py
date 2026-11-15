"""Dual-Dobot autonomous chess game: role binding, two Stockfish players, game loop, readiness.

Execution backends
------------------
* ``dry-run``  : the complete closed loop (observe -> validate -> decide -> plan -> execute ->
  re-observe -> commit) runs through `DualDobotAutonomousCoordinator` with `MockDobotSerial`
  arms and a synthetic AprilTag camera. No serial port is opened.
* ``hardware`` : NOT ENABLED in this build. `evaluate_hardware_readiness` lists every missing
  calibration / commissioning item; `require_physical_game_authorization` always fails closed
  until those items exist AND the physical executor has been separately reviewed and approved.

Roles (fixed, verified by USB serial + EEPROM SN in read-only diagnostics):
  Black = LEFT arm = COM5 = USB 598C001199 = EEPROM DT1426010297
  White = RIGHT arm = COM6 = USB 58E9040942 = EEPROM DT1426010182
No single Dobot reaches all 64 squares with the suction tool, so a colour's move may be
executed (or relayed through ranks 4-5) by the other arm; every transfer records which arm
physically performed it.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import chess
import chess.engine
import chess.pgn

from .dobot_adapter import (
    DOBOT_ARM_EEPROM_DEVICE_SN,
    DOBOT_ARM_USB_SERIALS,
    COMMISSIONING_GATE_NAMES,
    DobotCommissioningChecklist,
    resolve_dobot_arm_identity,
)
from .safety import SafetyFault

PHYSICAL_EXECUTOR_ENABLED = False  # flipped only by a reviewed change after gates G1-G9

ARM_ROLES: dict[str, dict] = {
    "black": {"arm_side": "left", "port": "COM5"},
    "white": {"arm_side": "right", "port": "COM6"},
}


def arm_role_table() -> dict[str, dict]:
    """Colour -> full arm identity; fails closed if the canonical bindings were ever confused."""
    table = {}
    for color, role in ARM_ROLES.items():
        ident = resolve_dobot_arm_identity(role["arm_side"])
        table[color] = {
            "color": color,
            "arm_side": role["arm_side"],
            "port": role["port"],
            "usb_serial_number": ident["usb_serial_number"],
            "eeprom_device_sn": ident["eeprom_device_sn"],
        }
    if table["black"]["port"] == table["white"]["port"] or (
        table["black"]["usb_serial_number"] == table["white"]["usb_serial_number"]
    ):
        raise SafetyFault("Black and White arms must have distinct ports and USB serials")
    return table


def verify_arm_roles_against_discovery(discovered: dict[str, str]) -> dict:
    """`discovered`: port -> USB serial (e.g. from `discover-dobots`). Fails on any swap/missing arm."""
    table = arm_role_table()
    checks = {}
    for color, row in table.items():
        seen = discovered.get(row["port"])
        if seen is None:
            raise SafetyFault(f"{color.upper()} arm port {row['port']} not present")
        if seen != row["usb_serial_number"]:
            raise SafetyFault(
                f"ARM ROLE MISMATCH: {row['port']} reports USB {seen!r}, {color.upper()} arm requires "
                f"{row['usb_serial_number']!r} (cables swapped or wrong arm)"
            )
        checks[color] = "MATCH"
    return {"status": "ROLES_VERIFIED", "checks": checks, "roles": table}


# ---------------------------------------------------------------------------
# Two independent players
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EngineSideConfig:
    color: str
    think_time_s: float = 0.2
    skill_level: int | None = None  # Stockfish "Skill Level" 0..20
    depth: int | None = None
    threads: int = 1
    hash_mb: int = 16

    def __post_init__(self):
        if self.color not in ("white", "black"):
            raise ValueError("color must be 'white' or 'black'")
        if not 0 < float(self.think_time_s) <= 30:
            raise ValueError("think_time_s must be in (0, 30]")
        if self.skill_level is not None and not 0 <= int(self.skill_level) <= 20:
            raise ValueError("skill_level must be in 0..20")
        if self.depth is not None and not 1 <= int(self.depth) <= 60:
            raise ValueError("depth must be in 1..60")


def find_stockfish(explicit: str | Path | None = None) -> str | None:
    """Explicit path -> STOCKFISH_EXECUTABLE -> PATH -> WinGet package folder."""
    for cand in (explicit, os.environ.get("STOCKFISH_EXECUTABLE")):
        if cand and Path(cand).expanduser().is_file():
            return str(Path(cand).expanduser().resolve())
    found = shutil.which("stockfish")
    if found:
        return found
    local = os.environ.get("LOCALAPPDATA")
    if local:
        pkgs = Path(local) / "Microsoft" / "WinGet" / "Packages"
        if pkgs.is_dir():
            hits = sorted(pkgs.glob("Stockfish.Stockfish_*/stockfish/stockfish-windows-*.exe"))
            if hits:
                return str(hits[-1])
    return None


class DualStockfishPlayers:
    """One Stockfish process per colour, each with its own configuration.

    ``mock=True`` replaces both engines with a seeded random legal-move player (for tests and for
    dry runs on a machine without Stockfish); results are labelled ``mock_random_player``."""

    def __init__(self, white: EngineSideConfig, black: EngineSideConfig, *,
                 stockfish_path: str | Path | None = None, mock: bool = False, seed: int = 0,
                 avoid_promotions: bool = False):
        if white.color != "white" or black.color != "black":
            raise ValueError("white/black configs swapped")
        self.configs = {chess.WHITE: white, chess.BLACK: black}
        self.mock = bool(mock)
        self.avoid_promotions = bool(avoid_promotions)
        self._rng = random.Random(seed)
        self.engines: dict[bool, chess.engine.SimpleEngine] = {}
        self.engine_ids: dict[str, dict] = {}
        self.path = None
        if not self.mock:
            self.path = find_stockfish(stockfish_path)
            if self.path is None:
                raise SafetyFault("Stockfish not found: pass --stockfish or set STOCKFISH_EXECUTABLE")
            for color, cfg in self.configs.items():
                eng = chess.engine.SimpleEngine.popen_uci(self.path, timeout=10.0)
                opts = {"Threads": cfg.threads, "Hash": cfg.hash_mb}
                if cfg.skill_level is not None:
                    opts["Skill Level"] = int(cfg.skill_level)
                eng.configure(opts)
                self.engines[color] = eng
                self.engine_ids[cfg.color] = dict(eng.id)

    def describe(self) -> dict:
        return {
            "backend": "mock_random_player" if self.mock else "stockfish_uci",
            "stockfish_path": self.path,
            "white": asdict(self.configs[chess.WHITE]),
            "black": asdict(self.configs[chess.BLACK]),
            "engine_ids": self.engine_ids,
        }

    def __call__(self, board: chess.Board):
        cfg = self.configs[board.turn]
        if self.mock:
            moves = sorted(board.legal_moves, key=lambda m: m.uci())
            if self.avoid_promotions:
                moves = [m for m in moves if not m.promotion] or moves
            move = self._rng.choice(moves)
            return move.uci(), {"source": "mock_random_player", "color": cfg.color}
        limit = chess.engine.Limit(time=float(cfg.think_time_s), depth=cfg.depth)
        res = self.engines[board.turn].play(board, limit)
        if res.move is None or res.move not in board.legal_moves:
            raise SafetyFault(f"{cfg.color} engine returned no legal move")
        return res.move.uci(), {"source": "stockfish", "color": cfg.color,
                                "think_time_s": cfg.think_time_s, "skill_level": cfg.skill_level}

    def close(self) -> None:
        for eng in self.engines.values():
            try:
                eng.quit()
            except Exception:
                pass
        self.engines.clear()


# ---------------------------------------------------------------------------
# Hardware readiness (what is still missing before any physical game)
# ---------------------------------------------------------------------------

REQUIRED_HARDWARE_FIELDS = {
    "physical_side_identification": "G1 passive unplug test: which USB arm stands behind rank 8 / rank 1",
    "base_left_T_board": "Black (left/COM5) arm base-to-board 4x4 transform (camera-witness or powered jog)",
    "base_right_T_board": "White (right/COM6) arm base-to-board 4x4 transform",
    "left_tcp_offset": "Left (Black, COM5) suction-cup TCP offset (r, z mm) caliper-verified and reconciled with controller end-effector bias (currently 0.0 mm after DobotStudio reset; previously 59.7 mm)",
    "right_tcp_offset": "Right (White, COM6) suction-cup TCP offset (r, z mm) caliper-verified and reconciled with controller end-effector bias (currently 0.0 mm)",
    "left_safe_park_xyz_mm": "Black arm safe park pose (outside the shared ranks 4-5)",
    "right_safe_park_xyz_mm": "White arm safe park pose",
    "capture_slots": "Measured off-board capture slot positions for both arms",
    "piece_dimensions_mm": "Caliper cube size and top height (camera estimate 24-25 mm)",
    "suction_bench_test": "G7 suction-only pick test on a spare cube (evidence path)",
    "commissioning_checklist": "Path to a DobotCommissioningChecklist JSON with all 8 gates PASSED",
}


def evaluate_hardware_readiness(hardware_config_path: Path | None) -> dict:
    """Never opens a port. Lists every missing item; ``ready_for_physical_game`` is False unless all
    items are present AND the physical executor is enabled in this build."""
    doc: dict = {}
    if hardware_config_path is not None and Path(hardware_config_path).is_file():
        doc = json.loads(Path(hardware_config_path).read_text(encoding="utf-8"))
    missing = []
    for key, desc in REQUIRED_HARDWARE_FIELDS.items():
        if doc.get(key) in (None, "", {}, []):
            missing.append({"item": key, "needed": desc})
    gates = {name: "UNKNOWN" for name in COMMISSIONING_GATE_NAMES}
    cl_path = doc.get("commissioning_checklist")
    if cl_path:
        p = Path(cl_path)
        if not p.is_absolute() and hardware_config_path is not None:
            p = Path(hardware_config_path).parent / p
        try:
            cl = DobotCommissioningChecklist.from_json(p)
            gates = {g: ("PASSED" if cl.gates[g].passed else "NOT_PASSED") for g in COMMISSIONING_GATE_NAMES}
            if not cl.all_gates_passed:
                missing.append({"item": "commissioning_gates", "needed": f"unpassed: {cl.unpassed_gates}"})
        except Exception as exc:
            missing.append({"item": "commissioning_checklist", "needed": f"unreadable: {exc}"})
    if not PHYSICAL_EXECUTOR_ENABLED:
        missing.append({"item": "physical_executor",
                        "needed": "Reviewed physical game executor (disabled in this build by design)"})
    return {
        "status": "READY" if not missing else "NOT_READY",
        "ready_for_physical_game": not missing,
        "hardware_config": None if hardware_config_path is None else str(hardware_config_path),
        "roles": arm_role_table(),
        "commissioning_gates": gates,
        "missing": missing,
        "hardware_commands": 0,
    }


def require_physical_game_authorization(hardware_config_path: Path | None, *,
                                        operator_token: str | None) -> None:
    """Fail-closed gate for any physical game request."""
    rep = evaluate_hardware_readiness(hardware_config_path)
    if not rep["ready_for_physical_game"]:
        raise SafetyFault("PHYSICAL GAME REFUSED: " + "; ".join(m["item"] for m in rep["missing"]))
    if operator_token != "I-AM-SUPERVISING-BOTH-ARMS":
        raise SafetyFault("PHYSICAL GAME REFUSED: explicit supervised authorization token missing")


# ---------------------------------------------------------------------------
# Game loop (shared by dry-run; the physical backend would plug in the same coordinator API)
# ---------------------------------------------------------------------------


def kinematics_summary(log_rows, limits) -> dict:
    """Independent FK re-check of every executed waypoint: FK(joints reported by the arm) must
    reproduce the commanded Cartesian point, and every joint must lie inside `limits`."""
    from .dobot_adapter import DobotKinematics

    kin = DobotKinematics(limits)
    per_arm: dict[str, dict] = {}
    for row in log_rows:
        if row.get("event") != "stage_sample":
            continue
        arm = row["arm"]
        j = row["joints_deg"]
        x, y, z, _ = kin.fk_mm(*j)  # raises SafetyFault if a joint is out of bounds
        cmd = [v * 1000.0 for v in row["xyz_m"]]
        err = ((x - cmd[0]) ** 2 + (y - cmd[1]) ** 2 + (z - cmd[2]) ** 2) ** 0.5
        a = per_arm.setdefault(arm, {"waypoints": 0, "max_fk_residual_mm": 0.0,
                                     "joint_min_deg": [1e9] * 4, "joint_max_deg": [-1e9] * 4})
        a["waypoints"] += 1
        a["max_fk_residual_mm"] = round(max(a["max_fk_residual_mm"], err), 6)
        a["joint_min_deg"] = [round(min(p, q), 3) for p, q in zip(a["joint_min_deg"], j)]
        a["joint_max_deg"] = [round(max(p, q), 3) for p, q in zip(a["joint_max_deg"], j)]
    return {"limits": {"j1": limits.j1_bounds_deg, "j2": limits.j2_bounds_deg, "j3": limits.j3_bounds_deg,
                       "radial_mm": limits.radial_reach_mm, "tool_offset_r_mm": limits.tool_offset_r_mm},
            "per_arm": per_arm}


def _write_report(out: Path, res: dict) -> None:
    lines = [
        "# Dual-Dobot autonomous game report",
        "",
        f"- Mode: **{res['mode']}** ({res['backend_note']})",
        f"- Status: {res['status']} / termination: {res['termination']}",
        f"- Plies: {res['plies']}; final FEN `{res['final_fen']}`",
        f"- Players: {json.dumps(res['players'], default=str)}",
        f"- Physical robot commands: {res['hardware_commands']}",
        f"- Fault: {res.get('fault')}",
        f"- FK re-check per arm: {json.dumps((res.get('kinematics') or {}).get('per_arm'))}",
        "",
        "| ply | colour | move | executing arm(s) | transfers |",
        "|---|---|---|---|---|",
    ]
    for m in res["moves"]:
        arms = ",".join(sorted({a["arm"] for a in m["assignments"]}))
        tr = "; ".join(f"{a['arm']}:{a['source']}->{a['destination']}{' (relay)' if a['is_relay'] else ''}"
                       for a in m["assignments"])
        lines.append(f"| {m['ply']} | {m['color']} | {m['uci']} | {arms} | {tr} |")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_dual_dobot_game(
    *,
    output_dir: Path,
    players,
    mode: str = "dry-run",
    max_plies: int = 200,
    start_fen: str = chess.STARTING_FEN,
    hardware_config_path: Path | None = None,
    operator_token: str | None = None,
    stop_file: Path | None = None,
) -> dict:
    """Play a complete game, one camera-verified turn at a time. Any fault stops the game with the
    last verified FEN preserved (fail closed). Writes episode.jsonl, moves.json, game.pgn,
    result.json and REPORT.md into a NEW `output_dir`."""
    from .coordinator import build_synthetic_dual_dobot_demo_system
    from .execution import EpisodeLog

    out = Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise SafetyFault(f"Refusing to overwrite existing evidence in {out}")
    if mode == "hardware":
        require_physical_game_authorization(hardware_config_path, operator_token=operator_token)
        raise SafetyFault("PHYSICAL GAME REFUSED: physical executor not enabled in this build")
    if mode != "dry-run":
        raise ValueError(f"Unknown mode {mode!r}")
    out.mkdir(parents=True, exist_ok=True)
    stop_file = Path(stop_file) if stop_file is not None else out / "STOP_REQUESTED"

    roles = arm_role_table()
    log = EpisodeLog(out / "episode.jsonl")
    log.append("game_start", mode=mode, roles=roles, players=players.describe(), start_fen=start_fen,
               wall_time=time.time())
    demo = build_synthetic_dual_dobot_demo_system(
        fen=start_fen, log=log, move_selector=players, layout_profile="rank_split_lab")
    coord = demo["coordinator"]
    game = chess.pgn.Game()
    game.headers.update({"Event": f"Dual-Dobot autonomous game ({mode})", "White": "Stockfish (right/COM6)",
                         "Black": "Stockfish (left/COM5)", "Date": time.strftime("%Y.%m.%d")})
    if start_fen != chess.STARTING_FEN:
        game.setup(chess.Board(start_fen))
    node = game
    moves, fault, termination, status = [], None, "max_plies", "GAME_INCOMPLETE"
    try:
        while len(moves) < int(max_plies):
            if coord.board.is_game_over(claim_draw=True):
                termination, status = "game_over", "GAME_COMPLETED"
                break
            if stop_file.exists():
                termination = "stop_file_requested"
                break
            color = "white" if coord.board.turn == chess.WHITE else "black"
            try:
                turn = coord.run_turn()
            except Exception as exc:  # any fault: stop, keep last camera-verified FEN
                fault, termination, status = f"{type(exc).__name__}: {exc}", "fault", "BLOCKED_FAIL_CLOSED"
                if type(exc).__name__ == "UnsupportedMove" and "Promotion" in str(exc):
                    # Needs a spare tagged queen placed by the operator; no executor for that yet.
                    termination, status = "promotion_requires_operator", "PAUSED_PROMOTION_NEEDS_OPERATOR"
                break
            node = node.add_variation(chess.Move.from_uci(turn["move"]))
            moves.append({
                "ply": len(moves) + 1, "color": color, "color_arm": roles[color]["arm_side"],
                "uci": turn["move"], "engine": turn["engine"], "assignments": turn["assignments"],
                "fen_after": turn["fen"], "stages": turn["stages"],
            })
            (out / "moves.json").write_text(json.dumps(moves, indent=2, default=str), encoding="utf-8")
    finally:
        players.close()
        log.close()
    board = coord.board
    if board.is_game_over(claim_draw=True):
        game.headers["Result"] = board.result(claim_draw=True)
    pgn = str(game)
    (out / "game.pgn").write_text(pgn + "\n", encoding="utf-8")
    (out / "moves.json").write_text(json.dumps(moves, indent=2, default=str), encoding="utf-8")
    res = {
        "status": status, "termination": termination, "mode": mode,
        "backend_note": "MockDobotSerial arms + synthetic AprilTag camera; no serial port opened",
        "geometry": "rank_split_lab SYNTHETIC profile (assumed, not measured)",
        "plies": len(moves), "final_fen": board.fen(),
        "outcome": board.result(claim_draw=True) if board.is_game_over(claim_draw=True) else None,
        "pgn": pgn, "fault": fault, "players": players.describe(), "roles": roles,
        "moves": moves, "left_mock_frames": len(demo["left_serial"].frames_received),
        "right_mock_frames": len(demo["right_serial"].frames_received),
        "hardware_commands": 0,
    }
    try:
        res["kinematics"] = kinematics_summary(log.rows, demo["dual_planner"].left_limits)
    except SafetyFault as exc:  # an executed waypoint outside joint limits is itself a failure
        res["kinematics"] = {"error": str(exc)}
        res["status"] = "BLOCKED_FAIL_CLOSED"
    (out / "result.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    _write_report(out, res)
    return res


__all__ = [
    "ARM_ROLES", "DOBOT_ARM_EEPROM_DEVICE_SN", "DOBOT_ARM_USB_SERIALS", "DualStockfishPlayers",
    "EngineSideConfig", "PHYSICAL_EXECUTOR_ENABLED", "arm_role_table", "evaluate_hardware_readiness",
    "find_stockfish", "require_physical_game_authorization", "run_dual_dobot_game",
    "verify_arm_roles_against_discovery",
]
