# Autonomous Dual-Arm Dobot Chess Robot

Autonomous physical chess system combining two Dobot Magician arms, a Hikrobot industrial camera, 4-corner AprilTag board registration (`SOLVEPNP_IPPE` with sub-pixel board refinement), a 3-class ResNet-18 square classifier, and Stockfish UCI with `python-chess` Maximum-Likelihood Legal-Move Inference.

Demonstrated live at ROSCon India 2026, including autonomous full-game play up to Stockfish Skill 20 and a completed 41-ply checkmate game.

---

## System Highlights

- **Dual-arm manipulation**: Two Dobot Magician 4-DOF arms (`COM5` and `COM6`) fitted with pneumatic suction cups (optional two-finger gripper support) mounted on opposite sides of a 279 mm chessboard (34.875 mm squares; a 240 mm single-arm profile is also supported).
- **5 shared center relay squares**: Moves crossing between the left and right arm workspaces are planned automatically as two-leg handoffs through an unoccupied shared center square, prioritizing squares along the move line and bishop/queen color diagonal.
- **Camera calibration and registration**: Single Hikrobot MVS camera (2592 x 1944, calibrated over 29 views at 0.89 px RMSE). Coarse board pose is estimated from 4 table-mounted `tag36h11` corner anchors (IDs 40-43) via `SOLVEPNP_IPPE` (with outlier rejection), followed by sub-pixel inner chessboard corner refinement.
- **Untagged piece perception**: 3-class ResNet-18 (`empty`, `white`, `black`) trained on 71,296 auto-labelled square crops (99.98% per-square validation accuracy) so standard physical chess pieces require no markers.
- **Legal-move inference**: Per-square class log-probabilities are scored over all `python-chess` legal moves from the current board state (Maximum-Likelihood Legal-Move Inference), with occlusion tolerance for leaning pieces and temporal stillness filtering.
- **Closed-loop execution and recovery**: Vision-verified pick and placement confirmation, sideways retry offsets, online per-square pick-offset learning, hover suction-cup tracking, automatic camera reopen on USB dropouts, and mid-game Dobot restart detection with alarm clearing and automatic recalibration.

---

## Architecture Overview

```text
  Hikrobot MVS Camera (2592x1944, LatestImagesOnly)
          |
          v
  4-Corner AprilTag (40-43) SOLVEPNP_IPPE + Inner-Corner Refinement
          |
          v
  Top-Down Homography Warp -> 64 Square Crops -> 3-Class ResNet-18
          |
          v
  python-chess Maximum-Likelihood Legal-Move Inference
          |
          v
  Stockfish UCI Engine (Skill 0-20)
          |
          v
  Dual-Arm Move Planner (Direct / 5-Square Relay Handoff / Capture / Castling)
          |
          v
  Guarded Motion + Suction Control -> Dobot Magician V2 Binary USB (COM5 / COM6)
          |
          +--> Vision Pick/Place Verification, Retry, Offset Learning & USB Recovery
```

See [docs/architecture.md](docs/architecture.md) for coordinate frames, relay planning, perception, and recovery details, and [docs/calibration.md](docs/calibration.md) for camera and dual-arm calibration workflows.

---

## Repository Layout

```text
.
├── run-chess.ps1                         # Windows one-command launcher (doctor, dry-run, aim, setup, play)
├── requirements.txt                      # Core and vision Python dependencies
├── docs/
│   ├── architecture.md                   # System architecture, frames, perception, and recovery loops
│   └── calibration.md                    # Camera intrinsics, board registration, arm calibration, and training
├── ros2_ws/src/chess_robot_core/         # Pure-Python chessboard coordinate geometry (BoardGeometry)
└── software/chess_robot/
    ├── pyproject.toml                    # Package definition (chess-robot-hardware)
    ├── chess_robot_hardware/             # Dobot V2 driver, kinematics, vision, ResNet, Stockfish, game loops
    ├── config/                           # Camera intrinsics, board/arm calibration, dry-run & checklist configs
    ├── tools/                            # Camera aiming, dataset builder, ResNet trainer, stress tests
    └── tests/                            # Offline unit and integration test suite
```

---

## Quickstart

### 1. Install Dependencies

Python 3.11+ is required.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
pip install -e ros2_ws/src/chess_robot_core -e software/chess_robot
```

Install [Stockfish](https://stockfishchess.org/download/) and ensure `stockfish` is on `PATH` or set `STOCKFISH_EXECUTABLE`.

For physical camera capture on Windows, install the Hikrobot MVS Runtime so `MvCameraControl.dll` is available.

### 2. Environment Variables

All local paths can be configured without editing code:

| Variable | Purpose | Default |
|---|---|---|
| `STOCKFISH_EXECUTABLE` | Path to Stockfish UCI binary | Auto-detected from `PATH` / WinGet |
| `MODEL_WEIGHTS_PATH` | Path to trained ResNet-18 `.pt` checkpoint | `.runtime/piece_model/latest.pt` |
| `CALIBRATION_PATH` | Override board/arm calibration JSON | `software/chess_robot/config/robot_demo_calibration.json` |
| `CAMERA_INTRINSICS_PATH` | Override camera intrinsics JSON | `software/chess_robot/config/camera_intrinsics.json` |
| `CHESS_BOARD` | Board profile: `big` (279 mm) or `small` (240 mm) | `big` |
| `PYTHON_EXECUTABLE` | Python binary used by `run-chess.ps1` | First `python` on `PATH` |

### 3. Run Offline Dry-Run and Unit Tests

Run the full non-hardware test suite:

```bash
pytest software/chess_robot/tests
```

Run a simulated dual-arm Stockfish game (no serial ports or camera opened):

```powershell
powershell -ExecutionPolicy Bypass -File .\run-chess.ps1 dry-run -MaxPlies 40
```

Check local environment readiness passively (no ports opened):

```powershell
powershell -ExecutionPolicy Bypass -File .\run-chess.ps1 doctor
```

### 4. Hardware Venue Setup and Live Play (Windows)

```powershell
# 1. Verify camera placement and framing (no robot motion)
powershell -ExecutionPolicy Bypass -File .\run-chess.ps1 aim

# 2. Register board pose and calibrate both Dobot arms
powershell -ExecutionPolicy Bypass -File .\run-chess.ps1 setup

# 3. Play human (Black) vs robot (White) with untagged pieces
powershell -ExecutionPolicy Bypass -File .\run-chess.ps1 play -NewGame -RobotSkill 20

# Or run aim -> setup -> play sequentially
powershell -ExecutionPolicy Bypass -File .\run-chess.ps1 roscon -RobotSkill 20
```

---

## Safety Model

- Hardware motion is disabled by default across CLI and dry-run paths; serial ports are never opened during discovery, import, or planning.
- Every commanded Cartesian move is checked against radial reach, joint limits, Z-floor clearance, and vertical-lift invariants before transmission.
- Inter-arm workspace exclusion parks the idle arm before the active arm enters the shared center zone.
- Controller restarts, USB dropouts, latched Dobot alarms, and board obstructions fail closed or trigger supervised recovery.
