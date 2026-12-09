# chess-robot-hardware

Python package implementing dual-arm Dobot Magician control, Hikrobot camera capture, AprilTag board registration, ResNet-18 piece classification, Stockfish UCI integration, and guarded chess execution.

## Installation

```bash
pip install -e ../../ros2_ws/src/chess_robot_core -e .
```

## Key Modules

| Module | Role |
|---|---|
| `dobot_adapter.py` | Dobot Magician V2 binary USB protocol, kinematics, limits, and hardware safety gates |
| `guarded_motion.py` | Bounded step execution, vertical lift invariants, and motion verification |
| `end_effector.py` | Suction cup and optional two-finger gripper tool geometry and control |
| `robot_game.py` | Dual-arm game loop, relay planning, arm recalibration, and USB/restart recovery |
| `untagged_game.py` | ResNet-18 untagged piece game loop, occlusion handling, and board-clear safety guard |
| `dual_game.py` | Dual-Dobot readiness checks, fail-closed authorization, and dry-run orchestration |
| `camera_pipeline.py` | Hikrobot MVS capture, camera intrinsics calibration, and AprilTag localization |
| `board_registration.py` | 4-corner AprilTag `SOLVEPNP_IPPE` pose estimation and sub-pixel inner-corner refinement |
| `piece_vision.py` | Orthographic top-down board warping, crop extraction, and legal-move log-likelihood scoring |
| `piece_classifier.py` | 3-class ResNet-18 (`empty` / `white` / `black`) model builder and inference |
| `coordinator.py` | Stockfish UCI wrapper and turn coordination |
| `serial_discovery.py` | Passive OS serial port discovery without opening hardware ports |
| `cli.py` | Command-line interface (`chess-hardware`) |

## Running Tests

```bash
pytest tests
```

See the root [README.md](../../README.md), [docs/architecture.md](../../docs/architecture.md), and [docs/calibration.md](../../docs/calibration.md) for full documentation.
