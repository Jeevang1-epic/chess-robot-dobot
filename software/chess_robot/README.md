# Chess hardware preparation

This package runs chess decisions and manipulation logic **offline**. The default
driver is a deterministic software mock, not a Gazebo or SO-101 dynamics model.
There is no real-robot execution CLI. FR3 packages, trajectories and controllers
are not imported or changed. Only the pure `chess_robot_core` square coordinates
are reused.

From the repository root, without sourcing ROS:

```bash
python3.12 -m venv .runtime/so101-venv
source .runtime/so101-venv/bin/activate
python -m pip install ./ros2_ws/src/chess_robot_core './software/chess_robot[test]'
chess-hardware mock --config software/chess_robot/config/mock.json \
  --moves e2e4 e7e5 g1f3 --output .runtime/so101-demo-01
python -m pytest software/chess_robot/tests
```

Output directories must be new. `episode.jsonl` records desired/observed positions,
mock timestamps, stage transitions and failures. This is our diagnostic schema,
**not** a fabricated LeRobot training dataset. `result.json` says `MOCK_ONLY`.

For a real local Stockfish UCI executable (no engine binary is bundled):

```bash
export STOCKFISH_EXECUTABLE=/usr/games/stockfish  # replace with the installed executable
chess-hardware engine --config software/chess_robot/config/mock.json \
  --stockfish "$STOCKFISH_EXECUTABLE" --output .runtime/so101-engine-01
python -m pytest software/chess_robot/tests
```

Without the environment variable, only the real-engine integration test skips;
the report for this implementation includes that test with Stockfish 16.
The engine path is explicit; no download or substitute move occurs at runtime.

`plan` emits one task specification, not a solved trajectory:

```bash
chess-hardware plan --config software/chess_robot/config/mock.json \
  --moves e2e4 --output .runtime/so101-plan-01
```

`config/mock.json` contains conspicuously synthetic test numbers. None is a campus
calibration, physical joint limit, gripper aperture conversion or SO-101 workspace
measurement. Do not use it to control an arm.

Implementation contracts:

| Module | Responsibility |
| --- | --- |
| `chess_logic` | Legal moves, Stockfish UCI, capture/en-passant/castling transfers |
| `geometry` | Existing board coordinates, rigid calibration without scale fitting |
| `planning` | Approach/open/descend/grasp/verify/lift/transfer/lower/support/release/retreat |
| `kinematics` | Supplied URDF FK and position/tool-axis IK; measured servo mapping |
| `model_path` | Supplied-model Cartesian sampling and bounded joint interpolation, mandatory collision callback |
| `safety` | Strict finite bounds, freshness, chronology, velocity, acceleration and tracking checks |
| `mock` | Synthetic Cartesian kinematics, schematic piece ownership/support, injected faults |
| `execution` | Transactional mock session, final observed board agreement, latched recovery |
| `lerobot_adapter` | Official 0.6.1 degree/percent transport, no automatic connection, writes disabled by default |
| `commissioning` | Fail-closed OS serial discovery, environment checks, 9-stage commissioning gates and dry-run mock transport |
| `dobot_adapter` | Dobot Magician V2 binary USB protocol, 4-DOF parallel-linkage FK/IK, alarms, workspace limits, gripper/suction |
| `camera_pipeline` | Overhead 4-ArUco board localization, DLT homography, 64-square segmentation, piece recognition, camera-to-robot calibration |
| `coordinator` | Closed-loop autonomous turn coordinator (`Observe -> Validate -> Decide -> Plan -> Execute -> Verify`) |
| `observation` | Camera/board observation and recording metadata interfaces |

For offline Dobot Magician + overhead ArUco camera + Stockfish autonomous dry-run (0 hardware commands):

```bash
export STOCKFISH_EXECUTABLE=/usr/games/stockfish  # or local Stockfish binary
env -u PYTHONPATH chess-hardware dobot-dry-run \
  --config software/chess_robot/config/dobot_dry_run.json \
  --stockfish "$STOCKFISH_EXECUTABLE" --turns 2 \
  --output .runtime/dobot-autonomous-dry-run-01
```

See [Dobot Magician architecture and commissioning requirements](../../docs/dobot-integration-01/README.md).

For offline SO-101 preflight and passive port discovery (no serial port opened, no motor commands):

```bash
env -u PYTHONPATH chess-hardware discover-ports --output .runtime/so101-ports-01
env -u PYTHONPATH chess-hardware preflight \
  --config software/chess_robot/config/so101_dry_run.json \
  --mode dry_run --output .runtime/so101-preflight-dry-run-01
```

`config/so101_commissioning_template.json` is an unconfigured hardware template whose
sentinel fields fail closed until replaced with verified campus measurements. See the
[first-session campus operator procedure](../../docs/so101-commissioning-01/campus-first-session.md)
and [campus commissioning guide](../../docs/so101-integration-01/campus-guide.md).

Promotions deliberately require a separately designed replacement-piece operation.
Captures need an empty calibrated storage location. Standard castling is decomposed
into king and rook transfers; Chess960 is rejected. Partial operations never update
the logical chess state or automatically reverse physical actions.

Physical chess execution requires the campus commissioning described in
[the bring-up guide](../../docs/so101-integration-01/campus-guide.md).
