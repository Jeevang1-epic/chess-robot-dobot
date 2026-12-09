# System Architecture

This document describes the coordinate frames, dual-arm motion planning, vision pipeline, legal-move inference, and recovery loops implemented in `software/chess_robot/chess_robot_hardware/`.

---

## 1. Coordinate Frames and Geometry

The system maintains three rigid 3D coordinate frames:

1. **Board frame (`B`)**: Origin at the center of the 8x8 playing surface (`z = 0` on the board plane, `+z` upward). Square centers are computed by `chess_robot_core.BoardGeometry` (`square_size_mm = 34.875` on the 279 mm board, `30.0` on the 240 mm board). Square `a1` is a dark square; board orientation can be inverted via calibration when camera/side layout flips.
2. **Camera frame (`C`)**: Right-handed OpenCV pinhole frame (`+z` along optical axis) defined by calibrated intrinsics (`camera_matrix_K`, `distortion_coeffs` in `software/chess_robot/config/camera_intrinsics.json`). The extrinsic rigid transform `camera_T_board` maps points from `B` to `C`.
3. **Arm base frames (`L` for COM5, `R` for COM6)**: Each Dobot Magician exposes a cylindrical/Cartesian frame `(x, y, z, r)` in millimeters relative to its base axis. Each arm's mounting is stored as a 2D base origin `axis = [x_mm, y_mm]`, base yaw `yaw` (deg), tool radial offset `tool` (mm), and vertical cup height offset `cup_height_offset_mm`.

Mapping a board target `(bx, by, bz)` to Dobot command coordinates applies the inverse planar rigid transform (`axis`, `yaw`), subtracts the radial tool offset along the arm ray, adds any learned per-square pick offset, and enforces joint/reach bounds before queueing motion.

---

## 2. Dual-Arm Workspace and 5-Square Relay Handoff

A single Dobot Magician cannot reliably reach all 64 squares of a 279 mm board from one side without hitting inner or outer radial limits (`~145-315 mm` working envelope depending on Z). Mounting two arms on opposite sides covers the full board with an overlapping central band containing **5 shared relay squares** reachable by both arms.

When planning a chess move `s -> t` in `robot_game.py`:

1. **Direct move**: If a single arm reaches both `s` and `t`, that arm executes `(arm, s, t)` directly while the other arm stays parked outside the board.
2. **Relay handoff**: If `s` is reachable only by arm A and `t` is reachable only by arm B, the planner selects an empty shared relay square `r` reachable by both arms and generates two legs: `[(A, s, r), (B, r, t)]`. Relay candidate ranking prefers:
   - Squares lying along the move's own geometric line (file, rank, or diagonal),
   - For bishops and diagonal queen moves, squares matching the moving piece's square color,
   - Squares nearest the center of the board.
3. **Captures, castling, en passant, and promotion**: Captures first clear the target (or en passant) piece to the removing arm's off-board capture slot before moving the attacking piece. Castling sequences king and rook legs without collisions.
4. **Mutual exclusion**: Before either arm enters the board, the controller verifies the opposing arm is at its park pose and checks controller uptime for mid-game resets.

---

## 3. Hikrobot Camera Pipeline and Board Warping

- **Capture (`camera_stream.py`, `live_view.py`)**: Uses the Hikrobot MVS SDK (`MvCameraControl.dll`) configured with `LatestImagesOnly` grab strategy before `StartGrabbing()` so board reads always receive the freshest frame rather than stale queue buffers. Frame grabbing is decoupled from MP4 recording and OpenCV GUI rendering.
- **Top-down projection (`piece_vision.py`)**: Using `camera_T_board`, `K`, and `dist`, `BoardCamera` warps each frame into an orthographic top-down image with margin around the 8x8 grid and extracts 64 perspective-corrected crops (`CROP_PX`) padded to accommodate leaning tall pieces (kings, queens, bishops).

---

## 4. ResNet-18 Classifier and Maximum-Likelihood Legal-Move Inference

- **Square classifier (`piece_classifier.py`)**: Standard `torchvision.models.resnet18` with a 3-class linear head (`empty`, `white`, `black`). Training (`tools/train_piece_classifier.py`) and live inference share `build_model()` and `preprocess()` (ImageNet normalization on RGB crops).
- **Training data**: Auto-labelled from recorded robot games where ground-truth board state is known after every confirmed move (71,296 crops; 99.98% per-square validation accuracy).
- **Legal-move inference (`piece_vision.py`, `untagged_game.py`)**:
  - Rather than classifying individual piece types (which is brittle under side-view occlusion), `python-chess` tracks exact piece identities from the starting position (or resumed PGN/FEN).
  - For every legal move `m` in `board.legal_moves` (plus the "no move" hypothesis), the expected 64-square 3-class occupancy vector is scored by summing per-square log-probabilities from the ResNet-18 output.
  - The highest-scoring legal move is accepted once the board remains still across consecutive frames and passes margin/change checks. Squares occluded by leaning neighboring pieces are explicitly excused using directional occlusion geometry and temporal pixel-change checks.

---

## 5. Closed-Loop Execution, Offset Learning, and Recovery

- **Pre-pick hover correction**: On suction picks, the camera detects the suction cup position while hovering above the target square and applies a bounded XY correction (falling back to the arm's rolling median `hover_typical` when detection is noisy or exceeds the 5 mm trust gate).
- **Vision-confirmed picks and retries**: Before and after each leg, the camera checks image change and classifier occupancy at the source and target squares. If a piece remains on the source square, the arm retries with small lateral shift offsets (`pick_learned` records successful corrections per square and arm for future moves).
- **Board-clear guard**: Before starting a robot turn, `untagged_game.py` verifies no hands or unexpected objects are moving over the board, with a bounded timeout (`2 * CLEAR_WAIT_S`) and keyboard pause (`E`) so continuous flicker cannot stall a live game indefinitely.
- **USB and controller recovery (`dobot_adapter.py`, `robot_game.py`)**:
  - Camera dropouts trigger automatic stream reopen.
  - Dobot controller restarts are detected via controller uptime / pose discontinuity before every move: latched alarms are cleared, the current pose is re-anchored, and camera-based J1/base recalibration runs before resuming motion.
- **State persistence**: Every move updates `game.pgn` and a serialized game state file under `.runtime/` (including pending move state), enabling safe resume after pauses or power cycles.
