# Calibration and Model Training Guide

This guide covers camera intrinsics, 4-corner AprilTag board registration, dual-arm calibration, reach verification, and ResNet-18 classifier training.

---

## 1. Camera Intrinsics

Calibrated Hikrobot intrinsics are stored in:

```text
software/chess_robot/config/camera_intrinsics.json
```

The default file was calibrated across 29 checkerboard views at `2592 x 1944` resolution (`0.888 px` reprojection RMSE). To override the file path at runtime without editing configs, set `CAMERA_INTRINSICS_PATH` or pass `-Intrinsics <path>` to `run-chess.ps1`.

To recalibrate a different lens or camera:

```bash
chess-hardware calibrate-camera --help
```

---

## 2. Camera Placement Check (`aim`)

Before calibrating at a new venue, check camera framing, distance, height, and tilt without moving either arm:

```powershell
powershell -ExecutionPolicy Bypass -File .\run-chess.ps1 aim
```

The live overlay displays green `OK` when the full 8x8 board, all 4 corner AprilTags (`40-43`), and both parked suction cups are visible within the validated viewing envelope. Pass `-SaveReference` to store a new venue reference.

---

## 3. 4-Corner AprilTag Registration and Sub-Pixel Refinement

Board-to-camera registration (`board_registration.py`) runs in two stages:

1. **Coarse pose (`SOLVEPNP_IPPE`)**: Detects `tag36h11` table anchors `40`, `41`, `42`, and `43` mounted around the board perimeter. If one marker disagrees strongly with the other three (for example, a stray tag in the background), the outlier marker is dropped automatically before solving `camera_T_board`.
2. **Sub-pixel board refinement**: Warps the board top-down using the coarse pose, locates inner chessboard corners between empty squares to sub-pixel accuracy (rejecting corners adjacent to pieces via an alternating dark/light quadrant test), and refines either:
   - In-plane rotation and translation (small stand drift), or
   - Full 6-DOF `solvePnP` pose (camera remounted or moved).

Start-position registration also supports markerless fallback (`pose_from_start_position`) using the empty central ranks (ranks 3-6) when markers are disturbed.

---

## 4. Dual-Arm Calibration (`setup` and `reach-check`)

Run the guided venue setup on an empty board:

```powershell
powershell -ExecutionPolicy Bypass -File .\run-chess.ps1 setup
```

`setup` executes the following sequence:
1. Registers `camera_T_board` on the empty board and verifies lighting/exposure (adjustable live via `Up`/`Down` or `+`/`-` within 3-25 ms).
2. Sweeps each Dobot arm (`COM5` left, `COM6` right) through calibration poses while the camera tracks the suction cup (`sweep_rms_mm` accepted up to 2.5 mm).
3. Hovers each arm over sample board squares (no suction) to fit board-frame rigid transforms (`board_fit_rms_mm`, typically `< 1.0 mm`).
4. Reports per-square reachability and shared relay-square coverage, advising if either base should be shifted.
5. Saves results to `software/chess_robot/config/robot_demo_calibration.json` (or `robot_demo_calibration_small.json` with `-Board small`, or `CALIBRATION_PATH`).

To audit exact per-square reachability, joint angles (`J1-J3`), and camera error across all 64 squares on an empty board:

```powershell
powershell -ExecutionPolicy Bypass -File .\run-chess.ps1 reach-check
```

To recalibrate arms only after a power cycle or base adjustment:

```powershell
powershell -ExecutionPolicy Bypass -File .\run-chess.ps1 robot-game -Recalibrate -CalibrateOnly
```

---

## 5. Suction-Cup and Pick-Offset Calibration

- **Piece Z heights**: Measured per piece type (`P`, `N`, `B`, `R`, `Q`, `K`) in `robot_demo_calibration.json` under `piece_pick_z_mm` and `cup_height_offset_mm`.
- **Online pick learning**: Successful pick corrections discovered during live play are recorded in `pick_learned` and `hover_typical` per arm so subsequent games start with sub-millimeter pick accuracy on the first attempt.
- **Optional two-finger gripper**: Measure `length_vs_cup_mm`, `reach_vs_cup_mm`, `grip_height_mm`, and `retry_grip_height_mm` in the `gripper` section of `robot_demo_calibration.json`, then test with `-Gripper -GripperTest` before enabling motion.

---

## 6. ResNet-18 Square Classifier Training

Live games with `-Collect` record labelled frames alongside ground-truth board states under `.runtime/`.

Build square crops and fine-tune the 3-class ResNet-18 classifier:

```bash
# 1. Extract labelled 64-square crops from recorded games
python software/chess_robot/tools/build_piece_dataset.py --skip-existing

# 2. Train or fine-tune the ResNet-18 model (GPU recommended)
python software/chess_robot/tools/train_piece_classifier.py --epochs 25

# 3. Stress-test a candidate checkpoint against lighting and game recordings
python software/chess_robot/tools/stress_piece_classifier.py \
  current=.runtime/piece_model/latest.pt \
  candidate=.runtime/piece_model/<run>/best.pt
```

Or run the combined dataset-build and fine-tuning pipeline on Windows:

```powershell
powershell -ExecutionPolicy Bypass -File .\run-chess.ps1 venue-train
```

Set `MODEL_WEIGHTS_PATH` (or pass `-Classifier <path.pt>`) to select a specific checkpoint at runtime.
