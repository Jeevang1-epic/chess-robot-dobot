<#
.SYNOPSIS
  One-command launcher for the Chess Robot (Hikrobot camera + two Dobot Magician arms + Stockfish).

.DESCRIPTION
  Modes (safe by default; nothing in this script can move a robot):
    doctor           Check Python packages, Stockfish, camera calibration files, passive Dobot USB
                     discovery (no port opened) and list every missing hardware calibration item.
    calibrate        Camera-only board registration with all 32 pieces on their start squares.
    camera-only      Human vs Stockfish game observed by the camera. No robot command.
    dry-run          Full autonomous two-Stockfish game through the dual-Dobot pipeline on SIMULATED
                     arms and a synthetic camera. No serial port opened.
    supervised-test  READ-ONLY pose read + plan of one guarded 5 mm step for one arm. Never executes;
                     execution needs the separately approved CLI command printed in the plan.
    play             You against the robot with REAL pieces (no AprilTags): COM6 plays White, you play Black;
                     the camera square classifier reads your moves. -Guide shows a suggested move for you,
                     -NewGame starts from the start position (otherwise the saved game continues),
                     -RobotSkill 0-20 sets the robot's strength (default 8). Same as: robot-game -NoTags -Human
                     -Classifier <model.pt> tries another square classifier (default .runtime\piece_model\latest.pt)
    setup            Run once at a new place (venue) or after moving the camera / a Dobot base: registers the camera
                     on the EMPTY board, saves it, checks the light, calibrates both arms (they move) and reports
                     which squares the arms reach and how to move a base if needed.
    restore-model    Put the previous piece model back (the newest latest_before_*.pt, or -Classifier <file>).
    roscon           The venue in one go: camera check (aim), set-up, then a new human-vs-robot game (-Guide, -RobotSkill pass on).
    aim              Camera check (no robot motion): green OK when the camera is placed right; tells you how far it is
                     from the tested place (distance, height, tilt) and which way to move it. -SaveReference stores it.
    reach-check      EMPTY board: the arm's cup visits every square at pick height (~3 cm above the board) and
                     reports per square: reached or which limit stops it, joint angles J1-J3, distance, camera error.
    -Board small     play / setup / reach-check on the 240 mm board (30 mm squares, one Dobot COM6) with its own
                     calibration file config\robot_demo_calibration_small.json; default -Board big = the 279 mm board.
    venue-train      Retrain the square classifier on everything recorded so far (incl. new -Collect games),
                     ~15 minutes on the GPU; the game uses the new model at the next start.
    autonomous-game  Physical two-arm game. Fails closed and prints the missing items until every
                     calibration / commissioning gate is passed and the physical executor is enabled.

  Every run writes a new timestamped evidence folder under .runtime\ (never overwritten).

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\run-chess.ps1 doctor
  powershell -ExecutionPolicy Bypass -File .\run-chess.ps1 dry-run -MaxPlies 80
  powershell -ExecutionPolicy Bypass -File .\run-chess.ps1 camera-only
  powershell -ExecutionPolicy Bypass -File .\run-chess.ps1 supervised-test -Arm right
  powershell -ExecutionPolicy Bypass -File .\run-chess.ps1 play -NewGame
  powershell -ExecutionPolicy Bypass -File .\run-chess.ps1 play -Guide -NewGame
  powershell -ExecutionPolicy Bypass -File .\run-chess.ps1 setup
  powershell -ExecutionPolicy Bypass -File .\run-chess.ps1 setup -Board small
  powershell -ExecutionPolicy Bypass -File .\run-chess.ps1 reach-check -Board small
  powershell -ExecutionPolicy Bypass -File .\run-chess.ps1 play -Guide -NewGame -RobotSkill 15 -Board small
  powershell -ExecutionPolicy Bypass -File .\run-chess.ps1 venue-train
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet("doctor", "calibrate", "camera-only", "dry-run", "supervised-test", "autonomous-game", "robot-demo", "robot-game", "play", "setup", "venue-train", "reach-check", "aim", "roscon", "restore-model")]
    [string]$Mode = "doctor",
    [ValidateSet("big", "small")]
    [string]$Board = "big",              # play / setup / reach-check: big = 279 mm board (default), small = 240 mm board, one Dobot
    [string]$Python = "",
    [string]$Stockfish = "",
    [string]$Registration = "",          # folder from 'calibrate' (default: newest .runtime\anchor_reg_pieces_*)
    [string]$Intrinsics = "",            # default: software\chess_robot\config\camera_intrinsics.json (or CAMERA_INTRINSICS_PATH)
    [string]$Manifest = "",              # default: software\chess_robot\config\piece_tag_print_manifest_20261114.json
    [string]$HardwareConfig = "",        # measured dual-Dobot hardware JSON (see README)
    [ValidateSet("white", "black", "both")]
    [string]$HumanColor = "white",
    [int]$SkillLevel = 10,
    [double]$ThinkTimeS = 0.3,
    [int]$WhiteSkill = 10,
    [int]$BlackSkill = 10,
    [double]$WhiteThinkS = 0.2,
    [double]$BlackThinkS = 0.2,
    [int]$MaxPlies = 200,
    [switch]$MockEngines,
    [ValidateSet("left", "right")]
    [string]$Arm = "left",
    [double]$ExposureUs = 13000,
    [double]$BoardWidthMm = 279.0,
    [string]$DemoCopyDir = "",
    [switch]$Headless,
    [string]$StartMoves = "",            # robot-demo: moves already on the board, e.g. "e2e4 e7e5"
    [switch]$PlanOnly,                   # robot-demo/robot-game: read-only (checks + camera + engine choices), no motion
    [switch]$NewGame,                    # robot-game: ignore the saved game and start from the start position
    [switch]$Recalibrate,                # robot-game: force the camera J1 re-calibration of both arms
    [switch]$CalibrateOnly,              # robot-game: run the checks + camera re-calibration, then stop
    [switch]$CalibrateBoard,             # robot-game: hover both arms over board squares (no suction), camera refit, then stop
    [switch]$Human,                      # robot-game: you play (Black by default) against the robot COM6; default = robot vs robot
    [int]$RobotSkill = 8,                # robot-game -Mode human: robot Stockfish skill 0-20
    [switch]$Guide,                      # robot-game -Mode human: show the suggested move for the human
    [switch]$NoWindow,                   # robot-game: no live camera window (video still recorded)
    [switch]$Gripper,                    # robot-game: two-finger gripper mounted instead of the suction cup
    [switch]$GripperTest,                # robot-game: open/close the gripper on both arms (no arm motion), then stop
    [switch]$NoTags,                     # robot-game: pieces without AprilTags (camera square classifier; GPU environment)
    [switch]$Collect,                    # robot-game -NoTags: robots play and record labelled frames to train the classifier
    [string]$Classifier = "",            # play / setup: square classifier model (default .runtime\piece_model\latest.pt)
    [switch]$SaveReference               # aim: store the current camera place as the tested reference
)

$ErrorActionPreference = "Stop"
if ($Mode -eq "restore-model") {
    # put the previous piece model back (the one a training replaced): the newest latest_before_*.pt, or the file
    # given with -Classifier; the model being replaced is kept as latest_replaced_<time>.pt
    $Dir = Join-Path $PSScriptRoot ".runtime\piece_model"
    $Src = if ($Classifier) { (Resolve-Path $Classifier -ErrorAction Stop).Path } else {
        (Get-ChildItem $Dir -Filter "latest_before_*.pt" | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName }
    if (-not $Src) { throw "no backup model (latest_before_*.pt) in $Dir" }
    $Cur = Join-Path $Dir "latest.pt"
    $Keep = Join-Path $Dir ("latest_replaced_{0}.pt" -f (Get-Date -Format "yyyyMMdd_HHmmss"))
    Copy-Item $Cur $Keep; Copy-Item $Src $Cur -Force
    Write-Host "Restored the piece model from $Src (the replaced one is kept as $Keep)" -ForegroundColor Green
    Write-Host "Restore the code too:  git checkout before-home-training-20261129   (back to main:  git checkout main)" -ForegroundColor Cyan
    exit 0
}
if ($Mode -eq "roscon") {
    # the venue in one command: camera check (close the window with q when it is green), set-up (empty board ->
    # start position -> GO), then a new human-vs-robot game
    $Self = Join-Path $PSScriptRoot "run-chess.ps1"
    Write-Host "1/3 Camera check: move the camera until the text is green OK, then press q in the window" -ForegroundColor Cyan
    & powershell -ExecutionPolicy Bypass -File $Self aim -Board $Board
    Write-Host "2/3 Set-up: follow the questions (empty board, start position, GO)" -ForegroundColor Cyan
    & powershell -ExecutionPolicy Bypass -File $Self setup -Board $Board
    if ($LASTEXITCODE -ne 0) { Write-Host "Set-up stopped - fix what it says and run this again" -ForegroundColor Red; exit $LASTEXITCODE }
    Write-Host "3/3 Game: you play Black against the robot" -ForegroundColor Cyan
    $Skill = if ($PSBoundParameters.ContainsKey("RobotSkill")) { $RobotSkill } else { 20 }
    $GameArgs = @("play", "-NewGame", "-RobotSkill", "$Skill", "-Board", $Board)
    if ($Guide) { $GameArgs += "-Guide" }
    & powershell -ExecutionPolicy Bypass -File $Self @GameArgs
    exit $LASTEXITCODE
}
if ($Mode -eq "play") {
    # human vs robot with real pieces, no AprilTags (the production mode): COM6 = White robot, you = Black
    $Mode = "robot-game"; $NoTags = [switch]$true; $Human = [switch]$true
}
$Setup = $false
if ($Mode -eq "setup") {
    $Mode = "robot-game"; $NoTags = [switch]$true; $Human = [switch]$true; $Setup = $true
}
$ReachCheck = $false
if ($Mode -eq "reach-check") {
    # EMPTY board: the cup visits every square at pick height; reach, joint angles and distances per square
    $Mode = "robot-game"; $NoTags = [switch]$true; $Human = [switch]$true; $ReachCheck = $true
}
if ($Mode -eq "aim") {
    # camera verification (no robot command): green OK = whole board + both parked cups seen from the side, q = quit.
    if ($Board -eq "small") { $env:CHESS_BOARD = "small" }
    $AimPy = if ($Python) { $Python } elseif ($env:PYTHON_EXECUTABLE) { $env:PYTHON_EXECUTABLE } else { (Get-Command python -ErrorAction Stop).Source }
    $AimArgs = @((Join-Path $PSScriptRoot "software\chess_robot\tools\aim_camera.py"))
    if ($SaveReference) { $AimArgs += "--save-reference" }
    & $AimPy @AimArgs
    exit $LASTEXITCODE
}
if ($Mode -eq "venue-train") {
    # dataset from every recording (skips the ones already built), then fine-tune the current model on all of it
    $TrainPy = Join-Path $PSScriptRoot ".runtime\train-venv\Scripts\python.exe"
    if (-not (Test-Path $TrainPy)) { $TrainPy = if ($Python) { $Python } elseif ($env:PYTHON_EXECUTABLE) { $env:PYTHON_EXECUTABLE } else { (Get-Command python -ErrorAction Stop).Source } }
    $SysPy = if ($Python) { $Python } elseif ($env:PYTHON_EXECUTABLE) { $env:PYTHON_EXECUTABLE } else { $TrainPy }
    $Tools = Join-Path $PSScriptRoot "software\chess_robot\tools"
    $Model = if ($env:MODEL_WEIGHTS_PATH) { $env:MODEL_WEIGHTS_PATH } else { Join-Path $PSScriptRoot ".runtime\piece_model\latest.pt" }
    & $SysPy (Join-Path $Tools "build_piece_dataset.py") --skip-existing
    if ($LASTEXITCODE -ne 0) { throw "dataset build failed" }
    & $TrainPy (Join-Path $Tools "train_piece_classifier.py") --init $Model --epochs 25 --patience 0 --real-weight 10 `
        --val-runs robot_20261121_132946 robot_20261121_132728
    exit $LASTEXITCODE
}
$Repo = $PSScriptRoot
$Pkg = Join-Path $Repo "software\chess_robot"
$Runtime = Join-Path $Repo ".runtime"
New-Item -ItemType Directory -Force -Path $Runtime | Out-Null
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Out = Join-Path $Runtime ("run_chess_{0}_{1}" -f $Mode, $Stamp)

function Resolve-Python {
    if ($Python) { return $Python }
    if ($env:PYTHON_EXECUTABLE -and (Test-Path $env:PYTHON_EXECUTABLE)) { return $env:PYTHON_EXECUTABLE }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $cmd = Get-Command py -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    throw "Python 3.11+ not found. Install it, set PYTHON_EXECUTABLE, or pass -Python <path to python.exe>."
}

function Resolve-Stockfish {
    if ($Stockfish) { return $Stockfish }
    if ($env:STOCKFISH_EXECUTABLE -and (Test-Path $env:STOCKFISH_EXECUTABLE)) { return $env:STOCKFISH_EXECUTABLE }
    $cmd = Get-Command stockfish -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $pk = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Packages"
    if (Test-Path $pk) {
        $hit = Get-ChildItem $pk -Recurse -Filter "stockfish-windows-x86-64*.exe" -ErrorAction SilentlyContinue |
            Select-Object -First 1 -ExpandProperty FullName
        if ($hit) { return $hit }
    }
    return ""
}

function Resolve-Registration {
    if ($Registration) { return $Registration }
    $r = Get-ChildItem $Runtime -Directory -Filter "anchor_reg_pieces_*" -ErrorAction SilentlyContinue |
        Where-Object { Test-Path (Join-Path $_.FullName "board_external_anchors.json") } |
        Sort-Object Name -Descending | Select-Object -First 1
    if ($r) { return $r.FullName }
    return ""
}

$Py = Resolve-Python
$Sf = Resolve-Stockfish
if (-not $Intrinsics) {
    $Intrinsics = if ($env:CAMERA_INTRINSICS_PATH) { $env:CAMERA_INTRINSICS_PATH } else { Join-Path $Pkg "config\camera_intrinsics.json" }
}
if (-not $Manifest) { $Manifest = Join-Path $Pkg "config\piece_tag_print_manifest_20261114.json" }
if (-not $HardwareConfig) {
    $hc = Join-Path $Pkg "config\dual_dobot_hardware.json"
    if (Test-Path $hc) { $HardwareConfig = $hc }
}
if ($Sf) { $env:STOCKFISH_EXECUTABLE = $Sf }

function Invoke-Cli([string[]]$CliArgs) {
    Push-Location $Pkg
    try {
        & $Py -m chess_robot_hardware.cli @CliArgs | Out-Host
        $code = $LASTEXITCODE
    } finally { Pop-Location }
    return $code
}

Write-Host "=== Chess Robot :: $Mode ===" -ForegroundColor Cyan
Write-Host "Python    : $Py"
Write-Host "Stockfish : $(if ($Sf) { $Sf } else { '(not found)' })"
Write-Host "Evidence  : $Out"
$code = 0

switch ($Mode) {
    "doctor" {
        New-Item -ItemType Directory -Force -Path $Out | Out-Null
        $ok = $true
        Write-Host "`n[1] Python packages"
        Push-Location $Pkg
        try {
            & $Py -c "import sys, numpy, chess, cv2; print('python', sys.version.split()[0], '| numpy', numpy.__version__, '| python-chess', chess.__version__, '| opencv', cv2.__version__)"
            if ($LASTEXITCODE -ne 0) { $ok = $false; Write-Host "  MISSING: pip install -e software\chess_robot (see README)" -ForegroundColor Red }
            & $Py -c "import serial; print('pyserial', serial.__version__)"
            if ($LASTEXITCODE -ne 0) { Write-Host "  pyserial missing (only needed for Dobot diagnostics)" -ForegroundColor Yellow }
        } finally { Pop-Location }
        Write-Host "`n[2] Stockfish"
        if ($Sf) { Invoke-Cli @("verify-stockfish", "--stockfish", $Sf, "--output", (Join-Path $Out "stockfish")) | Out-Null }
        else { $ok = $false; Write-Host "  NOT FOUND: winget install Stockfish.Stockfish, or pass -Stockfish <exe>" -ForegroundColor Red }
        Write-Host "`n[3] Camera calibration files"
        $reg = Resolve-Registration
        foreach ($f in @($Intrinsics, $Manifest)) {
            if (Test-Path $f) { Write-Host "  OK  $f" } else { $ok = $false; Write-Host "  MISSING $f" -ForegroundColor Red }
        }
        if ($reg) { Write-Host "  OK  board registration $reg" }
        else { Write-Host "  No board registration yet: run '.\run-chess.ps1 calibrate'" -ForegroundColor Yellow }
        $mvs = @("C:\Program Files (x86)\Common Files\MVS\Runtime\Win64_x64\MvCameraControl.dll",
                 "C:\Program Files (x86)\Common Files\MVS\Runtime\Win32_i86\MvCameraControl.dll") | Where-Object { Test-Path $_ }
        if ($mvs) { Write-Host "  OK  Hikrobot MVS runtime" } else { Write-Host "  Hikrobot MVS runtime not found (needed for the live camera)" -ForegroundColor Yellow }
        Write-Host "`n[4] Dobot USB discovery (passive: no serial port is opened)"
        Invoke-Cli @("discover-dobots", "--output", (Join-Path $Out "dobots")) | Out-Null
        Write-Host "`n[5] Dual-Dobot hardware readiness (what is still missing before a physical game)"
        $rargs = @("dual-dobot-readiness", "--output", (Join-Path $Out "readiness"))
        if ($HardwareConfig) { $rargs += @("--hardware-config", $HardwareConfig) }
        Invoke-Cli $rargs | Out-Null
        if ($ok) { Write-Host "`nDOCTOR: software prerequisites OK (physical readiness: see [5])" -ForegroundColor Green }
        else { Write-Host "`nDOCTOR: fix the red items above" -ForegroundColor Red; $code = 1 }
    }
    "calibrate" {
        $code = Invoke-Cli @("register-anchors-with-pieces", "--mvs-camera", "--exposure-us", "$ExposureUs",
            "--intrinsics", $Intrinsics, "--board-width-mm", "$BoardWidthMm",
            "--orientation-manifest", $Manifest, "--frames", "12",
            "--output", (Join-Path $Runtime ("anchor_reg_pieces_" + $Stamp)))
        Write-Host "Registration folder: $(Join-Path $Runtime ('anchor_reg_pieces_' + $Stamp))"
    }
    "camera-only" {
        $reg = Resolve-Registration
        if (-not $reg) { throw "No board registration found. Run '.\run-chess.ps1 calibrate' first." }
        if (-not $Sf) { throw "Stockfish not found (pass -Stockfish)." }
        Write-Host "Registration: $reg"
        Write-Host "Keys: SPACE confirm start | D claim draw | N then Y new game | Q quit and save"
        Write-Host "Close the Hikrobot MVS viewer first (one acquisition process only)."
        $a = @("play-camera-chess", "--mvs-camera", "--exposure-us", "$ExposureUs",
            "--intrinsics", $Intrinsics,
            "--external-anchors", (Join-Path $reg "board_external_anchors.json"),
            "--heights-from-registration", (Join-Path $reg "result.json"),
            "--manifest", $Manifest, "--stockfish", $Sf, "--human-color", $HumanColor,
            "--skill-level", "$SkillLevel", "--think-time-s", "$ThinkTimeS", "--multipv", "3",
            "--output", $Out)
        if ($DemoCopyDir) { $a += @("--demo-copy-dir", $DemoCopyDir) }
        if ($Headless) { $a += "--headless" }
        $code = Invoke-Cli $a
    }
    "dry-run" {
        $a = @("dual-dobot-game", "--mode", "dry-run", "--output", $Out, "--max-plies", "$MaxPlies",
            "--white-skill-level", "$WhiteSkill", "--black-skill-level", "$BlackSkill",
            "--white-think-time-s", "$WhiteThinkS", "--black-think-time-s", "$BlackThinkS")
        if ($MockEngines -or -not $Sf) {
            if (-not $Sf) { Write-Host "Stockfish not found: using seeded mock players" -ForegroundColor Yellow }
            $a += "--mock-engines"
        } else { $a += @("--stockfish", $Sf) }
        $code = Invoke-Cli $a
        Write-Host "Report: $(Join-Path $Out 'REPORT.md')"
    }
    "supervised-test" {
        Write-Host "READ-ONLY: reads the $Arm arm pose and writes a guarded-step PLAN. No motion command is sent." -ForegroundColor Yellow
        # Pure +Z lift in the controller frame: valid whatever the (unmeasured) tool offset is.
        $code = Invoke-Cli @("supervised-arm-step", "--arm-side", $Arm, "--vertical-lift-only",
                             "--dx", "0", "--dy", "0", "--dz", "5.0", "--output", $Out)
        $plan = Join-Path $Out "step_plan.json"
        if ($code -eq 0 -and (Test-Path $plan)) {
            Write-Host "`nPlan: $plan" -ForegroundColor Green
            Write-Host "Execute ONLY with operator + lab-supervisor approval, E-stop hand on the arm's 12 V supply:" -ForegroundColor Yellow
            Write-Host "  cd software\chess_robot"
            Write-Host "  python -m chess_robot_hardware.cli supervised-arm-step --arm-side $Arm --approved-plan `"$plan`" --execute --confirm-go GO --operator-present --workspace-clear --output `"$Out\exec`""
        }
    }
    "robot-demo" {
        # Two Stockfish players, two real Dobots (demo scope: non-capture moves each arm reaches directly).
        $plies = if ($PSBoundParameters.ContainsKey("MaxPlies")) { $MaxPlies } else { 6 }
        $a = @("-m", "chess_robot_hardware.robot_demo", "--max-plies", "$plies", "--white-skill", "$WhiteSkill",
               "--black-skill", "$BlackSkill", "--think-s", "$ThinkTimeS")
        if ($StartMoves) { $a += @("--start-moves", $StartMoves) }
        if ($Sf) { $a += @("--stockfish", $Sf) }
        if ($PlanOnly) { $a += "--plan-only" }
        Write-Host "Close the MVS viewer and any camera recorder first (one camera process at a time)." -ForegroundColor Yellow
        Push-Location $Pkg
        try { & $Py @a; $code = $LASTEXITCODE } finally { Pop-Location }
    }
    "robot-game" {
        # Full game, resumable (rerun the same command to continue). Re-calibrates automatically after a controller power cycle.
        $plies = if ($PSBoundParameters.ContainsKey("MaxPlies")) { $MaxPlies } else { 200 }
        $hc = if ($PSBoundParameters.ContainsKey("HumanColor") -and $HumanColor -ne "both") { $HumanColor } else { "black" }
        $a = @("-m", "chess_robot_hardware.robot_game", "--mode", $(if ($Human) { "human" } else { "dual" }), "--max-plies", "$plies", "--white-skill", "$WhiteSkill",
               "--black-skill", "$BlackSkill", "--think-s", "$ThinkTimeS", "--robot-skill", "$RobotSkill", "--human-color", $hc)
        $a += @("--board", $Board)
        if ($ReachCheck) { $a += "--reach-check" }
        if ($Guide) { $a += "--guide" }
        if ($NoWindow) { $a += "--no-window" }
        if ($StartMoves) { $a += @("--start-moves", $StartMoves) }
        if ($Sf) { $a += @("--stockfish", $Sf) }
        if ($PlanOnly) { $a += "--plan-only" }
        if ($NewGame) { $a += "--new-game" }
        if ($Recalibrate) { $a += "--recalibrate" }
        if ($CalibrateOnly) { $a += @("--recalibrate", "--calibrate-only") }
        if ($CalibrateBoard) { $a += "--calibrate-board" }
        if ($Gripper) { $a += @("--end-effector", "gripper") }
        if ($GripperTest) { $a += "--gripper-test" }
        $GamePy = $Py
        if ($NoTags) {
            $a += "--no-tags"
            if ($Collect) { $a += "--collect" }
            if ($Setup) { $a += "--setup" }
            $venvPy = Join-Path $Runtime "venv\Scripts\python.exe"
            if (-not $Python -and -not $env:PYTHON_EXECUTABLE -and (Test-Path $venvPy)) { $GamePy = $venvPy }
            $Clf = if ($env:MODEL_WEIGHTS_PATH) { $env:MODEL_WEIGHTS_PATH } else { Join-Path $Runtime 'piece_model\latest.pt' }
            if ($Classifier) {
                $Clf = (Resolve-Path $Classifier -ErrorAction Stop).Path
                $a += @("--classifier", $Clf)
            }
            Write-Host "No-tags mode: square classifier $Clf, Python $GamePy" -ForegroundColor Cyan
        }
        Write-Host "Close the MVS viewer and any camera recorder first (one camera process at a time)." -ForegroundColor Yellow
        Push-Location $Pkg
        try { & $GamePy @a; $code = $LASTEXITCODE } finally { Pop-Location }
    }
    "autonomous-game" {
        $a = @("dual-dobot-game", "--mode", "hardware", "--output", $Out, "--max-plies", "$MaxPlies")
        if ($HardwareConfig) { $a += @("--hardware-config", $HardwareConfig) }
        if ($Sf) { $a += @("--stockfish", $Sf) }
        $code = Invoke-Cli $a
        if ($code -ne 0) {
            Write-Host "`nPhysical game refused (fail closed). Missing items:" -ForegroundColor Red
            $r = @("dual-dobot-readiness")
            if ($HardwareConfig) { $r += @("--hardware-config", $HardwareConfig) }
            Invoke-Cli $r | Out-Null
        }
    }
}
exit $code
