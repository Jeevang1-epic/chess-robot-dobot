r"""Game-level light test of square classifiers: the recorded Dobot game photos (.runtime/piece_recordings/*/
recording.json), the whole board darkened / recoloured / glared / blurred, each move read with the game's own
infer_move. Read-only.

  .runtime\so101-venv\Scripts\python.exe software/chess_robot/tools/game_light_test.py ^
      current=.runtime/piece_model/latest.pt new=.runtime/piece_model/<folder>/best.pt

Per recorded move: RIGHT (the move is read, status ok), PAUSE (ambiguous / mismatch: the game waits or asks), WRONG
(ok but another move). Per unchanged board: QUIET (no move), PAUSE, PHANTOM (a move that did not happen: the
double-move risk). WRONG and PHANTOM must stay 0; fewer PAUSEs = fewer stops. Stricter than a game: one photo,
no second read and no tolerance for doubted squares that did not change.
"""
import argparse

import sys, os, json, glob
from pathlib import Path
import numpy as np, cv2, chess, torch
HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
from chess_robot_hardware.piece_vision import BoardCamera, square_crops, infer_move
from chess_robot_hardware.piece_classifier import build_model, preprocess
torch.set_num_threads(os.cpu_count())
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("models", nargs="+", help="name=path.pt (one or more)")
ap.add_argument("--out", default=None, help="write the results as JSON here")
A = ap.parse_args()
MODELS = dict(s.split("=", 1) for s in A.models)
REPO = HERE.parents[3]
rng = np.random.default_rng(0)

def u8(x): return np.clip(x, 0, 255).astype(np.uint8)
def dark(k, sn):
    def f(w):
        y = w.astype(np.float32) * k
        return u8(y + rng.normal(0, 1, y.shape) * np.sqrt(np.maximum(y, 1)) * sn)
    return f
def glare(w, n=3):
    H, W = w.shape[:2]; yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); add = np.zeros((H, W), np.float32)
    for _ in range(n):
        cx, cy = rng.uniform(.1, .9) * W, rng.uniform(.1, .9) * H; s = rng.uniform(15, 45)
        add += 150 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))
    a = rng.uniform(0, np.pi); c = rng.uniform(.2, .8)            # one lamp-tube stripe across the board
    d = np.abs(np.cos(a) * (xx / W - c) + np.sin(a) * (yy / H - .5)); add += 110 * (d < 0.02)
    return u8(w.astype(np.float32) + add[..., None])
def person_shadow(w):
    H, W = w.shape[:2]; yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    a = rng.uniform(0, 2 * np.pi); g = np.cos(a) * (xx / W - .5) + np.sin(a) * (yy / H - .5)
    m = 0.45 + 0.55 / (1 + np.exp(-g * 25))                       # soft edge, dark side at 45 %
    return u8(w.astype(np.float32) * m[..., None])
TESTS = {"as recorded": lambda w: w, "dim x0.5": dark(0.5, 0.6), "dark x0.3": dark(0.3, 0.8), "very dark x0.2": dark(0.2, 1.0),
         "warm lamps": lambda w: u8(w.astype(np.float32) * [0.7, 0.95, 1.25]), "cool / blue": lambda w: u8(w.astype(np.float32) * [1.25, 1.0, 0.75]),
         "low contrast haze": lambda w: u8((w.astype(np.float32) - 128) * 0.55 + 140), "person's shadow": person_shadow,
         "glare + lamp stripe": glare, "dim + glare": lambda w: glare(dark(0.5, 0.6)(w)),
         "blur": lambda w: cv2.GaussianBlur(w, (0, 0), 2.0)}

def moves_between(a, b):
    for m in a.legal_moves:
        c = a.copy(stack=False); c.push(m)
        if c.board_fen() == b.board_fen(): return m
    return None

items = []     # (warp, board_before, move, board_after)
for rec in sorted(glob.glob(str(REPO / ".runtime/piece_recordings/*/recording.json"))):
    meta = json.loads(open(rec).read()); d = Path(rec).parent
    intr = json.loads((REPO / meta.get("intrinsics_path")).read_text())
    by_pos = {}
    for it in meta["frames"]:
        by_pos.setdefault(it["position"], it)                     # first photo of every position
    pos = sorted(by_pos)
    for k in pos[1:]:
        if k - 1 not in by_pos or by_pos[k]["fen"] == "empty" or by_pos[k - 1]["fen"] == "empty": continue
        b0, b1 = chess.Board(by_pos[k - 1]["fen"]), chess.Board(by_pos[k]["fen"]); m = moves_between(b0, b1)
        f = cv2.imread(str(d / by_pos[k]["file"]))
        if m is None or f is None: continue
        cam = BoardCamera(intr["camera_matrix_K"], intr["distortion_coeffs"], meta["camera_T_board"], (f.shape[1], f.shape[0]),
                          tuple(intr.get("resolution_wh", (2592, 1944))))
        items.append((cam.warp(f), b0, m, b1))
print(f"{len(items)} recorded moves", flush=True)
models = {}
for k, p in MODELS.items():
    ck = torch.load(p, map_location="cpu", weights_only=False); mm = build_model(3); mm.load_state_dict(ck["state_dict"]); models[k] = mm.eval()
out = {}
for tname, tf in TESTS.items():
    warps = [tf(w) for w, *_ in items]
    crops = np.concatenate([square_crops(w) for w in warps])
    row = {}
    for mk, m in models.items():
        ps = []
        with torch.no_grad():
            for i in range(0, len(crops), 512):
                ps.append(torch.softmax(m(preprocess(crops[i:i + 512], "cpu")), 1).numpy())
        P = np.concatenate(ps).reshape(len(items), 64, 3)
        r = {"RIGHT": 0, "PAUSE": 0, "WRONG": 0, "QUIET": 0, "PAUSE_still": 0, "PHANTOM": 0}
        for (w, b0, mv, b1), p in zip(items, P):
            got, info = infer_move(b0, p)
            if info["status"] != "ok": r["PAUSE"] += 1
            elif got is not None and got.from_square == mv.from_square and got.to_square == mv.to_square: r["RIGHT"] += 1
            else: r["WRONG"] += 1
            got2, info2 = infer_move(b1, p)                     # same photo, board already known: nothing moved
            if info2["status"] != "ok": r["PAUSE_still"] += 1
            elif got2 is None: r["QUIET"] += 1
            else: r["PHANTOM"] += 1
        row[mk] = r
    out[tname] = row
    print(f"{tname:20s} " + " | ".join(f"{mk}: move right {r['RIGHT']:3d} pause {r['PAUSE']:3d} WRONG {r['WRONG']:2d} ; still: quiet {r['QUIET']:3d} pause {r['PAUSE_still']:3d} PHANTOM {r['PHANTOM']:2d}" for mk, r in row.items()), flush=True)
if A.out: open(A.out, "w").write(json.dumps(out, indent=1))
