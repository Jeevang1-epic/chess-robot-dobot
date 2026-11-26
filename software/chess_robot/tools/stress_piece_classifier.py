r"""Stress test of square classifiers: recorded Dobot real-piece positions under simulated venue conditions.

  .runtime\so101-venv\Scripts\python.exe software/chess_robot/tools/stress_piece_classifier.py ^
      current=.runtime/piece_model/latest.pt  candidate=.runtime/piece_model/<folder>/best.pt

Every square of the recordings is shown to each model as recorded and changed like a venue could change it: less
light than the exposure can make up for (with sensor noise), over-exposure, a shadow edge across the square, warm /
cool lamps, defocus, a lamp reflection (round spot / tube stripe), and the board registration a few mm off. Errors
are counted per square kind; "BLACK/DARK" = black piece on a dark square, the hardest case. Read-only: no model or
recording is changed. Default recordings: every Dobot real-piece run (.runtime/piece_dataset/robot_2026112*.npz and
20261121_131051.npz); --runs limits them, e.g. to runs a model was not trained on.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
RT = HERE.parents[3] / ".runtime"
DEFAULT_GLOBS = ("robot_2026112*.npz", "20261121_131051.npz")

YY, XX = np.mgrid[0:96, 0:96].astype(np.float32) / 95.0


def _u8(x):
    return np.clip(x, 0, 255).astype(np.uint8)


def tests(rng):
    def dark(k, sn):
        def f(x):
            y = x.astype(np.float32) * k
            return _u8(y + rng.normal(0, 1, y.shape) * np.sqrt(np.maximum(y, 1)) * sn)
        return f

    def per_crop(fn):
        def f(x):
            return np.stack([fn(c.astype(np.float32)) for c in x])
        return f

    def shadow(c):
        a = rng.uniform(0, 2 * np.pi); g = np.clip(np.cos(a) * (XX - .5) + np.sin(a) * (YY - .5) + .5, 0, 1)
        return _u8(c * (0.35 + 0.75 * g)[..., None])

    def spot(c):
        cx, cy = rng.uniform(.2, .8, 2); s = rng.uniform(.08, .2)
        return _u8(c + (140 * np.exp(-((XX - cx) ** 2 + (YY - cy) ** 2) / (2 * s * s)))[..., None])

    def stripe(c):          # a lamp tube: straight, sharp-edged
        a = rng.uniform(0, np.pi); d = np.abs(np.cos(a) * (XX - rng.uniform(.25, .75)) + np.sin(a) * (YY - .5))
        return _u8(c + (120.0 * (d < rng.uniform(.04, .12)))[..., None])

    def shift(px):
        def fn(c):
            dx, dy = rng.choice([-1, 1], 2) * px
            return cv2.warpAffine(_u8(c), np.float32([[1, 0, dx], [0, 1, dy]]), (96, 96), borderMode=cv2.BORDER_REFLECT)
        return per_crop(fn)

    return {
        "as recorded": lambda x: x,
        "dim x0.5 + noise": dark(0.5, 0.6),
        "dark x0.3 + noise": dark(0.3, 0.8),
        "very dark x0.2": dark(0.2, 1.0),
        "over-exposed x1.6": lambda x: _u8(x.astype(np.float32) * 1.6),
        "shadow across square": per_crop(shadow),
        "warm light": lambda x: _u8(x.astype(np.float32) * np.array([0.75, 0.95, 1.2], np.float32)),
        "cool light": lambda x: _u8(x.astype(np.float32) * np.array([1.2, 1.0, 0.8], np.float32)),
        "blur (focus)": lambda x: np.stack([cv2.GaussianBlur(c, (0, 0), 1.8) for c in x]),
        "glare spot": per_crop(spot),
        "lamp-tube stripe": per_crop(stripe),
        "dim + glare": lambda x: per_crop(spot)(dark(0.5, 0.6)(x)),
        "registration 3 mm off": shift(6),
        "registration 5 mm off": shift(9),
    }


def load_squares(data, runs):
    files = sorted({p for g in DEFAULT_GLOBS for p in Path(data).glob(g)})
    if runs:
        files = [p for p in files if p.stem in runs]
    if not files:
        raise SystemExit(f"no Dobot real-piece recordings found in {data} (runs {runs or 'all'})")
    X, Y, SQ = [], [], []
    for p in files:
        with np.load(p) as z:
            X.append(z["x"]); Y.append(z["y"].astype(int)); SQ.append(z["sq"].astype(int))
    X, Y, SQ = np.concatenate(X), np.concatenate(Y), np.concatenate(SQ)
    dark = (SQ % 8 + SQ // 8) % 2 == 0                       # a1 is dark
    kind = np.where(Y == 0, np.where(dark, "empty/dark", "empty/light"),
                    np.where(Y == 1, np.where(dark, "white/dark", "white/light"),
                             np.where(dark, "BLACK/DARK", "black/light")))
    return X, Y, kind, [p.stem for p in files]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", help="name=path.pt (one or more)")
    ap.add_argument("--data", default=str(RT / "piece_dataset"))
    ap.add_argument("--runs", nargs="*", default=None, help="only these recordings (file names without .npz)")
    ap.add_argument("--out", default=None, help="write the results as JSON here")
    a = ap.parse_args()
    import torch
    from chess_robot_hardware.piece_classifier import build_model, preprocess
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        torch.set_num_threads(os.cpu_count() or 4)
    models = {}
    for spec in a.models:
        name, _, path = spec.partition("=")
        if not path:
            raise SystemExit(f"give models as name=path.pt, got {spec!r}")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = build_model(3); m.load_state_dict(ck["state_dict"]); models[name] = m.to(dev).eval()
    X, Y, kind, used = load_squares(a.data, a.runs)
    print(f"{len(Y)} squares ({len(Y) // 64} positions) from {len(used)} recordings, device {dev}", flush=True)
    res = {"runs": used, "squares": int(len(Y)), "tests": {}}
    for tname, tf in tests(np.random.default_rng(0)).items():
        xs = tf(X); row = {}
        for mk, m in models.items():
            ps = []
            with torch.no_grad():
                for i in range(0, len(xs), 512):
                    ps.append(torch.softmax(m(preprocess(xs[i:i + 512], dev)).float(), 1).cpu().numpy())
            p = np.concatenate(ps); err = p.argmax(1) != Y; low = p[np.arange(len(Y)), Y] < 0.9
            row[mk] = {"errors": int(err.sum()), "error_pct": round(100 * float(err.mean()), 2), "low_confidence": int(low.sum()),
                       "by_kind": {k: int(err[kind == k].sum()) for k in sorted(set(kind))}}
        res["tests"][tname] = row
        print(f"{tname:22s} " + " | ".join(f"{mk}: {r['error_pct']:5.2f} % ({r['errors']:4d}), black/dark {r['by_kind']['BLACK/DARK']:4d}"
                                          for mk, r in row.items()), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
