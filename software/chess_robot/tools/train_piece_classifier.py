"""Train the square classifier (empty / white / black) on the dataset from build_piece_dataset.py.

  python software/chess_robot/tools/train_piece_classifier.py --check-gpu
  python software/chess_robot/tools/train_piece_classifier.py                      # defaults below
  python software/chess_robot/tools/train_piece_classifier.py --epochs 60 --batch 256 --real-weight 4

Validation uses whole held-out runs (never frames of a run that is also in training), so the reported accuracy
is what a new game looks like. The best epoch (balanced accuracy on validation) is kept; training stops early
when validation has not improved for --patience epochs. Augmentation runs on the GPU: random rotation /
shift / scale, flips, brightness / contrast / colour cast, grey-scale and noise (lighting differs at a venue).

Output: .runtime/piece_model/<time>/best.pt (+ history.csv, metrics.json); best.pt is also copied to
.runtime/piece_model/latest.pt, which the game loads by default.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
from chess_robot_hardware.piece_classifier import build_model, preprocess  # noqa: E402
from chess_robot_hardware.piece_vision import CLASSES, CROP_PX  # noqa: E402

RT = HERE.parents[3] / ".runtime"


def check_gpu():
    import torch
    print(f"torch {torch.__version__}, CUDA build {torch.version.cuda}, GPU available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name}, {p.total_memory / 2**30:.1f} GB")
    else:
        print("No GPU: install the CUDA build of torch (see docs/so101/README.md) or train on the CPU (slow).")
    return torch.cuda.is_available()


def load(dirs):
    runs = {}
    for d in dirs:
        for p in sorted(Path(d).glob("*.npz")):
            z = np.load(p)
            runs[str(z["run"])] = {"x": z["x"], "y": z["y"], "pos": z["pos"], "source": str(z["source"])}
    if not runs:
        raise SystemExit(f"no dataset files in {dirs}: run build_piece_dataset.py first")
    return runs


def split(runs, val_runs):
    names = sorted(runs, key=lambda r: len(runs[r]["y"]))
    if val_runs:
        val = [r for r in names if r in val_runs]
    else:                       # smallest runs first until >= 15 % of the data, never the largest run
        total = sum(len(runs[r]["y"]) for r in names); val, n = [], 0
        for r in names[:-1]:
            if n >= 0.15 * total:
                break
            val.append(r); n += len(runs[r]["y"])
        for src in {runs[r]["source"] for r in names}:   # every source (cubes / real pieces) in validation if possible
            same = [r for r in names if runs[r]["source"] == src]
            if len(same) > 1 and not any(r in val for r in same):
                val.append(same[0])
    train = [r for r in names if r not in val]
    if not train or not val:
        raise SystemExit("need at least two runs (one for validation); record more or pass --val-runs")
    return train, val


def stack(runs, names, real_weight=1):
    xs, ys = [], []
    for r in names:
        k = real_weight if runs[r]["source"] == "real_pieces" else 1
        xs += [runs[r]["x"]] * k; ys += [runs[r]["y"]] * k
    return np.concatenate(xs), np.concatenate(ys).astype(np.int64)


def augment(x):
    """GPU batch augmentation on a normalised (N, 3, H, W) tensor."""
    import torch
    import torch.nn.functional as F
    n = x.shape[0]; dev = x.device
    k = torch.randint(0, 4, (n,), device=dev)                       # top-down crops: any 90 deg rotation is plausible
    x = torch.where((k == 1).view(-1, 1, 1, 1), x.rot90(1, (2, 3)), x)
    x = torch.where((k == 2).view(-1, 1, 1, 1), x.rot90(2, (2, 3)), x)
    x = torch.where((k == 3).view(-1, 1, 1, 1), x.rot90(3, (2, 3)), x)
    x = torch.where((torch.rand(n, device=dev) < 0.5).view(-1, 1, 1, 1), x.flip(3), x)
    ang = (torch.rand(n, device=dev) - 0.5) * math.radians(20); sc = 0.9 + 0.2 * torch.rand(n, device=dev)
    sh = (torch.rand(n, 2, device=dev) - 0.5) * 0.16                # +-8 % shift (piece not centred)
    th = torch.zeros(n, 2, 3, device=dev)
    th[:, 0, 0] = torch.cos(ang) / sc; th[:, 0, 1] = -torch.sin(ang) / sc; th[:, 1, 0] = torch.sin(ang) / sc
    th[:, 1, 1] = torch.cos(ang) / sc; th[:, :, 2] = sh
    x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="reflection", align_corners=False)
    b = (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 1.2           # brightness (in normalised units)
    c = 0.7 + 0.6 * torch.rand(n, 1, 1, 1, device=dev)              # contrast
    g = 1 + (torch.rand(n, 3, 1, 1, device=dev) - 0.5) * 0.3        # colour cast
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * c * g + m + b
    grey = (torch.rand(n, device=dev) < 0.2).view(-1, 1, 1, 1)
    x = torch.where(grey, x.mean(1, keepdim=True).expand_as(x), x)
    return x + 0.05 * torch.randn_like(x)


def evaluate(model, x, y, device, batch):
    import torch
    model.eval(); preds, loss, n = [], 0.0, 0
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = preprocess(x[i:i + batch], device); yb = torch.as_tensor(y[i:i + batch], device=device)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                out = model(xb)
            loss += float(torch.nn.functional.cross_entropy(out.float(), yb, reduction="sum")); n += len(yb)
            preds.append(out.argmax(1).cpu().numpy())
    p = np.concatenate(preds); cm = np.zeros((len(CLASSES), len(CLASSES)), int)
    np.add.at(cm, (y, p), 1)
    recall = cm.diagonal() / np.maximum(cm.sum(1), 1)
    return {"loss": loss / n, "acc": float((p == y).mean()), "balanced_acc": float(recall[cm.sum(1) > 0].mean()),
            "recall": {c: round(float(r), 4) for c, r in zip(CLASSES, recall)}, "confusion": cm.tolist()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="*", default=[str(RT / "piece_dataset")])
    ap.add_argument("--out", default=str(RT / "piece_model"))
    ap.add_argument("--epochs", type=int, default=40, help="upper limit; early stopping usually ends sooner")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--no-pretrained", action="store_true", help="do not start from ImageNet weights")
    ap.add_argument("--real-weight", type=int, default=3, help="repeat real-piece recordings N times in training")
    ap.add_argument("--val-runs", nargs="*", default=None)
    ap.add_argument("--init", default=None, help="start from this model (fine-tune), e.g. .runtime/piece_model/latest.pt")
    ap.add_argument("--check-gpu", action="store_true", help="print the GPU status and exit")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import torch
    gpu = check_gpu()
    if a.check_gpu:
        return
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = "cuda" if gpu else "cpu"
    runs = load(a.data); train_runs, val_runs = split(runs, a.val_runs)
    xtr, ytr = stack(runs, train_runs, a.real_weight); xva, yva = stack(runs, val_runs)
    print(f"train: {len(ytr)} squares from {train_runs}\nval:   {len(yva)} squares from {val_runs}")
    print("class counts (train):", dict(zip(CLASSES, np.bincount(ytr, minlength=len(CLASSES)).tolist())))
    model = build_model(len(CLASSES), pretrained=not a.no_pretrained)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False)["state_dict"])
    model.to(device)
    w = torch.tensor(len(ytr) / (len(CLASSES) * np.maximum(np.bincount(ytr, minlength=len(CLASSES)), 1)), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * math.ceil(len(ytr) / a.batch); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    out = Path(a.out) / datetime.now().strftime("%Y%m%d_%H%M%S"); out.mkdir(parents=True, exist_ok=True)
    best, best_ep, hist = -1.0, 0, []
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); perm = np.random.permutation(len(ytr)); tl = 0.0
        for i in range(0, len(perm), a.batch):
            idx = np.sort(perm[i:i + a.batch])
            xb = augment(preprocess(xtr[idx], device)); yb = torch.as_tensor(ytr[idx], device=device)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                loss = torch.nn.functional.cross_entropy(model(xb), yb, weight=w)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += float(loss.detach()) * len(idx)
        ev = evaluate(model, xva, yva, device, a.batch)
        row = {"epoch": ep, "train_loss": round(tl / len(ytr), 4), "val_loss": round(ev["loss"], 4), "val_acc": round(ev["acc"], 4),
               "val_balanced_acc": round(ev["balanced_acc"], 4), "seconds": round(time.time() - t0, 1)}
        hist.append(row); print(json.dumps(row | {"recall": ev["recall"]}), flush=True)
        if ev["balanced_acc"] > best:
            best, best_ep = ev["balanced_acc"], ep
            torch.save({"state_dict": model.state_dict(), "classes": CLASSES, "crop_px": CROP_PX, "arch": "resnet18",
                        "epoch": ep, "val": ev, "train_runs": train_runs, "val_runs": val_runs,
                        "created": datetime.now().isoformat(timespec="seconds")}, out / "best.pt")
            (out / "metrics.json").write_text(json.dumps({"best_epoch": ep, **ev}, indent=1))
        elif ep - best_ep >= a.patience:
            print(f"no improvement for {a.patience} epochs: stopping"); break
    with open(out / "history.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(hist[0])); wr.writeheader(); wr.writerows(hist)
    shutil.copy(out / "best.pt", Path(a.out) / "latest.pt")
    print(f"\nbest epoch {best_ep}: balanced accuracy {best:.4f} on held-out runs -> {out / 'best.pt'} (also latest.pt)")


if __name__ == "__main__":
    main()
