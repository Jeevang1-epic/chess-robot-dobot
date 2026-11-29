"""Train the square classifier (empty / white / black) on the dataset from build_piece_dataset.py.

  python software/chess_robot/tools/train_piece_classifier.py --check-gpu
  python software/chess_robot/tools/train_piece_classifier.py                      # defaults below
  python software/chess_robot/tools/train_piece_classifier.py --epochs 60 --batch 256 --real-weight 4
  python software/chess_robot/tools/train_piece_classifier.py --epochs 200 --patience 0    # full overnight run

Validation uses whole held-out runs (never frames of a run that is also in training), so the reported accuracy
is what a new game looks like. The best epoch (balanced accuracy on validation, then validation loss) is kept;
training stops early when validation has not improved for --patience epochs (--patience 0: run all epochs). Augmentation runs on the GPU: random rotation /
shift / scale, flips, brightness / contrast / colour cast, grey-scale and noise (lighting differs at a venue).

--venue-aug adds venue light the lab recordings lack (too dark + sensor noise, lamp reflections, shadows, defocus)
and also scores validation under it. On a laptop without the GPU: --samples-per-epoch 20000 keeps epochs short.

Output: .runtime/piece_model/<time>/best.pt (+ history.csv, metrics.json); best.pt is also copied to
.runtime/piece_model/latest.pt, which the game loads by default (the replaced one is kept as
latest_before_<time>.pt). --no-install leaves latest.pt alone (try the result with run-chess.ps1 -Classifier).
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
    """Labels and metadata of every dataset file; the crops are read later by stack() (one copy in memory)."""
    runs = {}
    for d in dirs:
        for p in sorted(Path(d).glob("*.npz")):
            try:
                with np.load(p) as z:
                    runs[str(z["run"])] = {"path": p, "y": z["y"], "pos": z["pos"], "source": str(z["source"])}
            except Exception as e:      # e.g. a file from a stopped build: rebuild it with build_piece_dataset.py
                print(f"WARNING: skipped unreadable dataset file {p.name} ({e}); rerun build_piece_dataset.py", flush=True)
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


def stack(runs, names):
    """(crops, labels, is_real) of these runs, read file by file into one preallocated array."""
    n = sum(len(runs[r]["y"]) for r in names)
    x = np.empty((n, CROP_PX, CROP_PX, 3), np.uint8); y = np.empty(n, np.int64); real = np.zeros(n, bool); i = 0
    for r in names:
        with np.load(runs[r]["path"]) as z:
            xr = z["x"]
        k = len(xr)
        if xr.shape[1:] != x.shape[1:] or k != len(runs[r]["y"]):
            raise SystemExit(f"{runs[r]['path'].name}: crops {xr.shape} do not match the labels / {CROP_PX} px; rebuild the dataset")
        x[i:i + k] = xr; y[i:i + k] = runs[r]["y"]; real[i:i + k] = runs[r]["source"] == "real_pieces"; i += k
        del xr
    return x, y, real


def venue_light(x):
    """Venue lighting the lab recordings never had, on a normalised (N, 3, H, W) tensor, in image units (0-1):
    too little light for the exposure (darker + more sensor noise), glare / reflections of lamps on the board and
    the glossy pieces (bright, saturating ellipses and bands), shadows of people across a square, slight defocus.
    Each effect is applied to a random part of the batch; labels do not change."""
    import torch
    import torch.nn.functional as F
    n, _, H, W = x.shape; dev = x.device
    mean = torch.tensor((0.485, 0.456, 0.406), device=dev).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=dev).view(1, 3, 1, 1)
    x = (x * std + mean).clamp(0, 1)

    def pick(p):
        return (torch.rand(n, device=dev) < p).view(-1, 1, 1, 1)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, H, device=dev), torch.linspace(0, 1, W, device=dev), indexing="ij")
    # too dark: exposure gain 0.25-1, shot noise grows as the light drops
    gain = torch.exp(torch.empty(n, 1, 1, 1, device=dev).uniform_(math.log(0.25), 0.0))
    dark = x * gain
    dark = dark + torch.randn_like(x) * torch.empty(n, 1, 1, 1, device=dev).uniform_(0.0, 0.03) * (dark / 0.5).clamp(min=1e-4).sqrt()
    x = torch.where(pick(0.35), dark, x)
    # too bright: exposure gain 1.4-2.6, clipped like a saturated sensor (2026-11-29: exposure turned up to 60 ms,
    # white pieces on light squares washed out)
    bright = (x * torch.exp(torch.empty(n, 1, 1, 1, device=dev).uniform_(math.log(1.4), math.log(2.6)))).clamp(0, 1)
    x = torch.where(pick(0.2), bright, x)
    # shadow edge across the crop: one side 30-70 % of the light
    a = torch.rand(n, 1, 1, device=dev) * 2 * math.pi; lo = 0.3 + 0.4 * torch.rand(n, 1, 1, device=dev)
    s = ((torch.cos(a) * (xx - 0.5) + torch.sin(a) * (yy - 0.5)) * (2 + 6 * torch.rand(n, 1, 1, device=dev)) + 0.5).clamp(0, 1)
    x = torch.where(pick(0.25), x * (lo + (1 - lo) * s).unsqueeze(1), x)
    # glare: 1-2 rotated ellipses (round spots to long bands), 0.2-0.9 bright, clipped like a saturated sensor
    for _ in range(2):
        cx, cy = torch.rand(n, 1, 1, device=dev), torch.rand(n, 1, 1, device=dev)
        sa = 0.03 + 0.2 * torch.rand(n, 1, 1, device=dev); sb = sa * (1 + 5 * torch.rand(n, 1, 1, device=dev))
        t = torch.rand(n, 1, 1, device=dev) * math.pi; dx, dy = xx - cx, yy - cy
        u = torch.cos(t) * dx + torch.sin(t) * dy; v = -torch.sin(t) * dx + torch.cos(t) * dy
        spot = (0.2 + 0.7 * torch.rand(n, 1, 1, device=dev)) * torch.exp(-0.5 * ((u / sb) ** 2 + (v / sa) ** 2))
        x = torch.where(pick(0.2), x + spot.unsqueeze(1), x)
    # slight defocus
    blur = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    x = torch.where(pick(0.15), blur, x)
    return (x.clamp(0, 1) - mean) / std


def augment(x, venue=False):
    """GPU batch augmentation on a normalised (N, 3, H, W) tensor (venue=True: also venue_light)."""
    import torch
    import torch.nn.functional as F
    if venue:
        x = venue_light(x)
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


def evaluate(model, x, y, device, batch, venue_seed=None):
    """Loss / accuracy / recall on held-out crops; venue_seed: under venue_light (the same perturbation every call)."""
    import torch
    model.eval(); preds, loss, n = [], 0.0, 0
    rng_state = torch.random.get_rng_state() if venue_seed is not None else None
    if venue_seed is not None:
        torch.manual_seed(venue_seed)
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = preprocess(x[i:i + batch], device); yb = torch.as_tensor(y[i:i + batch], device=device)
            if venue_seed is not None:
                xb = venue_light(xb)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                out = model(xb)
            loss += float(torch.nn.functional.cross_entropy(out.float(), yb, reduction="sum")); n += len(yb)
            preds.append(out.argmax(1).cpu().numpy())
    if rng_state is not None:
        torch.random.set_rng_state(rng_state)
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
    ap.add_argument("--patience", type=int, default=8, help="stop after N epochs without improvement; 0 = run all epochs")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--no-pretrained", action="store_true", help="do not start from ImageNet weights")
    ap.add_argument("--real-weight", type=int, default=3, help="repeat real-piece recordings N times in training")
    ap.add_argument("--val-runs", nargs="*", default=None)
    ap.add_argument("--init", default=None, help="start from this model (fine-tune), e.g. .runtime/piece_model/latest.pt")
    ap.add_argument("--check-gpu", action="store_true", help="print the GPU status and exit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--venue-aug", action="store_true",
                    help="also train on simulated venue light (too dark + noise, glare / reflections, shadows, defocus); "
                         "validation is then also scored under that light")
    ap.add_argument("--samples-per-epoch", type=int, default=0,
                    help="random training squares per epoch (0 = all); short epochs for CPU-only training")
    ap.add_argument("--no-install", action="store_true",
                    help="keep the result in its own folder only; latest.pt (the model the game uses) is not replaced")
    a = ap.parse_args()
    import torch
    gpu = check_gpu()
    if a.check_gpu:
        return
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = "cuda" if gpu else "cpu"
    runs = load(a.data); train_runs, val_runs = split(runs, a.val_runs)
    xva, yva, _ = stack(runs, val_runs); xtr, ytr, real = stack(runs, train_runs)
    # real-piece recordings are repeated --real-weight times per epoch (by index, without copying the crops)
    tr_idx = np.concatenate([np.arange(len(ytr))] + [np.flatnonzero(real)] * max(a.real_weight - 1, 0))
    print(f"train: {len(ytr)} squares from {train_runs}\nval:   {len(yva)} squares from {val_runs}")
    print("class counts (train):", dict(zip(CLASSES, np.bincount(ytr[tr_idx], minlength=len(CLASSES)).tolist())))
    model = build_model(len(CLASSES), pretrained=not a.no_pretrained)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False)["state_dict"])
    model.to(device)
    cnt = np.bincount(ytr[tr_idx], minlength=len(CLASSES))
    w = torch.tensor(len(tr_idx) / (len(CLASSES) * np.maximum(cnt, 1)), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    per_epoch = min(len(tr_idx), a.samples_per_epoch) if a.samples_per_epoch > 0 else len(tr_idx)
    steps = a.epochs * math.ceil(per_epoch / a.batch); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    out = Path(a.out) / datetime.now().strftime("%Y%m%d_%H%M%S"); out.mkdir(parents=True, exist_ok=True)
    best, best_loss, best_ep, hist, t_start = -1.0, math.inf, 0, [], time.time()
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); perm = np.random.permutation(tr_idx)[:per_epoch]; tl = 0.0
        for i in range(0, len(perm), a.batch):
            idx = np.sort(perm[i:i + a.batch])
            xb = augment(preprocess(xtr[idx], device), venue=a.venue_aug); yb = torch.as_tensor(ytr[idx], device=device)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                loss = torch.nn.functional.cross_entropy(model(xb), yb, weight=w)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += float(loss.detach()) * len(idx)
        ev = evaluate(model, xva, yva, device, a.batch)
        eta = (time.time() - t_start) / ep * (a.epochs - ep) / 60
        row = {"epoch": ep, "train_loss": round(tl / len(perm), 4), "val_loss": round(ev["loss"], 4), "val_acc": round(ev["acc"], 4),
               "val_balanced_acc": round(ev["balanced_acc"], 4), "seconds": round(time.time() - t0, 1)}
        score, score_loss = ev["balanced_acc"], ev["loss"]
        if a.venue_aug:      # clean held-out data is usually 100 %: rank epochs by the venue-light copy as well
            evv = evaluate(model, xva, yva, device, a.batch, venue_seed=1234)
            row |= {"val_venue_balanced_acc": round(evv["balanced_acc"], 4), "val_venue_loss": round(evv["loss"], 4)}
            ev["venue"] = evv; score = ev["balanced_acc"] + evv["balanced_acc"]; score_loss = ev["loss"] + evv["loss"]
        hist.append(row); print(json.dumps(row | {"recall": ev["recall"], "eta_min": round(eta, 1)}), flush=True)
        # better = higher balanced accuracy; at equal accuracy (often 1.0 on easy data) the lower validation loss
        if score > best + 1e-9 or (score >= best - 1e-9 and score_loss < best_loss):
            best, best_loss, best_ep = max(best, score), score_loss, ep
            torch.save({"state_dict": model.state_dict(), "classes": CLASSES, "crop_px": CROP_PX, "arch": "resnet18",
                        "epoch": ep, "val": ev, "train_runs": train_runs, "val_runs": val_runs, "venue_aug": a.venue_aug,
                        "created": datetime.now().isoformat(timespec="seconds")}, out / "best.pt")
            (out / "metrics.json").write_text(json.dumps({"best_epoch": ep, **ev}, indent=1))
        elif a.patience > 0 and ep - best_ep >= a.patience:
            print(f"no improvement for {a.patience} epochs: stopping"); break
    with open(out / "history.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(hist[0])); wr.writeheader(); wr.writerows(hist)
    if a.no_install:
        print(f"\nbest epoch {best_ep}: score {best:.4f} on held-out runs -> {out / 'best.pt'} (latest.pt NOT replaced)")
        return
    latest = Path(a.out) / "latest.pt"
    if latest.exists():      # the model the game used until now stays available
        shutil.copy(latest, Path(a.out) / f"latest_before_{out.name}.pt")
    shutil.copy(out / "best.pt", latest)
    print(f"\nbest epoch {best_ep}: score {best:.4f} on held-out runs -> {out / 'best.pt'} (also latest.pt; "
          f"the previous one is latest_before_{out.name}.pt)")


if __name__ == "__main__":
    main()
