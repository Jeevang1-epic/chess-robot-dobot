"""Camera pose from the chessboard itself (venue set-up, camera stand moved or re-mounted).

The table anchor tags 40-43 give a first estimate of where the board is; the printed board then gives the exact
pose: the inner corners between empty squares are found in the top-down warp (sub-pixel), and the pose is corrected
until those corners sit exactly on their known board positions. Corners next to a piece are rejected by a pattern
test (the four quarters around a corner must alternate dark / light), so this works with the pieces on the board.

  small change (stand drift):     in-plane correction (rotation + shift), the stored tilt / height are kept
  large change (camera re-mounted): full camera pose (solvePnP) from the board corners

Nothing here moves a robot; the caller decides what to do with the result (accept, keep the old pose, stop).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .piece_vision import MARGIN_SQ, PX_PER_SQ, SQ_MM, BoardCamera, rigid_fit_2d

ANCHOR_IDS = (40, 41, 42, 43)
INNER = [(i, j) for i in range(1, 8) for j in range(1, 8)]      # inner corner between files i-1|i and ranks j-1|j
COARSE_MAX_MM = 30.0       # the coarse pattern search covers this much error of the first estimate (< 1 square)
COARSE_APPLY_MM = 6.0      # smaller errors are left to the corner fit (pieces bias the coarse search by ~2-4 mm)
FIT_OK_RMS_MM = 0.8        # accepted corner residual after the correction
MIN_CORNERS = 10
EMPTY_BOARD_CORNERS = 30       # a full camera pose from the corners alone needs them all over the board
EDGE_CONTINUATION_MAX = 0.45   # pattern beyond the found board edge, relative to on the board (shift by whole squares)
ANCHOR_AGREE_MM = 20.0         # a visible table marker must be this close to its stored position after the fit
MARKER_CONFIRM_MM = 12.0       # visible markers this close: no whole-square shift (that moves them >= 35 mm), so pieces
                               # beside the board continuing the pattern are not a reason to stop (2026-11-27: captured
                               # pieces beside the board, edge continuation 0.49, markers 1.7 / 4.2 mm)


def corner_mm(i, j):
    return -4 * SQ_MM + i * SQ_MM, -4 * SQ_MM + j * SQ_MM


def corner_warp_px(i, j):
    """Pixel-index coordinates (pixel centres at integers) of an inner corner in the top-down warp; warp pixel k
    covers board coordinates [k, k + 1) / px_per_mm, i.e. its centre is k + 0.5."""
    return (MARGIN_SQ + i) * PX_PER_SQ - 0.5, (MARGIN_SQ + 8 - j) * PX_PER_SQ - 0.5


_DARK_PARITY = None


def dark_parity():
    """0: a1 is a dark square (a normal board). 1: the board lies with its colours the other way round (dark square
    on White's right) - config "board_colours_flipped": true (2026-12-04 ROSCon: the board could not be turned)."""
    global _DARK_PARITY
    if _DARK_PARITY is None:
        try:
            import json
            from .board_profile import CFG_PATH
            _DARK_PARITY = 1 if json.loads(CFG_PATH.read_text()).get("board_colours_flipped") else 0
        except Exception:
            _DARK_PARITY = 0
    return _DARK_PARITY


def is_dark(f, r):
    """a1 is a dark square (or light on a board laid down with its colours flipped)."""
    return (f + r) % 2 == dark_parity()


# ---------- anchors ----------
def detect_anchors(frame, det, ids=ANCHOR_IDS) -> dict[int, np.ndarray]:
    """{tag id: centre pixel} of the table anchors. Also searched in a 2x enlarged copy: small or slightly blurred
    tags at the image edge are often only decoded there (seen 2026-11-21: tag 40 only at 2x)."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    found = {}
    for scale, im in ((1.0, g), (1.0, cv2.createCLAHE(3.0, (8, 8)).apply(g)),
                      (2.0, cv2.resize(g, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC))):
        c, got, _ = det.detectMarkers(im)
        for cc, i in zip(c or [], [] if got is None else got.ravel()):
            if int(i) in ids and int(i) not in found:
                found[int(i)] = cc[0].mean(0) / scale
    return found


def pose_from_anchor_centres(K, dist, anchor_px, anchors_mm, T_guess):
    """Board->camera pose from >= 3 anchor centres (iterative PnP started from T_guess)."""
    ids = [k for k in anchor_px if str(k) in anchors_mm]
    obj = np.array([[anchors_mm[str(k)][0] / 1000, anchors_mm[str(k)][1] / 1000, 0.0] for k in ids])
    img = np.array([anchor_px[k] for k in ids], float)
    rvec = cv2.Rodrigues(T_guess[:3, :3])[0]; tvec = T_guess[:3, 3].reshape(3, 1).copy()
    if len(ids) >= 4:
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, rvec, tvec, True, flags=cv2.SOLVEPNP_ITERATIVE)
    if len(ids) >= 4:
        # 30 Nov 18:31: a spare printed marker 42 on a paper beside the board was read instead of the real one - the
        # pose came out 16-24 cm off and every start stopped. A marker far from where the others put it is dropped.
        err = np.linalg.norm(cv2.projectPoints(obj, rvec, tvec, K, dist)[0].reshape(-1, 2) - img, axis=1)
        if float(err.max()) > 15.0:
            keep = [i for i in range(len(ids)) if i != int(err.argmax())]
            r0 = cv2.Rodrigues(T_guess[:3, :3])[0]; t0 = T_guess[:3, 3].reshape(3, 1).copy()
            ok, rvec, tvec = cv2.solvePnP(obj[keep], img[keep], K, dist, r0, t0, True, flags=cv2.SOLVEPNP_ITERATIVE)
    T = np.eye(4); T[:3, :3] = cv2.Rodrigues(rvec)[0]; T[:3, 3] = tvec.ravel()
    return T


# ---------- board pattern ----------
def _grey(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame


def coarse_shift_mm(cam: BoardCamera, frame, max_mm=COARSE_MAX_MM):
    """(dx, dy) mm: how far the printed board appears shifted from where the pose puts it (pattern correlation on a
    4x reduced top-down image), and the correlation score (1 = perfect)."""
    w = cam.warp(_grey(frame)).astype(np.float32)
    f = 4; small = cv2.resize(w, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA)
    px = PX_PER_SQ / f; n = small.shape[0]
    yy, xx = np.mgrid[0:n, 0:n] + 0.5
    best = (-2.0, 0, 0)
    r = int(math.ceil(max_mm / SQ_MM * px))
    for du in range(-r, r + 1):
        for dv in range(-r, r + 1):
            fu = (xx - du) / px - MARGIN_SQ; fv = 8 - ((yy - dv) / px - MARGIN_SQ)      # file / rank coordinates
            inside = (fu > 0.15) & (fu < 7.85) & (fv > 0.15) & (fv < 7.85) & (np.abs(fu - np.round(fu)) > 0.15) & (np.abs(fv - np.round(fv)) > 0.15)
            pat = np.where((np.floor(fu) + np.floor(fv)) % 2 == dark_parity(), -1.0, 1.0)   # dark = -1
            a = small[inside]; b = pat[inside]
            if a.size < 100:
                continue
            a = a - a.mean(); b = b - b.mean()
            c = float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
            if c > best[0]:
                best = (c, du, dv)
    c, du, dv = best
    return np.array([du * f / PX_PER_SQ * SQ_MM, -dv * f / PX_PER_SQ * SQ_MM]), c


def find_corners(cam: BoardCamera, frame, search_px=14):
    """Inner corners between four empty squares: [(i, j, warp_uv, image_uv)], found sub-pixel in the top-down warp."""
    w = cam.warp(_grey(frame)); wf = w.astype(np.float32)
    mx, my = cam._warp_maps()
    pred = np.array([corner_warp_px(i, j) for i, j in INNER], np.float32).reshape(-1, 1, 2)
    ref = cv2.cornerSubPix(wf, pred.copy(), (13, 13), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.01))
    ref = cv2.cornerSubPix(wf, ref, (7, 7), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01))
    out = []
    for (i, j), p0, p in zip(INNER, pred.reshape(-1, 2), ref.reshape(-1, 2)):
        if np.hypot(*(p - p0)) > search_px:
            continue
        u, v = int(round(p[0])), int(round(p[1])); a, b = 5, 21
        q = {(i - 1, j - 1): w[v + a:v + b, u - b:u - a], (i, j - 1): w[v + a:v + b, u + a:u + b],
             (i - 1, j): w[v - b:v - a, u - b:u - a], (i, j): w[v - b:v - a, u + a:u + b]}
        if any(x.size == 0 for x in q.values()):
            continue
        dark = [float(x.mean()) for (f, r), x in q.items() if is_dark(f, r)]
        light = [float(x.mean()) for (f, r), x in q.items() if not is_dark(f, r)]
        if max(dark) + 20 > min(light) or max(float(x.std()) for x in q.values()) > 22:
            continue                                   # a piece, a hand or a shadow at this corner
        iu = cv2.remap(mx, np.array([[p[0]]], np.float32), np.array([[p[1]]], np.float32), cv2.INTER_LINEAR)[0, 0]
        iv = cv2.remap(my, np.array([[p[0]]], np.float32), np.array([[p[1]]], np.float32), cv2.INTER_LINEAR)[0, 0]
        out.append((i, j, p.astype(float), np.array([iu, iv], float)))
    return out


def _measured_mm(warp_uv):
    s = PX_PER_SQ / SQ_MM; half = (4 + MARGIN_SQ) * SQ_MM
    return np.array([(warp_uv[0] + 0.5) / s - half, half - (warp_uv[1] + 0.5) / s])


def _residuals(cam, frames):
    """Per-corner board-plane error (mm) of the current pose, corners averaged over the frames."""
    acc = {}
    for fr in frames:
        for i, j, wuv, iuv in find_corners(cam, fr):
            acc.setdefault((i, j), []).append((wuv, iuv))
    keep = {k: v for k, v in acc.items() if len(v) * 2 >= len(frames)}
    meas = {k: _measured_mm(np.mean([x[0] for x in v], 0)) for k, v in keep.items()}
    img = {k: np.mean([x[1] for x in v], 0) for k, v in keep.items()}
    return meas, img


def _weighted_pose(cam, corner_uv, anchor_px, anchors_mm, prior_rvec, sigma_corner_px=0.7, sigma_anchor_mm=4.0, sigma_prior_deg=3.0):
    """Full camera pose: the board corners fix the board plane precisely, the table markers (spread around the board,
    placed by hand to a few mm) fix the tilt, a weak prior on the previous orientation avoids the mirrored solution.
    The board corners alone (a band of 3-5 ranks between the pieces) cannot determine the tilt."""
    import scipy.optimize as so
    oc = np.array([[*corner_mm(*k), 0.0] for k in sorted(corner_uv)]) / 1000.0
    uc = np.array([corner_uv[k] for k in sorted(corner_uv)], float)
    ids = sorted(anchor_px or {})
    oa = np.array([[anchors_mm[str(k)][0], anchors_mm[str(k)][1], 0.0] for k in ids]).reshape(-1, 3) / 1000.0
    ua = np.array([anchor_px[k] for k in ids], float).reshape(-1, 2)
    px_per_mm = cam.K[0, 0] / (np.linalg.norm(cam.T[:3, 3]) * 1000.0)
    sa = sigma_anchor_mm * px_per_mm; sr = math.radians(sigma_prior_deg)

    def res(x):
        rv, tv = x[:3], x[3:]
        pc = cv2.projectPoints(oc, rv, tv, cam.K, cam.dist)[0].reshape(-1, 2) - uc
        pa = (cv2.projectPoints(oa, rv, tv, cam.K, cam.dist)[0].reshape(-1, 2) - ua) if len(ids) else np.zeros((0, 2))
        return np.concatenate([pc.ravel() / sigma_corner_px, pa.ravel() / sa, (rv - prior_rvec) / sr])
    x0 = np.concatenate([cv2.Rodrigues(cam.T[:3, :3])[0].ravel(), cam.T[:3, 3]])
    sol = so.least_squares(res, x0, x_scale=np.array([0.01, 0.01, 0.01, 0.01, 0.01, 0.01]))
    T = np.eye(4); T[:3, :3] = cv2.Rodrigues(sol.x[:3])[0]; T[:3, 3] = sol.x[3:]
    return T


def edge_continuation(cam: BoardCamera, frame):
    """How strongly the checker pattern seems to continue beyond the board edge (0 = it stops at the edge, ~1 = it
    continues as on the board). A checkerboard repeats every two squares, so a pose shifted by whole squares fits
    the inner corners just as well; but then real squares appear outside the predicted board edge."""
    w = cam.warp(_grey(frame)).astype(np.float32); P = PX_PER_SQ; m = int(MARGIN_SQ * P)
    inside, outside = [], []
    for side in ("top", "bottom", "left", "right"):
        vin, vout = [], []
        for k in range(1, 7):                        # skip the corner squares (anchor tags sit near the corners)
            a = m + k * P + 8; b = a + P - 16
            if side == "top":
                vin.append(w[m + 8:m + P - 8, a:b].mean()); vout.append(w[6:m - 6, a:b].mean())
            elif side == "bottom":
                vin.append(w[m + 7 * P + 8:m + 8 * P - 8, a:b].mean()); vout.append(w[m + 8 * P + 6:2 * m + 8 * P - 6, a:b].mean())
            elif side == "left":
                vin.append(w[a:b, m + 8:m + P - 8].mean()); vout.append(w[a:b, 6:m - 6].mean())
            else:
                vin.append(w[a:b, m + 7 * P + 8:m + 8 * P - 8].mean()); vout.append(w[a:b, m + 8 * P + 6:2 * m + 8 * P - 6].mean())
        inside.append(np.mean(np.abs(np.diff(vin)))); outside.append(np.mean(np.abs(np.diff(vout))))
    # edge ranks / files may hold pieces: use the strongest inside alternation as the reference
    return float(max(outside) / (max(inside) + 1e-6))


def _spread_mm2(pts):
    """Area (mm^2) of the triangle with the largest area among the points (0 for collinear / fewer than 3)."""
    import itertools
    best = 0.0
    for a, b, c in itertools.combinations([np.asarray(p, float) for p in pts], 3):
        best = max(best, abs(float(np.cross(b - a, c - a))) / 2.0)
    return best


def _robust_pnp(obj, pts, K, dist):
    """(ok, rvec, tvec, median px error) of a flat grid; corners the detector put far off (2026-11-27 small board: 2 of
    49 at 23 / 39 px next to the parked arm) are dropped and the pose refitted from the rest (>= 80 %)."""
    ok, rvec, tvec = cv2.solvePnP(obj, pts, K, dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return False, None, None, 1e9
    r = np.hypot(*(cv2.projectPoints(obj, rvec, tvec, K, dist)[0].reshape(-1, 2) - pts).T)
    keep = r <= max(8.0, 3.0 * float(np.median(r)))
    if keep.sum() < len(r) and keep.sum() >= max(4, int(0.8 * len(r))):
        ok, rvec, tvec = cv2.solvePnP(obj[keep], pts[keep], K, dist, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return False, None, None, 1e9
        r = np.hypot(*(cv2.projectPoints(obj[keep], rvec, tvec, K, dist)[0].reshape(-1, 2) - pts[keep]).T)
    return True, rvec, tvec, float(np.median(r))


START_PLAIN_STD = 15.0      # grey std of a square centre below which it may be empty (top view)


def pose_from_start_position(frame, K, dist, max_reproj_px=3.0):
    """Camera pose from the START POSITION alone (no marker needed): ranks 3-6 are empty, so the 7 x 3 inner corners
    between them (rank lines 3|4, 4|5, 5|6) form a clean grid OpenCV's chessboard detector finds from any camera angle.
    Of the two ways round, the one with the white pieces on ranks 1-2 is taken (they are the lighter end).
    2026-11-27: markers and board disagreed by 2 cm after pieces were handled - the board itself is what the robots
    play on. Returns the 4x4 board->camera pose or None."""
    g = _grey(frame); c = None
    for scale, flags in ((1.0, cv2.CALIB_CB_NORMALIZE_IMAGE), (0.5, cv2.CALIB_CB_NORMALIZE_IMAGE),
                         (1.0, cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE),
                         (0.5, cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE)):
        im = g if scale == 1.0 else cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, found = cv2.findChessboardCornersSB(im, (7, 3), flags=flags)
        if ok:
            c = (found.reshape(-1, 2).astype(np.float64) + 0.5) / scale - 0.5; break
    if c is None:
        return None
    grid = c.reshape(3, 7, 2)                                 # 3 rows of 7
    K = np.asarray(K, float); dist = np.asarray(dist, float).ravel(); cands = []
    for j0, flip_r, flip_c in [(j, fr, fc) for j in (3, 2, 4) for fr in (False, True) for fc in (False, True)]:
        # normally rank lines 3|4..5|6 (the empty middle); one row either way is tried and judged by where the pieces are
        gg = grid[::-1] if flip_r else grid
        gg = gg[:, ::-1] if flip_c else gg
        obj = np.array([[*corner_mm(cc + 1, r + j0), 0.0] for r in range(3) for cc in range(7)]) / 1000.0
        pts = np.ascontiguousarray(gg.reshape(-1, 2))
        ok, rvec, tvec, err = _robust_pnp(obj, pts, K, dist)
        if not ok:
            continue
        R = cv2.Rodrigues(rvec)[0]
        if err > max_reproj_px or tvec.ravel()[2] <= 0 or R[2, 2] >= 0:
            continue
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = tvec.ravel()
        cam = BoardCamera(K, dist, T, (g.shape[1], g.shape[0]), (g.shape[1], g.shape[0]))
        w = cam.warp(g).astype(float); P, m = PX_PER_SQ, int(MARGIN_SQ * PX_PER_SQ)

        def crop(f, r):
            return w[m + (7 - r) * P + P // 4:m + (8 - r) * P - P // 4, m + f * P + P // 4:m + (f + 1) * P - P // 4]

        dark = [float(np.median(crop(f, r))) for f in range(8) for r in range(2, 6) if is_dark(f, r)]
        light = [float(np.median(crop(f, r))) for f in range(8) for r in range(2, 6) if not is_dark(f, r)]
        if np.median(dark) > np.median(light):          # the empty middle must have a1-parity colours
            continue
        thr = (np.median(dark) + np.median(light)) / 2.0

        def plain(r):
            """Share of squares on rank index r that look empty: one even colour, the colour of the square (a black
            piece is as even as a dark square - on a light square its colour gives it away)."""
            return float(np.mean([np.std(crop(f, r)) < START_PLAIN_STD and (np.median(crop(f, r)) < thr) == is_dark(f, r)
                                  for f in range(8)]))
        white_end = float(np.mean(w[m + 6 * P:m + 8 * P, m:m + 8 * P]) - np.mean(w[m:m + 2 * P, m:m + 8 * P]))
        if white_end <= 0:                              # ranks 1-2 (white pieces) lighter than ranks 7-8
            continue
        middle = np.mean([plain(r) for r in range(2, 6)])
        score = middle - (plain(1) + plain(6)) / 2.0     # ranks 3-6 empty, ranks 2 and 7 full of pawns
        cands.append((score, j0, T))
    if not cands:
        return None
    cands.sort(key=lambda c: -c[0]); best = cands[0]
    other = max((c[0] for c in cands if c[1] != best[1]), default=-1.0)
    if best[0] < 0.5 or best[0] - other < 0.2:          # not a start position seen clearly: no guess
        return None
    return best[2]


def pose_from_empty_board(frame, K, dist, T_prior, max_reproj_px=3.0, wh=None):
    """First estimate on the EMPTY board without any marker (set-up at a new place: board, camera and markers all
    moved): OpenCV's chessboard detector finds the 7 x 7 inner corners. The grid allows 4 turns of the board (mirror
    images are dropped: the camera must look at the printed side); the turn closest to T_prior (White still towards
    COM6) is taken. Returns the 4x4 board->camera pose, or None when the board is not found."""
    g = _grey(frame); c = None
    # 2026-11-27 new board (black frame round the squares, fold line): the plain detector found it at every scale,
    # the exhaustive one only at a third of the resolution - so plain first, then smaller images, exhaustive last
    for scale, flags in ((1.0, cv2.CALIB_CB_NORMALIZE_IMAGE), (0.5, cv2.CALIB_CB_NORMALIZE_IMAGE),
                         (1.0, cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE),      # small board 2026-11-27
                         (0.35, cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE)):
        im = g if scale == 1.0 else cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, found = cv2.findChessboardCornersSB(im, (7, 7), flags=flags)
        if ok:
            c = (found.reshape(-1, 2).astype(np.float64) + 0.5) / scale - 0.5; break
    if c is None:
        return pose_from_partial_board(frame, K, dist, T_prior, wh or (g.shape[1], g.shape[0]), max_reproj_px)
    img = c.reshape(7, 7, 2)
    K = np.asarray(K, float); dist = np.asarray(dist, float).ravel()
    obj = np.array([[corner_mm(cc + 1, r + 1)[0] / 1000.0, corner_mm(cc + 1, r + 1)[1] / 1000.0, 0.0]
                    for r in range(7) for cc in range(7)])
    cands = []
    for k in range(4):
        for mirror in (False, True):
            grid = np.rot90(img, k)
            if mirror:
                grid = grid.transpose(1, 0, 2)
            pts = np.ascontiguousarray(grid.reshape(-1, 2))
            ok, rvec, tvec, err = _robust_pnp(obj, pts, K, dist)
            if not ok:
                continue
            R = cv2.Rodrigues(rvec)[0]
            if err > max_reproj_px or tvec.ravel()[2] <= 0 or R[2, 2] >= 0:      # mirror / board seen from below
                continue
            turn = math.degrees(math.acos(np.clip((np.trace(np.asarray(T_prior)[:3, :3].T @ R) - 1) / 2, -1, 1)))
            T = np.eye(4); T[:3, :3] = R; T[:3, 3] = tvec.ravel(); cands.append((turn, T))
    if not cands:
        return None
    # a1 must be dark: of the 4 turns only 2 fit the colours (the camera may be turned any way); of those the one
    # nearest the stored pose (which end is White is checked later on the white pieces, Game.orient_by_pieces)
    cands.sort(key=lambda c: c[0])
    if wh is not None:
        for _, T in cands:
            if not colours_swapped(BoardCamera(K, dist, T, wh, wh), frame):
                return T
    return cands[0][1]


def pose_from_partial_board(frame, K, dist, T_prior, wh, max_reproj_px=3.0):
    """Empty board partly covered (2026-11-27 small board: the parked Dobot arm hides corners near rank 1): the largest
    clean sub-grid OpenCV finds (7x6 ... 5x5 inner corners) at every place it could sit on the 7x7 grid and every turn;
    kept are fits with a1 dark, and of those the one whose pattern ends at the board edge (edge_continuation), then
    the turn nearest T_prior (which end is White is checked later on the white pieces)."""
    g = _grey(frame); found_grid = None
    for shape in ((7, 6), (6, 7), (7, 5), (5, 7), (6, 6), (6, 5), (5, 6), (5, 5)):
        for scale, fl in ((1.0, 0), (0.5, 0), (1.0, cv2.CALIB_CB_EXHAUSTIVE)):
            im = g if scale == 1.0 else cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            ok, found = cv2.findChessboardCornersSB(im, shape, flags=cv2.CALIB_CB_NORMALIZE_IMAGE | fl)
            if ok:
                found_grid = ((found.reshape(-1, 2).astype(np.float64) + 0.5) / scale - 0.5).reshape(shape[1], shape[0], 2); break
        if found_grid is not None:
            break
    if found_grid is None:
        return None
    K = np.asarray(K, float); dist = np.asarray(dist, float).ravel(); cands = []
    for k in range(4):
        for mirror in (False, True):
            grid = np.rot90(found_grid, k)
            if mirror:
                grid = grid.transpose(1, 0, 2)
            nr, nc = grid.shape[:2]
            pts = np.ascontiguousarray(grid.reshape(-1, 2))
            for ro in range(7 - nr + 1):
                for co in range(7 - nc + 1):
                    obj = np.array([[corner_mm(cc + 1 + co, r + 1 + ro)[0] / 1000.0, corner_mm(cc + 1 + co, r + 1 + ro)[1] / 1000.0, 0.0]
                                    for r in range(nr) for cc in range(nc)])
                    ok, rvec, tvec, err = _robust_pnp(obj, pts, K, dist)
                    if not ok:
                        continue
                    R = cv2.Rodrigues(rvec)[0]
                    if err > max_reproj_px or tvec.ravel()[2] <= 0 or R[2, 2] >= 0:
                        continue
                    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = tvec.ravel()
                    cam = BoardCamera(K, dist, T, wh, wh)
                    if colours_swapped(cam, frame):
                        continue
                    turn = math.degrees(math.acos(np.clip((np.trace(np.asarray(T_prior)[:3, :3].T @ R) - 1) / 2, -1, 1)))
                    cands.append((round(edge_continuation(cam, g), 2), turn, T))
    if not cands:
        return None
    cands.sort(key=lambda c: (c[0], c[1]))
    return cands[0][2]


def colours_swapped(cam: BoardCamera, frame):
    """True when, at this pose, the squares that must be dark (a1, ...) are lighter than the light ones: the board
    lies turned a quarter turn (2026-11-27: the new board was put down with a dark square at White's right)."""
    w = cam.warp(_grey(frame)).astype(float); P, m = PX_PER_SQ, int(MARGIN_SQ * PX_PER_SQ); dark, light = [], []
    for f in range(8):
        for r in range(8):
            c = w[m + (7 - r) * P + P // 4:m + (8 - r) * P - P // 4, m + f * P + P // 4:m + (f + 1) * P - P // 4]
            (dark if is_dark(f, r) else light).append(float(np.median(c)))
    return float(np.median(dark)) > float(np.median(light))


def anchor_errors_mm(cam: BoardCamera, anchor_px, anchors_mm):
    """{tag: distance (mm) between where the camera sees the marker and its stored board position}."""
    return {k: round(float(np.linalg.norm(cam.ray(uv, 0.0) - np.array(anchors_mm[str(k)]))), 1)
            for k, uv in (anchor_px or {}).items() if str(k) in (anchors_mm or {})}


def register(frames, cam: BoardCamera, *, anchor_px=None, anchors_mm=None, full_pose_allowed=True, log=None,
             coarse_max_mm=COARSE_MAX_MM, markers_may_move=False):
    """Correct cam.T on the board pattern. Returns a report dict; cam.T is changed only when "ok" is True.
    anchor_px: {tag: centre pixel} of the table markers in these frames (needed only when the camera's tilt or
    height changed). coarse_max_mm: how far off the first estimate can be; a checkerboard shifted one square
    diagonally (49 mm) looks the same, so keep this small when the first estimate is good (2026-11-23: with the
    start position on the board a +-30 mm search locked onto (-30, 30))."""
    log = log or (lambda *a, **k: None)
    T0 = cam.T.copy(); rep = {"ok": False}; prior_rvec = cv2.Rodrigues(T0[:3, :3])[0].ravel()
    shift, score = coarse_shift_mm(cam, frames[0], max_mm=coarse_max_mm)
    rep["coarse_shift_mm"] = [round(float(v), 1) for v in shift]; rep["pattern_score"] = round(score, 3)
    if score < 0.35:
        rep["reason"] = f"board pattern not found (score {score:.2f})"; rep["kind"] = "no_board"; return rep
    if np.linalg.norm(shift) >= COARSE_APPLY_MM:
        cam.correct_drift(0.0, -shift)
    def board_rms():
        meas, img = _residuals(cam, frames); keys = sorted(meas)
        if not keys:
            return float("inf"), meas, img, keys
        e = np.linalg.norm(np.array([meas[k] for k in keys]) - np.array([corner_mm(*k) for k in keys]), axis=1)
        return float(np.sqrt(np.mean(e ** 2))), meas, img, keys

    # 1) in-plane: rotation + shift of the board, the stored tilt / height kept (camera stand drift)
    mode = "in-plane"
    for it in range(8):
        rms, meas, img, keys = board_rms()
        if len(keys) < MIN_CORNERS:
            cam.T = T0; cam._maps = None
            rep["reason"] = f"only {len(keys)} clean board corners visible (need {MIN_CORNERS})"; rep["kind"] = "no_board"; return rep
        th, t = rigid_fit_2d(np.array([meas[k] for k in keys]), np.array([corner_mm(*k) for k in keys]))
        if abs(th) < 1e-5 and np.linalg.norm(t) < 0.03:
            break
        cam.correct_drift(th, t)
    # 2) full camera pose, only when it is well determined: corners all over an (almost) empty board, or >= 3 table
    #    markers spread around the board (the corner band between the pieces alone cannot fix the tilt)
    rms, meas, img, keys = board_rms()
    used = {k: v for k, v in (anchor_px or {}).items() if anchors_mm and str(k) in anchors_mm}
    rows = len({k[1] for k in keys}); cols = len({k[0] for k in keys})
    spread = len(keys) >= EMPTY_BOARD_CORNERS and rows >= 6 and cols >= 6     # (nearly) empty board
    markers = len(used) >= 3 and _spread_mm2([anchors_mm[str(k)] for k in used]) > 150.0 ** 2
    if full_pose_allowed and (spread or (rms > FIT_OK_RMS_MM and markers)):
        T_in, rms_in = cam.T.copy(), rms
        for it in range(6):
            T = _weighted_pose(cam, {k: img[k] for k in keys}, used, anchors_mm, prior_rvec,
                               sigma_prior_deg=15.0 if spread else 3.0)
            moved = np.linalg.norm(T[:3, 3] - cam.T[:3, 3]) * 1000
            cam.T = T; cam._maps = None
            rms, meas, img, keys = board_rms()
            if moved < 0.05 or len(keys) < MIN_CORNERS:
                break
        if len(keys) >= MIN_CORNERS and rms < rms_in:
            mode = "full pose"
            rep["full_pose_from"] = "board corners" + (f" + {len(used)} markers" if used else "")
        else:
            cam.T = T_in; cam._maps = None
    elif rms > FIT_OK_RMS_MM:
        cam.T = T0; cam._maps = None
        rep["reason"] = (f"the camera's tilt or height changed (board fit {rms:.2f} mm after the in-plane correction): with "
                         f"pieces on the board this needs at least 3 of the table markers 40-43 in view (saw {sorted(used)}), "
                         "or run the set-up with the EMPTY board")
        rep["kind"] = "camera_changed"; return rep
    meas, img = _residuals(cam, frames); keys = sorted(meas)
    if len(keys) < MIN_CORNERS:
        cam.T = T0; cam._maps = None
        rep["reason"] = f"only {len(keys)} clean board corners after the correction"; rep["kind"] = "no_board"; return rep
    err = np.linalg.norm(np.array([meas[k] for k in keys]) - np.array([corner_mm(*k) for k in keys]), axis=1)
    rms, worst = float(np.sqrt(np.mean(err ** 2))), float(err.max())
    rows = len({k[1] for k in keys}); cols = len({k[0] for k in keys})
    rep.update(mode=mode, corners=len(keys), rows=rows, cols=cols, rms_mm=round(rms, 2), max_mm=round(worst, 2))
    # how much the pose changed where it matters: the board corners and 80 mm above them (cup height)
    e = 3.5 * SQ_MM                                     # corner square centres
    probe = np.array([[x, y, z] for x in (-e, e) for y in (-e, e) for z in (0.0, 80.0)])
    c0 = BoardCamera(cam.K, cam.dist, T0, cam.wh, (cam.wh[0], cam.wh[1])); c0.K = cam.K
    moved = [float(np.linalg.norm(c0.ray(cam.project([p])[0], p[2]) - p[:2])) for p in probe]
    rep["change_mm"] = round(max(moved), 1)
    if anchor_px:
        rep["anchor_error_mm"] = anchor_errors_mm(cam, anchor_px, anchors_mm)
    if rms > FIT_OK_RMS_MM or rows < 2 or cols < 4:
        cam.T = T0; cam._maps = None
        rep["reason"] = f"board fit not good enough (rms {rms:.2f} mm, {len(keys)} corners in {rows} rows)"; rep["kind"] = "camera_changed"; return rep
    cont = edge_continuation(cam, frames[0]); rep["edge_continuation"] = round(cont, 2)
    ae = rep.get("anchor_error_mm") or {}
    markers_confirm = bool(ae) and max(ae.values()) <= MARKER_CONFIRM_MM
    if cont > EDGE_CONTINUATION_MAX and markers_confirm:
        rep["edge_note"] = "pattern beyond the board edge (pieces beside the board), position confirmed by the markers"
    elif cont > EDGE_CONTINUATION_MAX:
        cam.T = T0; cam._maps = None
        rep["reason"] = ("the board was matched shifted by whole squares (the pattern continues beyond the found edge): "
                         "the first estimate was too far off - make the table markers 40-43 visible"); rep["kind"] = "inconsistent"; return rep
    bad = {k: v for k, v in rep.get("anchor_error_mm", {}).items() if v > ANCHOR_AGREE_MM}
    if bad and markers_may_move and spread and cont <= EDGE_CONTINUATION_MAX:
        # set-up at a new place: the empty board alone fixes the pose (corners all over it, clean edges); the markers
        # were put down anew and are measured again by the caller
        rep["markers_moved"] = sorted(bad)
    elif bad:
        cam.T = T0; cam._maps = None
        rep["reason"] = (f"table marker(s) {sorted(bad)} are {max(bad.values()):.0f} mm away from where the board says: a marker "
                         "was moved, or the board was matched shifted / turned - put the markers at their marks"); rep["kind"] = "inconsistent"; return rep
    rep["ok"] = True
    return rep
