"""MuJoCo stand-in for the Dobot(s), the board and the real pieces: the game's own motion code runs against it.

The arm is kinematic: every program goes through guarded_motion.plan_program (the same joint-limit / reach / Z-floor
checks the real arm gets) and the links follow the planned joint angles. Pieces are free rigid bodies (base + square
top plate, real heights from the board's calibration file), so a cup landing off-centre pushes or tips them, a carried
piece can knock a neighbour, and a released piece drops. Suction holds a piece when the cup comes down on its top
plate (centre within SEAL_MM, height within SEAL_Z_MM) - as the real cup seals on the 25 mm plate.

Board frame = world frame (mm in code, metres in MuJoCo), board surface z = 0. A Dobot's own frame (its reported
x, y, z) maps to it by the arm's TRUE base pose (axis, yaw) - which may differ from the calibration the game believes
(that is how calibration errors are studied). Heights: piece top = flange z + Z_REF_MM at a pick (taught).

Needs `mujoco` (.runtime/sim-venv).
"""
from __future__ import annotations

import math

import chess
import numpy as np

from .dobot_adapter import DOBOT_FOREARM_MM, DOBOT_REAR_ARM_MM, DobotKinematics
from .guarded_motion import controller_frame_limits, plan_program
from .piece_vision import SQ_MM
from .robot_demo import square_xy
from .safety import SafetyFault

Z_REF_MM = 75.13            # piece top (mm above the board) = flange z (Dobot frame) + this, where the cup seals (taught)
CUP_LEN_MM = 60.0           # flange -> cup tip (servo box + cup), vertical
CUP_R_MM = 7.0              # suction cup radius
PLATE_MM = 25.0             # square top plate of the real pieces
PLATE_T_MM = 3.0
BASE_R_MM = 11.5            # round piece base
SEAL_MM = 6.0               # cup centre within this of the plate centre: the cup seals (25 mm plate, 7 mm cup)
SEAL_Z_MM = 4.0             # cup tip within this of the plate top when the pump runs
PIECE_MASS_KG = 0.015
TYPES = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop", chess.ROOK: "rook", chess.QUEEN: "queen",
         chess.KING: "king"}


def _fmt(v):
    return " ".join(f"{float(x):.6g}" for x in v)


class SimWorld:
    def __init__(self, cfg, true_pose=None, board=None, arms=("right",), slots_xy=()):
        """cfg: the board's calibration dict (piece_top_mm, square size via SQ_MM); true_pose: {side: (axis_x, axis_y,
        yaw_deg, tool_mm)} - where the base REALLY stands (default: the calibration in cfg); board: chess.Board whose
        pieces are put on their squares (default the start position)."""
        import mujoco
        self.mj = mujoco
        self.cfg = cfg; self.sides = list(arms)
        self.tops = {k: float(v) for k, v in cfg["piece_top_mm"].items() if not k.startswith("_")}
        self.true = {s: tuple(true_pose[s]) if true_pose and s in true_pose else
                     (cfg["arms"][s]["axis"][0], cfg["arms"][s]["axis"][1], cfg["arms"][s]["yaw"], cfg["arms"][s]["tool"])
                     for s in self.sides}
        board = chess.Board() if board is None else board
        self.pieces = {}                                  # body name -> (square at start, chess.Piece)
        for sq, pc in board.piece_map().items():
            self.pieces[f"p{sq}"] = (sq, pc)
        self.slots_xy = list(slots_xy)
        self.model = mujoco.MjModel.from_xml_string(self._xml())
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.kin = DobotKinematics(controller_frame_limits(0.0, 0.0))
        self.joints = {}; self.held = {s: None for s in self.sides}; self.pump = {s: False for s in self.sides}
        self.events = []; self.t_sim = 0.0; self.recorders = []

    # ---------- scene ----------
    def _xml(self):
        sq = SQ_MM / 1000.0; half = 4 * sq; border = 0.018
        g = ['<mujoco model="chess_robot_sim">',
             '<option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>',
             '<visual><global offwidth="1296" offheight="972"/><quality shadowsize="2048"/></visual>',
             '<default><geom solref="0.004 1" solimp="0.95 0.99 0.001" friction="0.6 0.02 0.002"/></default>',
             '<asset><material name="light" rgba="0.92 0.92 0.9 1"/><material name="dark" rgba="0.08 0.08 0.09 1"/>'
             '<material name="frame" rgba="0.95 0.95 0.95 1"/><material name="wpiece" rgba="0.93 0.93 0.9 1"/>'
             '<material name="bpiece" rgba="0.1 0.1 0.11 1"/><material name="arm" rgba="0.85 0.85 0.85 1"/>'
             '<material name="black" rgba="0.05 0.05 0.05 1"/><material name="table" rgba="0.62 0.6 0.56 1"/>'
             '<material name="armwhite" rgba="0.95 0.95 0.95 1" specular="0.4" shininess="0.6"/>'
             '<material name="cup" rgba="0.75 0.82 0.9 0.9"/></asset>',
             '<worldbody>',
             '<light pos="0.4 0.6 1.6" dir="-0.25 -0.35 -1" diffuse="0.75 0.75 0.75" castshadow="true"/>',
             '<light pos="-0.6 -0.2 1.2" dir="0.5 0.15 -1" diffuse="0.35 0.35 0.38" castshadow="false"/>',
             '<geom name="table" type="plane" size="1 1 0.01" pos="0 0 -0.003" material="table"/>',
             f'<geom name="board" type="box" size="{half + border} {half + border} 0.0015" pos="0 0 -0.0015" material="frame"/>']
        for s in chess.SQUARES:
            x, y = square_xy(s)
            dark = (chess.square_file(s) + chess.square_rank(s)) % 2 == 0
            g.append(f'<geom type="box" size="{sq / 2:.5f} {sq / 2:.5f} 0.0001" pos="{x / 1000:.5f} {y / 1000:.5f} 0.0001" '
                     f'material="{"dark" if dark else "light"}" contype="0" conaffinity="0"/>')
        for name, (s, pc) in self.pieces.items():
            x, y = square_xy(s); top = self.tops[TYPES[pc.piece_type]] / 1000.0; mat = "wpiece" if pc.color else "bpiece"
            hb = (top - PLATE_T_MM / 1000.0) / 2
            g.append(f'<body name="{name}" pos="{x / 1000:.5f} {y / 1000:.5f} 0"><freejoint/>'
                     f'<geom type="cylinder" size="{BASE_R_MM / 1000:.4f} {hb:.5f}" pos="0 0 {hb:.5f}" material="{mat}" mass="{PIECE_MASS_KG * 0.8}"/>'
                     f'<geom type="box" size="{PLATE_MM / 2000:.4f} {PLATE_MM / 2000:.4f} {PLATE_T_MM / 2000:.4f}" '
                     f'pos="0 0 {top - PLATE_T_MM / 2000:.5f}" material="{mat}" mass="{PIECE_MASS_KG * 0.2}"/></body>')
        for s in self.sides:
            ax, ay, yaw, tool = self.true[s]; zo = (Z_REF_MM + CUP_LEN_MM) / 1000.0
            g.append(f'<geom name="{s}_base" type="box" size="0.079 0.079 0.025" pos="{ax / 1000:.4f} {ay / 1000:.4f} 0.022" '
                     f'euler="0 0 {yaw}" material="armwhite" contype="0" conaffinity="0"/>')
            g.append(f'<geom name="{s}_turret" type="cylinder" size="0.055 {(zo - 0.047) / 2:.4f}" '
                     f'pos="{ax / 1000:.4f} {ay / 1000:.4f} {0.047 + (zo - 0.047) / 2 - 0.02:.4f}" material="arm" contype="0" conaffinity="0"/>')
            for part, geom in (("rear", f'<geom type="capsule" size="0.019" fromto="0 0 0 0 0 {DOBOT_REAR_ARM_MM / 1000}" material="armwhite"/>'),
                               ("fore", f'<geom type="capsule" size="0.016" fromto="0 0 0 {DOBOT_FOREARM_MM / 1000} 0 0" material="armwhite"/>'
                                        f'<geom type="box" size="0.012 0.022 0.012" pos="{DOBOT_FOREARM_MM / 1000} 0 0" material="black" contype="0" conaffinity="0"/>'),
                               ("tool", f'<geom type="box" size="{tool / 2000:.4f} 0.007 0.005" pos="{-tool / 2000:.4f} 0 0.023" material="black" contype="0" conaffinity="0"/>'
                                        f'<geom type="box" size="0.022 0.018 0.024" pos="0 0 0.022" material="black"/>'
                                        f'<geom type="cylinder" size="0.004 0.006" pos="0 0 -0.011" material="arm"/>'
                                        f'<geom type="cylinder" size="{CUP_R_MM / 1000} 0.0085" pos="0 0 -0.0285" material="cup"/>')):
                g.append(f'<body name="{s}_{part}" mocap="true">{geom}</body>')
        g += self.camera_xml()
        g.append('</worldbody></mujoco>')
        return "\n".join(g)

    def camera_xml(self):
        out = []
        T = np.asarray(self.cfg.get("camera_T_board") or np.eye(4), float); K = self.cfg.get("_K")
        if K is not None:
            R, t = T[:3, :3], T[:3, 3]; c = -R.T @ t; x = R.T[:, 0]; y = -R.T[:, 1]
            fovy = math.degrees(2 * math.atan(972 / 2 / (float(K[1][1]) / 2)))      # 1296x972 = half the calibration size
            out.append(f'<camera name="real" pos="{_fmt(c)}" xyaxes="{_fmt(x)} {_fmt(y)}" fovy="{fovy:.3f}"/>')
        s0 = self.sides[0]; ax, ay, yaw, _ = self.true[s0]
        a = math.radians(yaw); side_dir = np.array([-math.sin(a), math.cos(a)]); fwd = np.array([math.cos(a), math.sin(a)])
        base = np.array([ax, ay]) / 1000.0

        def cam(name, eye_xy, eye_z, tgt_xy, tgt_z, fovy):
            pos = np.array([*eye_xy, eye_z]); look = np.array([*tgt_xy, tgt_z]); zc = pos - look; zc /= np.linalg.norm(zc)
            xc = np.cross([0, 0, 1], zc); xc /= np.linalg.norm(xc); yc = np.cross(zc, xc)
            out.append(f'<camera name="{name}" pos="{_fmt(pos)}" xyaxes="{_fmt(xc)} {_fmt(yc)}" fovy="{fovy}"/>')
        centre = base + fwd * 0.20                                      # between the robot and the board centre
        cam("hero", base + fwd * 0.52 + side_dir * 0.30, 0.40, centre + fwd * 0.02, 0.05, 36)
        cam("arm", base + fwd * 0.12 + side_dir * 0.36, 0.26, base + fwd * 0.17, 0.05, 50)
        return out

    # ---------- arm kinematics in the board frame ----------
    def to_board(self, side, dobot_xyz):
        """A point of the Dobot's own frame (its reported x, y, z) in the board frame, at the TRUE base pose."""
        ax, ay, yaw, _ = self.true[side]; x, y, z = dobot_xyz; c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        return np.array([ax + c * x - s * y, ay + s * x + c * y, z + Z_REF_MM + CUP_LEN_MM])

    def cup_tip(self, side, j=None):
        """Cup tip (board frame, mm) for joint angles j (default: current)."""
        j = self.joints[side] if j is None else j
        x, y, z, _ = self.kin.fk_mm(*j); tool = self.true[side][3]; r = math.hypot(x, y)
        ext = (r + tool) / r if r > 1e-6 else 1.0
        p = self.to_board(side, (x * ext, y * ext, z)); p[2] -= CUP_LEN_MM
        return p

    def set_joints(self, side, j):
        self.joints[side] = list(j)
        j1, j2, j3 = (math.radians(v) for v in j[:3]); ax, ay, yaw, tool = self.true[side]
        a = j1 + math.radians(yaw); zo = Z_REF_MM + CUP_LEN_MM
        elbow_r, elbow_z = DOBOT_REAR_ARM_MM * math.sin(j2), DOBOT_REAR_ARM_MM * math.cos(j2)
        wrist_r, wrist_z = elbow_r + DOBOT_FOREARM_MM * math.cos(j3), elbow_z - DOBOT_FOREARM_MM * math.sin(j3)

        def world(rad, z):
            return np.array([ax + rad * math.cos(a), ay + rad * math.sin(a), z + zo]) / 1000.0

        def quat_z_then_y(yaw_rad, pitch_rad):            # rotate about z (heading), then about the local y (pitch)
            cz, sz, cy, sy = math.cos(yaw_rad / 2), math.sin(yaw_rad / 2), math.cos(pitch_rad / 2), math.sin(pitch_rad / 2)
            return np.array([cz * cy, -sz * sy, cz * sy, sz * cy])
        mid = self.model.body("{}_rear".format(side)).mocapid[0]
        self.data.mocap_pos[mid] = world(0.0, 0.0); self.data.mocap_quat[mid] = quat_z_then_y(a, j2)
        mid = self.model.body(f"{side}_fore").mocapid[0]
        self.data.mocap_pos[mid] = world(elbow_r, elbow_z); self.data.mocap_quat[mid] = quat_z_then_y(a, j3)
        mid = self.model.body(f"{side}_tool").mocapid[0]
        tip = world(wrist_r + tool, wrist_z) * 1000.0
        self.data.mocap_pos[mid] = (tip - np.array([0, 0, CUP_LEN_MM - 37.0])) / 1000.0
        self.data.mocap_quat[mid] = quat_z_then_y(a, 0.0)

    # ---------- physics ----------
    def piece_pose(self, name):
        b = self.model.body(name); return self.data.xpos[b.id] * 1000.0, self.data.xmat[b.id].reshape(3, 3)

    def piece_top(self, name):
        """Centre of the piece's top plate (board frame, mm) and how much it is tilted (deg)."""
        pos, R = self.piece_pose(name); s, pc = self.pieces[name]; top = self.tops[TYPES[pc.piece_type]]
        return pos + R @ np.array([0, 0, top]), math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2]))))

    def step(self, n=1):
        for _ in range(n):
            for s in self.sides:
                if self.pump[s] and self.held[s] is None:
                    self.try_seal(s)
                h = self.held[s]
                if h is not None:                          # held by suction: the piece follows the cup
                    name, off = h; tip = self.cup_tip(s)
                    jid = self.model.body(name).jntadr[0]; qa = self.model.jnt_qposadr[jid]; va = self.model.jnt_dofadr[jid]
                    self.data.qpos[qa:qa + 3] = (tip - off) / 1000.0; self.data.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]
                    self.data.qvel[va:va + 6] = 0.0
            self.mj.mj_step(self.model, self.data)
            self.t_sim += self.model.opt.timestep
            for rec in self.recorders:
                rec.maybe_frame(self)

    def settle(self, s=0.3):
        self.step(int(s / self.model.opt.timestep))

    def suction(self, side, on):
        """Pump on/off. While it runs the cup holds the first top plate it seals on (try_seal, every step)."""
        if on and not self.pump[side]:
            self.pump[side] = True; self.try_seal(side); return
        if not on:
            if self.held[side] is not None:
                self.events.append(("release", side, self.held[side][0]))
            elif self.pump[side]:
                self.events.append(("suction_missed", side, [round(float(v), 1) for v in self.cup_tip(side)]))
            self.pump[side] = False; self.held[side] = None

    def try_seal(self, side):
        tip = self.cup_tip(side); best = None
        for name in self.pieces:
            ptop, tilt = self.piece_top(name)
            d = float(np.hypot(*(ptop[:2] - tip[:2]))); dz = float(tip[2] - ptop[2])
            if d <= SEAL_MM and abs(dz) <= SEAL_Z_MM and tilt < 15.0 and (best is None or d < best[1]):
                best = (name, d)
        if best is None:
            return
        name = best[0]; pos, _ = self.piece_pose(name)
        self.held[side] = (name, tip - pos); self.events.append(("suction_holds", side, name, round(best[1], 2)))

    # ---------- programs (the game's motion steps) ----------
    def pose_dict(self, side):
        j = self.joints[side]; x, y, z, _ = self.kin.fk_mm(*j)
        return {"x_mm": x, "y_mm": y, "z_mm": z, "r_deg": j[0] + j[3], "j1_deg": j[0], "j2_deg": j[1], "j3_deg": j[2], "j4_deg": j[3]}

    def park(self, side, x, y, z):
        j = list(self.kin.ik_mm(x, y, z, 0.0)); self.set_joints(side, j); self.settle(0.5)

    def run(self, side, steps, z_floor=None, profile=None, speed_mm_s=250.0):
        """Plan the steps exactly as guarded_motion does (raises SafetyFault like the real arm) and play them."""
        start = self.pose_dict(side); prof = profile or {}
        plan = plan_program(start, steps, bias=(0.0, 0.0, 0.0), z_floor_mm=z_floor,
                            max_lateral_mm=float(prof.get("max_lateral_mm", 60.0)),
                            max_vertical_step_mm=float(prof.get("max_vertical_step_mm", 10.0)))
        dt = self.model.opt.timestep
        for st in plan:
            kind = st["step"]["type"]
            if kind == "suction":
                self.suction(side, bool(st["step"]["on"])); continue
            if kind == "wait":
                self.step(max(1, int(min(float(st["step"]["s"]), 2.0) / dt))); continue
            j0 = np.array(self.joints[side], float); j1 = np.array(st["expected_joints_deg"], float)
            p0 = np.array(self.kin.fk_mm(*j0)[:3]); p1 = np.array(st["expected_xyz_mm"], float)
            n = max(2, int(np.linalg.norm(p1 - p0) / (speed_mm_s * dt * 4)))
            for k in range(1, n + 1):                      # straight line in the controller frame (MOVL)
                p = p0 + (p1 - p0) * k / n
                try:
                    j = list(self.kin.ik_mm(*p, j1[0] + j1[3])); j[3] = j0[3] + (j1[3] - j0[3]) * k / n
                except SafetyFault:
                    j = list(j0 + (j1 - j0) * k / n)
                self.set_joints(side, j); self.step(4)
            self.set_joints(side, list(j1)); self.step(2)
        return {"start_pose": start}

    # ---------- what the camera would see ----------
    def board_state(self, tol_mm=8.0):
        """{square: chess.Piece} from where the pieces really stand (upright, centre within tol of a square centre),
        plus the pieces that are off the board / fallen."""
        out, off = {}, []
        for name, (s0, pc) in self.pieces.items():
            pos, R = self.piece_pose(name); tilt = math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2]))))
            sq = min(chess.SQUARES, key=lambda q: math.dist(square_xy(q), pos[:2]))
            if tilt > 20.0 or math.dist(square_xy(sq), pos[:2]) > tol_mm or abs(pos[0]) > 4 * SQ_MM or abs(pos[1]) > 4 * SQ_MM:
                off.append((name, [round(float(v), 1) for v in pos], round(tilt, 1)))
            else:
                out[sq] = pc
        return out, off

    def name_at(self, sq_xy, tol_mm=12.0):
        best = None
        for name in self.pieces:
            pos, _ = self.piece_pose(name); d = math.dist(pos[:2], sq_xy)
            if d <= tol_mm and (best is None or d < best[1]):
                best = (name, d)
        return None if best is None else best[0]


class Recorder:
    """Renders a camera of the simulation at fps (simulated time) into an MP4."""

    def __init__(self, world, path, camera="hero", fps=30, size=(1280, 720), caption=None):
        import cv2
        self.cv2 = cv2; self.path = str(path); self.cam = camera; self.dt = 1.0 / fps; self.next_t = 0.0
        self.r = world.mj.Renderer(world.model, height=size[1], width=size[0]); self.caption = caption
        self.out = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size); self.n = 0; self.text = ""

    def maybe_frame(self, world):
        if world.t_sim + 1e-9 < self.next_t:
            return
        self.next_t += self.dt
        self.r.update_scene(world.data, camera=self.cam); img = self.r.render()[:, :, ::-1].copy()
        for i, line in enumerate([t for t in (self.caption, self.text) if t]):
            self.cv2.putText(img, line, (24, 44 + 40 * i), self.cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 4, self.cv2.LINE_AA)
            self.cv2.putText(img, line, (24, 44 + 40 * i), self.cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, self.cv2.LINE_AA)
        self.out.write(img); self.n += 1

    def close(self):
        self.out.release(); self.r.close()
