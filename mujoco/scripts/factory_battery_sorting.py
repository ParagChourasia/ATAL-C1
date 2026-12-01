#!/usr/bin/env python3
"""
Autonomous Cluttered Battery-from-Garbage Sorting Simulation for WISERLI-ATAL-C1.1 + Robotiq 2F-85.

Simulates a realistic waste-recovery battery sorting conveyor cell:
  - 220mm wide motorized PVC conveyor carrying a cluttered, randomly oriented stream
    of original branded batteries mixed with realistic garbage debris (crushed soda cans,
    plastic bottles, cardboard scraps, foil snack wrappers, e-waste PCB, scrap metal)
  - Pose-aware 6-DOF grasping: detects whether each target battery is standing upright,
    tilted, or lying flat on its side, aligns the Robotiq 2F-85 jaws perpendicular to the
    battery's cylinder/short axis (with clutter-clearance yaw selection for upright cells),
    picks it out of the garbage stream, and sorts it into its brand/chemistry bin
  - Non-battery garbage and damaged/unknown scrap cells ride untouched down the belt and
    slide off the discharge chute into the End-of-Line Garbage / Reject tote
  - Supports --randomize and --seed to generate fresh random cluttered piles on startup
    and across continuous --loop batches

Usage:
  # Run interactive 3D MuJoCo viewer + live Overhead RGB-D & Mask HUD (vision enabled by default)
  ~/venv/bin/python mujoco/scripts/factory_battery_sorting.py

  # Randomize initial clutter pile & run continuously
  ~/venv/bin/python mujoco/scripts/factory_battery_sorting.py --randomize --loop

  # Disable camera vision (legacy physics baseline) or headless verification
  ~/venv/bin/python mujoco/scripts/factory_battery_sorting.py --no-vision
  ~/venv/bin/python mujoco/scripts/factory_battery_sorting.py --headless --snapshot-dir /tmp/clutter_sim
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
import time

import cv2
import mujoco
import mujoco.viewer
import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from overhead_battery_detector import OverheadBatteryDetector


ARM_JOINTS = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]
ARM_ACTUATORS = [f"{name}_act" for name in ARM_JOINTS]

# Elbow-up posture anchor for nullspace bias so wrist never flips elbow-down.
Q_ELBOW_UP_BIAS = np.array([0.0, 0.25, -0.55, 0.12, -0.20, 1.57], dtype=float)
KN_NULL = np.array([0.0, 6.0, 6.0, 2.0, 2.0, 1.0], dtype=float)

CONVEYOR_SPEED = 0.015      # m/s continuous smooth belt flow along +Y
CONVEYOR_ACCEL = 0.40       # m/s^2 smooth ramp
BELT_MU = 1.10              # Coulomb traction coefficient on PVC belt
CLEAT_SPACING = 0.10        # m between visual cleats
CLEAT_MIN_Y = -0.92
CLEAT_MAX_Y = 0.88

PICK_CENTER_X = 0.40
PICK_WINDOW_Y_MIN = -0.080
PICK_WINDOW_Y_MAX = 0.090
BELT_X_MIN = 0.295
BELT_X_MAX = 0.505


@dataclass(frozen=True)
class BeltItemSpec:
    body_name: str
    category: str           # "battery" or "garbage"
    brand: str
    model_name: str
    chemistry: str
    target_bin: str
    grip_cmd: float | None  # None -> pass downstream as garbage/reject
    radius_bound: float     # Footprint radius in XY when lying flat (for clutter placement)
    flat_half_h: float      # Center Z above belt when lying flat
    upright_half_h: float   # Center Z above belt when standing upright
    pregrasp_cmd: float = 110.0  # Diameter-aware pre-shape aperture for clutter clearance
    is_box_9v: bool = False
    can_stand: bool = True


ITEM_CATALOG: list[BeltItemSpec] = [
    # --- Original Branded Batteries ---
    BeltItemSpec("bat_duracell_d_1",      "battery", "DURACELL",    "Coppertop D (LR20)",     "Alkaline 1.5V", "bin_duracell",  255.0, 0.036, 0.0176, 0.0312, pregrasp_cmd=98.0),
    BeltItemSpec("bat_panasonic_18650_1", "battery", "PANASONIC",   "NCR18650B (3400mAh)",    "Li-Ion 3.6V",   "bin_panasonic", 255.0, 0.036, 0.0098, 0.0330, pregrasp_cmd=144.0),
    BeltItemSpec("bat_energizer_c_1",     "battery", "ENERGIZER",   "MAX C (LR14)",           "Alkaline 1.5V", "bin_energizer", 255.0, 0.030, 0.0136, 0.0255, pregrasp_cmd=118.0),
    BeltItemSpec("bat_samsung_21700_1",   "battery", "SAMSUNG SDI", "INR21700-50E (5000mAh)", "Li-Ion 3.6V",   "bin_samsung",   255.0, 0.038, 0.0114, 0.0355, pregrasp_cmd=134.0),
    BeltItemSpec("bat_duracell_9v_1",     "battery", "DURACELL",    "Coppertop 9V (6LR61)",   "Alkaline 9V",   "bin_duracell",  255.0, 0.030, 0.0092, 0.0247, pregrasp_cmd=122.0, is_box_9v=True),
    BeltItemSpec("bat_energizer_d_1",     "battery", "ENERGIZER",   "Industrial D (EN95)",    "Alkaline 1.5V", "bin_energizer", 255.0, 0.036, 0.0176, 0.0312, pregrasp_cmd=98.0),
    BeltItemSpec("bat_samsung_30q_1",     "battery", "SAMSUNG SDI", "INR18650-30Q (3000mAh)", "Li-Ion 3.6V",   "bin_samsung",   255.0, 0.036, 0.0098, 0.0330, pregrasp_cmd=144.0),
    BeltItemSpec("bat_scrap_1",           "battery", "UNKNOWN",     "Damaged / Unlabeled",    "SCRAP/REJECT",  "bin_reject",    None,  0.032, 0.0136, 0.0280),
    BeltItemSpec("bat_panasonic_18650_2", "battery", "PANASONIC",   "NCR18650B (3400mAh)",    "Li-Ion 3.6V",   "bin_panasonic", 255.0, 0.036, 0.0098, 0.0330, pregrasp_cmd=144.0),
    # --- Random Garbage Material ---
    BeltItemSpec("garb_can_cola_1",       "garbage", "GARBAGE",     "Crushed Soda Can (Red)",  "Aluminum",      "bin_reject",    None,  0.054, 0.0185, 0.0480, can_stand=False),
    BeltItemSpec("garb_wrapper_1",        "garbage", "GARBAGE",     "Snack Foil Wrapper",      "Plastic Film",  "bin_reject",    None,  0.044, 0.0060, 0.0060, can_stand=False),
    BeltItemSpec("garb_cardboard_1",      "garbage", "GARBAGE",     "Cardboard Scrap",         "Paperboard",    "bin_reject",    None,  0.052, 0.0045, 0.0045, can_stand=False),
    BeltItemSpec("garb_bottle_1",         "garbage", "GARBAGE",     "Crushed PET Bottle",      "PET Plastic",   "bin_reject",    None,  0.066, 0.0245, 0.0620, can_stand=False),
    BeltItemSpec("garb_pcb_1",            "garbage", "GARBAGE",     "Broken PCB Scrap",        "E-Waste",       "bin_reject",    None,  0.040, 0.0030, 0.0030, can_stand=False),
    BeltItemSpec("garb_can_blue_1",       "garbage", "GARBAGE",     "Crushed Soda Can (Blue)", "Aluminum",      "bin_reject",    None,  0.054, 0.0185, 0.0480, can_stand=False),
    BeltItemSpec("garb_wrapper_2",        "garbage", "GARBAGE",     "Foil Pouch Trash",        "Plastic Film",  "bin_reject",    None,  0.044, 0.0060, 0.0060, can_stand=False),
    BeltItemSpec("garb_cardboard_2",      "garbage", "GARBAGE",     "Torn Carton Piece",       "Paperboard",    "bin_reject",    None,  0.052, 0.0045, 0.0045, can_stand=False),
    BeltItemSpec("garb_metal_1",          "garbage", "GARBAGE",     "Scrap Metal Bracket",     "Steel Debris",  "bin_reject",    None,  0.028, 0.0085, 0.0085, can_stand=False),
    BeltItemSpec("garb_bottle_2",         "garbage", "GARBAGE",     "Crushed Water Bottle",    "PET Plastic",   "bin_reject",    None,  0.066, 0.0245, 0.0620, can_stand=False),
]

BIN_DROP_CENTERS = {
    "bin_duracell":  np.array([ 0.02,  0.39, 0.06], dtype=float),
    "bin_energizer": np.array([-0.33,  0.20, 0.06], dtype=float),
    "bin_panasonic": np.array([-0.33, -0.20, 0.06], dtype=float),
    "bin_samsung":   np.array([ 0.02, -0.39, 0.06], dtype=float),
}

BIN_SLOT_OFFSETS = [
    np.array([ 0.026,  0.022, 0.0]),
    np.array([-0.026, -0.022, 0.0]),
    np.array([-0.026,  0.022, 0.0]),
    np.array([ 0.026, -0.022, 0.0]),
]


def enable_robot_gravcomp(model: mujoco.MjModel) -> None:
    """Enable gravity compensation on all robot links/gripper while leaving belt items natural."""
    robot_prefixes = (
        "base_link", "Actuator_", "link_", "tool0", "wrist_camera",
        "base_mount", "base", "right_", "left_",
    )
    for body_id in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
        if name.startswith(robot_prefixes):
            model.body_gravcomp[body_id] = 1.0


def rot_z_quat(theta: float) -> np.ndarray:
    return np.array([math.cos(theta * 0.5), 0.0, 0.0, math.sin(theta * 0.5)], dtype=float)


def world_lay_quat(roll: float, yaw: float) -> np.ndarray:
    """Lay an object down by roll around X, then rotate around WORLD +Z by yaw."""
    q = np.zeros(4, dtype=float)
    cr, sr = math.cos(roll), math.sin(roll)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    R = Rz @ Rx
    mat = np.asarray(R.reshape(9), dtype=np.float64)
    mujoco.mju_mat2Quat(q, mat)
    return q


def wrap_angle_near(angle: float, ref: float) -> float:
    """Wrap angle (with 180-deg symmetric jaw equivalence) closest to ref."""
    candidates = []
    for base in (angle, angle + math.pi):
        diff = (base - ref + math.pi) % (2.0 * math.pi) - math.pi
        candidates.append(ref + diff)
    return min(candidates, key=lambda a: abs(a - ref))


def downward_quat_at_yaw(theta: float) -> np.ndarray:
    """Return unit quaternion pointing pinch +Z straight down (-Z_world), X_pinch along theta."""
    base_down = np.array([0.0, 1.0, 0.0, 0.0], dtype=float)
    out = np.zeros(4, dtype=float)
    mujoco.mju_mulQuat(out, rot_z_quat(theta), base_down)
    return out


class FactorySortingController:
    """PLC conveyor + cluttered pose-aware DiffIK battery-from-garbage sorting controller."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        loop_batches: bool = False,
        randomize_first: bool = False,
        seed: int = 42,
        use_vision: bool = False,
        vision_dir: str = "",
        scan_interval_s: float = 0.18,
    ):
        self.model = model
        self.data = data
        self.loop_batches = loop_batches
        self.randomize_first = randomize_first
        self.rng = np.random.default_rng(seed)
        self.use_vision = use_vision
        self.vision_scan_interval = float(scan_interval_s)
        self.vision_dir = Path(vision_dir) if vision_dir else None
        if self.vision_dir is not None:
            self.vision_dir.mkdir(parents=True, exist_ok=True)
        self.detector = (
            OverheadBatteryDetector(model, camera_name="vision_overhead", width=1280, height=720)
            if use_vision
            else None
        )

        enable_robot_gravcomp(model)

        self.arm_jnt_ids = np.array([model.joint(n).id for n in ARM_JOINTS])
        self.qpos_ids = np.array([model.jnt_qposadr[j] for j in self.arm_jnt_ids])
        self.dof_ids = np.array([model.jnt_dofadr[j] for j in self.arm_jnt_ids])
        self.arm_act_ids = np.array([model.actuator(n).id for n in ARM_ACTUATORS])
        for aid in self.arm_act_ids:
            model.actuator_gainprm[aid, 0] = 550.0
            model.actuator_biasprm[aid, 1] = -550.0
            model.actuator_biasprm[aid, 2] = -55.0

        self.jnt_lo = model.jnt_range[self.arm_jnt_ids, 0]
        self.jnt_hi = model.jnt_range[self.arm_jnt_ids, 1]
        self.gripper_act_id = model.actuator("fingers_actuator").id
        self.pinch_site_id = model.site("pinch").id
        self.mocap_target_id = model.body("target").mocapid[0]
        self.belt_geom_id = model.geom("conveyor_belt_col").id

        self.cleat_mocap_ids: list[int] = []
        for idx in range(18):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"belt_cleat_{idx:02d}")
            if bid >= 0 and model.body_mocapid[bid] >= 0:
                self.cleat_mocap_ids.append(model.body_mocapid[bid])
        self.belt_speed_curr = 0.0
        self.belt_offset = 0.0

        # Resolve all belt items (batteries + garbage debris)
        self.items: list[dict] = []
        self.batteries: list[dict] = []
        self.garbage_items: list[dict] = []
        self.geom_to_item: dict[int, dict] = {}
        for spec in ITEM_CATALOG:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, spec.body_name)
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{spec.body_name}_joint")
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{spec.body_name}_col")
            if bid < 0 or jid < 0 or gid < 0:
                raise RuntimeError(f"Missing scene entities for {spec.body_name}")
            entry = {
                "spec": spec,
                "bid": bid,
                "jid": jid,
                "gid": gid,
                "qpos_adr": int(model.jnt_qposadr[jid]),
                "dof_adr": int(model.jnt_dofadr[jid]),
                "mass": float(model.body_mass[bid]),
                "handled": False,
            }
            self.items.append(entry)
            self.geom_to_item[gid] = entry
            if spec.category == "battery":
                self.batteries.append(entry)
            else:
                self.garbage_items.append(entry)

        self._jac = np.zeros((6, model.nv))
        self._diag = 1.2e-3 * np.eye(6)
        self._eye_arm = np.eye(6)
        self._twist = np.zeros(6)
        self._site_quat = np.zeros(4)
        self._site_quat_conj = np.zeros(4)
        self._err_quat = np.zeros(4)
        self._wrench = np.zeros(6)

        self.batch_num = 0
        self.reset_batch(randomize=self.randomize_first)

    def _obb_footprint(
        self, entry: dict, pos_xy: np.ndarray | None = None, rot_mat: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        """Return (center_xy, u_axis, v_axis, half_u, half_v) for an item's true 2D footprint."""
        pos = self.data.xpos[entry["bid"]][:2] if pos_xy is None else pos_xy
        R = self.data.xmat[entry["bid"]].reshape(3, 3) if rot_mat is None else rot_mat
        gs = self.model.geom_size[entry["gid"]]
        gtype = int(self.model.geom_type[entry["gid"]])
        if gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
            z_ax = R[:, 2]
            if abs(z_ax[2]) > 0.65:
                u_vec = np.array([1.0, 0.0])
                hu, hv = float(gs[0]), float(gs[0])
            else:
                u_xy = z_ax[:2]
                u_vec = u_xy / max(1e-6, float(np.linalg.norm(u_xy)))
                hu, hv = float(gs[1]), float(gs[0])
            v_vec = np.array([-u_vec[1], u_vec[0]])
            return pos, u_vec, v_vec, hu, hv

        ext = [float(gs[0]), float(gs[1]), float(gs[2])]
        horiz = sorted(range(3), key=lambda k: abs(R[2, k]))[:2]
        u_xy = R[:2, horiz[0]]
        u_vec = u_xy / max(1e-6, float(np.linalg.norm(u_xy)))
        v_vec = np.array([-u_vec[1], u_vec[0]])
        hu = sum(ext[k] * abs(float(np.dot(R[:2, k], u_vec))) for k in range(3))
        hv = sum(ext[k] * abs(float(np.dot(R[:2, k], v_vec))) for k in range(3))
        return pos, u_vec, v_vec, hu, hv

    def _point_to_obb_dist(self, pt_xy: np.ndarray, fp: tuple[np.ndarray, np.ndarray, np.ndarray, float, float]) -> float:
        pos, u_vec, v_vec, hu, hv = fp
        delta = pt_xy - pos
        du = max(0.0, abs(float(np.dot(delta, u_vec))) - hu)
        dv = max(0.0, abs(float(np.dot(delta, v_vec))) - hv)
        return math.hypot(du, dv)

    def _obb_pair_gap(
        self,
        fp_a: tuple[np.ndarray, np.ndarray, np.ndarray, float, float],
        fp_b: tuple[np.ndarray, np.ndarray, np.ndarray, float, float],
    ) -> float:
        """Exact 2D Separating Axis Theorem gap between two oriented boxes (positive = separated)."""
        ca, ua, va, hua, hva = fp_a
        cb, ub, vb, hub, hvb = fp_b
        d = cb - ca
        max_sep = -1e9
        for axis in (ua, va, ub, vb):
            ra = hua * abs(float(np.dot(axis, ua))) + hva * abs(float(np.dot(axis, va)))
            rb = hub * abs(float(np.dot(axis, ub))) + hvb * abs(float(np.dot(axis, vb)))
            sep = abs(float(np.dot(d, axis))) - (ra + rb)
            if sep > max_sep:
                max_sep = sep
        return max_sep

    def _randomize_belt_clutter(self) -> None:
        """Scatter all 19 batteries + garbage items into a non-overlapping cluttered belt stream."""
        placed: list[tuple[tuple[np.ndarray, np.ndarray, np.ndarray, float, float], BeltItemSpec]] = []
        # Stratified longitudinal slots guarantee even coverage without bottlenecking big bottles,
        # while shuffled slot assignments + random X/yaw/upright keep every batch uniquely cluttered.
        y_anchors = np.linspace(-0.88, 0.03, len(self.items))
        slot_perm = self.rng.permutation(len(self.items))
        keyed = [
            (-entry["spec"].radius_bound + float(self.rng.uniform(-0.008, 0.008)), idx)
            for idx, entry in enumerate(self.items)
        ]
        order = [idx for _, idx in sorted(keyed)]

        for rank, idx in enumerate(order):
            entry = self.items[int(idx)]
            spec: BeltItemSpec = entry["spec"]
            y_pref = float(y_anchors[int(slot_perm[rank])])

            chosen = None
            best_fallback = None
            best_score = -1e9
            for attempt in range(400):
                yaw = float(self.rng.uniform(-math.pi, math.pi))
                if spec.category == "battery" and spec.can_stand and self.rng.random() < 0.25:
                    z = spec.upright_half_h + 0.0005
                    quat = rot_z_quat(yaw)
                elif spec.category == "battery":
                    z = spec.flat_half_h + 0.0005
                    quat = world_lay_quat(math.pi * 0.5, yaw)
                else:
                    z = spec.flat_half_h + 0.0005
                    roll = math.pi * 0.5 if spec.body_name.startswith(("garb_can_", "garb_bottle_")) else 0.0
                    quat = world_lay_quat(roll, yaw)

                rmat = np.zeros(9, dtype=np.float64)
                mujoco.mju_quat2Mat(rmat, quat)
                R = rmat.reshape(3, 3)
                _, u_vec, v_vec, hu, hv = self._obb_footprint(entry, pos_xy=np.zeros(2), rot_mat=R)
                half_x = hu * abs(float(u_vec[0])) + hv * abs(float(v_vec[0]))
                if spec.category == "battery":
                    x_min = max(0.336, 0.302 + half_x + 0.006)
                    x_max = min(0.464, 0.498 - half_x - 0.006)
                else:
                    x_min = min(0.395, 0.302 + half_x + 0.007)
                    x_max = max(0.405, 0.498 - half_x - 0.007)
                cx = float(self.rng.uniform(x_min, x_max))
                cy = float(np.clip(y_pref + self.rng.uniform(-0.09, 0.09) if attempt < 220 else self.rng.uniform(-0.89, 0.05), -0.89, 0.05))

                fp_cand = (np.array([cx, cy]), u_vec, v_vec, hu, hv)
                ok = True
                min_req_margin = 1e9
                for fp_other, pspec in placed:
                    sep = self._obb_pair_gap(fp_cand, fp_other)
                    is_bat_vs_tall = (spec.category != pspec.category) and (
                        max(spec.flat_half_h, pspec.flat_half_h) > 0.015
                    )
                    if is_bat_vs_tall:
                        req = 0.044
                    elif spec.category == "battery" and pspec.category == "battery":
                        req = 0.022
                    else:
                        req = 0.012
                    min_req_margin = min(min_req_margin, sep - req)
                    if sep < req:
                        ok = False
                        break
                if ok:
                    chosen = (cx, cy, z, quat, fp_cand)
                    break
                if min_req_margin > best_score:
                    best_score = min_req_margin
                    best_fallback = (cx, cy, z, quat, fp_cand)

            if chosen is None:
                # Deterministic grid sweep over the same oriented pose to guarantee non-overlapping fallback
                _, u_vec, v_vec, hu, hv = self._obb_footprint(entry, pos_xy=np.zeros(2), rot_mat=R)
                best_grid_score = -1e9
                for gcy in np.linspace(-0.89, 0.05, 48):
                    for gcx in np.linspace(x_min, x_max, 9):
                        fp_cand = (np.array([float(gcx), float(gcy)]), u_vec, v_vec, hu, hv)
                        min_sep = min(
                            (self._obb_pair_gap(fp_cand, fp_other) for fp_other, _ in placed),
                            default=1.0,
                        )
                        if min_sep > best_grid_score:
                            best_grid_score = min_sep
                            best_fallback = (float(gcx), float(gcy), z, quat, fp_cand)
                chosen = best_fallback

            cx, cy, z, quat, fp_cand = chosen
            placed.append((fp_cand, spec))
            adr = entry["qpos_adr"]
            self.data.qpos[adr : adr + 3] = [cx, cy, z]
            self.data.qpos[adr + 3 : adr + 7] = quat

        mujoco.mj_forward(self.model, self.data)

    def reset_batch(self, randomize: bool = False) -> None:
        key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        if key_id >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, key_id)
        else:
            mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

        if randomize:
            self._randomize_belt_clutter()

        for entry in self.items:
            entry["handled"] = False

        self.bin_counts = {k: 0 for k in BIN_DROP_CENTERS}
        self.reject_count = 0
        self.garbage_cleared = 0
        self.batch_num += 1
        self.belt_speed_curr = 0.0
        self.belt_offset = 0.0
        self.belt_travel_m = 0.0
        self.state = "WAIT_CONVEYOR"
        self.state_t0 = self.data.time
        self.active_bat: dict | None = None
        self.pick_pos = np.array([PICK_CENTER_X, 0.0, 0.026], dtype=float)
        self.pick_yaw = 0.0
        self.active_pregrasp = 110.0
        self.active_grip_ctrl = 255.0
        self.vision_last_res = None
        self.vision_next_scan_t = 0.0
        self.vision_handled_scrap_pts: list[np.ndarray] = []
        self.vision_skip_pts: list[np.ndarray] = []
        self.vision_last_pick_xy: np.ndarray | None = None
        self.vision_last_pick_belt_travel = -1.0
        self.vision_repeat_pick_count = 0
        self.vision_empty_s = 0.0
        self.vision_save_idx = 0
        self.vision_hud_seq = 0
        self.vision_hud_status = ""
        self.bin_drop_pos = BIN_DROP_CENTERS["bin_duracell"].copy()
        self.transit_start_theta = 0.0
        self.transit_end_theta = 0.0
        self.transit_start_r = 0.40
        self.transit_end_r = 0.39
        self.gripper_cmd = 0.0
        park_y = 0.145 if self.use_vision else 0.0
        self.target_pos = np.array([PICK_CENTER_X, park_y, 0.215 if self.use_vision else 0.18], dtype=float)
        self.target_quat = downward_quat_at_yaw(0.0)
        self.batch_done = False

    def close(self) -> None:
        if self.detector is not None:
            self.detector.close()
            self.detector = None

    def _item_pos(self, entry: dict) -> np.ndarray:
        return self.data.xpos[entry["bid"]].copy()

    def _score_jaw_clearance(
        self, bpos: np.ndarray, pinch_yaw: float, pre_cmd: float, min_top_z: float, entry: dict
    ) -> float:
        """Estimate true 2D OBB clearance from descended gripper pads/outer walls to nearby clutter & rails."""
        inner_span = max(0.016, (85.1 - 0.327 * pre_cmd) * 0.0005)
        outer_span = inner_span + 0.024
        jy_x, jy_y = -math.sin(pinch_yaw), math.cos(pinch_yaw)
        check_pts = (
            np.array([bpos[0] + inner_span * jy_x, bpos[1] + inner_span * jy_y]),
            np.array([bpos[0] - inner_span * jy_x, bpos[1] - inner_span * jy_y]),
            np.array([bpos[0] + outer_span * jy_x, bpos[1] + outer_span * jy_y]),
            np.array([bpos[0] - outer_span * jy_x, bpos[1] - outer_span * jy_y]),
        )
        # Also penalize jaw walls approaching the outer pick-zone curbs (X=0.289 / 0.511)
        min_clear = min(min(pt[0] - 0.289, 0.511 - pt[0]) for pt in check_pts)
        for other in self.items:
            if other is entry:
                continue
            op = self._item_pos(other)
            if op[2] < -0.05 or abs(op[1] - bpos[1]) > 0.18 or op[2] + other["spec"].flat_half_h < min_top_z:
                continue
            fp = self._obb_footprint(other)
            d = min(self._point_to_obb_dist(pt, fp) for pt in check_pts)
            min_clear = min(min_clear, d)
        return min_clear

    def _compute_battery_grasp_pose(self, entry: dict) -> tuple[np.ndarray, float, float]:
        """Compute exact grasp (x, y, z), jaw yaw, and pre-shape cmd for standing, lying, or 9V batteries."""
        spec: BeltItemSpec = entry["spec"]
        bpos = self._item_pos(entry)
        R = self.data.xmat[entry["bid"]].reshape(3, 3)
        radial_yaw = math.atan2(bpos[1], bpos[0])

        if spec.is_box_9v:
            # 9V half-sizes: X=0.01325 (26.5mm), Y=0.00875 (17.5mm), Z=0.02425 (48.5mm)
            dims = [0.01325, 0.00875, 0.02425]
            axes = [R[:, 0], R[:, 1], R[:, 2]]
            horiz = sorted(range(3), key=lambda k: abs(axes[k][2]))[:2]
            horiz_sorted = sorted(horiz, key=lambda k: dims[k])  # [narrow_idx, wide_idx]
            candidates = []
            for k in horiz_sorted:
                axis_vec = axes[k]
                jaw_close_yaw = math.atan2(axis_vec[1], axis_vec[0])
                cand_yaw = wrap_angle_near(jaw_close_yaw - math.pi * 0.5, radial_yaw)
                # Narrow face (17.5/26.5mm) -> pregrasp 122; wide 48.5mm face -> pregrasp 52 (gap ~68mm)
                cand_pre = 52.0 if dims[k] > 0.020 else float(spec.pregrasp_cmd)
                clr = self._score_jaw_clearance(bpos, cand_yaw, cand_pre, 0.012, entry)
                candidates.append((clr, cand_yaw, cand_pre))
            best_yaw, best_pre = candidates[0][1], candidates[0][2]
            if len(candidates) > 1 and candidates[0][0] < 0.008 and candidates[1][0] > candidates[0][0] + 0.006:
                best_yaw, best_pre = candidates[1][1], candidates[1][2]
            grasp_z = max(0.0180, float(bpos[2]) + 0.0085)
            return np.array([bpos[0], bpos[1], grasp_z], dtype=float), best_yaw, best_pre

        z_bat = R[:, 2]
        if abs(z_bat[2]) > 0.65:
            # Standing upright: evaluate 16 jaw orientations checking both inner pads and outer finger walls
            grasp_z = max(0.022, float(bpos[2]) + 0.002)
            best_yaw = radial_yaw
            best_score = -1e9
            for k in range(16):
                cand_yaw = radial_yaw + k * (math.pi / 16.0)
                min_clear = self._score_jaw_clearance(bpos, cand_yaw, spec.pregrasp_cmd, 0.014, entry)
                score = min_clear - 0.004 * abs(wrap_angle_near(cand_yaw, radial_yaw) - radial_yaw)
                if score > best_score:
                    best_score = score
                    best_yaw = cand_yaw
            pinch_yaw = wrap_angle_near(best_yaw, radial_yaw)
            return np.array([bpos[0], bpos[1], grasp_z], dtype=float), pinch_yaw, float(spec.pregrasp_cmd)

        # Lying flat / tilted cylinder: align X_pinch along cylinder XY axis so jaws close across it
        cyl_yaw = math.atan2(z_bat[1], z_bat[0])
        pinch_yaw = wrap_angle_near(cyl_yaw, radial_yaw)
        grasp_z = max(0.0185, float(bpos[2]) + 0.0075)
        return np.array([bpos[0], bpos[1], grasp_z], dtype=float), pinch_yaw, float(spec.pregrasp_cmd)

    def _find_pick_zone_battery(self) -> dict | None:
        """Return first unhandled battery in the active pick window (sortable first, then most downstream)."""
        best = None
        best_key = (-1, -1e9)
        for entry in self.batteries:
            if entry["handled"]:
                continue
            p = self._item_pos(entry)
            if (
                BELT_X_MIN < p[0] < BELT_X_MAX
                and -0.04 < p[2] < 0.12
                and PICK_WINDOW_Y_MIN <= p[1] <= PICK_WINDOW_Y_MAX
            ):
                key = (1 if entry["spec"].grip_cmd is not None else 0, p[1])
                if key > best_key:
                    best = entry
                    best_key = key
        return best

    def _any_unhandled_battery_on_belt(self) -> bool:
        for entry in self.batteries:
            if entry["handled"]:
                continue
            p = self._item_pos(entry)
            if BELT_X_MIN < p[0] < BELT_X_MAX and p[1] < 0.85 and p[2] > -0.05:
                return True
        return False

    def _any_waste_still_on_belt(self) -> bool:
        for entry in self.items:
            if entry["spec"].grip_cmd is None:
                p = self._item_pos(entry)
                if BELT_X_MIN < p[0] < BELT_X_MAX and p[1] < 0.90 and p[2] > -0.05:
                    return True
        return False

    def _step_conveyor(self, belt_run: bool) -> None:
        dt = self.model.opt.timestep
        target_speed = CONVEYOR_SPEED if belt_run else 0.0
        max_dv = CONVEYOR_ACCEL * dt
        dv = np.clip(target_speed - self.belt_speed_curr, -max_dv, max_dv)
        self.belt_speed_curr += float(dv)

        dy = self.belt_speed_curr * dt
        self.belt_offset = (self.belt_offset + dy) % CLEAT_SPACING
        self.belt_travel_m += dy
        if abs(dy) > 1e-8:
            for sp in self.vision_handled_scrap_pts:
                sp[1] += dy
            self.vision_handled_scrap_pts = [sp for sp in self.vision_handled_scrap_pts if sp[1] < 0.16]
            for sp in self.vision_skip_pts:
                sp[1] += dy
            self.vision_skip_pts = [sp for sp in self.vision_skip_pts if sp[1] < 0.16]
        for i, mid in enumerate(self.cleat_mocap_ids):
            y = CLEAT_MIN_Y + i * CLEAT_SPACING + self.belt_offset
            if y > CLEAT_MAX_Y:
                y -= (CLEAT_MAX_Y - CLEAT_MIN_Y + CLEAT_SPACING)
            self.data.mocap_pos[mid] = [PICK_CENTER_X, y, 0.0008]

        self.data.xfrc_applied[:, :] = 0.0

        # Accumulate normal forces across ALL contacts between conveyor_belt_col and every belt item
        belt_normals: dict[int, tuple[dict, float]] = {}
        for c_idx in range(self.data.ncon):
            con = self.data.contact[c_idx]
            g1, g2 = int(con.geom1), int(con.geom2)
            item_entry = None
            if g1 == self.belt_geom_id and g2 in self.geom_to_item:
                item_entry = self.geom_to_item[g2]
            elif g2 == self.belt_geom_id and g1 in self.geom_to_item:
                item_entry = self.geom_to_item[g1]
            if item_entry is None:
                continue

            if item_entry is self.active_bat and self.state in {"LIFT", "TRANSIT_TO_BIN"}:
                continue

            mujoco.mj_contactForce(self.model, self.data, c_idx, self._wrench)
            normal_force = max(0.0, float(abs(self._wrench[0])))
            if normal_force <= 1e-6:
                continue
            bid = item_entry["bid"]
            prev_n = belt_normals[bid][1] if bid in belt_normals else 0.0
            belt_normals[bid] = (item_entry, prev_n + normal_force)

        for bid, (item_entry, total_n) in belt_normals.items():
            v_x = float(self.data.qvel[item_entry["dof_adr"]])
            v_y = float(self.data.qvel[item_entry["dof_adr"] + 1])
            max_f = BELT_MU * total_n
            f_x = float(np.clip(38.0 * item_entry["mass"] * (0.0 - v_x), -max_f, max_f))
            f_y = float(np.clip(38.0 * item_entry["mass"] * (self.belt_speed_curr - v_y), -max_f, max_f))
            self.data.xfrc_applied[bid, 0] = f_x
            self.data.xfrc_applied[bid, 1] = f_y

    def _compute_transit_waypoint(
        self, frac: float, z_height: float, start_yaw: float, end_yaw: float
    ) -> tuple[np.ndarray, np.ndarray]:
        s = frac * frac * (3.0 - 2.0 * frac)
        theta = self.transit_start_theta + s * (self.transit_end_theta - self.transit_start_theta)
        r = self.transit_start_r + s * (self.transit_end_r - self.transit_start_r)
        yaw = start_yaw + s * (end_yaw - start_yaw)
        pos = np.array([r * math.cos(theta), r * math.sin(theta), z_height], dtype=float)
        return pos, downward_quat_at_yaw(yaw)

    def _save_vision_frame(self, res) -> None:
        if self.detector is None or self.vision_dir is None:
            return
        self.vision_save_idx += 1
        annotated, masks_vis, _ = self.detector.render_visualizations(self.data, res)
        Image.fromarray(annotated).save(self.vision_dir / f"vision_pick_{self.vision_save_idx:02d}_annotated.png")
        Image.fromarray(masks_vis).save(self.vision_dir / f"vision_pick_{self.vision_save_idx:02d}_masks.png")

    def _update_vision_wait_conveyor(self, t: float) -> bool:
        """Drive pick discovery, brand/bin routing, and grasp pose purely from OverheadBatteryDetector."""
        assert self.detector is not None
        self.gripper_cmd = 0.0
        self.target_pos = np.array([PICK_CENTER_X, 0.145, 0.215], dtype=float)
        self.target_quat = downward_quat_at_yaw(0.0)

        if self.batch_done and not self.loop_batches:
            return False

        # Wait until parked arm clears the overhead camera's view of the pick window (belt keeps moving)
        if float(self.data.site(self.pinch_site_id).xpos[1]) < 0.10:
            return True

        if self.vision_last_res is None or self.data.time >= self.vision_next_scan_t:
            self.vision_last_res = self.detector.detect(self.data)
            self.vision_next_scan_t = float(self.data.time) + self.vision_scan_interval
            res_cur = self.vision_last_res
            n_sort = sum(1 for b in res_cur.batteries if b.is_sortable)
            self.vision_hud_status = (
                f"OVERHEAD SCAN  |  Batch #{self.batch_num}  |  {n_sort} Sortable Batteries + "
                f"{len(res_cur.batteries) - n_sort} Scrap + {len(res_cur.garbage)} Debris  |  "
                f"Sorted: {sum(self.bin_counts.values())}/8"
            )
            self.vision_hud_seq += 1
            if self.vision_save_idx == 0:
                self._save_vision_frame(self.vision_last_res)

        res = self.vision_last_res
        sortable_in_win = [
            b
            for b in res.batteries
            if b.is_sortable
            and BELT_X_MIN < float(b.center_world[0]) < BELT_X_MAX
            and PICK_WINDOW_Y_MIN <= float(b.center_world[1]) <= PICK_WINDOW_Y_MAX
            and not any(
                float(np.linalg.norm(b.center_world[:2] - sp)) < 0.018
                for sp in self.vision_skip_pts
            )
        ]
        scrap_in_win = [
            b
            for b in res.batteries
            if not b.is_sortable
            and BELT_X_MIN < float(b.center_world[0]) < BELT_X_MAX
            and PICK_WINDOW_Y_MIN <= float(b.center_world[1]) <= PICK_WINDOW_Y_MAX
            and not any(
                float(np.linalg.norm(b.center_world[:2] - sp)) < 0.045
                for sp in self.vision_handled_scrap_pts
            )
        ]

        if scrap_in_win and not sortable_in_win:
            for sc in scrap_in_win:
                self.vision_handled_scrap_pts.append(sc.center_world[:2].copy())
                self.reject_count += 1
                print(
                    f"[OVHD-VISION][REJECT] #{sc.object_id} {sc.name} at "
                    f"({sc.center_world[0]:+.3f}, {sc.center_world[1]:+.3f})m -> Garbage/Reject Tote"
                )
            return True

        if sortable_in_win:
            self.vision_empty_s = 0.0
            # Fresh precision capture on the moving conveyor at trigger instant
            res = self.detector.detect(self.data)
            self.vision_last_res = res
            live_sort = [
                b
                for b in res.batteries
                if b.is_sortable
                and BELT_X_MIN < float(b.center_world[0]) < BELT_X_MAX
                and PICK_WINDOW_Y_MIN <= float(b.center_world[1]) <= PICK_WINDOW_Y_MAX
                and not any(
                    float(np.linalg.norm(b.center_world[:2] - sp)) < 0.018
                    for sp in self.vision_skip_pts
                )
            ]
            if not live_sort:
                return True
            cand = max(live_sort, key=lambda b: float(b.center_world[1]))
            if (
                self.vision_last_pick_xy is not None
                and abs(self.belt_travel_m - self.vision_last_pick_belt_travel) < 0.005
                and float(np.linalg.norm(cand.center_world[:2] - self.vision_last_pick_xy)) < 0.012
            ):
                self.vision_repeat_pick_count += 1
            else:
                self.vision_last_pick_xy = cand.center_world[:2].copy()
                self.vision_last_pick_belt_travel = float(self.belt_travel_m)
                self.vision_repeat_pick_count = 0
            if self.vision_repeat_pick_count >= 2:
                self.vision_skip_pts.append(cand.center_world[:2].copy())
                self.vision_last_pick_xy = None
                self.vision_repeat_pick_count = 0
                print(
                    f"[OVHD-VISION][SKIP]   #{cand.object_id:<2d} {cand.name:<34s} at "
                    f"({cand.center_world[0]:+.3f},{cand.center_world[1]:+.3f}) stalled — advancing belt"
                )
                return True
            self._save_vision_frame(res)
            self.active_bat = None
            self.pick_pos = cand.grasp_pos.copy()
            self.pick_yaw = float(cand.grasp_yaw_rad)
            self.active_pregrasp = float(cand.pregrasp_ctrl)
            self.active_grip_ctrl = float(cand.grip_ctrl or 255.0)
            slot_idx = self.bin_counts[cand.target_bin] % len(BIN_SLOT_OFFSETS)
            self.bin_counts[cand.target_bin] += 1
            self.bin_drop_pos = BIN_DROP_CENTERS[cand.target_bin] + BIN_SLOT_OFFSETS[slot_idx]
            print(
                f"[OVHD-VISION][SORT]   #{cand.object_id:<2d} {cand.name:<34s} | {cand.pose_mode:<10s} | "
                f"pos=({cand.center_world[0]:+.3f},{cand.center_world[1]:+.3f}) gYaw={cand.grasp_yaw_deg:+5.1f}d "
                f"w={cand.pregrasp_width_mm:.0f}mm -> {cand.target_bin.upper()}"
            )
            self.vision_hud_status = (
                f"PICKING #{cand.object_id}: {cand.name} -> {cand.target_bin.upper()}  |  "
                f"gYaw={cand.grasp_yaw_deg:+.1f}d, gap={cand.pregrasp_width_mm:.0f}mm  |  "
                f"Sorted: {sum(self.bin_counts.values())}/8"
            )
            self.vision_hud_seq += 1
            self.state = "APPROACH_ABOVE"
            self.state_t0 = self.data.time
            return True

        # Log any scrap passing alongside nothing sortable, then advance belt
        for sc in scrap_in_win:
            self.vision_handled_scrap_pts.append(sc.center_world[:2].copy())
            self.reject_count += 1
            self.vision_hud_status = (
                f"PASS TO REJECT: #{sc.object_id} {sc.name} ({sc.center_world[0]:+.3f}, {sc.center_world[1]:+.3f})m"
            )
            self.vision_hud_seq += 1
            print(
                f"[OVHD-VISION][REJECT] #{sc.object_id} {sc.name} at "
                f"({sc.center_world[0]:+.3f}, {sc.center_world[1]:+.3f})m -> Garbage/Reject Tote"
            )

        if len(res.objects) > 0:
            self.vision_empty_s = 0.0
            return True

        # Conveyor camera sees empty FOV: keep belt moving until last debris clears chute into bin_reject
        self.vision_empty_s += float(self.model.opt.timestep)
        drain_dur_s = 0.88 / max(0.01, CONVEYOR_SPEED)
        if self.vision_empty_s < drain_dur_s:
            return True
        self.batch_done = True
        self.vision_hud_status = f"BATCH #{self.batch_num} COMPLETE  |  Sorted: {sum(self.bin_counts.values())}/8, Rejected: {self.reject_count}"
        self.vision_hud_seq += 1
        if self.loop_batches and t > 2.0:
            print(f"\n[FACTORY] Batch #{self.batch_num} sorted — generating next random clutter pile...\n")
            self.reset_batch(randomize=True)
        return False

    def _update_state_machine(self) -> bool:
        t = self.data.time - self.state_t0
        dt = float(self.model.opt.timestep)
        belt_run = not (self.batch_done and not self.loop_batches)

        if self.state == "WAIT_CONVEYOR":
            if self.use_vision:
                return self._update_vision_wait_conveyor(t)
            self.gripper_cmd = 0.0
            self.target_pos = np.array([PICK_CENTER_X, 0.0, 0.18], dtype=float)
            self.target_quat = downward_quat_at_yaw(0.0)

            candidate = self._find_pick_zone_battery()
            if candidate is not None:
                spec: BeltItemSpec = candidate["spec"]
                p = self._item_pos(candidate)
                if spec.grip_cmd is None:
                    candidate["handled"] = True
                    self.reject_count += 1
                    print(
                        f"[VISION][REJECT] {spec.brand} ({spec.model_name}) at ({p[0]:+.3f}, {p[1]:+.3f})m "
                        f"-> Passing to Garbage/Reject Tote"
                    )
                else:
                    candidate["handled"] = True
                    self.active_bat = candidate
                    self.pick_pos, self.pick_yaw, self.active_pregrasp = self._compute_battery_grasp_pose(candidate)
                    self.active_grip_ctrl = float(spec.grip_cmd)
                    slot_idx = self.bin_counts[spec.target_bin] % len(BIN_SLOT_OFFSETS)
                    self.bin_counts[spec.target_bin] += 1
                    self.bin_drop_pos = BIN_DROP_CENTERS[spec.target_bin] + BIN_SLOT_OFFSETS[slot_idx]
                    R = self.data.xmat[candidate["bid"]].reshape(3, 3)
                    pose_tag = "UPRIGHT" if abs(R[2, 2]) > 0.65 else "CLUTTER/FLAT"
                    print(
                        f"[VISION][SORT]   {spec.brand:<11s} | {spec.model_name:<23s} | "
                        f"{pose_tag:<12s} -> {spec.target_bin.upper()}"
                    )
                    self.state = "APPROACH_ABOVE"
                    self.state_t0 = self.data.time
            else:
                if self._any_unhandled_battery_on_belt() or self._any_waste_still_on_belt():
                    belt_run = True
                else:
                    self.batch_done = True
                    belt_run = False
                    if self.loop_batches and t > 2.0:
                        print(f"\n[FACTORY] Batch #{self.batch_num} sorted — generating next random clutter pile...\n")
                        self.reset_batch(randomize=True)

        elif self.state == "REJECT_PASS":
            self.gripper_cmd = 0.0
            self.target_pos = np.array([PICK_CENTER_X, 0.0, 0.18], dtype=float)
            self.target_quat = downward_quat_at_yaw(0.0)
            p = self._item_pos(self.active_bat)
            if p[1] > PICK_WINDOW_Y_MAX + 0.02 or t > 1.8:
                self.state = "WAIT_CONVEYOR"
                self.state_t0 = self.data.time

        elif self.state == "APPROACH_ABOVE":
            if not self.use_vision and self.active_bat is not None:
                self.pick_pos, self.pick_yaw, self.active_pregrasp = self._compute_battery_grasp_pose(self.active_bat)
                self.active_grip_ctrl = float(self.active_bat["spec"].grip_cmd)
            else:
                self.pick_pos[1] += self.belt_speed_curr * dt
            self.target_pos = np.array([self.pick_pos[0], self.pick_pos[1], 0.135], dtype=float)
            self.target_quat = downward_quat_at_yaw(self.pick_yaw)
            self.gripper_cmd = self.active_pregrasp
            err = np.linalg.norm(self.data.site(self.pinch_site_id).xpos - self.target_pos)
            if (err < 0.012 and t > 0.25) or t > 0.70:
                self.state = "DESCEND"
                self.state_t0 = self.data.time

        elif self.state == "DESCEND":
            self.pick_pos[1] += self.belt_speed_curr * dt
            descend_dur = 0.42
            frac = min(1.0, t / descend_dur)
            s = frac * frac * (3.0 - 2.0 * frac)
            z_cmd = 0.135 + s * (self.pick_pos[2] - 0.135)
            self.target_pos = np.array([self.pick_pos[0], self.pick_pos[1], z_cmd], dtype=float)
            self.target_quat = downward_quat_at_yaw(self.pick_yaw)
            self.gripper_cmd = self.active_pregrasp
            err = np.linalg.norm(self.data.site(self.pinch_site_id).xpos - self.pick_pos)
            if (frac >= 1.0 and err < 0.008 and t > descend_dur + 0.06) or t > 0.80:
                self.state = "GRASP"
                self.state_t0 = self.data.time

        elif self.state == "GRASP":
            self.pick_pos[1] += self.belt_speed_curr * dt
            self.target_pos = self.pick_pos.copy()
            self.target_quat = downward_quat_at_yaw(self.pick_yaw)
            # Smoothly close from pregrasp aperture to full clamp over 0.32s while tracking belt
            pre_cmd = self.active_pregrasp
            full_cmd = float(self.active_grip_ctrl)
            grip_frac = min(1.0, t / 0.32)
            self.gripper_cmd = pre_cmd + grip_frac * (full_cmd - pre_cmd)
            if t > 0.55:
                self.state = "LIFT"
                self.state_t0 = self.data.time

        elif self.state == "LIFT":
            self.target_pos = np.array([self.pick_pos[0], self.pick_pos[1], 0.21], dtype=float)
            self.target_quat = downward_quat_at_yaw(self.pick_yaw)
            self.gripper_cmd = float(self.active_grip_ctrl)
            if self.data.site(self.pinch_site_id).xpos[2] > 0.175 or t > 0.70:
                self.transit_start_theta = math.atan2(self.pick_pos[1], self.pick_pos[0])
                self.transit_end_theta = math.atan2(self.bin_drop_pos[1], self.bin_drop_pos[0])
                self.transit_start_r = math.hypot(self.pick_pos[0], self.pick_pos[1])
                self.transit_end_r = math.hypot(self.bin_drop_pos[0], self.bin_drop_pos[1])
                self.state = "TRANSIT_TO_BIN"
                self.state_t0 = self.data.time

        elif self.state == "TRANSIT_TO_BIN":
            d_theta = abs(self.transit_end_theta - self.transit_start_theta)
            dur = max(1.10, d_theta / 1.45)
            frac = min(1.0, t / dur)
            self.target_pos, self.target_quat = self._compute_transit_waypoint(
                frac, z_height=0.20, start_yaw=self.pick_yaw, end_yaw=self.transit_end_theta
            )
            self.gripper_cmd = float(self.active_grip_ctrl)
            if frac >= 1.0 and t > dur + 0.08:
                self.state = "LOWER_INTO_BIN"
                self.state_t0 = self.data.time

        elif self.state == "LOWER_INTO_BIN":
            self.target_pos = self.bin_drop_pos.copy()
            self.target_quat = downward_quat_at_yaw(self.transit_end_theta)
            self.gripper_cmd = float(self.active_grip_ctrl)
            err = np.linalg.norm(self.data.site(self.pinch_site_id).xpos - self.target_pos)
            if (err < 0.018 and t > 0.30) or t > 0.70:
                self.state = "RELEASE"
                self.state_t0 = self.data.time

        elif self.state == "RELEASE":
            self.target_pos = self.bin_drop_pos.copy()
            self.target_quat = downward_quat_at_yaw(self.transit_end_theta)
            self.gripper_cmd = 0.0
            if t > 0.28:
                self.state = "RETRACT_FROM_BIN"
                self.state_t0 = self.data.time

        elif self.state == "RETRACT_FROM_BIN":
            self.target_pos = np.array([self.bin_drop_pos[0], self.bin_drop_pos[1], 0.20], dtype=float)
            self.target_quat = downward_quat_at_yaw(self.transit_end_theta)
            self.gripper_cmd = 0.0
            if self.data.site(self.pinch_site_id).xpos[2] > 0.165 or t > 0.55:
                park_y = 0.145 if self.use_vision else 0.0
                self.transit_start_theta, self.transit_end_theta = self.transit_end_theta, math.atan2(park_y, PICK_CENTER_X)
                self.transit_start_r = math.hypot(self.bin_drop_pos[0], self.bin_drop_pos[1])
                self.transit_end_r = math.hypot(PICK_CENTER_X, park_y)
                self.state = "RETURN_TO_BELT"
                self.state_t0 = self.data.time

        elif self.state == "RETURN_TO_BELT":
            d_theta = abs(self.transit_end_theta - self.transit_start_theta)
            dur = max(0.85, d_theta / 1.85)
            frac = min(1.0, t / dur)
            z_ret = 0.215 if self.use_vision else 0.19
            self.target_pos, self.target_quat = self._compute_transit_waypoint(
                frac, z_height=z_ret, start_yaw=self.transit_start_theta, end_yaw=0.0
            )
            self.gripper_cmd = 0.0
            if frac >= 1.0 and t > dur + 0.06:
                self.state = "WAIT_CONVEYOR"
                self.state_t0 = self.data.time

        return belt_run

    def _step_diffik(self) -> None:
        integration_dt = 0.10
        max_angvel = 3.2

        dx = self.target_pos - self.data.site(self.pinch_site_id).xpos
        self._twist[:3] = 1.15 * dx / integration_dt
        if self.state in {"APPROACH_ABOVE", "DESCEND", "GRASP"}:
            self._twist[1] += self.belt_speed_curr

        mujoco.mju_mat2Quat(self._site_quat, self.data.site(self.pinch_site_id).xmat)
        mujoco.mju_negQuat(self._site_quat_conj, self._site_quat)
        mujoco.mju_mulQuat(self._err_quat, self.target_quat, self._site_quat_conj)
        mujoco.mju_quat2Vel(self._twist[3:], self._err_quat, 1.0)
        self._twist[3:] *= 0.90 / integration_dt

        mujoco.mj_jacSite(self.model, self.data, self._jac[:3], self._jac[3:], self.pinch_site_id)
        J = self._jac[:, self.dof_ids]
        A_inv = np.linalg.inv(J @ J.T + self._diag)
        dq = J.T @ (A_inv @ self._twist)

        q_curr = self.data.qpos[self.qpos_ids]
        if self.state in {"WAIT_CONVEYOR", "TRANSIT_TO_BIN", "RETURN_TO_BELT", "REJECT_PASS"}:
            dq += (self._eye_arm - J.T @ (A_inv @ J)) @ (KN_NULL * (Q_ELBOW_UP_BIAS - q_curr))

        dq_max = float(np.abs(dq).max())
        if dq_max > max_angvel:
            dq *= max_angvel / dq_max

        q_des = np.clip(q_curr + dq * integration_dt, self.jnt_lo, self.jnt_hi)
        self.data.ctrl[self.arm_act_ids] = q_des
        self.data.ctrl[self.gripper_act_id] = self.gripper_cmd
        self.data.mocap_pos[self.mocap_target_id] = self.target_pos

        # Exact active gravity + Coriolis compensation for the 6 arm DOFs
        # (needed because MuJoCo skips body_gravcomp at runtime when XML compiled with ngravcomp==0).
        self.data.qfrc_applied[self.dof_ids] = self.data.qfrc_bias[self.dof_ids]

    def step(self) -> None:
        belt_run = self._update_state_machine()
        self._step_conveyor(belt_run)
        self._step_diffik()
        mujoco.mj_step(self.model, self.data)

    def print_summary(self) -> None:
        print("\n=== Cluttered Garbage-to-Battery Sorting Summary ===")
        expected_bins = {k: 0 for k in BIN_DROP_CENTERS}
        verified_bins = {k: 0 for k in BIN_DROP_CENTERS}
        scrap_in_tote = 0
        scrap_expected = 0
        for entry in self.batteries:
            tbin = entry["spec"].target_bin
            p = self._item_pos(entry)
            if tbin == "bin_reject":
                scrap_expected += 1
                if 0.20 < p[0] < 0.60 and p[1] > 0.92 and p[2] < -0.15:
                    scrap_in_tote += 1
            else:
                expected_bins[tbin] += 1
                bc = BIN_DROP_CENTERS[tbin]
                if abs(p[0] - bc[0]) < 0.145 and abs(p[1] - bc[1]) < 0.145 and -0.22 < p[2] < -0.02:
                    verified_bins[tbin] += 1

        for bid in BIN_DROP_CENTERS:
            print(f"  {bid:15s}: {verified_bins[bid]}/{expected_bins[bid]} sorted")
        garb_in_tote = sum(
            1
            for g in self.garbage_items
            if 0.20 < self._item_pos(g)[0] < 0.60 and self._item_pos(g)[1] > 0.92 and self._item_pos(g)[2] < -0.15
        )
        print(
            f"  {'bin_reject':15s}: {scrap_in_tote}/{scrap_expected} scrap battery + "
            f"{garb_in_tote}/{len(self.garbage_items)} garbage items"
        )
        print("--- Batteries ---")
        for entry in self.batteries:
            p = self._item_pos(entry)
            print(f"  - {entry['spec'].body_name:22s}: final pos=({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f})")
        print("--- Garbage Debris ---")
        for entry in self.garbage_items:
            p = self._item_pos(entry)
            print(f"  - {entry['spec'].body_name:22s}: final pos=({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cluttered Battery-from-Garbage Sorting Simulation for WISERLI-ATAL-C1.1."
    )
    parser.add_argument(
        "--randomize",
        action="store_true",
        help="Randomize initial battery and garbage clutter positions/orientations on startup.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for clutter randomization (default: 42).",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Automatically respawn fresh random cluttered batches indefinitely.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run physics simulation without launching the GUI viewer.",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=165.0,
        help="Maximum simulated seconds in --headless mode (default: 165s).",
    )
    parser.add_argument(
        "--snapshot-dir",
        type=str,
        default="",
        help="Optional directory to save mid-run and final rendered PNG snapshots.",
    )
    parser.add_argument(
        "--vision",
        action="store_true",
        help="Drive sorting purely from overhead RGB-D detection & segmentation (enabled by default).",
    )
    parser.add_argument(
        "--no-vision",
        action="store_true",
        help="Disable overhead RGB-D camera detection and use simulator pose baseline.",
    )
    parser.add_argument(
        "--no-hud",
        action="store_true",
        help="Disable live Overhead RGB-D + Segmentation Mask GUI window in interactive mode.",
    )
    parser.add_argument(
        "--vision-dir",
        type=str,
        default="",
        help="Optional directory to save live overhead RGB-D annotated & segmentation mask PNGs during --vision.",
    )
    args = parser.parse_args()

    mujoco_dir = Path(__file__).resolve().parent.parent
    xml_path = mujoco_dir / "scene_factory_battery_sorting.xml"
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    dt = 0.002
    model.opt.timestep = dt

    use_vision = not args.no_vision
    vision_dir = args.vision_dir or (args.snapshot_dir if use_vision and args.snapshot_dir else "")
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    use_live_hud = (not args.headless) and use_vision and (not args.no_hud) and has_display
    ctrl = FactorySortingController(
        model,
        data,
        loop_batches=args.loop,
        randomize_first=args.randomize,
        seed=args.seed,
        use_vision=use_vision,
        vision_dir=vision_dir,
        scan_interval_s=0.25 if use_live_hud else 0.18,
    )

    if args.headless:
        snap_dir = Path(args.snapshot_dir) if args.snapshot_dir else None
        renderer = None
        if snap_dir is not None:
            snap_dir.mkdir(parents=True, exist_ok=True)
            renderer = mujoco.Renderer(model, height=720, width=1280)

        snap_times = {1.0, 12.0, 26.0, 45.0}
        taken = set()
        max_steps = int(args.max_seconds / dt)
        for _ in range(max_steps):
            ctrl.step()
            if renderer is not None:
                for ts in snap_times:
                    if ts not in taken and data.time >= ts:
                        taken.add(ts)
                        renderer.update_scene(data, camera="factory_overview")
                        Image.fromarray(renderer.render()).save(snap_dir / f"clutter_t{int(ts):02d}s.png")
                        if ts == 1.0:
                            renderer.update_scene(data, camera="conveyor_closeup")
                            Image.fromarray(renderer.render()).save(snap_dir / "clutter_closeup_t01s.png")
            if ctrl.batch_done and not args.loop:
                for _ in range(2500):
                    ctrl._step_conveyor(True)
                    ctrl._step_diffik()
                    mujoco.mj_step(model, data)
                break

        if renderer is not None:
            renderer.update_scene(data, camera="factory_overview")
            Image.fromarray(renderer.render()).save(snap_dir / "clutter_final_overview.png")
            renderer.update_scene(data, camera="bins_view")
            Image.fromarray(renderer.render()).save(snap_dir / "clutter_final_bins.png")
            renderer.close()

        ctrl.print_summary()
        ctrl.close()
        return

    hud_win = "Overhead RGB-D Vision & Segmentation HUD"
    hud_opened = False
    last_hud_seq = -1
    steps_per_sync = 8  # ~62.5 Hz viewer + HUD pump for 500 Hz physics

    try:
        with mujoco.viewer.launch_passive(
            model=model, data=data, show_left_ui=True, show_right_ui=False
        ) as viewer:
            cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "factory_overview")
            if cam_id >= 0:
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = cam_id

            step_i = 0
            frame_t0 = time.time()
            while viewer.is_running():
                ctrl.step()
                step_i += 1
                if step_i % steps_per_sync == 0:
                    viewer.sync()
                    if use_live_hud:
                        if ctrl.vision_last_res is not None and ctrl.vision_hud_seq != last_hud_seq and ctrl.detector is not None:
                            last_hud_seq = ctrl.vision_hud_seq
                            hud_rgb = ctrl.detector.render_hud_composite(
                                ctrl.data, ctrl.vision_last_res, status_line=ctrl.vision_hud_status
                            )
                            hud_bgr = cv2.cvtColor(hud_rgb, cv2.COLOR_RGB2BGR)
                            if not hud_opened:
                                cv2.namedWindow(hud_win, cv2.WINDOW_NORMAL)
                                cv2.resizeWindow(hud_win, 1200, 473)
                                hud_opened = True
                            cv2.imshow(hud_win, hud_bgr)
                        if hud_opened:
                            key = cv2.waitKey(1) & 0xFF
                            if key in (ord("q"), ord("Q"), 27):
                                break
                            if cv2.getWindowProperty(hud_win, cv2.WND_PROP_VISIBLE) < 1:
                                use_live_hud = False
                                hud_opened = False
                                cv2.destroyWindow(hud_win)
                    sleep_dt = (steps_per_sync * dt) - (time.time() - frame_t0)
                    if sleep_dt > 0:
                        time.sleep(sleep_dt)
                    frame_t0 = time.time()
    except KeyboardInterrupt:
        pass
    finally:
        ctrl.close()
        if hud_opened:
            cv2.destroyAllWindows()
            for _ in range(5):
                cv2.waitKey(1)


if __name__ == "__main__":
    main()
