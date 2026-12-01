#!/usr/bin/env python3
"""
Overhead RGB-D Object Detection, Instance Segmentation & Grasp Pose Pipeline
for WISERLI-ATAL-C1.1 Cluttered Battery-from-Garbage Sorting.

Processes calibrated RGB + Metric Depth frames from the overhead machine-vision
camera (`vision_overhead`) using OpenCV + NumPy/SciPy (without reading simulator
ground-truth object poses for detection):
  1. Deprojects camera depth into 3D world-space point clouds within the conveyor corridor.
  2. Segments individual object masks via belt-height gating + distance-transform
     watershed splitting (robust to lighting shadows, cleats, and laser lines).
  3. Extracts 3D geometry (length, width, height, planarity, aspect) and HSV/Lab color
     signatures inside each mask to identify battery brand, model, chemistry, pose mode
     (UPRIGHT / LYING_FLAT / RECT_9V), and separate all garbage debris.
  4. Computes 2D PCA orientation and the optimal collision-aware Robotiq 2F-85 grasp
     pose (X, Y, Z, yaw, pre-grasp aperture) against detected neighbor OBBs.

Usage:
  ~/venv/bin/python mujoco/scripts/overhead_battery_detector.py --out-dir /tmp/vision_out --eval
  ~/venv/bin/python mujoco/scripts/overhead_battery_detector.py --randomize --seed 123 --out-dir /tmp/vision_rand --eval
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import cv2
import mujoco
import numpy as np
from PIL import Image


BELT_X_MIN = 0.301
BELT_X_MAX = 0.499
BELT_Y_MIN = -0.960
BELT_Y_MAX = 0.115
BELT_Z_TOP = 0.000
PICK_CENTER_X = 0.400

# Display BGR/RGB palette per brand
BRAND_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "DURACELL": (245, 130, 32),      # Copper-Orange
    "ENERGIZER": (250, 204, 21),     # Bright Yellow-Gold
    "PANASONIC": (34, 197, 94),      # Emerald Green
    "SAMSUNG SDI": (56, 189, 248),   # Cyan-Blue
    "SAMSUNG_30Q": (244, 114, 182),  # Coral-Pink
    "UNKNOWN": (248, 113, 113),      # Reject Coral Red
    "GARBAGE": (148, 163, 184),      # Neutral Muted Slate
}


def wrap_angle_near(angle: float, ref: float) -> float:
    """Wrap symmetric jaw yaw (pi-periodic) closest to ref."""
    best = ref
    best_diff = 1e9
    for base in (angle, angle + math.pi, angle - math.pi):
        diff = (base - ref + math.pi) % (2.0 * math.pi) - math.pi
        if abs(diff) < best_diff:
            best_diff = abs(diff)
            best = ref + diff
    return best


def rot_z_quat(theta: float) -> np.ndarray:
    return np.array([math.cos(theta * 0.5), 0.0, 0.0, math.sin(theta * 0.5)], dtype=float)


def downward_quat_at_yaw(theta: float) -> np.ndarray:
    """Unit quaternion [w, x, y, z] pointing gripper +Z straight down with X_pinch at theta."""
    base_down = np.array([0.0, 1.0, 0.0, 0.0], dtype=float)
    out = np.zeros(4, dtype=float)
    mujoco.mju_mulQuat(out, rot_z_quat(theta), base_down)
    return out


def lying_quat_at_yaw(yaw: float) -> np.ndarray:
    """Unit quaternion [w, x, y, z] for a horizontal cylinder lying on the belt along yaw."""
    cr, sr = 0.0, 1.0  # roll = pi/2
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    q = np.zeros(4, dtype=float)
    mujoco.mju_mat2Quat(q, (Rz @ Rx).reshape(9))
    return q


def _width_to_pregrasp_ctrl(width_mm: float) -> float:
    """Map target battery width (mm) -> Robotiq 2F-85 pre-shape control (gap_mm ~= 85.1 - 0.327*ctrl)."""
    target_gap = float(np.clip(width_mm + 18.5, 36.0, 74.0))
    return float(np.clip((85.1 - target_gap) / 0.327, 35.0, 150.0))


@dataclass
class DetectedConveyorObject:
    """Complete vision-recovered metadata, mask, 3D pose, and grasp plan for one object."""

    object_id: int
    category: str              # "battery" or "garbage"
    name: str                  # Full model name, e.g. "Duracell Coppertop D (LR20)"
    brand: str                 # "DURACELL", "ENERGIZER", "PANASONIC", "SAMSUNG SDI", "UNKNOWN", "GARBAGE"
    chemistry: str             # "Alkaline 1.5V", "Alkaline 9V", "Li-Ion 3.6V", "SCRAP/REJECT", ...
    target_bin: str            # "bin_duracell", "bin_energizer", "bin_panasonic", "bin_samsung", "bin_reject"
    is_sortable: bool
    confidence: float
    pose_mode: str             # "UPRIGHT", "LYING_FLAT", "RECT_9V", "DEBRIS"
    center_world: np.ndarray   # Estimated 3D center [x, y, z] (meters)
    dimensions_mm: tuple[float, float, float]  # (length_mm, width_mm, height_mm)
    yaw_rad: float             # Major principal axis yaw in world XY [-pi, pi]
    yaw_deg: float
    pose_quat_wxyz: np.ndarray
    grasp_pos: np.ndarray      # Optimal Robotiq 2F-85 TCP pinch position [x, y, z] (meters)
    grasp_yaw_rad: float
    grasp_yaw_deg: float
    grasp_quat_wxyz: np.ndarray
    pregrasp_ctrl: float
    pregrasp_width_mm: float
    grip_ctrl: float | None
    clearance_m: float
    area_cm2: float
    area_px: int
    bbox_xyxy: tuple[int, int, int, int]
    obb_pixels: np.ndarray     # (4, 2) int32 polygon
    contour: np.ndarray        # (N, 2) int32 contour
    mask: np.ndarray           # (H, W) bool instance mask
    obb_world: tuple[np.ndarray, np.ndarray, np.ndarray, float, float]
    color_key: str = "GARBAGE"
    features: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_id": int(self.object_id),
            "category": self.category,
            "name": self.name,
            "brand": self.brand,
            "chemistry": self.chemistry,
            "target_bin": self.target_bin,
            "is_sortable": bool(self.is_sortable),
            "confidence": round(float(self.confidence), 3),
            "pose_mode": self.pose_mode,
            "center_world_m": [round(float(v), 4) for v in self.center_world],
            "dimensions_mm": [round(float(v), 1) for v in self.dimensions_mm],
            "orientation_yaw_deg": round(float(self.yaw_deg), 2),
            "pose_quat_wxyz": [round(float(v), 4) for v in self.pose_quat_wxyz],
            "grasp_pos_m": [round(float(v), 4) for v in self.grasp_pos],
            "grasp_yaw_deg": round(float(self.grasp_yaw_deg), 2),
            "grasp_quat_wxyz": [round(float(v), 4) for v in self.grasp_quat_wxyz],
            "pregrasp_ctrl": round(float(self.pregrasp_ctrl), 1),
            "pregrasp_width_mm": round(float(self.pregrasp_width_mm), 1),
            "grip_ctrl": None if self.grip_ctrl is None else round(float(self.grip_ctrl), 1),
            "clutter_clearance_mm": round(float(self.clearance_m) * 1000.0, 1),
            "mask_area_px": int(self.area_px),
            "footprint_area_cm2": round(float(self.area_cm2), 2),
            "bbox_xyxy": [int(x) for x in self.bbox_xyxy],
            "features": {k: round(float(v), 4) for k, v in self.features.items()},
        }


@dataclass
class DetectionResult:
    timestamp_s: float
    camera_name: str
    width: int
    height: int
    rgb: np.ndarray                  # (H, W, 3) uint8
    depth_m: np.ndarray              # (H, W) float32
    pts_world: np.ndarray            # (H, W, 3) float32
    belt_mask: np.ndarray            # (H, W) bool
    battery_union_mask: np.ndarray   # (H, W) bool (all detected battery masks combined)
    instance_id_map: np.ndarray      # (H, W) int32 (0 = background, k = object_id)
    objects: list[DetectedConveyorObject]

    @property
    def batteries(self) -> list[DetectedConveyorObject]:
        return [o for o in self.objects if o.category == "battery"]

    @property
    def garbage(self) -> list[DetectedConveyorObject]:
        return [o for o in self.objects if o.category == "garbage"]


def _point_to_obb_dist(
    pt_xy: np.ndarray, obb: tuple[np.ndarray, np.ndarray, np.ndarray, float, float]
) -> float:
    pos, u_vec, v_vec, hu, hv = obb
    delta = pt_xy - pos
    du = max(0.0, abs(float(np.dot(delta, u_vec))) - hu)
    dv = max(0.0, abs(float(np.dot(delta, v_vec))) - hv)
    return math.hypot(du, dv)


class OverheadBatteryDetector:
    """Real RGB-D overhead object detector, instance segmenter, and grasp pose estimator."""

    def __init__(
        self,
        model: mujoco.MjModel,
        camera_name: str = "vision_overhead",
        width: int = 1280,
        height: int = 720,
    ) -> None:
        self.model = model
        self.camera_name = camera_name
        self.cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if self.cam_id < 0:
            raise ValueError(f"Camera '{camera_name}' not found in MJCF model.")

        self.width = int(width)
        self.height = int(height)
        self.renderer = mujoco.Renderer(model, height=self.height, width=self.width)

        fovy_rad = math.radians(float(model.cam_fovy[self.cam_id]))
        self.fy = 0.5 * self.height / math.tan(0.5 * fovy_rad)
        self.fx = self.fy
        self.cx = 0.5 * self.width
        self.cy = 0.5 * self.height

        # Precompute unit camera rays per pixel: p_cam = ray * depth
        u = np.arange(self.width, dtype=np.float32)[None, :]
        v = np.arange(self.height, dtype=np.float32)[:, None]
        self._ray_x = (u - self.cx) / self.fx
        self._ray_y = -(v - self.cy) / self.fy  # OpenGL +Y points up while pixel v points down

    def close(self) -> None:
        self.renderer.close()

    def capture_rgbd(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Render RGB + metric Depth and deproject into (H, W, 3) world XYZ."""
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(data, camera=self.camera_name)
        rgb = self.renderer.render().copy()

        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(data, camera=self.camera_name)
        depth_m = self.renderer.render().astype(np.float32)
        self.renderer.disable_depth_rendering()

        # Surgically replace narrow (<=4px) airborne optical spikes (e.g. pick_sensor_beam at Y=+0.018)
        # where BOTH opposite neighbors +-4px away sit >=6mm deeper, leaving all real battery edges intact.
        ref_u = np.minimum(np.roll(depth_m, 4, axis=1), np.roll(depth_m, -4, axis=1))
        ref_v = np.minimum(np.roll(depth_m, 4, axis=0), np.roll(depth_m, -4, axis=0))
        spike_u = (ref_u - depth_m) > 0.006
        spike_v = (ref_v - depth_m) > 0.006
        spike_u[:, :4] = False
        spike_u[:, -4:] = False
        spike_v[:4, :] = False
        spike_v[-4:, :] = False
        if np.any(spike_u):
            depth_m = np.where(spike_u, ref_u, depth_m)
        if np.any(spike_v):
            depth_m = np.where(spike_v, ref_v, depth_m)

        cam_pos = data.cam_xpos[self.cam_id].astype(np.float32)
        R_cam = data.cam_xmat[self.cam_id].reshape(3, 3).astype(np.float32)

        p_cam = np.stack([self._ray_x * depth_m, self._ray_y * depth_m, -depth_m], axis=-1)
        pts_world = p_cam @ R_cam.T + cam_pos[None, None, :]
        return rgb, depth_m, pts_world

    def _segment_instances(
        self, rgb: np.ndarray, pts_world: np.ndarray
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """Segment individual objects resting on the belt using metric height + watershed."""
        xw = pts_world[:, :, 0]
        yw = pts_world[:, :, 1]
        zw = pts_world[:, :, 2]

        belt_mask = (
            (xw >= BELT_X_MIN)
            & (xw <= BELT_X_MAX)
            & (yw >= BELT_Y_MIN)
            & (yw <= BELT_Y_MAX)
            & ~((yw < -0.80) & ((xw < 0.314) | (xw > 0.486)))
        )
        # Foreground objects sit cleanly above belt slats (0.8mm) and below gripper hover (>92mm)
        fg = belt_mask & (zw >= 0.0024) & (zw <= 0.092)
        fg_u8 = (fg.astype(np.uint8)) * 255

        # Remove thin 1-2px optical artifacts (e.g. pick_sensor_beam laser line at Y=+0.018)
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg_clean = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, k_open)
        fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_CLOSE, k_close)

        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_clean, connectivity=8)
        instance_masks: list[np.ndarray] = []

        for cid in range(1, n_labels):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area < 130:
                continue
            comp_mask = (labels == cid).astype(np.uint8) * 255
            split_masks = self._split_if_touching(comp_mask, zw)
            for sm in split_masks:
                if int(np.count_nonzero(sm)) >= 130:
                    instance_masks.append(sm)

        return belt_mask, instance_masks

    def _split_if_touching(self, comp_mask: np.ndarray, zw: np.ndarray) -> list[np.ndarray]:
        """Split a connected component ONLY if distance transform reveals distinct pinched necks."""
        dist = cv2.distanceTransform(comp_mask, cv2.DIST_L2, 5)
        max_dist = float(dist.max())
        if max_dist < 6.0:
            return [comp_mask > 0]

        # Local maxima on heavily smoothed distance transform locate distinct object cores
        smooth_dist = cv2.GaussianBlur(dist, (9, 9), 2.5)
        dilated = cv2.dilate(smooth_dist, np.ones((19, 19), np.uint8))
        peaks_mask = (smooth_dist >= dilated - 1e-4) & (smooth_dist >= max(4.5, 0.30 * max_dist))
        n_peaks, peak_labels, _, centroids = cv2.connectedComponentsWithStats(
            peaks_mask.astype(np.uint8), connectivity=8
        )
        if n_peaks <= 2:
            return [comp_mask > 0]

        # Keep peaks separated by a real neck AND (for tall items) a true height valley
        valid_peaks: list[tuple[int, float, float]] = []
        for pid in range(1, n_peaks):
            cx, cy = float(centroids[pid][0]), float(centroids[pid][1])
            pk_val = float(smooth_dist[int(round(cy)), int(round(cx))])
            z_pk = float(zw[int(round(cy)), int(round(cx))])
            keep = True
            for j, (oid, ocx, ocy) in enumerate(valid_peaks):
                if math.hypot(cx - ocx, cy - ocy) < 22.0:
                    keep = False
                    break
                # Sample minimum distance-transform & height values along segment connecting the two peaks
                ts = np.linspace(0.15, 0.85, 13)
                sx = np.clip(np.round(cx + ts * (ocx - cx)).astype(int), 0, comp_mask.shape[1] - 1)
                sy = np.clip(np.round(cy + ts * (ocy - cy)).astype(int), 0, comp_mask.shape[0] - 1)
                ridge_min = float(smooth_dist[sy, sx].min())
                other_val = float(smooth_dist[int(round(ocy)), int(round(ocx))])
                z_other = float(zw[int(round(ocy)), int(round(ocx))])
                z_ridge_min = float(zw[sy, sx].min())
                # Never split a single upright battery/PET bottle from its continuous body unless
                # a tall upright cap (>=48mm) meets a lower lying cell (<=29mm) across a pinched neck.
                tall_meets_lying_neck = (
                    max(z_pk, z_other) >= 0.048
                    and min(z_pk, z_other) <= 0.029
                    and ridge_min <= 0.50 * min(pk_val, other_val)
                )
                if (
                    not tall_meets_lying_neck
                    and max(z_pk, z_other) >= 0.030
                    and z_ridge_min >= max(0.014, 0.48 * min(z_pk, z_other))
                ):
                    keep = False
                    break
                # Tall/medium battery touching flat trash (PCB/cardboard/wrapper) separates by height step
                height_step_split = (max(z_pk, z_other) >= 0.0165) and (min(z_pk, z_other) <= 0.012)
                if not height_step_split and ridge_min > 0.62 * min(pk_val, other_val):
                    keep = False
                    break
            if keep:
                valid_peaks.append((pid, cx, cy))

        if len(valid_peaks) <= 1:
            return [comp_mask > 0]

        # Seed-isolated core extraction + exact Euclidean distance transform assignment
        # so touching objects always split at their narrowest neck or height cliff with zero race bias.
        ys_nz, xs_nz = np.nonzero(comp_mask)
        y0, y1 = int(ys_nz.min()), int(ys_nz.max()) + 1
        x0, x1 = int(xs_nz.min()), int(xs_nz.max()) + 1
        sub_mask = comp_mask[y0:y1, x0:x1] > 0
        sub_dist = smooth_dist[y0:y1, x0:x1]
        sub_zw = zw[y0:y1, x0:x1]
        h_c, w_c = sub_mask.shape

        seeds: list[tuple[int, int, float, float]] = []
        for _, pcx, pcy in valid_peaks:
            px_i = int(np.clip(round(pcx) - x0, 0, w_c - 1))
            py_i = int(np.clip(round(pcy) - y0, 0, h_c - 1))
            seeds.append((px_i, py_i, float(sub_dist[py_i, px_i]), float(sub_zw[py_i, px_i])))

        has_cliff = (max(s[3] for s in seeds) >= 0.0165) and (min(s[3] for s in seeds) <= 0.012)
        dist_stack = np.full((len(seeds), h_c, w_c), 1e9, dtype=np.float32)

        for k, (px_i, py_i, pk_r, pk_z) in enumerate(seeds):
            core_k = None
            if has_cliff:
                dom_z = sub_mask & (sub_zw <= 0.0130 if pk_z <= 0.012 else sub_zw >= 0.0150)
                _, z_lbl = cv2.connectedComponents(dom_z.astype(np.uint8), connectivity=8)
                zc = int(z_lbl[py_i, px_i])
                if zc > 0 and not any(
                    j != k and int(z_lbl[sjy, sjx]) == zc
                    for j, (sjx, sjy, _, _) in enumerate(seeds)
                ):
                    core_k = z_lbl == zc

            if core_k is None:
                for frac in (0.42, 0.54, 0.66, 0.78, 0.88):
                    dom = sub_mask & (sub_dist >= frac * pk_r)
                    if not dom[py_i, px_i]:
                        continue
                    _, cc_lbl = cv2.connectedComponents(dom.astype(np.uint8), connectivity=8)
                    cid_seed = int(cc_lbl[py_i, px_i])
                    if cid_seed > 0 and not any(
                        j != k and int(cc_lbl[sjy, sjx]) == cid_seed
                        for j, (sjx, sjy, _, _) in enumerate(seeds)
                    ):
                        core_k = cc_lbl == cid_seed
                        break

            if core_k is None or not np.any(core_k):
                core_k = np.zeros(sub_mask.shape, dtype=bool)
                core_k[py_i, px_i] = True

            dist_k = cv2.distanceTransform((~core_k).astype(np.uint8), cv2.DIST_L2, 3)
            if has_cliff:
                if pk_z >= 0.0165:
                    dist_k = np.where(sub_zw <= 0.0125, dist_k + 40.0, dist_k)
                else:
                    dist_k = np.where(sub_zw >= 0.0155, dist_k + 40.0, dist_k)
            dist_stack[k] = dist_k

        owner = np.argmin(dist_stack, axis=0)
        out: list[np.ndarray] = []
        for k in range(len(seeds)):
            sub = np.zeros(comp_mask.shape, dtype=bool)
            sub[y0:y1, x0:x1] = sub_mask & (owner == k)
            out.append(sub)
        return out

    def _extract_visual_features(
        self,
        mask: np.ndarray,
        rgb: np.ndarray,
        hsv: np.ndarray,
        pts_world: np.ndarray,
    ) -> dict[str, Any]:
        """Compute pure-vision 3D geometric + color descriptors inside a segmented mask."""
        pts = pts_world[mask]
        z_vals = pts[:, 2]
        z_97 = float(np.percentile(z_vals, 97))
        z_50 = float(np.percentile(z_vals, 50))
        height_m = max(0.002, z_97)

        # Select top ridge / top cap points to suppress perspective side-skirt bias on tall cells
        if height_m >= 0.042:
            core_sel = z_vals >= max(0.008, z_97 - 0.010)
        elif height_m >= 0.014:
            core_sel = z_vals >= 0.62 * z_97
        else:
            core_sel = z_vals >= 0.35 * z_97

        core_pts = pts[core_sel] if int(np.count_nonzero(core_sel)) >= 25 else pts
        xy_all = pts[:, :2].astype(np.float32)
        xy_core = core_pts[:, :2].astype(np.float32)

        # 2D PCA on core XY points gives clean barrel / block axis yaw
        centered = xy_core - xy_core.mean(axis=0, keepdims=True)
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        major_vec = eigvecs[:, int(np.argmax(eigvals))]
        yaw_rad = math.atan2(float(major_vec[1]), float(major_vec[0]))
        u_vec = np.array([math.cos(yaw_rad), math.sin(yaw_rad)], dtype=float)
        v_vec = np.array([-u_vec[1], u_vec[0]], dtype=float)

        # Robust quantile extents along PCA axes suppress stray border pixels while full OBB preserves area
        # For lying cylinders/boxes (14..42mm tall), slice at 56% height to strip side-wall parallax;
        # for tall upright bodies (>=42mm), slice above 14mm so neighboring flat trash cannot widen bounds.
        if 0.014 <= height_m < 0.042:
            ridge_sel = z_vals >= 0.56 * z_97
            xy_dim = pts[ridge_sel, :2].astype(np.float32) if int(np.count_nonzero(ridge_sel)) >= 25 else xy_all
        elif height_m >= 0.042:
            tall_sel = z_vals >= max(0.014, 0.25 * z_97)
            xy_dim = pts[tall_sel, :2].astype(np.float32) if int(np.count_nonzero(tall_sel)) >= 25 else xy_all
        else:
            xy_dim = xy_all
        proj_du = xy_dim @ u_vec.astype(np.float32)
        proj_dv = xy_dim @ v_vec.astype(np.float32)
        lu_mm = float(np.percentile(proj_du, 98.5) - np.percentile(proj_du, 1.5)) * 1000.0
        wv_mm = float(np.percentile(proj_dv, 98.5) - np.percentile(proj_dv, 1.5)) * 1000.0
        mm_pts = (xy_all * 1000.0).reshape(-1, 1, 2)
        rect_all = cv2.minAreaRect(mm_pts)
        full_l_mm = max(float(rect_all[1][0]), float(rect_all[1][1]))
        full_w_mm = min(float(rect_all[1][0]), float(rect_all[1][1]))
        length_mm = max(lu_mm, wv_mm)
        width_mm = min(lu_mm, wv_mm)

        # Use core centroid so tall upright batteries don't shift radially due to side wall parallax
        center_xy = np.median(xy_core, axis=0)
        aspect = length_mm / max(1.0, width_mm)

        # Pixel-space OBB & contour for visualization
        ys, xs = np.nonzero(mask)
        px_pts = np.stack([xs, ys], axis=1).astype(np.float32).reshape(-1, 1, 2)
        px_rect = cv2.minAreaRect(px_pts)
        obb_px = np.int32(np.round(cv2.boxPoints(px_rect)))
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea).reshape(-1, 2) if contours else obb_px
        bbox_xyxy = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))

        # Estimate true world-metric half extents
        proj_u = np.abs(xy_all @ u_vec)
        proj_v = np.abs(xy_all @ v_vec)
        hu_m = 0.5 * float(np.percentile(proj_u, 98) - np.percentile(proj_u, 2))
        hv_m = 0.5 * float(np.percentile(proj_v, 98) - np.percentile(proj_v, 2))
        area_cm2 = float(cv2.contourArea((xy_all * 100.0).reshape(-1, 1, 2))) if len(xy_all) >= 3 else 0.0
        if area_cm2 <= 0.1:
            area_cm2 = (length_mm * width_mm) / 100.0
        fill_ratio = (length_mm * width_mm / 100.0)
        rectangularity = min(1.2, area_cm2 / max(0.5, fill_ratio))

        # Top surface flatness distinguishes 9V prism vs round cylinder
        top_band = z_vals[z_vals >= 0.78 * z_97]
        top_std_mm = float(np.std(top_band) * 1000.0) if len(top_band) > 10 else 0.0

        # HSV color distribution inside full mask (OpenCV H in [0..179], S,V in [0..255])
        mhsv = hsv[mask]
        H = mhsv[:, 0]
        S = mhsv[:, 1]
        V = mhsv[:, 2]
        n = max(1, len(H))

        f_copper = float(np.count_nonzero((H >= 6) & (H <= 21) & (S >= 95) & (V >= 70))) / n
        f_yellow = float(np.count_nonzero((H >= 20) & (H <= 35) & (S >= 100) & (V >= 90))) / n
        f_green_pan = float(np.count_nonzero((H >= 40) & (H <= 84) & (S >= 45) & (V >= 45))) / n
        f_cyan_sam = float(np.count_nonzero((H >= 90) & (H <= 110) & (S >= 65) & (V >= 75))) / n
        f_blue_can = float(np.count_nonzero((H >= 102) & (H <= 128) & (S >= 110) & (V >= 55))) / n
        f_pink_30q = float(np.count_nonzero((H >= 150) & (H <= 179) & (S >= 45) & (V >= 50))) / n
        f_red_can = float(np.count_nonzero(((H <= 8) | (H >= 170)) & (S >= 135) & (V >= 85))) / n
        f_tan_card = float(np.count_nonzero((H >= 11) & (H <= 26) & (S >= 45) & (S <= 165) & (V >= 110))) / n
        f_black = float(np.count_nonzero((V <= 65))) / n
        f_silver = float(np.count_nonzero((S <= 42) & (V >= 155))) / n

        return {
            "center_xy": center_xy,
            "length_mm": length_mm,
            "width_mm": width_mm,
            "full_length_mm": full_l_mm,
            "full_width_mm": full_w_mm,
            "height_mm": height_m * 1000.0,
            "z_50_mm": z_50 * 1000.0,
            "aspect": aspect,
            "yaw_rad": yaw_rad,
            "u_vec": u_vec,
            "v_vec": v_vec,
            "hu_m": max(0.008, hu_m),
            "hv_m": max(0.008, hv_m),
            "area_cm2": (length_mm * width_mm) / 100.0,
            "rectangularity": rectangularity,
            "top_std_mm": top_std_mm,
            "area_px": int(np.count_nonzero(mask)),
            "bbox_xyxy": bbox_xyxy,
            "obb_px": obb_px,
            "contour": contour,
            "hsv_fracs": {
                "copper": f_copper,
                "yellow": f_yellow,
                "green": f_green_pan,
                "cyan": f_cyan_sam,
                "blue_can": f_blue_can,
                "pink": f_pink_30q,
                "red_can": f_red_can,
                "tan": f_tan_card,
                "black": f_black,
                "silver": f_silver,
            },
        }

    def _classify_instance(self, feat: dict[str, Any]) -> tuple[dict[str, Any], float]:
        """Identify battery brand/model/chemistry or garbage class from pure vision descriptors."""
        L = feat["length_mm"]
        W = feat["width_mm"]
        H = feat["height_mm"]
        asp = feat["aspect"]
        c = feat["hsv_fracs"]

        # ------------------------------------------------------------------
        # 1. UPRIGHT BATTERIES (height >= 43 mm, compact cross-section W <= 40.5 mm or >51 mm tall)
        # ------------------------------------------------------------------
        if (H >= 43.0 and W <= 40.5 and L <= 85.0) or (H >= 51.0 and feat["area_px"] < 4200):
            # 9V upright has rectangular footprint or brass terminal studs + black top
            if (W <= 23.0 and L >= 24.5 and H <= 54.0) or (c["copper"] >= 0.03 and H <= 53.0):
                return (
                    dict(
                        category="battery",
                        name="Duracell Coppertop 9V (6LR61)",
                        brand="DURACELL",
                        chemistry="Alkaline 9V",
                        target_bin="bin_duracell",
                        is_sortable=True,
                        pose_mode="UPRIGHT",
                        grip_ctrl=255.0,
                        color_key="DURACELL",
                    ),
                    0.91,
                )
            if H >= 66.5 or (H >= 58.0 and (c["cyan"] + c["blue_can"]) >= 0.25 and c["yellow"] < 0.04 and W <= 26.0):
                return (
                    dict(
                        category="battery",
                        name="Samsung SDI INR21700-50E (5000mAh)",
                        brand="SAMSUNG SDI",
                        chemistry="Li-Ion 3.6V",
                        target_bin="bin_samsung",
                        is_sortable=True,
                        pose_mode="UPRIGHT",
                        grip_ctrl=255.0,
                        color_key="SAMSUNG SDI",
                    ),
                    0.93,
                )
            if H >= 58.5 and (W <= 26.5 or c["green"] >= 0.08 or c["pink"] >= 0.08):
                if c["pink"] > c["green"] + 0.0005:
                    return (
                        dict(
                            category="battery",
                            name="Samsung SDI INR18650-30Q (3000mAh)",
                            brand="SAMSUNG SDI",
                            chemistry="Li-Ion 3.6V",
                            target_bin="bin_samsung",
                            is_sortable=True,
                            pose_mode="UPRIGHT",
                            grip_ctrl=255.0,
                            color_key="SAMSUNG_30Q",
                        ),
                        0.93,
                    )
                return (
                    dict(
                        category="battery",
                        name="Panasonic NCR18650B (3400mAh)",
                        brand="PANASONIC",
                        chemistry="Li-Ion 3.6V",
                        target_bin="bin_panasonic",
                        is_sortable=True,
                        pose_mode="UPRIGHT",
                        grip_ctrl=255.0,
                        color_key="PANASONIC",
                    ),
                    0.92,
                )
            if 53.0 <= H <= 58.0 and W <= 28.0:
                return (
                    dict(
                        category="battery",
                        name="Unknown Damaged / Scrap Cell",
                        brand="UNKNOWN",
                        chemistry="SCRAP/REJECT",
                        target_bin="bin_reject",
                        is_sortable=False,
                        pose_mode="UPRIGHT",
                        grip_ctrl=None,
                        color_key="UNKNOWN",
                    ),
                    0.88,
                )
            if W >= 29.0 and H >= 54.0:
                if c["copper"] > c["yellow"] and c["copper"] >= 0.04:
                    return (
                        dict(
                            category="battery",
                            name="Duracell Coppertop D (LR20)",
                            brand="DURACELL",
                            chemistry="Alkaline 1.5V",
                            target_bin="bin_duracell",
                            is_sortable=True,
                            pose_mode="UPRIGHT",
                            grip_ctrl=255.0,
                            color_key="DURACELL",
                        ),
                        0.94,
                    )
                return (
                    dict(
                        category="battery",
                        name="Energizer Industrial D (EN95)",
                        brand="ENERGIZER",
                        chemistry="Alkaline 1.5V",
                        target_bin="bin_energizer",
                        is_sortable=True,
                        pose_mode="UPRIGHT",
                        grip_ctrl=255.0,
                        color_key="ENERGIZER",
                    ),
                    0.91,
                )
            # Medium upright (~26 mm diameter): Energizer C vs Scrap (guard against cropped tall debris)
            if 44.0 <= H <= 53.2 and W <= 30.0 and feat["area_px"] <= 2300 and c["copper"] < 0.07:
                return (
                    dict(
                        category="battery",
                        name="Energizer MAX C (LR14)",
                        brand="ENERGIZER",
                        chemistry="Alkaline 1.5V",
                        target_bin="bin_energizer",
                        is_sortable=True,
                        pose_mode="UPRIGHT",
                        grip_ctrl=255.0,
                        color_key="ENERGIZER",
                    ),
                    0.90,
                )
            return (
                dict(
                    category="battery",
                    name="Unknown Damaged / Scrap Cell",
                    brand="UNKNOWN",
                    chemistry="SCRAP/REJECT",
                    target_bin="bin_reject",
                    is_sortable=False,
                    pose_mode="UPRIGHT",
                    grip_ctrl=None,
                    color_key="UNKNOWN",
                ),
                0.86,
            )

        # ------------------------------------------------------------------
        # 2. OBVIOUS GARBAGE DEBRIS (large footprint, ultra-flat, or multi-color trash)
        # ------------------------------------------------------------------
        if H <= 8.5:
            if c["green"] >= 0.18 and W >= 34.0:
                return (
                    dict(
                        category="garbage",
                        name="Broken E-Waste PCB Scrap",
                        brand="GARBAGE",
                        chemistry="E-Waste",
                        target_bin="bin_reject",
                        is_sortable=False,
                        pose_mode="DEBRIS",
                        grip_ctrl=None,
                        color_key="GARBAGE",
                    ),
                    0.96,
                )
            if L >= 75.0 or (c["tan"] >= 0.35 and W >= 40.0):
                return (
                    dict(
                        category="garbage",
                        name="Corrugated Cardboard Scrap",
                        brand="GARBAGE",
                        chemistry="Paperboard",
                        target_bin="bin_reject",
                        is_sortable=False,
                        pose_mode="DEBRIS",
                        grip_ctrl=None,
                        color_key="GARBAGE",
                    ),
                    0.95,
                )

        # Snack wrapper: flat ~10-13 mm, wide (~52 mm), red+yellow+blue multi-band
        if H <= 15.0 and W >= 38.0 and (c["red_can"] + c["yellow"] + c["blue_can"] >= 0.35):
            return (
                dict(
                    category="garbage",
                    name="Snack Foil Wrapper",
                    brand="GARBAGE",
                    chemistry="Plastic Film",
                    target_bin="bin_reject",
                    is_sortable=False,
                    pose_mode="DEBRIS",
                    grip_ctrl=None,
                    color_key="GARBAGE",
                ),
                0.95,
            )

        # Large cans & crushed PET bottles: L > 80 mm or W >= 40 mm or oversized mask (> 4800 px)
        if L >= 80.0 or W >= 40.5 or H >= 41.0 or feat["full_length_mm"] >= 82.0 or feat["area_px"] >= 4800:
            if L >= 104.0 or (H >= 40.0 and c["silver"] >= 0.25):
                return (
                    dict(
                        category="garbage",
                        name="Crushed PET Plastic Bottle",
                        brand="GARBAGE",
                        chemistry="PET Plastic",
                        target_bin="bin_reject",
                        is_sortable=False,
                        pose_mode="DEBRIS",
                        grip_ctrl=None,
                        color_key="GARBAGE",
                    ),
                    0.96,
                )
            if c["red_can"] >= 0.15:
                return (
                    dict(
                        category="garbage",
                        name="Crushed Soda Can (Red)",
                        brand="GARBAGE",
                        chemistry="Aluminum",
                        target_bin="bin_reject",
                        is_sortable=False,
                        pose_mode="DEBRIS",
                        grip_ctrl=None,
                        color_key="GARBAGE",
                    ),
                    0.96,
                )
            if c["blue_can"] >= 0.15 or c["cyan"] >= 0.15:
                return (
                    dict(
                        category="garbage",
                        name="Crushed Soda Can (Blue)",
                        brand="GARBAGE",
                        chemistry="Aluminum",
                        target_bin="bin_reject",
                        is_sortable=False,
                        pose_mode="DEBRIS",
                        grip_ctrl=None,
                        color_key="GARBAGE",
                    ),
                    0.95,
                )
            return (
                dict(
                    category="garbage",
                    name="Large Packaging Debris",
                    brand="GARBAGE",
                    chemistry="Mixed Waste",
                    target_bin="bin_reject",
                    is_sortable=False,
                    pose_mode="DEBRIS",
                    grip_ctrl=None,
                    color_key="GARBAGE",
                ),
                0.85,
            )

        # Small dark steel bracket debris: low height (~12-17mm), non-cylindrical / neutral dark gray, L < 49mm
        if H <= 17.5 and L <= 49.0 and c["copper"] < 0.04 and c["yellow"] < 0.04 and c["green"] < 0.05 and c["pink"] < 0.05 and c["cyan"] < 0.05:
            if asp < 1.9 and (c["black"] + c["silver"] < 0.85 or feat["z_50_mm"] < 12.0):
                return (
                    dict(
                        category="garbage",
                        name="Scrap Metal Bracket",
                        brand="GARBAGE",
                        chemistry="Steel Debris",
                        target_bin="bin_reject",
                        is_sortable=False,
                        pose_mode="DEBRIS",
                        grip_ctrl=None,
                        color_key="GARBAGE",
                    ),
                    0.90,
                )

        # ------------------------------------------------------------------
        # 3. LYING / FLAT BRANDED BATTERIES
        # ------------------------------------------------------------------
        # 3A. Duracell 9V block (~48.5 x 26.5 x 17.5 mm)
        if 15.0 <= H <= 21.5 and 22.0 <= W <= 33.0 and 42.0 <= L <= 56.0 and (c["copper"] >= 0.04 or c["black"] >= 0.35):
            return (
                dict(
                    category="battery",
                    name="Duracell Coppertop 9V (6LR61)",
                    brand="DURACELL",
                    chemistry="Alkaline 9V",
                    target_bin="bin_duracell",
                    is_sortable=True,
                    pose_mode="RECT_9V",
                    grip_ctrl=255.0,
                    color_key="DURACELL",
                ),
                0.95,
            )

        # 3B. Slim cylindrical Li-Ion cells: 18650 (18.6x65mm) & 21700 (21.7x70mm)
        if 15.0 <= H <= 25.0 and W <= 26.5 and 56.0 <= L <= 78.0:
            if c["green"] >= 0.14:
                return (
                    dict(
                        category="battery",
                        name="Panasonic NCR18650B (3400mAh)",
                        brand="PANASONIC",
                        chemistry="Li-Ion 3.6V",
                        target_bin="bin_panasonic",
                        is_sortable=True,
                        pose_mode="LYING_FLAT",
                        grip_ctrl=255.0,
                        color_key="PANASONIC",
                    ),
                    0.97,
                )
            if c["pink"] >= 0.14:
                return (
                    dict(
                        category="battery",
                        name="Samsung SDI INR18650-30Q (3000mAh)",
                        brand="SAMSUNG SDI",
                        chemistry="Li-Ion 3.6V",
                        target_bin="bin_samsung",
                        is_sortable=True,
                        pose_mode="LYING_FLAT",
                        grip_ctrl=255.0,
                        color_key="SAMSUNG_30Q",
                    ),
                    0.97,
                )
            if (c["cyan"] + c["blue_can"]) >= 0.14:
                return (
                    dict(
                        category="battery",
                        name="Samsung SDI INR21700-50E (5000mAh)",
                        brand="SAMSUNG SDI",
                        chemistry="Li-Ion 3.6V",
                        target_bin="bin_samsung",
                        is_sortable=True,
                        pose_mode="LYING_FLAT",
                        grip_ctrl=255.0,
                        color_key="SAMSUNG SDI",
                    ),
                    0.96,
                )

        # 3C. Large D-cells (~35 x 61.5 mm, H ~ 31..39 mm)
        if H >= 29.0 and 29.0 <= W <= 40.5 and 54.0 <= L <= 70.0:
            if c["copper"] >= 0.10 and c["copper"] > c["yellow"]:
                return (
                    dict(
                        category="battery",
                        name="Duracell Coppertop D (LR20)",
                        brand="DURACELL",
                        chemistry="Alkaline 1.5V",
                        target_bin="bin_duracell",
                        is_sortable=True,
                        pose_mode="LYING_FLAT",
                        grip_ctrl=255.0,
                        color_key="DURACELL",
                    ),
                    0.97,
                )
            if c["yellow"] >= 0.06 or c["black"] >= 0.25:
                return (
                    dict(
                        category="battery",
                        name="Energizer Industrial D (EN95)",
                        brand="ENERGIZER",
                        chemistry="Alkaline 1.5V",
                        target_bin="bin_energizer",
                        is_sortable=True,
                        pose_mode="LYING_FLAT",
                        grip_ctrl=255.0,
                        color_key="ENERGIZER",
                    ),
                    0.96,
                )

        # 3D. Medium C-cells & Scrap cell (~26 x 50..56 mm, H ~ 22..29 mm)
        if 21.0 <= H <= 29.5 and 20.5 <= W <= 31.0 and 44.0 <= L <= 63.0:
            if c["silver"] >= 0.20 and c["yellow"] <= 0.14 and c["copper"] < 0.07:
                return (
                    dict(
                        category="battery",
                        name="Energizer MAX C (LR14)",
                        brand="ENERGIZER",
                        chemistry="Alkaline 1.5V",
                        target_bin="bin_energizer",
                        is_sortable=True,
                        pose_mode="LYING_FLAT",
                        grip_ctrl=255.0,
                        color_key="ENERGIZER",
                    ),
                    0.93,
                )
            return (
                dict(
                    category="battery",
                    name="Unknown Damaged / Scrap Cell",
                    brand="UNKNOWN",
                    chemistry="SCRAP/REJECT",
                    target_bin="bin_reject",
                    is_sortable=False,
                    pose_mode="LYING_FLAT",
                    grip_ctrl=None,
                    color_key="UNKNOWN",
                ),
                0.90,
            )

        # Fallback: classify high-aspect metallic/colored bodies as scrap/unknown rather than crashing
        if H >= 15.0 and 1.4 <= asp <= 4.2 and L <= 76.0 and W <= 38.0:
            return (
                dict(
                    category="battery",
                    name="Unknown Damaged / Scrap Cell",
                    brand="UNKNOWN",
                    chemistry="SCRAP/REJECT",
                    target_bin="bin_reject",
                    is_sortable=False,
                    pose_mode="LYING_FLAT",
                    grip_ctrl=None,
                    color_key="UNKNOWN",
                ),
                0.70,
            )

        return (
            dict(
                category="garbage",
                name="Mixed Clutter Debris",
                brand="GARBAGE",
                chemistry="Mixed Waste",
                target_bin="bin_reject",
                is_sortable=False,
                pose_mode="DEBRIS",
                grip_ctrl=None,
                color_key="GARBAGE",
            ),
            0.75,
        )

    def _score_grasp_clearance(
        self,
        center_xy: np.ndarray,
        pinch_yaw: float,
        pre_cmd: float,
        min_top_mm: float,
        self_idx: int,
        all_obbs: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float]],
        all_heights_mm: list[float],
    ) -> float:
        """Compute minimum clearance (m) of inner pads & outer housing against detected neighbors & rails."""
        inner_span = max(0.016, (85.1 - 0.327 * pre_cmd) * 0.0005)
        outer_span = inner_span + 0.024
        jy_x, jy_y = -math.sin(pinch_yaw), math.cos(pinch_yaw)
        pts = (
            np.array([center_xy[0] + inner_span * jy_x, center_xy[1] + inner_span * jy_y]),
            np.array([center_xy[0] - inner_span * jy_x, center_xy[1] - inner_span * jy_y]),
            np.array([center_xy[0] + outer_span * jy_x, center_xy[1] + outer_span * jy_y]),
            np.array([center_xy[0] - outer_span * jy_x, center_xy[1] - outer_span * jy_y]),
        )
        # Pick-zone outer curbs sit at X = 0.289 and X = 0.511
        min_clear = min(min(float(pt[0]) - 0.289, 0.511 - float(pt[0])) for pt in pts)
        for j, obb in enumerate(all_obbs):
            if j == self_idx or all_heights_mm[j] < min_top_mm:
                continue
            if abs(float(obb[0][1]) - float(center_xy[1])) > 0.18:
                continue
            d = min(_point_to_obb_dist(pt, obb) for pt in pts)
            min_clear = min(min_clear, d)
        return min_clear

    def _plan_grasp(
        self,
        self_idx: int,
        cls_info: dict[str, Any],
        feat: dict[str, Any],
        all_obbs: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float]],
        all_heights_mm: list[float],
    ) -> tuple[np.ndarray, float, float, float, float]:
        """Compute optimal grasp (pos, yaw, pre_ctrl, pre_width_mm, clearance_m) from vision pose."""
        cxy = feat["center_xy"]
        cz_m = 0.5 * (feat["height_mm"] * 0.001)
        radial_yaw = math.atan2(float(cxy[1]), float(cxy[0]))
        pose_mode = cls_info["pose_mode"]
        yaw_rad = float(feat["yaw_rad"])

        if not cls_info["is_sortable"]:
            # Return nominal pose for telemetry/visualization even for reject/garbage objects
            grasp_yaw = wrap_angle_near(yaw_rad, radial_yaw)
            pre_ctrl = _width_to_pregrasp_ctrl(feat["width_mm"])
            gap_mm = 85.1 - 0.327 * pre_ctrl
            return np.array([cxy[0], cxy[1], max(0.0185, cz_m + 0.0075)]), grasp_yaw, pre_ctrl, gap_mm, 0.05

        if pose_mode == "RECT_9V":
            narrow_yaw = wrap_angle_near(yaw_rad, radial_yaw)
            pre_narrow = _width_to_pregrasp_ctrl(feat["width_mm"])
            clr_narrow = self._score_grasp_clearance(
                cxy, narrow_yaw, pre_narrow, 12.0, self_idx, all_obbs, all_heights_mm
            )
            wide_yaw = wrap_angle_near(yaw_rad + math.pi * 0.5, radial_yaw)
            pre_wide = 52.0  # ~68mm jaw gap clears 48.5mm 9V length
            clr_wide = self._score_grasp_clearance(
                cxy, wide_yaw, pre_wide, 12.0, self_idx, all_obbs, all_heights_mm
            )
            if clr_narrow < 0.012 and clr_wide > clr_narrow + 0.005:
                best_yaw, best_pre, best_clr = wide_yaw, pre_wide, clr_wide
            else:
                best_yaw, best_pre, best_clr = narrow_yaw, pre_narrow, clr_narrow
            gap_mm = 85.1 - 0.327 * best_pre
            grasp_z = max(0.0180, cz_m + 0.0085)
            return np.array([cxy[0], cxy[1], grasp_z]), best_yaw, best_pre, gap_mm, best_clr

        if pose_mode == "UPRIGHT":
            pre_ctrl = _width_to_pregrasp_ctrl(feat["width_mm"])
            if "9V" in cls_info["name"]:
                # Upright 9V prism: prefer closing across its thinner 17.5mm face (major axis = yaw_rad)
                cand_list = [wrap_angle_near(yaw_rad, radial_yaw), wrap_angle_near(yaw_rad + math.pi * 0.5, radial_yaw)]
                c0 = self._score_grasp_clearance(cxy, cand_list[0], pre_ctrl, 14.0, self_idx, all_obbs, all_heights_mm)
                c1 = self._score_grasp_clearance(cxy, cand_list[1], 110.0, 14.0, self_idx, all_obbs, all_heights_mm)
                if c0 < 0.008 and c1 > c0 + 0.006:
                    pinch_yaw, pre_ctrl, best_clr = cand_list[1], 110.0, c1
                else:
                    pinch_yaw, best_clr = cand_list[0], c0
            else:
                best_yaw = radial_yaw
                best_score = -1e9
                best_clr = 0.0
                for k in range(16):
                    cand_yaw = radial_yaw + k * (math.pi / 16.0)
                    clr = self._score_grasp_clearance(
                        cxy, cand_yaw, pre_ctrl, 14.0, self_idx, all_obbs, all_heights_mm
                    )
                    score = clr - 0.004 * abs(wrap_angle_near(cand_yaw, radial_yaw) - radial_yaw)
                    if score > best_score:
                        best_score = score
                        best_yaw = cand_yaw
                        best_clr = clr
                pinch_yaw = wrap_angle_near(best_yaw, radial_yaw)
            gap_mm = 85.1 - 0.327 * pre_ctrl
            grasp_z = max(0.0220, cz_m + 0.0020)
            return np.array([cxy[0], cxy[1], grasp_z]), pinch_yaw, pre_ctrl, gap_mm, best_clr

        # LYING_FLAT cylinder: X_pinch along cylinder major axis so jaws clamp perpendicular across barrel
        pinch_yaw = wrap_angle_near(yaw_rad, radial_yaw)
        pre_ctrl = _width_to_pregrasp_ctrl(feat["width_mm"])
        clr = self._score_grasp_clearance(
            cxy, pinch_yaw, pre_ctrl, 12.0, self_idx, all_obbs, all_heights_mm
        )
        gap_mm = 85.1 - 0.327 * pre_ctrl
        grasp_z = max(0.0185, cz_m + 0.0075)
        return np.array([cxy[0], cxy[1], grasp_z]), pinch_yaw, pre_ctrl, gap_mm, clr

    def detect(self, data: mujoco.MjData) -> DetectionResult:
        """Capture an overhead RGB-D frame and return all segmented objects, poses, and grasp angles."""
        rgb, depth_m, pts_world = self.capture_rgbd(data)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        belt_mask, inst_masks = self._segment_instances(rgb, pts_world)

        raw_feats: list[tuple[np.ndarray, dict[str, Any], dict[str, Any], float]] = []
        all_obbs: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] = []
        all_heights: list[float] = []

        for mask in inst_masks:
            feat = self._extract_visual_features(mask, rgb, hsv, pts_world)
            # Filter out slender gantry/funnel edge artifacts and partial fragments exiting downstream FOV
            if (
                feat["height_mm"] > 73.5
                or (feat["width_mm"] < 8.0 and feat["height_mm"] > 35.0)
                or (feat["bbox_xyxy"][2] >= self.width - 2 and float(feat["center_xy"][1]) > 0.068)
            ):
                continue
            cls_info, conf = self._classify_instance(feat)
            obb = (feat["center_xy"], feat["u_vec"], feat["v_vec"], feat["hu_m"], feat["hv_m"])
            raw_feats.append((mask, feat, cls_info, conf))
            all_obbs.append(obb)
            all_heights.append(feat["height_mm"])

        # Order downstream first (largest world Y first) for deterministic IDs matching conveyor flow
        order = sorted(range(len(raw_feats)), key=lambda i: -float(raw_feats[i][1]["center_xy"][1]))

        objects: list[DetectedConveyorObject] = []
        battery_union = np.zeros((self.height, self.width), dtype=bool)
        inst_id_map = np.zeros((self.height, self.width), dtype=np.int32)

        for new_idx, orig_i in enumerate(order, start=1):
            mask, feat, cls_info, conf = raw_feats[orig_i]
            grasp_pos, grasp_yaw, pre_ctrl, pre_gap_mm, clr_m = self._plan_grasp(
                orig_i, cls_info, feat, all_obbs, all_heights
            )
            cxy = feat["center_xy"]
            cz = 0.5 * (feat["height_mm"] * 0.001)
            center_world = np.array([float(cxy[0]), float(cxy[1]), float(cz)], dtype=float)
            yaw_rad = float(feat["yaw_rad"])
            pose_quat = rot_z_quat(yaw_rad) if cls_info["pose_mode"] == "UPRIGHT" else lying_quat_at_yaw(yaw_rad)
            grasp_quat = downward_quat_at_yaw(grasp_yaw)

            obj = DetectedConveyorObject(
                object_id=new_idx,
                category=cls_info["category"],
                name=cls_info["name"],
                brand=cls_info["brand"],
                chemistry=cls_info["chemistry"],
                target_bin=cls_info["target_bin"],
                is_sortable=cls_info["is_sortable"],
                confidence=conf,
                pose_mode=cls_info["pose_mode"],
                center_world=center_world,
                dimensions_mm=(feat["length_mm"], feat["width_mm"], feat["height_mm"]),
                yaw_rad=yaw_rad,
                yaw_deg=math.degrees(yaw_rad),
                pose_quat_wxyz=pose_quat,
                grasp_pos=grasp_pos,
                grasp_yaw_rad=grasp_yaw,
                grasp_yaw_deg=math.degrees(grasp_yaw),
                grasp_quat_wxyz=grasp_quat,
                pregrasp_ctrl=pre_ctrl,
                pregrasp_width_mm=pre_gap_mm,
                grip_ctrl=cls_info["grip_ctrl"],
                clearance_m=clr_m,
                area_cm2=feat["area_cm2"],
                area_px=feat["area_px"],
                bbox_xyxy=feat["bbox_xyxy"],
                obb_pixels=feat["obb_px"],
                contour=feat["contour"],
                mask=mask,
                obb_world=all_obbs[orig_i],
                color_key=cls_info["color_key"],
                features={
                    "length_mm": feat["length_mm"],
                    "width_mm": feat["width_mm"],
                    "height_mm": feat["height_mm"],
                    **{f"color_{k}": v for k, v in feat["hsv_fracs"].items()},
                },
            )
            objects.append(obj)
            inst_id_map[mask] = new_idx
            if obj.category == "battery":
                battery_union |= mask

        return DetectionResult(
            timestamp_s=float(data.time),
            camera_name=self.camera_name,
            width=self.width,
            height=self.height,
            rgb=rgb,
            depth_m=depth_m,
            pts_world=pts_world,
            belt_mask=belt_mask,
            battery_union_mask=battery_union,
            instance_id_map=inst_id_map,
            objects=objects,
        )

    def _project_world_to_pixel(self, data: mujoco.MjData, p_world: np.ndarray) -> tuple[int, int]:
        cam_pos = data.cam_xpos[self.cam_id]
        R_cam = data.cam_xmat[self.cam_id].reshape(3, 3)
        p_cam = R_cam.T @ (p_world - cam_pos)
        denom = max(1e-4, -float(p_cam[2]))
        u = int(round(self.cx + self.fx * float(p_cam[0]) / denom))
        v = int(round(self.cy - self.fy * float(p_cam[1]) / denom))
        return u, v

    def render_visualizations(
        self, data: mujoco.MjData, result: DetectionResult
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Render (annotated_rgb, mask_overlay, depth_colormap) RGB uint8 images."""
        overlay = result.rgb.copy()
        mask_canvas = np.zeros_like(result.rgb)
        mask_canvas[result.belt_mask] = (24, 28, 36)

        # Draw subtle slate outlines for garbage first, then vivid masks + grasp poses for batteries
        for obj in result.garbage:
            col = BRAND_COLORS_RGB["GARBAGE"]
            mask_canvas[obj.mask] = (75, 85, 99)
            cv2.polylines(overlay, [obj.obb_pixels], True, col, 1, cv2.LINE_AA)
            cv2.polylines(mask_canvas, [obj.obb_pixels], True, col, 1, cv2.LINE_AA)
            x1, y1, _, _ = obj.bbox_xyxy
            cv2.putText(
                overlay,
                f"[TRASH] {obj.name[:16]}",
                (x1, max(14, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (203, 213, 225),
                1,
                cv2.LINE_AA,
            )

        # Blend translucent battery instance segmentation masks cleanly onto RGB
        blend = overlay.copy()
        for obj in result.batteries:
            col = BRAND_COLORS_RGB.get(obj.color_key, (0, 220, 255))
            blend[obj.mask] = col
            mask_canvas[obj.mask] = col
        overlay = cv2.addWeighted(blend, 0.42, overlay, 0.58, 0.0)

        # Place HUD label cards above or below each battery without overlapping sibling cards
        placed_cards: list[tuple[int, int, int, int]] = []
        for obj in result.batteries:
            col = BRAND_COLORS_RGB.get(obj.color_key, (0, 220, 255))
            # Sharp segmentation contour + oriented bounding box
            cv2.drawContours(overlay, [obj.contour], -1, col, 2, cv2.LINE_AA)
            cv2.polylines(overlay, [obj.obb_pixels], True, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.drawContours(mask_canvas, [obj.contour], -1, (255, 255, 255), 1, cv2.LINE_AA)

            # Project grasp center + jaw closing direction (Y_pinch = [-sin(gyaw), cos(gyaw)])
            gp = obj.grasp_pos
            pu, pv = self._project_world_to_pixel(data, gp)
            jy = np.array([-math.sin(obj.grasp_yaw_rad), math.cos(obj.grasp_yaw_rad), 0.0])
            jx = np.array([math.cos(obj.grasp_yaw_rad), math.sin(obj.grasp_yaw_rad), 0.0])
            half_gap_m = 0.0005 * obj.pregrasp_width_mm
            pad_a = self._project_world_to_pixel(data, gp + half_gap_m * jy)
            pad_b = self._project_world_to_pixel(data, gp - half_gap_m * jy)
            ax_tip = self._project_world_to_pixel(data, gp + 0.028 * jx)

            # Draw Robotiq 2F-85 jaw line + parallel finger pad markers
            cv2.line(overlay, pad_a, pad_b, (0, 255, 255), 2, cv2.LINE_AA)
            for p_pad in (pad_a, pad_b):
                t0 = (int(p_pad[0] - 0.16 * (ax_tip[0] - pu)), int(p_pad[1] - 0.16 * (ax_tip[1] - pv)))
                t1 = (int(p_pad[0] + 0.16 * (ax_tip[0] - pu)), int(p_pad[1] + 0.16 * (ax_tip[1] - pv)))
                cv2.line(overlay, t0, t1, (0, 255, 255), 3, cv2.LINE_AA)
            cv2.arrowedLine(overlay, (pu, pv), ax_tip, (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.25)
            cv2.circle(overlay, (pu, pv), 4, (0, 255, 0), -1, cv2.LINE_AA)

            short_name = obj.name.replace(" (3400mAh)", "").replace(" (5000mAh)", "").replace(" (3000mAh)", "")
            tag1 = f"#{obj.object_id} {short_name}"
            tag2 = f"{obj.pose_mode} | gYaw={obj.grasp_yaw_deg:+.0f}d | w={obj.pregrasp_width_mm:.0f}mm"
            tx = max(8, min(self.width - 235, obj.bbox_xyxy[0] - 12))
            cand_ys = [
                obj.bbox_xyxy[1] - 32,
                obj.bbox_xyxy[3] + 18,
                obj.bbox_xyxy[1] - 68,
                obj.bbox_xyxy[3] + 54,
            ]
            ty = cand_ys[0] if cand_ys[0] > 48 else cand_ys[1]
            for cy_try in cand_ys:
                if cy_try < 48 or cy_try + 20 > self.height - 8:
                    continue
                bx0, by0, bx1, by1 = tx - 3, cy_try - 13, tx + 228, cy_try + 18
                if not any(bx0 < px1 and bx1 > px0 and by0 < py1 and by1 > py0 for px0, py0, px1, py1 in placed_cards):
                    ty = cy_try
                    break
            placed_cards.append((tx - 3, ty - 13, tx + 228, ty + 18))
            cv2.rectangle(overlay, (tx - 3, ty - 13), (tx + 228, ty + 18), (15, 18, 25), -1)
            cv2.rectangle(overlay, (tx - 3, ty - 13), (tx + 228, ty + 18), col, 1)
            cv2.putText(overlay, tag1, (tx, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(overlay, tag2, (tx, ty + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 245, 255), 1, cv2.LINE_AA)

            # Mirror concise name onto pure mask panel
            mx, my = self._project_world_to_pixel(data, obj.center_world)
            cv2.putText(
                mask_canvas,
                f"#{obj.object_id} {obj.brand} ({obj.pose_mode[:4]})",
                (max(6, mx - 55), max(16, my - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # Top HUD Banner
        n_sort = sum(1 for b in result.batteries if b.is_sortable)
        n_scrap = len(result.batteries) - n_sort
        hud = (
            f"OVERHEAD RGB-D PIPELINE  |  Batteries: {len(result.batteries)} "
            f"({n_sort} Sortable, {n_scrap} Scrap)  |  Garbage Masked: {len(result.garbage)}  |  t={result.timestamp_s:.2f}s"
        )
        cv2.rectangle(overlay, (0, 0), (self.width, 32), (12, 16, 24), -1)
        cv2.putText(overlay, hud, (14, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (240, 248, 255), 1, cv2.LINE_AA)
        cv2.rectangle(mask_canvas, (0, 0), (self.width, 32), (12, 16, 24), -1)
        cv2.putText(
            mask_canvas,
            f"INSTANCE SEGMENTATION MASKS (Green/Orange/Blue/Pink/Yellow = Batteries, Gray = Filtered Debris)",
            (14, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (240, 248, 255),
            1,
            cv2.LINE_AA,
        )

        # Depth Height Map (normalized across 0..75mm above belt)
        zw = np.where(result.belt_mask, np.clip(result.pts_world[:, :, 2], 0.0, 0.075), 0.0)
        norm_h = np.clip(zw / 0.075 * 255.0, 0, 255).astype(np.uint8)
        depth_rgb = cv2.cvtColor(cv2.applyColorMap(norm_h, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        depth_rgb[~result.belt_mask] = (14, 17, 24)
        cv2.putText(
            depth_rgb,
            "BELT HEIGHT MAP (0 mm -> 75 mm above conveyor)",
            (14, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return overlay, mask_canvas, depth_rgb

    def render_hud_composite(
        self,
        data: mujoco.MjData,
        result: DetectionResult,
        status_line: str = "",
    ) -> np.ndarray:
        """Compose a 1440x568 RGB HUD showing Annotated Detections (left) + Masks & Height Map (right)."""
        overlay, mask_canvas, depth_rgb = self.render_visualizations(data, result)
        left = cv2.resize(overlay, (960, 540), interpolation=cv2.INTER_AREA)
        top_r = cv2.resize(mask_canvas, (480, 270), interpolation=cv2.INTER_AREA)
        bot_r = cv2.resize(depth_rgb, (480, 270), interpolation=cv2.INTER_AREA)
        right = np.vstack([top_r, bot_r])
        canvas = np.hstack([left, right])
        canvas[:, 959:961] = (48, 58, 76)
        canvas[269:271, 960:] = (48, 58, 76)

        bar = np.full((28, 1440, 3), (12, 16, 24), dtype=np.uint8)
        if not status_line:
            n_sort = sum(1 for b in result.batteries if b.is_sortable)
            n_scrap = len(result.batteries) - n_sort
            status_line = (
                f"OVERHEAD RGB-D HUD  |  {n_sort} Sortable Batteries + {n_scrap} Scrap + "
                f"{len(result.garbage)} Garbage  |  t={result.timestamp_s:.2f}s"
            )
        cv2.putText(bar, status_line[:135], (14, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 234, 248), 1, cv2.LINE_AA)
        return np.vstack([canvas, bar])


def evaluate_against_ground_truth(
    result: DetectionResult, model: mujoco.MjModel, data: mujoco.MjData
) -> dict[str, Any]:
    """Compare pure RGB-D predictions against simulator ground-truth body names and poses."""
    from factory_battery_sorting import ITEM_CATALOG

    gt_items = []
    for spec in ITEM_CATALOG:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, spec.body_name)
        pos = data.xpos[bid].copy()
        if not (BELT_X_MIN - 0.01 <= pos[0] <= BELT_X_MAX + 0.01 and BELT_Y_MIN <= pos[1] <= BELT_Y_MAX):
            continue
        R = data.xmat[bid].reshape(3, 3)
        gt_items.append((spec, pos, R))

    matched_names = 0
    matched_bins = 0
    bat_pos_errs_mm: list[float] = []
    bat_yaw_errs_deg: list[float] = []
    details: list[str] = []

    used_preds: set[int] = set()
    gt_bats = [g for g in gt_items if g[0].category == "battery"]
    for spec, gpos, gR in gt_bats:
        best_pred = None
        best_dist = 1e9
        for p in result.objects:
            if p.object_id in used_preds:
                continue
            d = float(np.linalg.norm(p.center_world[:2] - gpos[:2]))
            if d < best_dist:
                best_dist = d
                best_pred = p
        if best_pred is None or best_dist > 0.060:
            details.append(f"  [MISS] {spec.body_name} at ({gpos[0]:.3f},{gpos[1]:.3f}) unrecovered")
            continue
        used_preds.add(best_pred.object_id)
        perr_mm = best_dist * 1000.0
        bat_pos_errs_mm.append(perr_mm)
        brand_ok = best_pred.brand == spec.brand
        bin_ok = best_pred.target_bin == spec.target_bin
        model_key = spec.model_name.split()[0].lower() in best_pred.name.lower()
        if brand_ok and model_key:
            matched_names += 1
        if bin_ok:
            matched_bins += 1

        # Ground-truth ideal grasp yaw comparison for lying batteries
        yaw_err = 0.0
        if spec.is_box_9v:
            dims = [0.01325, 0.00875, 0.02425]
            horiz = sorted(range(3), key=lambda k: abs(gR[2, k]))[:2]
            narrow_vec = gR[:, min(horiz, key=lambda k: dims[k])]
            gt_gyaw = math.atan2(narrow_vec[1], narrow_vec[0]) - math.pi * 0.5
            diff = abs((best_pred.grasp_yaw_rad - gt_gyaw + math.pi * 0.5) % math.pi - math.pi * 0.5)
            yaw_err = math.degrees(diff)
            # If wide axis intentionally selected due to clutter, check 90-deg axis alignment
            yaw_err = min(yaw_err, abs(90.0 - yaw_err))
        elif abs(gR[2, 2]) <= 0.65:
            gt_cyl_yaw = math.atan2(gR[1, 2], gR[0, 2])
            diff = abs((best_pred.grasp_yaw_rad - gt_cyl_yaw + math.pi * 0.5) % math.pi - math.pi * 0.5)
            yaw_err = math.degrees(diff)
        bat_yaw_errs_deg.append(yaw_err)

        status = "OK" if (brand_ok and bin_ok) else "MISMATCH"
        details.append(
            f"  [{status:8s}] {spec.body_name:22s} -> {best_pred.name:36s} "
            f"| dXY={perr_mm:4.1f}mm | gYawErr={yaw_err:4.1f}deg"
        )

    return {
        "gt_batteries_in_fov": len(gt_bats),
        "detected_batteries": len(result.batteries),
        "detected_garbage": len(result.garbage),
        "matched_names": matched_names,
        "matched_bins": matched_bins,
        "mean_pos_err_mm": float(np.mean(bat_pos_errs_mm)) if bat_pos_errs_mm else 0.0,
        "max_pos_err_mm": float(np.max(bat_pos_errs_mm)) if bat_pos_errs_mm else 0.0,
        "mean_grasp_yaw_err_deg": float(np.mean(bat_yaw_errs_deg)) if bat_yaw_errs_deg else 0.0,
        "details": details,
    }


def print_detection_report(result: DetectionResult) -> None:
    print(
        f"\n=== Overhead RGB-D Battery Detection @ t={result.timestamp_s:.2f}s "
        f"({len(result.batteries)} Batteries, {len(result.garbage)} Garbage Items) ==="
    )
    print(
        f"  {'ID':>2s} | {'Battery Name / Model':<35s} | {'Bin':<13s} | {'Pose':<10s} | "
        f"{'Center XYZ (m)':<21s} | {'Dims LxWxH (mm)':<16s} | {'Grasp Yaw':>9s} | {'Gap':>5s} | {'Conf':>4s}"
    )
    print("  " + "-" * 136)
    for o in result.batteries:
        L, W, H = o.dimensions_mm
        cx, cy, cz = o.center_world
        print(
            f"  {o.object_id:2d} | {o.name:<35s} | {o.target_bin:<13s} | {o.pose_mode:<10s} | "
            f"({cx:+.3f},{cy:+.3f},{cz:+.3f}) | {L:4.1f}x{W:4.1f}x{H:4.1f}  | "
            f"{o.grasp_yaw_deg:+7.1f}dg | {o.pregrasp_width_mm:4.0f}m | {o.confidence:4.2f}"
        )
    print("\n--- Filtered Garbage Debris ---")
    for g in result.garbage:
        L, W, H = g.dimensions_mm
        cx, cy, cz = g.center_world
        print(
            f"  #{g.object_id:2d} {g.name:<28s} at ({cx:+.3f}, {cy:+.3f}, {cz:+.3f})m "
            f"[{L:4.1f}x{W:4.1f}x{H:4.1f} mm, {g.area_px:4d} px]"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Overhead RGB-D Battery Detection, Segmentation & Grasp Pose Estimator."
    )
    parser.add_argument("--camera", type=str, default="vision_overhead", help="MuJoCo overhead camera name.")
    parser.add_argument("--width", type=int, default=1280, help="Camera width in pixels (default: 1280).")
    parser.add_argument("--height", type=int, default=720, help="Camera height in pixels (default: 720).")
    parser.add_argument("--randomize", action="store_true", help="Randomize belt clutter before detection.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for clutter randomization.")
    parser.add_argument("--sim-seconds", type=float, default=0.30, help="Seconds to settle/run belt before capture.")
    parser.add_argument("--out-dir", type=str, default="", help="Save RGB, annotated, masks, depth PNGs & JSON.")
    parser.add_argument("--eval", action="store_true", help="Evaluate pure RGB-D predictions against GT poses.")
    parser.add_argument("--show", action="store_true", help="Open interactive window with Annotated RGB, Masks & Depth.")
    parser.add_argument("--no-show", action="store_true", help="Disable automatic interactive preview window.")
    args = parser.parse_args()

    mujoco_dir = Path(__file__).resolve().parent.parent
    xml_path = mujoco_dir / "scene_factory_battery_sorting.xml"
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    model.opt.timestep = 0.002

    # Import clutter helper & physics stepping cleanly from factory_battery_sorting
    import factory_battery_sorting as fbs

    ctrl = fbs.FactorySortingController(model, data, randomize_first=args.randomize, seed=args.seed, use_vision=False)
    steps = max(1, int(args.sim_seconds / model.opt.timestep))
    for _ in range(steps):
        ctrl._step_conveyor(args.sim_seconds > 0.6)
        ctrl._step_diffik()
        mujoco.mj_step(model, data)

    detector = OverheadBatteryDetector(model, camera_name=args.camera, width=args.width, height=args.height)
    result = detector.detect(data)
    print_detection_report(result)

    if args.eval:
        metrics = evaluate_against_ground_truth(result, model, data)
        print("\n=== Pure RGB-D vs Simulator Ground-Truth Evaluation ===")
        print(
            f"  Batteries in FOV : {metrics['gt_batteries_in_fov']} | "
            f"Detected: {metrics['detected_batteries']} | Garbage Detected: {metrics['detected_garbage']}"
        )
        print(
            f"  Brand+Model Exact: {metrics['matched_names']}/{metrics['gt_batteries_in_fov']} | "
            f"Target Bin Exact: {metrics['matched_bins']}/{metrics['gt_batteries_in_fov']}"
        )
        print(
            f"  Center XY Error  : mean={metrics['mean_pos_err_mm']:.2f} mm, max={metrics['max_pos_err_mm']:.2f} mm | "
            f"Grasp Yaw Error: mean={metrics['mean_grasp_yaw_err_deg']:.2f} deg"
        )
        for line in metrics["details"]:
            print(line)

    if args.out_dir:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        annotated, masks_vis, depth_vis = detector.render_visualizations(data, result)
        Image.fromarray(result.rgb).save(out / "overhead_rgb_raw.png")
        Image.fromarray(annotated).save(out / "overhead_annotated.png")
        Image.fromarray(masks_vis).save(out / "overhead_masks.png")
        Image.fromarray(depth_vis).save(out / "overhead_depth.png")
        payload = {
            "timestamp_s": result.timestamp_s,
            "camera": result.camera_name,
            "resolution": [result.width, result.height],
            "num_batteries": len(result.batteries),
            "num_garbage": len(result.garbage),
            "batteries": [b.to_dict() for b in result.batteries],
            "garbage": [g.to_dict() for g in result.garbage],
        }
        (out / "detections.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n[SAVED] Annotated overlay, segmentation masks, depth map & JSON -> {out}")

    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    show_gui = args.show or (not args.no_show and has_display and sys.stdout.isatty())
    hud_bgr = None
    if show_gui:
        n_sort = sum(1 for b in result.batteries if b.is_sortable)
        status = (
            f"OVERHEAD RGB-D DETECTOR  |  {n_sort} Sortable Batteries, {len(result.batteries) - n_sort} Scrap, "
            f"{len(result.garbage)} Garbage  |  Press Q / Esc / Enter or close window to exit"
        )
        hud_bgr = cv2.cvtColor(detector.render_hud_composite(data, result, status_line=status), cv2.COLOR_RGB2BGR)

    detector.close()

    if hud_bgr is not None:
        win_name = "Overhead RGB-D Battery Detection & Segmentation"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 1440, 568)
        cv2.imshow(win_name, hud_bgr)
        while True:
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), ord("Q"), 27, 13, 32):
                break
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break
        cv2.destroyAllWindows()
        for _ in range(5):
            cv2.waitKey(1)


if __name__ == "__main__":
    main()
