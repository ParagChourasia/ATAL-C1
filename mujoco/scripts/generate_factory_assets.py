#!/usr/bin/env python3
"""
Procedural 3D Mesh (.obj with cylindrical/box UV mapping) and Texture (.png) Generator
for the WISERLI-ATAL-C1.1 Factory Battery Sorting MuJoCo Scene.

Generates:
  1. High-resolution UV-mapped battery wrapper textures for authentic original brands:
     - Duracell Coppertop D-Cell (LR20) & 9V Block (6LR61)
     - Energizer MAX C-Cell (LR14) & Industrial D-Cell (EN95)
     - Panasonic NCR18650B Li-Ion (18650)
     - Samsung SDI INR21700-50E & INR18650-30Q Li-Ion
     - Scrap / Unrecognized Hazard Cell (Reject)
  2. Watertight Wavefront .obj meshes with exact cylindrical / box UV coordinates
     so brand labels wrap cleanly around batteries in MuJoCo without distortion.
  3. Industrial factory textures:
     - Epoxied factory floor tile & hazard safety zone texture
     - Ribbed chevron PVC conveyor belt texture
     - Color-coded sorting bin signage placards (Bins 1-4 + Reject)
     - Robot controller cabinet front panel & warning signage

Usage:
  python mujoco/scripts/generate_factory_assets.py
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ASSET_DIR = Path(__file__).resolve().parent.parent / "assets" / "factory"
MESH_DIR = ASSET_DIR / "meshes"
TEX_DIR = ASSET_DIR / "textures"


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "C:/Windows/Fonts/arial.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# UV-Mapped .obj Mesh Generators
# ---------------------------------------------------------------------------

def write_uv_cylinder_sleeve_obj(
    out_path: Path,
    radius: float,
    height: float,
    segments: int = 48,
    z_offset: float = 0.0,
) -> None:
    """Write an open-ended (or slight-lip) cylindrical sleeve .obj with clean 360-deg UVs.

    Note on MuJoCo .obj UV orientation:
      u runs [0, 1] around circumference (theta = 0..2pi),
      v runs [0, 1] from bottom (-h/2) to top (+h/2) (MuJoCo flips v appropriately).
    """
    half_h = height * 0.5
    lines: list[str] = [
        f"# UV-mapped cylindrical battery sleeve (r={radius:.5f}, h={height:.5f})",
        "o sleeve",
    ]

    # Vertices: bottom ring (0..segments) then top ring (0..segments)
    for ring_idx, z in enumerate((-half_h + z_offset, half_h + z_offset)):
        for i in range(segments + 1):
            theta = (2.0 * math.pi * i) / segments
            x = radius * math.cos(theta)
            y = radius * math.sin(theta)
            lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")

    # Normals: radial outward
    for i in range(segments + 1):
        theta = (2.0 * math.pi * i) / segments
        nx = math.cos(theta)
        ny = math.sin(theta)
        lines.append(f"vn {nx:.6f} {ny:.6f} 0.000000")

    # Texture coords: bottom v=0, top v=1
    for v_coord in (0.0, 1.0):
        for i in range(segments + 1):
            u_coord = i / segments
            lines.append(f"vt {u_coord:.6f} {v_coord:.6f}")

    # Faces (CCW outward)
    n_ring = segments + 1
    for i in range(segments):
        b0 = 1 + i
        b1 = 1 + i + 1
        t0 = 1 + n_ring + i
        t1 = 1 + n_ring + i + 1

        vt_b0 = 1 + i
        vt_b1 = 1 + i + 1
        vt_t0 = 1 + n_ring + i
        vt_t1 = 1 + n_ring + i + 1

        vn0 = 1 + i
        vn1 = 1 + i + 1

        lines.append(f"f {b0}/{vt_b0}/{vn0} {b1}/{vt_b1}/{vn1} {t1}/{vt_t1}/{vn1}")
        lines.append(f"f {b0}/{vt_b0}/{vn0} {t1}/{vt_t1}/{vn1} {t0}/{vt_t0}/{vn0}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_uv_box_obj(
    out_path: Path,
    sx: float,
    sy: float,
    sz: float,
) -> None:
    """Write a rectangular box (full dimensions sx, sy, sz) with clean per-face UVs.

    Front/back (+X, -X) and sides (+Y, -Y) map the 4-panel wrap texture cleanly [0..1] x [0..1].
    Top/bottom faces map to clean border corners.
    """
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    lines: list[str] = [
        f"# UV-mapped prismatic battery casing ({sx:.4f} x {sy:.4f} x {sz:.4f})",
        "o prismatic_box",
    ]

    # 6 faces, each with 4 dedicated vertices so UVs & normals are crisp per face
    faces = [
        # (normal, [(x,y,z, u,v), ...] in CCW order)
        ((1, 0, 0),  [(hx, -hy, -hz, 0.00, 0.0), (hx,  hy, -hz, 0.35, 0.0), (hx,  hy,  hz, 0.35, 1.0), (hx, -hy,  hz, 0.00, 1.0)]),
        ((0, 1, 0),  [(hx,  hy, -hz, 0.35, 0.0), (-hx, hy, -hz, 0.50, 0.0), (-hx, hy,  hz, 0.50, 1.0), (hx,  hy,  hz, 0.35, 1.0)]),
        ((-1, 0, 0), [(-hx, hy, -hz, 0.50, 0.0), (-hx,-hy, -hz, 0.85, 0.0), (-hx,-hy,  hz, 0.85, 1.0), (-hx, hy,  hz, 0.50, 1.0)]),
        ((0, -1, 0), [(-hx,-hy, -hz, 0.85, 0.0), (hx, -hy, -hz, 1.00, 0.0), (hx, -hy,  hz, 1.00, 1.0), (-hx,-hy,  hz, 0.85, 1.0)]),
        ((0, 0, 1),  [(-hx,-hy,  hz, 0.02, 0.92), (hx, -hy,  hz, 0.12, 0.92), (hx,  hy,  hz, 0.12, 0.98), (-hx, hy,  hz, 0.02, 0.98)]),
        ((0, 0, -1), [(-hx, hy, -hz, 0.02, 0.02), (hx,  hy, -hz, 0.12, 0.02), (hx, -hy, -hz, 0.12, 0.08), (-hx,-hy, -hz, 0.02, 0.08)]),
    ]

    v_idx = 1
    for idx, (nrm, corners) in enumerate(faces):
        lines.append(f"vn {nrm[0]:.1f} {nrm[1]:.1f} {nrm[2]:.1f}")
        for x, y, z, u, v in corners:
            lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")
            lines.append(f"vt {u:.6f} {v:.6f}")
        vn_i = idx + 1
        a, b, c, d = v_idx, v_idx + 1, v_idx + 2, v_idx + 3
        lines.append(f"f {a}/{a}/{vn_i} {b}/{b}/{vn_i} {c}/{c}/{vn_i}")
        lines.append(f"f {a}/{a}/{vn_i} {c}/{c}/{vn_i} {d}/{d}/{vn_i}")
        v_idx += 4

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_uv_flat_box_obj(out_path: Path, sx: float, sy: float, sz: float) -> None:
    """Write a rectangular slab where top/bottom (+Z/-Z) map the full [0..1]x[0..1] texture."""
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    lines = [f"# UV-mapped flat scrap slab ({sx:.4f} x {sy:.4f} x {sz:.4f})", "o flat_slab"]
    faces = [
        ((0, 0, 1),  [(-hx,-hy,  hz, 0.0, 0.0), (hx, -hy,  hz, 1.0, 0.0), (hx,  hy,  hz, 1.0, 1.0), (-hx, hy,  hz, 0.0, 1.0)]),
        ((0, 0, -1), [(-hx, hy, -hz, 0.0, 0.0), (hx,  hy, -hz, 1.0, 0.0), (hx, -hy, -hz, 1.0, 1.0), (-hx,-hy, -hz, 0.0, 1.0)]),
        ((1, 0, 0),  [(hx, -hy, -hz, 0.0, 0.0), (hx,  hy, -hz, 1.0, 0.0), (hx,  hy,  hz, 1.0, 0.1), (hx, -hy,  hz, 0.0, 0.1)]),
        ((-1, 0, 0), [(-hx, hy, -hz, 0.0, 0.0), (-hx,-hy, -hz, 1.0, 0.0), (-hx,-hy,  hz, 1.0, 0.1), (-hx, hy,  hz, 0.0, 0.1)]),
        ((0, 1, 0),  [(hx,  hy, -hz, 0.0, 0.0), (-hx, hy, -hz, 1.0, 0.0), (-hx, hy,  hz, 1.0, 0.1), (hx,  hy,  hz, 0.0, 0.1)]),
        ((0, -1, 0), [(-hx,-hy, -hz, 0.0, 0.0), (hx, -hy, -hz, 1.0, 0.0), (hx, -hy,  hz, 1.0, 0.1), (-hx,-hy,  hz, 0.0, 0.1)]),
    ]
    v_idx = 1
    for idx, (nrm, corners) in enumerate(faces):
        lines.append(f"vn {nrm[0]:.1f} {nrm[1]:.1f} {nrm[2]:.1f}")
        for x, y, z, u, v in corners:
            lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")
            lines.append(f"vt {u:.6f} {v:.6f}")
        vn_i = idx + 1
        a, b, c, d = v_idx, v_idx + 1, v_idx + 2, v_idx + 3
        lines.append(f"f {a}/{a}/{vn_i} {b}/{b}/{vn_i} {c}/{c}/{vn_i}")
        lines.append(f"f {a}/{a}/{vn_i} {c}/{c}/{vn_i} {d}/{d}/{vn_i}")
        v_idx += 4
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_dented_can_obj(
    out_path: Path,
    rx: float = 0.029,
    ry: float = 0.019,
    height: float = 0.095,
    segments: int = 36,
) -> None:
    """Write an oval/dented crushed soda can sleeve .obj with 360-deg UVs."""
    half_h = height * 0.5
    lines = [f"# Dented crushed beverage can sleeve", "o soda_can_sleeve"]
    rings = [(-half_h, 1.0), (-half_h * 0.3, 0.86), (half_h * 0.3, 0.92), (half_h, 1.0)]
    for z, pinch in rings:
        for i in range(segments + 1):
            theta = (2.0 * math.pi * i) / segments
            dent = 1.0 - 0.16 * max(0.0, math.sin(2.0 * theta + z * 18.0))
            x = rx * pinch * dent * math.cos(theta)
            y = ry * pinch * dent * math.sin(theta)
            lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")
    for i in range(segments + 1):
        theta = (2.0 * math.pi * i) / segments
        nx, ny = math.cos(theta) / rx, math.sin(theta) / ry
        nrm = math.hypot(nx, ny)
        lines.append(f"vn {nx/nrm:.6f} {ny/nrm:.6f} 0.000000")
    for r_idx, (z, _) in enumerate(rings):
        v_coord = r_idx / (len(rings) - 1)
        for i in range(segments + 1):
            lines.append(f"vt {i / segments:.6f} {v_coord:.6f}")
    n_ring = segments + 1
    for r_idx in range(len(rings) - 1):
        for i in range(segments):
            b0 = 1 + r_idx * n_ring + i
            b1 = b0 + 1
            t0 = b0 + n_ring
            t1 = t0 + 1
            vn0 = 1 + i
            vn1 = 1 + i + 1
            lines.append(f"f {b0}/{b0}/{vn0} {b1}/{b1}/{vn1} {t1}/{t1}/{vn1}")
            lines.append(f"f {b0}/{b0}/{vn0} {t1}/{t1}/{vn1} {t0}/{t0}/{vn0}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Branded Original Battery Label Texture Generators
# ---------------------------------------------------------------------------

def _draw_rotated_text(
    img: Image.Image,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int, int] | tuple[int, int, int],
    angle: int = 90,
) -> None:
    tmp = Image.new("RGBA", (800, 220), (0, 0, 0, 0))
    d = ImageDraw.Draw(tmp)
    d.text((10, 10), text, font=font, fill=fill)
    bbox = tmp.getbbox()
    if bbox:
        cropped = tmp.crop(bbox)
        rot = cropped.rotate(angle, expand=True)
        img.paste(rot, (xy[0] - rot.width // 2, xy[1] - rot.height // 2), rot)


def _draw_barcode(draw: ImageDraw.ImageDraw, x0: int, y0: int, w: int, h: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    draw.rectangle([x0 - 4, y0 - 4, x0 + w + 4, y0 + h + 4], fill=(245, 245, 245))
    x = x0
    while x < x0 + w - 2:
        bw = int(rng.integers(2, 6))
        if rng.random() > 0.45:
            draw.rectangle([x, y0, min(x + bw, x0 + w), y0 + h], fill=(20, 20, 22))
        x += bw + int(rng.integers(1, 3))


def _draw_datamatrix(draw: ImageDraw.ImageDraw, x0: int, y0: int, size: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    grid = 10
    cell = size // grid
    draw.rectangle([x0 - 3, y0 - 3, x0 + grid * cell + 3, y0 + grid * cell + 3], fill=(242, 244, 248))
    for r in range(grid):
        for c in range(grid):
            border = r == grid - 1 or c == 0 or (r == 0 and c % 2 == 0) or (c == grid - 1 and r % 2 == 0)
            if border or rng.random() > 0.48:
                draw.rectangle(
                    [x0 + c * cell, y0 + r * cell, x0 + (c + 1) * cell - 1, y0 + (r + 1) * cell - 1],
                    fill=(18, 20, 24),
                )


def _draw_recycling_badge(draw: ImageDraw.ImageDraw, cx: int, cy: int, r: int, color: tuple[int, int, int]) -> None:
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=3)
    f = _load_font(max(10, int(r * 0.85)), bold=True)
    draw.text((cx - r // 2 - 2, cy - r // 2), "Li", font=f, fill=color)


def make_duracell_cyl_texture(out_path: Path, size_label: str = "D", spec: str = "1.5V LR20") -> None:
    """Generate iconic Duracell Coppertop cylindrical label (1024x512)."""
    W, H = 1024, 512
    img = Image.new("RGB", (W, H), (18, 18, 20))
    draw = ImageDraw.Draw(img)

    # Top copper band (~31% of height) with subtle metallic gradient
    copper_h = int(H * 0.31)
    for y in range(copper_h):
        t = y / max(1, copper_h - 1)
        shade = 0.85 + 0.25 * math.sin(t * math.pi)
        r = min(255, int(204 * shade))
        g = min(255, int(122 * shade))
        b = min(255, int(52 * shade))
        draw.line([(0, y), (W, y)], fill=(r, g, b))

    # Crisp gold separator ring
    draw.rectangle([0, copper_h - 6, W, copper_h + 4], fill=(225, 175, 95))
    # Subtle matte black vertical sheen
    for x in range(W):
        sheen = int(12 * (0.5 + 0.5 * math.sin(2.0 * math.pi * x / W)))
        draw.line([(x, copper_h + 5), (x, H)], fill=(18 + sheen, 18 + sheen, 20 + sheen))

    # Repeat branding twice around cylinder (front + back) so it's readable from any camera angle
    f_brand = _load_font(44, bold=True)
    f_sub = _load_font(22, bold=True)
    f_small = _load_font(17, bold=False)

    for cx in (W // 4, 3 * W // 4):
        # "+" polarity inside copper zone
        draw.text((cx - 14, 24), "+", font=_load_font(44, bold=True), fill=(25, 18, 12))
        draw.text((cx - 65, 92), "COPPERTOP", font=_load_font(20, bold=True), fill=(35, 22, 10))
        # Vertical DURACELL wordmark
        _draw_rotated_text(img, (cx - 12, int(H * 0.65)), "DURACELL", f_brand, (245, 245, 245, 255), angle=90)
        # Size & chemistry badge
        draw.text((cx + 42, int(H * 0.44)), size_label, font=_load_font(44, bold=True), fill=(212, 134, 62))
        draw.text((cx + 42, int(H * 0.56)), "ALKALINE", font=f_sub, fill=(210, 210, 214))
        draw.text((cx + 42, int(H * 0.63)), spec, font=f_small, fill=(175, 175, 180))
        draw.text((cx - 88, int(H * 0.84)), "0% MERCURY ADDED", font=f_small, fill=(140, 140, 148))

    # Barcode & caution block between front and back
    _draw_barcode(draw, W // 2 - 45, int(H * 0.48), 90, 135, seed=101)
    draw.text((W // 2 - 45, int(H * 0.77)), "DO NOT RECHARGE", font=_load_font(12, bold=True), fill=(185, 185, 190))

    # Bottom rim silver-grey stripe
    draw.rectangle([0, H - 18, W, H], fill=(160, 162, 168))
    img.save(out_path)


def make_duracell_9v_texture(out_path: Path) -> None:
    """Generate iconic Duracell Coppertop 9V block battery texture (1024x512)."""
    W, H = 1024, 512
    img = Image.new("RGB", (W, H), (20, 20, 22))
    draw = ImageDraw.Draw(img)

    copper_h = int(H * 0.30)
    for y in range(copper_h):
        shade = 0.88 + 0.20 * math.sin((y / copper_h) * math.pi)
        draw.line([(0, y), (W, y)], fill=(min(255, int(208 * shade)), min(255, int(124 * shade)), min(255, int(52 * shade))))
    draw.rectangle([0, copper_h - 5, W, copper_h + 4], fill=(228, 178, 96))

    f_brand = _load_font(44, bold=True)
    f_9v = _load_font(52, bold=True)
    f_small = _load_font(18, bold=True)

    # Front (+X: u in [0, 0.35]) & Back (-X: u in [0.50, 0.85])
    for u0, u1 in [(0.0, 0.35), (0.50, 0.85)]:
        cx = int((u0 + u1) * 0.5 * W)
        draw.text((cx - 48, 45), "9V", font=f_9v, fill=(22, 16, 10))
        draw.text((cx + 32, 55), "6LR61", font=_load_font(20, bold=True), fill=(38, 24, 14))
        _draw_rotated_text(img, (cx - 18, int(H * 0.64)), "DURACELL", f_brand, (245, 245, 245, 255), angle=90)
        draw.text((cx + 30, int(H * 0.56)), "ALKALINE", font=f_small, fill=(208, 130, 58))
        draw.text((cx + 30, int(H * 0.63)), "POWER", font=f_small, fill=(200, 200, 205))
        draw.text((cx - 75, int(H * 0.86)), "+         -", font=_load_font(28, bold=True), fill=(215, 140, 68))

    # Narrow side panels (+Y: u in [0.35, 0.50], -Y: u in [0.85, 1.00])
    for u0, u1 in [(0.35, 0.50), (0.85, 1.00)]:
        cx = int((u0 + u1) * 0.5 * W)
        _draw_barcode(draw, cx - 35, int(H * 0.44), 70, 140, seed=109)
        draw.text((cx - 26, 55), "9V", font=_load_font(34, bold=True), fill=(25, 18, 12))

    draw.rectangle([0, H - 14, W, H], fill=(160, 162, 168))
    img.save(out_path)


def make_energizer_cyl_texture(out_path: Path, variant: str = "MAX_C") -> None:
    """Generate Energizer MAX C-cell or Industrial D-cell wrap texture (1024x512)."""
    W, H = 1024, 512
    is_ind = variant == "IND_D"
    img = Image.new("RGB", (W, H), (28, 28, 32))
    draw = ImageDraw.Draw(img)

    # Top brushed metallic silver-grey collar
    top_h = int(H * 0.25)
    for y in range(top_h):
        v = int(170 + 35 * math.sin((y / top_h) * math.pi))
        draw.line([(0, y), (W, y)], fill=(v, v + 3, v + 8))

    if is_ind:
        # Energizer Industrial: bold safety-yellow + black + red stripe
        draw.rectangle([0, top_h, W, int(H * 0.42)], fill=(235, 185, 22))
        draw.rectangle([0, int(H * 0.42), W, int(H * 0.46)], fill=(210, 32, 32))
    else:
        # Energizer MAX: silver + deep black + red/gold swoosh accent
        draw.rectangle([0, top_h, W, int(H * 0.38)], fill=(205, 32, 32))
        draw.rectangle([0, int(H * 0.38), W, int(H * 0.43)], fill=(242, 190, 38))

    for x in range(W):
        sheen = int(14 * (0.5 + 0.5 * math.sin(2.0 * math.pi * x / W)))
        draw.line([(x, int(H * 0.43)), (x, H)], fill=(24 + sheen, 25 + sheen, 28 + sheen))

    f_brand = _load_font(38, bold=True)
    f_badge = _load_font(42, bold=True)
    f_sub = _load_font(20, bold=True)

    for cx in (W // 4, 3 * W // 4):
        draw.text((cx - 12, 22), "+", font=_load_font(42, bold=True), fill=(25, 25, 28))
        if is_ind:
            draw.text((cx - 95, int(H * 0.28)), "INDUSTRIAL", font=_load_font(30, bold=True), fill=(20, 20, 22))
            _draw_rotated_text(img, (cx - 18, int(H * 0.70)), "Energizer", f_brand, (248, 248, 250, 255), angle=90)
            draw.text((cx + 35, int(H * 0.55)), "D", font=f_badge, fill=(238, 190, 28))
            draw.text((cx + 35, int(H * 0.67)), "EN95", font=f_sub, fill=(210, 212, 218))
            draw.text((cx + 35, int(H * 0.74)), "1.5V ALK", font=_load_font(16, bold=False), fill=(180, 182, 190))
        else:
            draw.text((cx - 48, int(H * 0.26)), "MAX", font=_load_font(40, bold=True), fill=(252, 252, 255))
            _draw_rotated_text(img, (cx - 18, int(H * 0.70)), "Energizer", f_brand, (248, 248, 250, 255), angle=90)
            draw.text((cx + 35, int(H * 0.55)), "C", font=f_badge, fill=(235, 58, 45))
            draw.text((cx + 35, int(H * 0.67)), "LR14", font=f_sub, fill=(210, 212, 218))
            draw.text((cx + 35, int(H * 0.74)), "1.5V", font=_load_font(18, bold=True), fill=(242, 190, 38))

    _draw_barcode(draw, W // 2 - 42, int(H * 0.52), 84, 125, seed=202 if not is_ind else 203)
    draw.rectangle([0, H - 18, W, H], fill=(175, 178, 184))
    img.save(out_path)


def make_panasonic_liion_texture(out_path: Path) -> None:
    """Generate authentic Panasonic NCR18650B emerald-green Li-Ion heat-shrink wrap."""
    W, H = 1024, 512
    img = Image.new("RGB", (W, H), (44, 132, 68))
    draw = ImageDraw.Draw(img)

    # Subtle satin heat-shrink cylinder shading
    for x in range(W):
        s = 0.90 + 0.14 * math.sin(2.0 * math.pi * x / W)
        draw.line([(x, 0), (x, H)], fill=(int(42 * s), int(138 * s), int(68 * s)))

    # Iconic dark-green longitudinal accent stripe + white top insulator rim
    draw.rectangle([0, 0, W, 22], fill=(240, 242, 244))  # white insulator ring
    draw.rectangle([0, 22, W, 38], fill=(22, 82, 42))
    draw.rectangle([0, H - 22, W, H], fill=(180, 184, 188))

    f_brand = _load_font(38, bold=True)
    f_code = _load_font(26, bold=True)
    f_spec = _load_font(18, bold=True)

    for cx in (W // 4, 3 * W // 4):
        _draw_rotated_text(img, (cx - 42, int(H * 0.52)), "Panasonic", f_brand, (245, 248, 245, 255), angle=90)
        _draw_rotated_text(img, (cx + 12, int(H * 0.52)), "NCR18650B", f_code, (18, 42, 22, 255), angle=90)
        draw.text((cx + 42, 75), "Li-ion", font=f_spec, fill=(242, 246, 242))
        draw.text((cx + 42, 105), "MH12210", font=_load_font(16, bold=False), fill=(215, 235, 220))
        draw.text((cx + 42, 135), "3.6V 3400mAh", font=_load_font(16, bold=True), fill=(235, 245, 235))
        draw.text((cx + 42, H - 90), "MADE IN JAPAN", font=_load_font(14, bold=True), fill=(220, 238, 224))
        _draw_recycling_badge(draw, cx + 68, int(H * 0.65), 22, (240, 245, 240))

    _draw_datamatrix(draw, W // 2 - 36, int(H * 0.42), 72, seed=301)
    img.save(out_path)


def make_samsung_liion_texture(out_path: Path, variant: str = "50E_BLUE") -> None:
    """Generate authentic Samsung SDI INR21700-50E (sky blue) or INR18650-30Q (pink) wrap."""
    W, H = 1024, 512
    if variant == "30Q_PINK":
        base = (212, 108, 128)
        dark = (128, 46, 66)
        code = "INR18650-30Q"
        cap = "3.6V 3000mAh"
        seed = 402
    else:
        base = (48, 146, 206)
        dark = (20, 74, 122)
        code = "INR21700-50E"
        cap = "3.6V 5000mAh"
        seed = 401

    img = Image.new("RGB", (W, H), base)
    draw = ImageDraw.Draw(img)

    for x in range(W):
        s = 0.90 + 0.14 * math.sin(2.0 * math.pi * x / W)
        draw.line(
            [(x, 0), (x, H)],
            fill=(min(255, int(base[0] * s)), min(255, int(base[1] * s)), min(255, int(base[2] * s))),
        )

    # White insulator collar + dark brand band
    draw.rectangle([0, 0, W, 22], fill=(244, 246, 248))
    draw.rectangle([0, 22, W, 38], fill=dark)
    draw.rectangle([0, H - 22, W, H], fill=(182, 186, 190))

    f_brand = _load_font(38, bold=True)
    f_code = _load_font(25, bold=True)
    f_spec = _load_font(17, bold=True)

    for cx in (W // 4, 3 * W // 4):
        _draw_rotated_text(img, (cx - 44, int(H * 0.52)), "SAMSUNG", f_brand, (248, 250, 255, 255), angle=90)
        _draw_rotated_text(img, (cx + 10, int(H * 0.52)), code, f_code, (18, 24, 32, 255), angle=90)
        draw.text((cx + 42, 72), "SDI 5", font=f_spec, fill=(245, 248, 252))
        draw.text((cx + 42, 102), cap, font=_load_font(16, bold=True), fill=(235, 242, 248))
        draw.text((cx + 42, 130), "LI-ION CELL", font=_load_font(14, bold=True), fill=(215, 228, 238))
        _draw_recycling_badge(draw, cx + 68, int(H * 0.64), 21, (245, 248, 252))

    _draw_datamatrix(draw, W // 2 - 36, int(H * 0.42), 72, seed=seed)
    img.save(out_path)


def make_scrap_reject_texture(out_path: Path) -> None:
    """Generate hazard-striped damaged/unrecognized battery texture for Reject chute."""
    W, H = 1024, 512
    img = Image.new("RGB", (W, H), (140, 142, 146))
    draw = ImageDraw.Draw(img)

    # Top & bottom hazard chevron bands
    stripe_w = 48
    for x in range(-H, W + H, stripe_w * 2):
        draw.polygon([(x, 0), (x + stripe_w, 0), (x + stripe_w - 90, 90), (x - 90, 90)], fill=(230, 175, 20))
        draw.polygon([(x + stripe_w, 0), (x + stripe_w * 2, 0), (x + stripe_w * 2 - 90, 90), (x + stripe_w - 90, 90)], fill=(24, 24, 26))
        draw.polygon([(x, H - 90), (x + stripe_w, H - 90), (x + stripe_w - 90, H), (x - 90, H)], fill=(230, 175, 20))
        draw.polygon([(x + stripe_w, H - 90), (x + stripe_w * 2, H - 90), (x + stripe_w * 2 - 90, H), (x + stripe_w - 90, H)], fill=(24, 24, 26))

    # Scuffed slate-grey midsection with "DAMAGED / UNKNOWN"
    for cx in (W // 4, 3 * W // 4):
        _draw_rotated_text(img, (cx - 18, int(H * 0.50)), "UNKNOWN", _load_font(40, bold=True), (240, 210, 40, 255), angle=90)
        _draw_rotated_text(img, (cx + 30, int(H * 0.50)), "REJECT / SCRAP", _load_font(22, bold=True), (230, 65, 50, 255), angle=90)

    img.save(out_path)


# ---------------------------------------------------------------------------
# Factory Environment & Signage Textures
# ---------------------------------------------------------------------------

def make_soda_can_texture(out_path: Path, variant: str = "COLA") -> None:
    """Generate crushed aluminum beverage can wrap texture (512x512)."""
    W, H = 512, 512
    bg = (195, 24, 28) if variant == "COLA" else (24, 92, 188)
    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, W, 38], fill=(195, 198, 204))
    draw.rectangle([0, H - 38, W, H], fill=(195, 198, 204))
    draw.polygon([(0, 140), (W, 210), (W, 280), (0, 210)], fill=(242, 244, 248))
    label = "COLA" if variant == "COLA" else "SODA"
    for cx in (128, 384):
        _draw_rotated_text(img, (cx, 250), label, _load_font(54, bold=True), (245, 245, 250, 255), angle=90)
    img.save(out_path)


def make_cardboard_texture(out_path: Path) -> None:
    """Generate torn brown corrugated cardboard scrap texture with packing tape."""
    W, H = 512, 512
    rng = np.random.default_rng(505)
    base = np.zeros((H, W, 3), dtype=np.float32)
    base[:, :, 0] = 168
    base[:, :, 1] = 128
    base[:, :, 2] = 82
    # Corrugated ribs + paper fiber speckle
    ribs = 8.0 * np.sin(np.arange(W)[None, :, None] * 0.28)
    noise = rng.normal(0.0, 7.0, size=(H, W, 1))
    arr = np.clip(base + ribs + noise, 95, 210).astype(np.uint8)
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    # Packing tape strip across corner
    draw.polygon([(0, 40), (W, 120), (W, 195), (0, 115)], fill=(208, 178, 118))
    draw.text((40, 250), "FRAGILE / RECYCLE", font=_load_font(34, bold=True), fill=(52, 36, 22))
    draw.rectangle([32, 315, 220, 395], outline=(48, 34, 20), width=4)
    draw.text((48, 336), "CARTON", font=_load_font(32, bold=True), fill=(48, 34, 20))
    img.save(out_path)


def make_wrapper_texture(out_path: Path) -> None:
    """Generate crumpled colorful plastic snack/foil wrapper trash texture."""
    W, H = 512, 512
    img = Image.new("RGB", (W, H), (225, 165, 24))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, W, 85], fill=(195, 34, 34))
    draw.rectangle([0, H - 85, W, H], fill=(195, 34, 34))
    draw.polygon([(0, 150), (W, 220), (W, 350), (0, 280)], fill=(38, 112, 198))
    draw.text((68, 210), "SNACK WRAP", font=_load_font(48, bold=True), fill=(250, 248, 240))
    draw.text((110, 390), "PLASTIC WASTE", font=_load_font(30, bold=True), fill=(35, 28, 18))
    img.save(out_path)


def make_pcb_scrap_texture(out_path: Path) -> None:
    """Generate e-waste broken green circuit board scrap texture."""
    W, H = 512, 512
    img = Image.new("RGB", (W, H), (24, 96, 48))
    draw = ImageDraw.Draw(img)
    rng = np.random.default_rng(606)
    # Copper/gold traces
    for _ in range(36):
        x0, y0 = int(rng.integers(20, W - 80)), int(rng.integers(20, H - 80))
        x1, y1 = x0 + int(rng.integers(-90, 90)), y0 + int(rng.integers(-90, 90))
        draw.line([(x0, y0), (x1, y1)], fill=(96, 175, 102), width=4)
        draw.ellipse([x0 - 5, y0 - 5, x0 + 5, y0 + 5], fill=(215, 178, 68))
    # IC black chips & gold edge fingers
    draw.rectangle([140, 140, 270, 270], fill=(24, 24, 28), outline=(195, 198, 205), width=3)
    draw.rectangle([310, 280, 410, 370], fill=(24, 24, 28), outline=(195, 198, 205), width=3)
    for x in range(40, W - 40, 24):
        draw.rectangle([x, H - 36, x + 14, H - 8], fill=(224, 182, 58))
    img.save(out_path)


def make_bottle_label_texture(out_path: Path) -> None:
    """Generate plastic water bottle wrap label texture."""
    W, H = 512, 256
    img = Image.new("RGB", (W, H), (28, 132, 214))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 30, W, H - 30], fill=(238, 246, 252))
    draw.text((42, 75), "SPRING WATER", font=_load_font(46, bold=True), fill=(18, 92, 168))
    draw.text((135, 145), "PET 1 • 500mL", font=_load_font(28, bold=True), fill=(42, 135, 198))
    img.save(out_path)


def make_factory_floor_texture(out_path: Path) -> None:
    """Generate realistic epoxied industrial concrete floor tile texture (1024x1024)."""
    W, H = 1024, 1024
    rng = np.random.default_rng(77)
    base = np.full((H, W, 3), 78, dtype=np.float32)
    # Concrete speckle grain
    noise = rng.normal(0.0, 4.5, size=(H, W, 1))
    arr = np.clip(base + noise, 55, 105).astype(np.uint8)
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)

    # Subtle epoxy expansion joint grid (2x2 tiles per repeat)
    for pos in (0, 512):
        draw.line([(pos, 0), (pos, H)], fill=(52, 56, 62), width=4)
        draw.line([(0, pos), (W, pos)], fill=(52, 56, 62), width=4)
        draw.line([(pos + 4, 0), (pos + 4, H)], fill=(92, 96, 102), width=1)
        draw.line([(0, pos + 4), (W, pos + 4)], fill=(92, 96, 102), width=1)

    img.save(out_path)


def make_conveyor_belt_texture(out_path: Path) -> None:
    """Generate ribbed/chevron industrial PVC conveyor belt texture (512x1024)."""
    W, H = 512, 1024
    rng = np.random.default_rng(88)
    base = np.full((H, W, 3), 36, dtype=np.float32)
    noise = rng.normal(0.0, 3.0, size=(H, W, 1))
    arr = np.clip(base + noise, 22, 54).astype(np.uint8)
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)

    # Edge guide stripes (subtle safety yellow/blue edge track lines)
    draw.rectangle([16, 0, 26, H], fill=(55, 95, 130))
    draw.rectangle([W - 26, 0, W - 16, H], fill=(55, 95, 130))

    # Molded rubber chevron grip cleats along belt travel
    step = 64
    cx = W // 2
    for y in range(-step, H + step, step):
        pts_top = [(34, y), (cx, y + 26), (W - 34, y), (W - 34, y + 10), (cx, y + 36), (34, y + 10)]
        draw.polygon(pts_top, fill=(56, 60, 66))
        draw.line([(34, y + 10), (cx, y + 36), (W - 34, y + 10)], fill=(22, 24, 28), width=2)

    img.save(out_path)


def make_bin_placard_texture(
    out_path: Path,
    bin_title: str,
    brand_name: str,
    chemistry: str,
    accent_rgb: tuple[int, int, int],
) -> None:
    """Generate crisp industrial sorting bin front label placard (512x256)."""
    W, H = 512, 256
    img = Image.new("RGB", (W, H), (242, 244, 248))
    draw = ImageDraw.Draw(img)

    # Colored header bar
    draw.rectangle([0, 0, W, 74], fill=accent_rgb)
    draw.rectangle([6, 6, W - 6, H - 6], outline=(35, 38, 45), width=4)

    # Choose header text contrast
    lum = 0.299 * accent_rgb[0] + 0.587 * accent_rgb[1] + 0.114 * accent_rgb[2]
    hdr_fg = (18, 20, 24) if lum > 155 else (248, 250, 252)

    draw.text((22, 16), bin_title, font=_load_font(38, bold=True), fill=hdr_fg)
    draw.text((22, 98), brand_name, font=_load_font(46, bold=True), fill=(20, 22, 28))
    draw.text((22, 168), chemistry, font=_load_font(26, bold=True), fill=(72, 78, 90))
    draw.rectangle([22, 212, W - 22, 228], fill=accent_rgb)

    img.save(out_path)


def make_control_panel_texture(out_path: Path) -> None:
    """Generate WISERLI-ATAL-C1.1 industrial controller cabinet front panel (512x512)."""
    W, H = 512, 512
    img = Image.new("RGB", (W, H), (54, 58, 66))
    draw = ImageDraw.Draw(img)

    # Border & top brand plate
    draw.rectangle([16, 16, W - 16, H - 16], outline=(110, 116, 128), width=4)
    draw.rectangle([28, 28, W - 28, 118], fill=(170, 22, 24))
    draw.text((48, 44), "WISERLI-ATAL", font=_load_font(40, bold=True), fill=(248, 248, 250))
    draw.text((48, 88), "BATTERY SORTING CELL CONTROLLER", font=_load_font(16, bold=True), fill=(240, 215, 215))

    # Simulated HMI screen
    draw.rectangle([42, 146, W - 42, 326], fill=(18, 28, 42), outline=(140, 150, 165), width=4)
    draw.text((62, 166), "AUTO SORT: READY", font=_load_font(26, bold=True), fill=(52, 225, 118))
    draw.text((62, 210), "CONVEYOR: 0.12 m/s", font=_load_font(20, bold=False), fill=(185, 215, 245))
    draw.text((62, 242), "VISION OCR: ACTIVE", font=_load_font(20, bold=False), fill=(185, 215, 245))
    draw.text((62, 274), "BINS 1-4: ONLINE", font=_load_font(20, bold=False), fill=(245, 195, 65))

    # High-voltage warning triangle
    draw.polygon([(95, 365), (50, 445), (140, 445)], fill=(235, 190, 24), outline=(20, 20, 22))
    draw.text((88, 392), "!", font=_load_font(40, bold=True), fill=(20, 20, 22))
    draw.text((165, 392), "400V 3-PHASE\nMAIN DISCONNECT", font=_load_font(20, bold=True), fill=(220, 224, 230))

    img.save(out_path)


def write_uv_quad_obj(
    out_path: Path,
    width: float,
    height: float,
    u_repeat: float = 1.0,
    v_repeat: float = 1.0,
    plane: str = "xz",
) -> None:
    """Write a single-sided UV-mapped rectangular panel/quad .obj for crisp signage or belt skin.

    plane='xz': faces +Y normal, width along +X, height along +Z (great for vertical placards).
    plane='xy': faces +Z normal, width along +X, height along +Y (great for conveyor belt top).
    """
    hw, hh = width * 0.5, height * 0.5
    if plane == "xy":
        verts = [(-hw, -hh, 0.0), (hw, -hh, 0.0), (hw, hh, 0.0), (-hw, hh, 0.0)]
        nrm = (0.0, 0.0, 1.0)
    else:
        # Faces -Y (front toward -Y when bin faces outward, or +Y when rotated)
        verts = [(-hw, 0.0, -hh), (hw, 0.0, -hh), (hw, 0.0, hh), (-hw, 0.0, hh)]
        nrm = (0.0, -1.0, 0.0)

    uvs = [(0.0, 0.0), (u_repeat, 0.0), (u_repeat, v_repeat), (0.0, v_repeat)]
    lines = [f"# UV-mapped quad ({width:.4f} x {height:.4f}, plane={plane})", "o quad"]
    lines.append(f"vn {nrm[0]:.1f} {nrm[1]:.1f} {nrm[2]:.1f}")
    for (x, y, z), (u, v) in zip(verts, uvs):
        lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")
        lines.append(f"vt {u:.6f} {v:.6f}")
    lines.append("f 1/1/1 2/2/1 3/3/1")
    lines.append("f 1/1/1 3/3/1 4/4/1")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    TEX_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Cylindrical & prismatic UV-mapped meshes (exact real-world SI dimensions)
    write_uv_cylinder_sleeve_obj(MESH_DIR / "sleeve_d_cell.obj", radius=0.0171, height=0.0565, segments=48)
    write_uv_cylinder_sleeve_obj(MESH_DIR / "sleeve_c_cell.obj", radius=0.0131, height=0.0455, segments=48)
    write_uv_cylinder_sleeve_obj(MESH_DIR / "sleeve_18650.obj", radius=0.0093, height=0.0622, segments=40)
    write_uv_cylinder_sleeve_obj(MESH_DIR / "sleeve_21700.obj", radius=0.01085, height=0.0670, segments=40)
    write_uv_cylinder_sleeve_obj(MESH_DIR / "sleeve_scrap.obj", radius=0.0131, height=0.0510, segments=40)
    write_uv_box_obj(MESH_DIR / "casing_9v.obj", sx=0.0265, sy=0.0175, sz=0.0435)

    # UV-mapped flat panels for signage & conveyor belt surface
    write_uv_quad_obj(MESH_DIR / "placard_bin.obj", width=0.145, height=0.072, u_repeat=1.0, v_repeat=1.0, plane="xz")
    write_uv_quad_obj(MESH_DIR / "placard_reject.obj", width=0.230, height=0.115, u_repeat=1.0, v_repeat=1.0, plane="xz")
    write_uv_quad_obj(MESH_DIR / "panel_control.obj", width=0.310, height=0.310, u_repeat=1.0, v_repeat=1.0, plane="xz")
    write_uv_quad_obj(MESH_DIR / "conveyor_belt_skin.obj", width=0.214, height=1.800, u_repeat=1.0, v_repeat=6.0, plane="xy")

    # Cluttered Garbage Meshes
    write_dented_can_obj(MESH_DIR / "garbage_soda_can.obj", rx=0.029, ry=0.019, height=0.095)
    write_uv_cylinder_sleeve_obj(MESH_DIR / "garbage_bottle_label.obj", radius=0.0255, height=0.044, segments=32)
    write_uv_flat_box_obj(MESH_DIR / "garbage_cardboard.obj", sx=0.092, sy=0.064, sz=0.008)
    write_uv_flat_box_obj(MESH_DIR / "garbage_wrapper.obj", sx=0.076, sy=0.052, sz=0.011)
    write_uv_flat_box_obj(MESH_DIR / "garbage_pcb.obj", sx=0.068, sy=0.046, sz=0.004)

    # 2. Original Brand Battery Textures
    make_duracell_cyl_texture(TEX_DIR / "bat_duracell_d.png", size_label="D", spec="1.5V LR20")
    make_duracell_9v_texture(TEX_DIR / "bat_duracell_9v.png")
    make_energizer_cyl_texture(TEX_DIR / "bat_energizer_max_c.png", variant="MAX_C")
    make_energizer_cyl_texture(TEX_DIR / "bat_energizer_ind_d.png", variant="IND_D")
    make_panasonic_liion_texture(TEX_DIR / "bat_panasonic_18650.png")
    make_samsung_liion_texture(TEX_DIR / "bat_samsung_21700_blue.png", variant="50E_BLUE")
    make_samsung_liion_texture(TEX_DIR / "bat_samsung_18650_pink.png", variant="30Q_PINK")
    make_scrap_reject_texture(TEX_DIR / "bat_scrap_reject.png")

    # 3. Factory Floor, Belt, Signage & Controller Textures
    make_factory_floor_texture(TEX_DIR / "factory_floor.png")
    make_conveyor_belt_texture(TEX_DIR / "conveyor_belt.png")
    make_control_panel_texture(TEX_DIR / "control_panel.png")

    # 4. Realistic Garbage Material Textures
    make_soda_can_texture(TEX_DIR / "garbage_soda_red.png", variant="COLA")
    make_soda_can_texture(TEX_DIR / "garbage_soda_blue.png", variant="SODA")
    make_cardboard_texture(TEX_DIR / "garbage_cardboard.png")
    make_wrapper_texture(TEX_DIR / "garbage_wrapper.png")
    make_pcb_scrap_texture(TEX_DIR / "garbage_pcb.png")
    make_bottle_label_texture(TEX_DIR / "garbage_bottle_label.png")

    make_bin_placard_texture(
        TEX_DIR / "bin_label_duracell.png",
        bin_title="BIN 01 • ALKALINE",
        brand_name="DURACELL",
        chemistry="D (LR20) / 9V (6LR61)",
        accent_rgb=(204, 120, 48),
    )
    make_bin_placard_texture(
        TEX_DIR / "bin_label_energizer.png",
        bin_title="BIN 02 • ALKALINE",
        brand_name="ENERGIZER",
        chemistry="MAX C / INDUSTRIAL D",
        accent_rgb=(208, 42, 38),
    )
    make_bin_placard_texture(
        TEX_DIR / "bin_label_panasonic.png",
        bin_title="BIN 03 • LI-ION",
        brand_name="PANASONIC",
        chemistry="NCR18650B (3.6V)",
        accent_rgb=(42, 148, 72),
    )
    make_bin_placard_texture(
        TEX_DIR / "bin_label_samsung.png",
        bin_title="BIN 04 • LI-ION",
        brand_name="SAMSUNG SDI",
        chemistry="INR21700 / 18650-30Q",
        accent_rgb=(44, 134, 204),
    )
    make_bin_placard_texture(
        TEX_DIR / "bin_label_reject.png",
        bin_title="END LINE • WASTE",
        brand_name="GARBAGE / REJECT",
        chemistry="NON-BATTERY DEBRIS",
        accent_rgb=(228, 174, 22),
    )

    print(f"Generated factory meshes in: {MESH_DIR}")
    print(f"Generated factory textures in: {TEX_DIR}")


if __name__ == "__main__":
    main()
