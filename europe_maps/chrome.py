#!/usr/bin/env python3
"""
Logos, Unified Chrome, Edge-Aligned Colorbars, City & Mountain Labels,
Collision-Free Contour & H/L Placement, Two-Tier Wind Arrows & Atomic Image Saving
for Europe & Greece Synoptic Maps.
"""

import datetime as dt
import math
import os
import threading
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.collections import LineCollection, PolyCollection
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter, minimum_filter

from .grid import BaseEuropeProjector, FIG_DPI, LOGO_PATH, SQLOGO_PATH
from .palettes import (
    ARCTIC_POLAR_CITIES,
    ARCTIC_POLAR_MOUNTAINS,
    EURO_ATLANTIC_CITIES,
    EURO_ATLANTIC_MOUNTAINS,
    EUROPE_CITIES,
    EUROPE_MOUNTAINS,
    GREECE_CITIES,
    GREECE_MOUNTAINS,
)

SUPPORTED_IMG_FORMATS = ("png8", "png", "webp", "webp_lossless")


def image_ext_for_format(img_format: str) -> str:
    if img_format in ("webp", "webp_lossless"):
        return ".webp"
    return ".png"


# ---------------------------------------------------------------------------
# Logos & Renderer Utilities
# ---------------------------------------------------------------------------
def load_contrasted_logo(path: Path, neutral_gamma: float = 4.5) -> np.ndarray:
    im = Image.open(path).convert("RGBA")
    bbox = im.getbbox()
    if bbox:
        im = im.crop(bbox)
    arr = np.array(im, dtype=np.float32)
    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3:4]
    mx = rgb.max(axis=2)
    mn = rgb.min(axis=2)
    sat = np.where(mx > 0.0, (mx - mn) / np.maximum(mx, 1.0), 0.0)
    w_vivid = np.clip((sat - 0.35) / 0.15, 0.0, 1.0)[:, :, None]
    norm = np.clip(rgb / 255.0, 0.0, 1.0)
    dark_neutral = np.power(norm, neutral_gamma) * 255.0
    rich_vivid = np.power(norm, 1.15) * 255.0
    out_rgb = np.clip((1.0 - w_vivid) * dark_neutral + w_vivid * rich_vivid, 0.0, 255.0)
    return np.concatenate([out_rgb, alpha], axis=2).astype(np.uint8)


class MapTemplateCache:
    def __init__(self) -> None:
        self.sqlogo = np.array(Image.open(SQLOGO_PATH).convert("RGBA")) if SQLOGO_PATH.exists() else None
        self.logo = load_contrasted_logo(LOGO_PATH) if LOGO_PATH.exists() else None


def _get_agg_renderer(fig, ax):
    """Return Agg renderer without triggering a full figure rasterization unless needed."""
    ax.apply_aspect()
    try:
        renderer = fig.canvas.get_renderer()
        if renderer is not None:
            return renderer
    except Exception:
        pass
    fig.canvas.draw()
    return fig.canvas.get_renderer()


def _boxes_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return not (a[1] < b[0] or a[0] > b[1] or a[3] < b[2] or a[2] > b[3])


def _box_overlap_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    dx = min(a[1], b[1]) - max(a[0], b[0])
    dy = min(a[3], b[3]) - max(a[2], b[2])
    if dx <= 0.0 or dy <= 0.0:
        return 0.0
    return dx * dy


def _text_window_box(
    txt_obj, renderer, px_per_pt: float, pad_px: float = 0.0,
) -> tuple[float, float, float, float]:
    """Return rendered window box of `txt_obj`, taking union of stroked glyph halo and bbox patch."""
    t_bb = txt_obj.get_window_extent(renderer)
    stroke_pad = max(
        (
            0.5 * float(gc["linewidth"]) * px_per_pt
            for eff in (txt_obj.get_path_effects() or ())
            for gc in (getattr(eff, "_gc", None),)
            if isinstance(gc, dict) and gc.get("linewidth")
        ),
        default=0.0,
    )
    x0 = float(t_bb.x0) - stroke_pad
    x1 = float(t_bb.x1) + stroke_pad
    y0 = float(t_bb.y0) - stroke_pad
    y1 = float(t_bb.y1) + stroke_pad
    patch = txt_obj.get_bbox_patch()
    if patch is not None:
        txt_obj.update_bbox_position_size(renderer)
        p_bb = patch.get_window_extent(renderer)
        ec = patch.get_edgecolor()
        edge_pad = 0.5 * float(patch.get_linewidth() or 0.0) * px_per_pt if (len(ec) >= 4 and ec[3] > 0.0) else 0.0
        x0 = min(x0, float(p_bb.x0) - edge_pad)
        x1 = max(x1, float(p_bb.x1) + edge_pad)
        y0 = min(y0, float(p_bb.y0) - edge_pad)
        y1 = max(y1, float(p_bb.y1) + edge_pad)
    return (x0 - pad_px, x1 + pad_px, y0 - pad_px, y1 + pad_px)


def _measure_label_rel_box(
    fig,
    renderer,
    px_per_pt: float,
    text: str,
    fontsize: float,
    fontweight: str = "bold",
    bbox_kw: dict[str, Any] | None = None,
    stroke_lw: float | None = None,
    pad_px: float = 0.0,
) -> tuple[float, float, float, float]:
    """Measure exact signed pixel offsets `(dx0, dx1, dy0, dy1)` around `(0, 0)` for a centered label."""
    t = Text(0.0, 0.0, text, fontsize=fontsize, fontweight=fontweight, ha="center", va="center", bbox=bbox_kw)
    t.set_figure(fig)
    t_bb = t.get_window_extent(renderer)
    stroke_pad = 0.5 * float(stroke_lw) * px_per_pt if stroke_lw else 0.0
    x0 = float(t_bb.x0) - stroke_pad
    x1 = float(t_bb.x1) + stroke_pad
    y0 = float(t_bb.y0) - stroke_pad
    y1 = float(t_bb.y1) + stroke_pad
    if bbox_kw is not None:
        patch = t.get_bbox_patch()
        if patch is not None:
            t.update_bbox_position_size(renderer)
            p_bb = patch.get_window_extent(renderer)
            ec = patch.get_edgecolor()
            edge_pad = 0.5 * float(patch.get_linewidth() or 0.0) * px_per_pt if (len(ec) >= 4 and ec[3] > 0.0) else 0.0
            x0 = min(x0, float(p_bb.x0) - edge_pad)
            x1 = max(x1, float(p_bb.x1) + edge_pad)
            y0 = min(y0, float(p_bb.y0) - edge_pad)
            y1 = max(y1, float(p_bb.y1) + edge_pad)
    return (x0 - pad_px, x1 + pad_px, y0 - pad_px, y1 + pad_px)


def _format_contour_level(lev: Any, fmt: Any, levels: Any = None) -> str:
    if isinstance(lev, str):
        return lev
    if isinstance(lev, (int, float, np.number)) and float(lev) == 0.0:
        lev = 0.0
    if isinstance(fmt, dict):
        if lev in fmt:
            return str(fmt[lev])
        flev = float(lev)
        for k, v in fmt.items():
            try:
                if math.isclose(float(k), flev, rel_tol=0.0, abs_tol=1e-6):
                    return str(v)
            except (TypeError, ValueError):
                continue
        return f"{flev:g}"
    if callable(getattr(fmt, "format_ticks", None)):
        return str(fmt.format_ticks([*levels, lev] if levels is not None else [lev])[-1])
    if callable(fmt):
        return str(fmt(lev))
    return str(fmt % lev)


def _collect_obstacle_boxes(fig, ax, proj: BaseEuropeProjector, pad_px: float = 5.0) -> list[tuple[float, float, float, float]]:
    renderer = _get_agg_renderer(fig, ax)
    ax_bb = ax.bbox
    w_px, h_px = max(1.0, float(ax_bb.width)), max(1.0, float(ax_bb.height))
    px_per_pt = fig.dpi / 72.0

    obs_boxes: list[tuple[float, float, float, float]] = [
        (ax_bb.x0, ax_bb.x0 + 0.30 * w_px, ax_bb.y0 + 0.89 * h_px, ax_bb.y1),
        (ax_bb.x0, ax_bb.x0 + 0.22 * w_px, ax_bb.y0, ax_bb.y0 + 0.11 * h_px),
    ]
    if proj.view_name in ("greece_zoom", "arctic_polar"):
        obs_boxes.append((ax_bb.x0 + 0.56 * w_px, ax_bb.x1, ax_bb.y0, ax_bb.y0 + 0.11 * h_px))

    for txt_obj in ax.texts:
        if not txt_obj.get_visible() or not txt_obj.get_text():
            continue
        obs_boxes.append(_text_window_box(txt_obj, renderer, px_per_pt, pad_px=pad_px))

    for ln in ax.lines:
        xd, yd = ln.get_xdata(), ln.get_ydata()
        if len(xd) == 1:
            cx, cy = ax.transData.transform((float(xd[0]), float(yd[0])))
            r = 0.5 * (float(ln.get_markersize()) + float(ln.get_markeredgewidth() or 0.0)) * px_per_pt + pad_px
            obs_boxes.append((cx - r, cx + r, cy - r, cy + r))

    return obs_boxes


# ---------------------------------------------------------------------------
# Contour Labels & Pressure Centers
# ---------------------------------------------------------------------------
def _place_clean_clabels(
    ax,
    proj: BaseEuropeProjector,
    cs,
    fmt: Any = "%d",
    fontsize: float = 7.2,
    color: str = "white",
    stroke_color: str = "black",
    inline: bool = False,
    inline_spacing: float = 4.0,
    min_tot_px: float = 65.0,
    min_sep_px: float = 54.0,
    same_seg_sep_px: float = 150.0,
    long_seg_px: float = 420.0,
    max_per_seg: int = 2,
    box_pill: bool = False,
    stroke_lw: float | None = 2.3,
    zorder: int = 12,
    char_count: int = 4,
) -> list:
    """
    Place upright contour labels along unobstructed interior curve points away from edges, badges, cities, and H/L.
    Contour paths are never sliced (even if `inline=True` is passed) so closed and steep contours stay continuous.
    """
    del inline, inline_spacing, char_count
    fig = ax.figure
    renderer = _get_agg_renderer(fig, ax)
    obs_boxes = _collect_obstacle_boxes(fig, ax, proj, pad_px=3.0)
    ax_bb = ax.bbox
    px_per_pt = fig.dpi / 72.0
    inv = ax.transData.inverted()

    if box_pill:
        bbox_kw: dict[str, Any] | None = dict(
            boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor="#475569", linewidth=0.55, alpha=0.92,
        )
        path_effects = None
        eff_stroke_lw: float | None = None
    elif stroke_lw is None:
        bbox_kw = None
        path_effects = None
        eff_stroke_lw = None
    else:
        bbox_kw = None
        path_effects = [pe.withStroke(linewidth=stroke_lw, foreground=stroke_color)]
        eff_stroke_lw = float(stroke_lw)

    size_cache: dict[str, tuple[float, float, float, float]] = {}
    placements: list[tuple[float, float, str]] = []
    placed_boxes: list[tuple[float, float, float, float, float, float]] = []

    def _clear_pt(
        px: float,
        py: float,
        rel_box: tuple[float, float, float, float],
        seg_pts: list[tuple[float, float]],
    ) -> tuple[float, float, float, float] | None:
        box = (px + rel_box[0], px + rel_box[1], py + rel_box[2], py + rel_box[3])
        if box[0] < ax_bb.x0 + 12.0 or box[1] > ax_bb.x1 - 12.0 or box[2] < ax_bb.y0 + 12.0 or box[3] > ax_bb.y1 - 12.0:
            return None
        if proj.view_name == "arctic_polar":
            corners = inv.transform([(box[0], box[2]), (box[0], box[3]), (box[1], box[2]), (box[1], box[3])])
            if any(math.hypot(float(cx), float(cy)) > 0.975 for cx, cy in corners):
                return None
        if any(_boxes_overlap(box, ob) for ob in obs_boxes):
            return None
        if any(math.hypot(px - sx, py - sy) < same_seg_sep_px for sx, sy in seg_pts):
            return None
        for bx0, bx1, by0, by1, qx, qy in placed_boxes:
            if _boxes_overlap(box, (bx0, bx1, by0, by1)) or math.hypot(px - qx, py - qy) < min_sep_px:
                return None
        return box

    cand_fracs = (0.50, 0.36, 0.64, 0.24, 0.76, 0.14, 0.86, 0.43, 0.57, 0.30, 0.70, 0.19, 0.81, 0.06, 0.94)
    for lev, segs in zip(cs.levels, cs.allsegs):
        lbl_str = _format_contour_level(lev, fmt, cs.levels)
        if not lbl_str:
            continue
        rel_box = size_cache.get(lbl_str)
        if rel_box is None:
            rel_box = _measure_label_rel_box(
                fig, renderer, px_per_pt, lbl_str, fontsize=fontsize, fontweight="bold",
                bbox_kw=bbox_kw, stroke_lw=eff_stroke_lw, pad_px=3.0,
            )
            size_cache[lbl_str] = rel_box
        for seg in segs:
            if len(seg) < 4:
                continue
            disp = ax.transData.transform(seg)
            dl = np.hypot(np.diff(disp[:, 0]), np.diff(disp[:, 1]))
            cum = np.concatenate([[0.0], np.cumsum(dl)])
            tot = float(cum[-1])
            if tot < min_tot_px:
                continue
            n_want = max_per_seg if (max_per_seg > 1 and tot > long_seg_px) else 1
            seg_pts: list[tuple[float, float]] = []
            for fr in cand_fracs:
                s_target = fr * tot
                idx = min(len(disp) - 2, max(0, int(np.searchsorted(cum, s_target, side="right")) - 1))
                seg_dl = float(dl[idx])
                if seg_dl > 1e-9:
                    t_frac = (s_target - float(cum[idx])) / seg_dl
                    px = float(disp[idx, 0] + t_frac * (disp[idx + 1, 0] - disp[idx, 0]))
                    py = float(disp[idx, 1] + t_frac * (disp[idx + 1, 1] - disp[idx, 1]))
                else:
                    px, py = float(disp[idx, 0]), float(disp[idx, 1])
                box = _clear_pt(px, py, rel_box, seg_pts)
                if box is not None:
                    seg_pts.append((px, py))
                    placed_boxes.append((box[0], box[1], box[2], box[3], px, py))
                    xd, yd = inv.transform((px, py))
                    placements.append((float(xd), float(yd), lbl_str))
                    if len(seg_pts) >= n_want:
                        break

    texts: list = []
    for xd, yd, lbl_str in placements:
        kw: dict[str, Any] = dict(
            fontsize=fontsize, fontweight="bold", color=color,
            ha="center", va="center", rotation=0, zorder=zorder, clip_on=True,
        )
        if bbox_kw is not None:
            kw["bbox"] = bbox_kw
        if path_effects is not None:
            kw["path_effects"] = path_effects
        texts.append(ax.text(xd, yd, lbl_str, **kw))
    return texts


def _find_centers(
    field: np.ndarray, kind: str, threshold: float, nbr: int, prominence: float,
    min_sep_cells: float, margin_x: int, margin_y: int, nx: int, ny: int,
) -> list[tuple[int, int, float]]:
    from scipy.ndimage import gaussian_filter

    if kind == "max":
        loc = (maximum_filter(field, size=nbr) == field) & (field >= threshold)
        env = gaussian_filter(field, sigma=nbr / 2.0)
        prom_ok = (field - env) >= prominence
    else:
        loc = (minimum_filter(field, size=nbr) == field) & (field <= threshold)
        env = gaussian_filter(field, sigma=nbr / 2.0)
        prom_ok = (env - field) >= prominence
    ys, xs = np.where(loc & prom_ok)
    cands = [
        (iy, ix, float(field[iy, ix]))
        for iy, ix in zip(ys, xs)
        if margin_x <= ix < nx - margin_x and margin_y <= iy < ny - margin_y
    ]
    cands.sort(key=lambda c: -c[2] if kind == "max" else c[2])
    kept: list[tuple[int, int, float]] = []
    for c in cands:
        if all(math.hypot(c[0] - k[0], c[1] - k[1]) >= min_sep_cells for k in kept):
            kept.append(c)
    return kept


def _place_hl_markers(
    ax,
    proj: BaseEuropeProjector,
    det: np.ndarray,
    src: np.ndarray,
    specs: tuple[tuple[str, str, str, str, float, float], ...],
    r_px: int,
    letter_fs: float,
    val_fs: float,
    nbr: int,
    min_sep: float,
    margin_x: int,
    margin_y: int,
    limit_per_kind: int | None = None,
    disc_mask: np.ndarray | None = None,
) -> None:
    """Place collision-nudged H/L markers and central value badges for MSLP or Z10 fields."""
    stroke_w = [pe.withStroke(linewidth=2.6, foreground="white")]
    val_bbox_kw = dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88)
    fig = ax.figure
    renderer = _get_agg_renderer(fig, ax)
    obs_boxes = _collect_obstacle_boxes(fig, ax, proj, pad_px=3.0)
    ax_bb = ax.bbox
    px_per_pt = fig.dpi / 72.0
    inv_data = ax.transData.inverted()
    dpi_scale = px_per_pt / (200.0 / 72.0)

    nudge_offsets_px: list[tuple[float, float]] = [(0.0, 0.0)]
    for r_base in (16.0, 26.0, 38.0, 50.0, 64.0, 78.0):
        rn = r_base * dpi_scale
        dn = 0.72 * rn
        nudge_offsets_px.extend([
            (0.0, rn), (0.0, -rn), (rn, 0.0), (-rn, 0.0),
            (dn, dn), (-dn, dn), (dn, -dn), (-dn, -dn),
        ])

    def _in_bounds(box: tuple[float, float, float, float]) -> bool:
        if box[0] < ax_bb.x0 + 8.0 or box[1] > ax_bb.x1 - 8.0 or box[2] < ax_bb.y0 + 8.0 or box[3] > ax_bb.y1 - 8.0:
            return False
        if disc_mask is not None:
            corners = inv_data.transform([(box[0], box[2]), (box[0], box[3]), (box[1], box[2]), (box[1], box[3])])
            if any(math.hypot(float(cx), float(cy)) > 0.96 for cx, cy in corners):
                return False
        return True

    hl_size_cache: dict[tuple[str, float, bool], tuple[float, float, float, float]] = {}

    for kind, letter, c_main, c_val, thr, prom in specs:
        centers = _find_centers(
            det, kind, thr, nbr, prominence=prom,
            min_sep_cells=min_sep, margin_x=margin_x,
            margin_y=margin_y, nx=proj.grid_nx, ny=proj.grid_ny,
        )
        l_rel = hl_size_cache.get((letter, letter_fs, False))
        if l_rel is None:
            l_rel = _measure_label_rel_box(
                fig, renderer, px_per_pt, letter, fontsize=letter_fs, fontweight="bold",
                bbox_kw=None, stroke_lw=2.6, pad_px=2.0,
            )
            hl_size_cache[(letter, letter_fs, False)] = l_rel

        placed_kind = 0
        for iy, ix, _ in centers:
            if disc_mask is not None and not disc_mask[iy, ix]:
                continue
            x_pos = float(proj.x_1d[ix])
            y_pos = float(proj.y_1d[iy])
            if disc_mask is not None and math.hypot(x_pos, y_pos) > 0.88:
                continue

            y0_w = max(0, iy - r_px)
            y1_w = min(proj.grid_ny, iy + r_px + 1)
            x0_w = max(0, ix - r_px)
            x1_w = min(proj.grid_nx, ix + r_px + 1)
            patch_arr = src[y0_w:y1_w, x0_w:x1_w]
            raw_ext = float(np.nanmax(patch_arr) if kind == "max" else np.nanmin(patch_arr))
            val = int(round(raw_ext))
            val_str = f"{val}"

            v_rel = hl_size_cache.get((val_str, val_fs, True))
            if v_rel is None:
                v_rel = _measure_label_rel_box(
                    fig, renderer, px_per_pt, val_str, fontsize=val_fs, fontweight="bold",
                    bbox_kw=val_bbox_kw, stroke_lw=2.6, pad_px=2.0,
                )
                hl_size_cache[(val_str, val_fs, True)] = v_rel

            cx0, cy0 = ax.transData.transform((x_pos, y_pos))
            dy_l_px = float(ax.transData.transform((x_pos, y_pos + proj.hl_dy_letter))[1] - cy0)
            dy_v_px = float(ax.transData.transform((x_pos, y_pos + proj.hl_dy_val))[1] - cy0)

            chosen: tuple[float, float, tuple[float, float, float, float], tuple[float, float, float, float]] | None = None
            pass2_cand: tuple[float, float, tuple[float, float, float, float], tuple[float, float, float, float]] | None = None
            pass3_best: tuple[float, float, float, float, tuple[float, float, float, float], tuple[float, float, float, float]] | None = None

            for dx_px, dy_px in nudge_offsets_px:
                cx = cx0 + dx_px
                cy = cy0 + dy_px
                ly = cy + dy_l_px
                vy = cy + dy_v_px
                lb = (cx + l_rel[0], cx + l_rel[1], ly + l_rel[2], ly + l_rel[3])
                vb = (cx + v_rel[0], cx + v_rel[1], vy + v_rel[2], vy + v_rel[3])
                if not (_in_bounds(lb) and _in_bounds(vb)):
                    continue
                ub = (min(lb[0], vb[0]), max(lb[1], vb[1]), min(lb[2], vb[2]), max(lb[3], vb[3]))
                if _in_bounds(ub) and not any(_boxes_overlap(ub, ob) for ob in obs_boxes):
                    chosen = (cx, cy, lb, vb)
                    break
                if pass2_cand is None and not any(_boxes_overlap(lb, ob) or _boxes_overlap(vb, ob) for ob in obs_boxes):
                    pass2_cand = (cx, cy, lb, vb)
                ov_area = sum(_box_overlap_area(lb, ob) + _box_overlap_area(vb, ob) for ob in obs_boxes)
                dist = math.hypot(dx_px, dy_px)
                if pass3_best is None or (ov_area, dist) < (pass3_best[0], pass3_best[1]):
                    pass3_best = (ov_area, dist, cx, cy, lb, vb)

            if chosen is None:
                if pass2_cand is not None:
                    chosen = pass2_cand
                elif pass3_best is not None:
                    chosen = (pass3_best[2], pass3_best[3], pass3_best[4], pass3_best[5])

            if chosen is not None:
                cx, cy, chosen_lb, chosen_vb = chosen
                xd, yd = inv_data.transform((cx, cy))
                chosen_x, chosen_y = float(xd), float(yd)
                obs_boxes.append((chosen_lb[0] - 1.0, chosen_lb[1] + 1.0, chosen_lb[2] - 1.0, chosen_lb[3] + 1.0))
                obs_boxes.append((chosen_vb[0] - 1.0, chosen_vb[1] + 1.0, chosen_vb[2] - 1.0, chosen_vb[3] + 1.0))
            else:
                chosen_x, chosen_y = x_pos, y_pos

            ax.text(
                chosen_x, chosen_y + proj.hl_dy_letter, letter, color=c_main, fontsize=letter_fs, fontweight="bold",
                ha="center", va="center", path_effects=stroke_w, zorder=13,
            )
            ax.text(
                chosen_x, chosen_y + proj.hl_dy_val, val_str, color=c_val, fontsize=val_fs, fontweight="bold",
                ha="center", va="center", path_effects=stroke_w,
                bbox=val_bbox_kw,
                zorder=13,
            )
            placed_kind += 1
            if limit_per_kind is not None and placed_kind >= limit_per_kind:
                break


def draw_pressure_centers(
    ax, proj: BaseEuropeProjector, mslp_smooth: np.ndarray, mslp_raw: np.ndarray | None = None,
) -> None:
    det_km = 18.0 if proj.view_name == "greece_zoom" else 26.0
    det = proj.smooth_for_contours(mslp_smooth, smooth_km=det_km)
    src = mslp_raw if mslp_raw is not None else mslp_smooth
    r_px = max(2, min(8, int(round(22.0 / max(proj.dx_km, 0.5)))))
    specs = (
        ("max", "H", "#1d4ed8", "#1e3a8a", proj.hl_h_min, proj.hl_prominence),
        ("min", "L", "#dc2626", "#991b1b", proj.hl_l_max, proj.hl_prominence),
    )
    _place_hl_markers(
        ax, proj, det, src, specs, r_px, 12.4, 7.6,
        proj.hl_nbr, proj.hl_min_sep, proj.hl_margin_x, proj.hl_margin_y,
    )


def draw_z10_centers(
    ax,
    proj: BaseEuropeProjector,
    z10_smooth: np.ndarray,
    z10_raw: np.ndarray,
    disc_mask: np.ndarray,
) -> None:
    """Draw 10 hPa stratospheric polar vortex L (core) and H (Aleutian/mid-lat ridge) centers."""
    det = np.where(disc_mask, z10_smooth, float(np.nanmean(z10_smooth[disc_mask])))
    r_px = max(2, min(8, int(round(60.0 / max(proj.dx_km, 1.0)))))
    specs = (
        ("max", "H", "#dc2626", "#991b1b", 3090.0, 18.0),
        ("min", "L", "#1d4ed8", "#1e3a8a", 3040.0, 28.0),
    )
    _place_hl_markers(
        ax, proj, det, z10_raw, specs, r_px, 11.0, 7.2,
        proj.hl_nbr, proj.hl_min_sep, proj.hl_margin_x, proj.hl_margin_y,
        limit_per_kind=2, disc_mask=disc_mask,
    )


def draw_mslp_hierarchy(
    ax,
    proj: BaseEuropeProjector,
    mslp_hpa: np.ndarray,
    major_color: str,
    minor_color: str,
    label_color: str,
    label_stroke: str,
    smooth_km: float | None = None,
) -> np.ndarray:
    resolved_km = (22.0 if proj.view_name == "greece_zoom" else 26.0) if smooth_km is None else float(smooth_km)
    mslp_s = proj.smooth_for_contours(mslp_hpa, smooth_km=resolved_km)

    all_lvls = np.arange(920, 1075, proj.mslp_minor_step)
    major_lvls = [int(v) for v in all_lvls if int(v) % proj.mslp_major_step == 0]
    minor_lvls = [int(v) for v in all_lvls if int(v) % proj.mslp_major_step != 0]

    if minor_lvls:
        ax.contour(
            proj.xx, proj.yy, mslp_s, levels=minor_lvls,
            colors=minor_color, linewidths=0.68, linestyles="solid", alpha=0.76, zorder=9,
        )
    cs = ax.contour(
        proj.xx, proj.yy, mslp_s, levels=major_lvls,
        colors=major_color, linewidths=1.45, linestyles="solid", zorder=10,
    )
    draw_pressure_centers(ax, proj, mslp_s, mslp_raw=mslp_hpa)
    _place_clean_clabels(
        ax, proj, cs, fmt="%d", fontsize=7.5, color=label_color, stroke_color=label_stroke,
        inline=False, inline_spacing=3.0, min_tot_px=65.0, min_sep_px=58.0, same_seg_sep_px=160.0, max_per_seg=2,
        stroke_lw=2.6, zorder=12, char_count=4,
    )
    return mslp_s


# ---------------------------------------------------------------------------
# Geography, Cities & Mountains
# ---------------------------------------------------------------------------
def add_land_sea_base(ax, proj: BaseEuropeProjector, sea_color: str = "#e8f1f8", land_color: str = "#f5f4ef") -> None:
    ax.set_facecolor(sea_color)
    ax.add_collection(PolyCollection(proj.land_polys, facecolor=land_color, edgecolor="none", zorder=1))
    if proj.lake_polys:
        ax.add_collection(PolyCollection(proj.lake_polys, facecolor=sea_color, edgecolor="none", zorder=2))


def draw_place_labels(ax, proj: BaseEuropeProjector) -> None:
    """Render distinct City (dot + upright bold) and Mountain (triangle + italic) labels across all 4 views."""
    if proj.view_name == "euro_atlantic":
        cities = EURO_ATLANTIC_CITIES
        mountains = EURO_ATLANTIC_MOUNTAINS
        base_fs, hub_fs, ms = 5.4, 6.0, 2.6
        mtn_fs, mtn_ms = 5.2, 3.2
        stroke_city = [pe.withStroke(linewidth=2.1, foreground="white")]
        stroke_hub = [pe.withStroke(linewidth=2.4, foreground="#fffbeb")]
        stroke_mtn = [pe.withStroke(linewidth=2.0, foreground="#fffbeb")]
    elif proj.view_name == "europe_zoom":
        cities = EUROPE_CITIES
        mountains = EUROPE_MOUNTAINS
        base_fs, hub_fs, ms = 5.9, 6.6, 3.0
        mtn_fs, mtn_ms = 5.6, 3.8
        stroke_city = [pe.withStroke(linewidth=2.3, foreground="white")]
        stroke_hub = [pe.withStroke(linewidth=2.6, foreground="#fffbeb")]
        stroke_mtn = [pe.withStroke(linewidth=2.2, foreground="#fffbeb")]
    elif proj.view_name == "arctic_polar":
        cities = ARCTIC_POLAR_CITIES
        mountains = ARCTIC_POLAR_MOUNTAINS
        base_fs, hub_fs, ms = 5.6, 6.2, 2.8
        mtn_fs, mtn_ms = 5.3, 3.4
        stroke_city = [pe.withStroke(linewidth=2.1, foreground="white")]
        stroke_hub = [pe.withStroke(linewidth=2.3, foreground="#fffbeb")]
        stroke_mtn = [pe.withStroke(linewidth=2.0, foreground="#fffbeb")]
        ax.plot(0.0, 0.0, marker="+", markersize=6.0, color="#0f172a", markeredgewidth=1.0, zorder=14)
    else:
        cities = GREECE_CITIES
        mountains = GREECE_MOUNTAINS
        base_fs, hub_fs, ms = 5.4, 6.0, 2.7
        mtn_fs, mtn_ms = 5.2, 3.6
        stroke_city = [pe.withStroke(linewidth=2.0, foreground="white")]
        stroke_hub = [pe.withStroke(linewidth=2.2, foreground="#fffbeb")]
        stroke_mtn = [pe.withStroke(linewidth=2.0, foreground="#fffbeb")]

    def _in_corner_badge(x_val: float, y_val: float) -> bool:
        fx = (x_val - proj.x_min) / (proj.x_max - proj.x_min)
        fy = (y_val - proj.y_min) / (proj.y_max - proj.y_min)
        if fx < 0.30 and fy > 0.89:
            return True
        if fx < 0.22 and fy < 0.11:
            return True
        if proj.view_name in ("greece_zoom", "arctic_polar") and fx > 0.56 and fy < 0.11:
            return True
        return False

    for name, lon, lat, dx_off, dy_off, ha, is_hub in cities:
        px, py = proj.forward(np.array([lon]), np.array([lat]))
        x0, y0 = float(px[0]), float(py[0])
        if proj.view_name == "arctic_polar":
            if math.hypot(x0, y0) > 0.96:
                continue
        elif not (proj.x_min + 8 <= x0 <= proj.x_max - 8 and proj.y_min + 8 <= y0 <= proj.y_max - 8):
            continue
        if _in_corner_badge(x0, y0) or _in_corner_badge(x0 + dx_off, y0 + dy_off):
            continue
        ax.plot(x0, y0, marker="o", markersize=ms, color="#0f172a", markeredgecolor="white", markeredgewidth=0.65, zorder=14)
        ax.text(
            x0 + dx_off, y0 + dy_off, name,
            fontsize=hub_fs if is_hub else base_fs,
            fontweight="bold",
            color="#0f2942" if is_hub else "#111827",
            ha=ha, va="center",
            path_effects=stroke_hub if is_hub else stroke_city,
            zorder=14,
        )

    for name, lon, lat, dx_off, dy_off, ha in mountains:
        px, py = proj.forward(np.array([lon]), np.array([lat]))
        x0, y0 = float(px[0]), float(py[0])
        if proj.view_name == "arctic_polar":
            if math.hypot(x0, y0) > 0.96:
                continue
        elif not (proj.x_min + 8 <= x0 <= proj.x_max - 8 and proj.y_min + 8 <= y0 <= proj.y_max - 8):
            continue
        if _in_corner_badge(x0, y0) or _in_corner_badge(x0 + dx_off, y0 + dy_off):
            continue
        ax.plot(
            x0, y0, marker="^", markersize=mtn_ms,
            color="#57534e", markeredgecolor="white", markeredgewidth=0.65, zorder=14,
        )
        ax.text(
            x0 + dx_off, y0 + dy_off, name,
            fontsize=mtn_fs,
            fontweight="semibold",
            fontstyle="italic",
            color="#44403c",
            ha=ha, va="center",
            path_effects=stroke_mtn,
            zorder=14,
        )


def clip_artists_to_arctic_disc(ax, proj: BaseEuropeProjector) -> None:
    """Clip all geographic/data artists to the circular 20°N polar disc and add rim + meridian labels."""
    clip_circle = mpatches.Circle((0.0, 0.0), 1.0, transform=ax.transData)
    ax.set_facecolor("#f1f5f9")
    for coll in ax.collections:
        coll.set_clip_path(clip_circle)
    for ln in ax.lines:
        ln.set_clip_path(clip_circle)
    for txt in ax.texts:
        if txt.get_zorder() < 15:
            txt.set_clip_path(clip_circle)

    rim = mpatches.Circle(
        (0.0, 0.0), 1.0, transform=ax.transData,
        fill=False, edgecolor="#1e293b", linewidth=1.25, zorder=14.5,
    )
    ax.add_patch(rim)

    for lon_val in range(-150, 185, 30):
        px, py = proj.forward(np.array([float(lon_val)]), np.array([20.0]))
        x_rim, y_rim = float(px[0]) * 1.045, float(py[0]) * 1.045
        if lon_val == 0:
            lbl = "0°"
        elif lon_val == 180:
            lbl = "180°"
        elif lon_val > 0:
            lbl = f"{lon_val}°E"
        else:
            lbl = f"{abs(lon_val)}°W"
        ax.text(
            x_rim, y_rim, lbl,
            fontsize=6.4, fontweight="semibold", color="#475569",
            ha="center", va="center", zorder=15,
        )


def add_coast_and_borders(
    ax, proj: BaseEuropeProjector, coast_lw: float | None = None, border_lw: float | None = None,
) -> None:
    is_gr = proj.view_name == "greece_zoom"
    res_coast_lw = (1.05 if is_gr else 0.88) if coast_lw is None else coast_lw
    res_border_lw = (0.80 if is_gr else 0.60) if border_lw is None else border_lw
    ax.add_collection(
        LineCollection(
            proj.graticule_segs,
            colors="#334155",
            linewidths=0.52,
            linestyles=(0, (2, 3)),
            alpha=0.28,
            zorder=6,
        )
    )
    if proj.prefecture_segs:
        ax.add_collection(
            LineCollection(
                proj.prefecture_segs,
                colors="#475569",
                linewidths=0.40,
                linestyles=(0, (3, 2)),
                alpha=0.20,
                zorder=7,
            )
        )
    if proj.river_segs:
        ax.add_collection(
            LineCollection(proj.river_segs, colors="#0284c7", linewidths=0.50, alpha=0.30, zorder=7)
        )
    ax.add_collection(LineCollection(proj.border_segs, colors="#1f2937", linewidths=res_border_lw, zorder=8))
    ax.add_collection(LineCollection(proj.coast_segs, colors="#000000", linewidths=res_coast_lw, zorder=11))
    draw_place_labels(ax, proj)


# ---------------------------------------------------------------------------
# Map Badges, Colorbars & Unified Chrome
# ---------------------------------------------------------------------------
def draw_map_badges(ax, map_pill_text: str) -> None:
    """Render forecast-step pill inside the top-left corner of the map."""
    ax.text(
        0.012, 0.976,
        map_pill_text,
        transform=ax.transAxes,
        fontsize=8.0, fontweight="bold", color="#f8fafc",
        ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#0f2942", edgecolor="#94a3b8", linewidth=0.75, alpha=0.84),
        zorder=15,
    )


def draw_summary_badge(ax, proj: BaseEuropeProjector, summary_text: str) -> None:
    """Compact domain extrema pill in bottom-right corner for `greece_zoom` and `arctic_polar`."""
    if proj.view_name not in ("greece_zoom", "arctic_polar") or not summary_text:
        return
    ax.text(
        0.988, 0.022,
        summary_text,
        transform=ax.transAxes,
        fontsize=7.3, fontweight="bold", color="#0f172a",
        ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8fafc", edgecolor="#64748b", linewidth=0.80, alpha=0.88),
        zorder=15,
    )


def _wcag_contrast_text_color(hex_color: str) -> str:
    """Return 'white' or '#0f172a', whichever maximizes WCAG 2.1 contrast ratio against `hex_color`."""
    r, g, b = mcolors.to_rgb(hex_color)
    r_l = r / 12.92 if r <= 0.04045 else ((r + 0.055) / 1.055) ** 2.4
    g_l = g / 12.92 if g <= 0.04045 else ((g + 0.055) / 1.055) ** 2.4
    b_l = b / 12.92 if b <= 0.04045 else ((b + 0.055) / 1.055) ** 2.4
    lum = 0.2126 * r_l + 0.7152 * g_l + 0.0722 * b_l
    return "white" if (1.05 / (lum + 0.05)) > ((lum + 0.05) / 0.068) else "#0f172a"


def _draw_colorbar_boxes(
    ax_cb,
    colors: list[str],
    tick_labels: list[str],
    unit_label: str,
    bf_notes: list[tuple[int, str]] | None = None,
    extend: str = "neither",
    under_color: str | None = None,
    over_color: str | None = None,
) -> None:
    ext_w = 1.15
    has_min = extend in ("min", "both")
    has_max = extend in ("max", "both")
    bar_x0 = ext_w if has_min else 0.0
    right_reserve = 8.4 if len(unit_label) >= 6 else 7.2
    bar_x1 = 100.0 - right_reserve - (ext_w if has_max else 0.0)
    bar_w = max(40.0, bar_x1 - bar_x0)
    box_y0, box_h, tick_y = 1.0, 4.1, 5.7
    n_boxes = len(colors)
    box_w = bar_w / n_boxes

    if has_min:
        ax_cb.add_patch(
            mpatches.Polygon(
                [(bar_x0 - ext_w, box_y0 + 0.5 * box_h), (bar_x0, box_y0), (bar_x0, box_y0 + box_h)],
                closed=True,
                facecolor=under_color or colors[0],
                edgecolor="#1e293b",
                linewidth=0.55,
            )
        )

    for i, hex_c in enumerate(colors):
        ax_cb.add_patch(
            mpatches.Rectangle(
                (bar_x0 + i * box_w, box_y0), box_w, box_h,
                facecolor=hex_c, edgecolor="#1e293b", linewidth=0.55,
            )
        )

    if has_max:
        ax_cb.add_patch(
            mpatches.Polygon(
                [(bar_x1, box_y0), (bar_x1 + ext_w, box_y0 + 0.5 * box_h), (bar_x1, box_y0 + box_h)],
                closed=True,
                facecolor=over_color or colors[-1],
                edgecolor="#1e293b",
                linewidth=0.55,
            )
        )

    if bf_notes:
        for idx, bfl in bf_notes:
            if 0 <= idx < n_boxes:
                ax_cb.text(
                    bar_x0 + (idx + 0.5) * box_w, box_y0 + 2.0, bfl,
                    fontsize=5.6, fontweight="bold",
                    color=_wcag_contrast_text_color(colors[idx]),
                    ha="center", va="center",
                )

    n_ticks = len(tick_labels)
    if n_ticks == n_boxes + 1:
        tick_step = 2 if n_ticks > 38 else 1
        tick_fs = 5.8 if n_ticks > 38 else (6.1 if n_ticks > 30 else 6.4)
        for i, lbl in enumerate(tick_labels):
            if (i % tick_step != 0 and lbl != "0") or not lbl:
                continue
            ax_cb.text(
                bar_x0 + i * box_w, tick_y, lbl, fontsize=tick_fs, fontweight="bold",
                color="#0f172a", ha="center", va="bottom",
            )
    else:
        step_skip = 2 if n_ticks > 32 else 1
        for i, lbl in enumerate(tick_labels):
            if (i % step_skip != 0 and lbl != "0") or not lbl:
                continue
            ax_cb.text(
                bar_x0 + (i + 0.5) * box_w, tick_y, lbl,
                fontsize=6.2 if n_ticks > 25 else 6.5,
                fontweight="bold", color="#0f172a", ha="center", va="bottom",
            )

    unit_x = bar_x1 + (ext_w if has_max else 0.0) + 1.0
    ax_cb.text(unit_x, 3.05, unit_label, fontsize=7.5, fontweight="bold", color="#0f2942", ha="left", va="center")


def create_map_figure(
    proj: BaseEuropeProjector,
    logos: MapTemplateCache,
    title: str,
    subtitle: str,
    init_dt: dt.datetime,
    valid_pill_text: str,
    map_pill_text: str,
    footer_text: str,
    colors: list[str],
    tick_labels: list[str],
    unit_label: str,
    bf_notes: list[tuple[int, str]] | None = None,
    detail_subtitle: str | None = None,
    extend: str = "neither",
    under_color: str | None = None,
    over_color: str | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Unified figure chrome for `europe_zoom`, `greece_zoom` (1600x1450), `euro_atlantic` (1600x1210) & `arctic_polar` (1600x1820)."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig_w = proj.fig_w_in
    fig_h = proj.fig_h_in
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=FIG_DPI, facecolor="white")

    has_sub = bool(detail_subtitle)
    top_bar_in = 0.055
    header_in = 0.600 if has_sub else 0.525
    gap_top_in = 0.025
    map_w_frac = 0.972
    map_w_in = map_w_frac * fig_w
    y_span = proj.y_max - proj.y_min
    x_span = proj.x_max - proj.x_min
    map_h_in = map_w_in * (y_span / x_span)
    bottom_in = fig_h - (top_bar_in + header_in + gap_top_in + map_h_in)

    # 1. Top Navy Accent Bar + Subtle Header Background
    bar_ax = fig.add_axes([0.0, 1.0 - (top_bar_in / fig_h), 1.0, top_bar_in / fig_h])
    bar_ax.set_facecolor("#0f2942")
    bar_ax.axis("off")

    hdr_y0 = (bottom_in + map_h_in + gap_top_in) / fig_h
    hdr_h = header_in / fig_h
    hdr_bg = fig.add_axes([0.0, hdr_y0, 1.0, hdr_h])
    hdr_bg.set_facecolor("#f8fafc")
    hdr_bg.axis("off")

    has_sq = logos is not None and getattr(logos, "sqlogo", None) is not None
    has_lg = logos is not None and getattr(logos, "logo", None) is not None
    logo_pad_in = 0.10 if has_sub else 0.06
    sq_w_in = 0.40
    if has_sq:
        ax_sq = fig.add_axes([0.014, hdr_y0 + logo_pad_in / fig_h, sq_w_in / fig_w, sq_w_in / fig_h])
        ax_sq.imshow(logos.sqlogo, interpolation="bilinear")
        ax_sq.axis("off")

    if has_lg:
        ax_lg = fig.add_axes([0.802, hdr_y0 + logo_pad_in / fig_h, 0.184, 0.40 / fig_h])
        ax_lg.imshow(logos.logo, interpolation="bilinear")
        ax_lg.axis("off")

    if has_sub:
        row1_y = hdr_y0 + 0.465 / fig_h
        sub_y = hdr_y0 + 0.295 / fig_h
        row2_y = hdr_y0 + 0.125 / fig_h
    else:
        row1_y = hdr_y0 + 0.365 / fig_h
        row2_y = hdr_y0 + 0.145 / fig_h

    left_x = 0.072 if has_sq else 0.018
    right_x = 0.790 if has_lg else 0.986

    title_txt = fig.text(left_x, row1_y, title, fontsize=10.5, fontweight="bold", color="#0f2942", ha="left", va="center")
    sub_txt = (
        fig.text(
            left_x, sub_y, detail_subtitle,
            fontsize=7.3, fontweight="semibold", color="#475569", ha="left", va="center",
        )
        if has_sub
        else None
    )

    badge_txt = fig.text(
        left_x, row2_y, proj.domain_badge,
        fontsize=6.4, fontweight="bold", color="white", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#0f2942", edgecolor="none"),
    )
    run_str = init_dt.strftime("%d/%m %HZ")
    vpill_txt = fig.text(
        right_x, row2_y, valid_pill_text,
        fontsize=6.8, fontweight="bold", color="#1e3a8a", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#eff6ff", edgecolor="#93c5fd", linewidth=0.8),
    )

    div_ax = fig.add_axes([0.014, hdr_y0, 0.972, 0.002])
    div_ax.axhline(0.5, color="#cbd5e1", linewidth=1.1)
    div_ax.axis("off")

    # 2. Main Map Axes
    map_y0 = bottom_in / fig_h
    map_h_frac = map_h_in / fig_h
    ax = fig.add_axes([0.014, map_y0, map_w_frac, map_h_frac])
    ax.set_xlim(proj.x_min, proj.x_max)
    ax.set_ylim(proj.y_min, proj.y_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])

    # Guard against header title/subtitle overlapping the right-side logo or edge
    # and position Row-2 metadata dynamically between domain badge and valid pill
    hdr_renderer = _get_agg_renderer(fig, ax)
    badge_txt.update_bbox_position_size(hdr_renderer)
    vpill_txt.update_bbox_position_size(hdr_renderer)
    badge_x1 = badge_txt.get_bbox_patch().get_window_extent(hdr_renderer).transformed(fig.transFigure.inverted()).x1
    vpill_x0 = vpill_txt.get_bbox_patch().get_window_extent(hdr_renderer).transformed(fig.transFigure.inverted()).x0
    meta_txt = fig.text(
        badge_x1 + 0.013, row2_y, f"{subtitle}  |  Run: {run_str}",
        fontsize=6.6, color="#334e68", ha="left", va="center",
    )
    for _ in range(2):
        m_bb = meta_txt.get_window_extent(hdr_renderer).transformed(fig.transFigure.inverted())
        if m_bb.x1 <= vpill_x0 - 0.012:
            break
        cur_w_m = max(m_bb.x1 - m_bb.x0, 1e-4)
        avail_w_m = max(0.05, (vpill_x0 - 0.012) - m_bb.x0)
        meta_txt.set_fontsize(max(5.0, meta_txt.get_fontsize() * (avail_w_m / cur_w_m) * 0.985))

    for txt_obj, min_fs in ((title_txt, 7.6), (sub_txt, 5.6)):
        if txt_obj is None:
            continue
        for _ in range(2):
            bb = txt_obj.get_window_extent(hdr_renderer).transformed(fig.transFigure.inverted())
            if bb.x1 <= right_x:
                break
            cur_w = max(bb.x1 - bb.x0, 1e-4)
            avail_w = right_x - bb.x0
            txt_obj.set_fontsize(max(min_fs, txt_obj.get_fontsize() * (avail_w / cur_w) * 0.985))

    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")
        spine.set_linewidth(0.95)

    draw_map_badges(ax, map_pill_text)

    # 3. Colorbar Strip
    cb_h_in = 0.34
    cb_y0 = (bottom_in - cb_h_in - 0.03) / fig_h
    ax_cb = fig.add_axes([0.014, cb_y0, 0.972, cb_h_in / fig_h])
    ax_cb.set_xlim(0.0, 100.0)
    ax_cb.set_ylim(0.0, 10.0)
    ax_cb.axis("off")

    _draw_colorbar_boxes(
        ax_cb, colors, tick_labels, unit_label, bf_notes=bf_notes,
        extend=extend, under_color=under_color, over_color=over_color,
    )

    # 4. Footer (with horizontal auto-shrink guard for longer climatology attributions)
    footer_txt = fig.text(
        0.50, 0.11 / fig_h, footer_text,
        fontsize=6.2, fontweight="semibold", color="#334155", ha="center", va="center",
    )
    for _ in range(2):
        bb_f = footer_txt.get_window_extent(hdr_renderer).transformed(fig.transFigure.inverted())
        cur_w_f = max(bb_f.x1 - bb_f.x0, 1e-4)
        if bb_f.x0 >= 0.015 and bb_f.x1 <= 0.985:
            break
        footer_txt.set_fontsize(max(4.4, footer_txt.get_fontsize() * (0.968 / cur_w_f) * 0.985))
    return fig, ax


# ---------------------------------------------------------------------------
# Two-Tier Wind Arrows (Down to 1 km/h, Omitting Only Calm < 1 km/h)
# ---------------------------------------------------------------------------
def _draw_wind_arrows(
    ax,
    proj: BaseEuropeProjector,
    u_map: np.ndarray,
    v_map: np.ndarray,
    speed_kmh: np.ndarray,
    min_speed_kmh: float = 1.0,
) -> None:
    """Draw directional wind arrows for all non-calm winds (>= 1 km/h), two-tier styled."""
    stride = proj.quiver_stride_w10
    off = 14
    sl_y = slice(off, None, stride)
    sl_x = slice(off, None, stride)
    scale = 36.0 if proj.view_name == "greece_zoom" else 35.0

    sub_x = proj.xx[sl_y, sl_x]
    sub_y = proj.yy[sl_y, sl_x]
    sub_u = u_map[sl_y, sl_x]
    sub_v = v_map[sl_y, sl_x]
    sub_s = speed_kmh[sl_y, sl_x]

    mask_light = (sub_s >= min_speed_kmh) & (sub_s < 12.0)
    if np.any(mask_light):
        mag = np.maximum(np.hypot(sub_u[mask_light], sub_v[mask_light]), 1e-4)
        ax.quiver(
            sub_x[mask_light], sub_y[mask_light], sub_u[mask_light] / mag, sub_v[mask_light] / mag,
            pivot="middle", color="#1e293b", edgecolor="white", linewidth=0.25,
            scale=scale, width=0.0018, headwidth=3.6, headlength=4.2, headaxislength=3.7,
            alpha=0.66, zorder=10,
        )

    mask_mod = sub_s >= 12.0
    if np.any(mask_mod):
        mag = np.maximum(np.hypot(sub_u[mask_mod], sub_v[mask_mod]), 1e-4)
        ax.quiver(
            sub_x[mask_mod], sub_y[mask_mod], sub_u[mask_mod] / mag, sub_v[mask_mod] / mag,
            pivot="middle", color="#0f172a", edgecolor="white", linewidth=0.30,
            scale=scale, width=0.0022, headwidth=3.8, headlength=4.4, headaxislength=3.9,
            alpha=0.88, zorder=10,
        )


# ---------------------------------------------------------------------------
# Atomic PNG-8 / PNG-24 / WebP Saving
# ---------------------------------------------------------------------------
def save_figure_atomic(fig: plt.Figure, out_path: Path, img_format: str = "png8") -> None:
    """Render Agg canvas to RGB and save atomically in PNG-8, PNG-24, WebP (q=90), or lossless WebP."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        im = Image.fromarray(rgba[:, :, :3], mode="RGB")
        if img_format == "png8":
            im_q = im.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
            im_q.save(tmp_path, format="PNG", optimize=False, compress_level=6)
        elif img_format == "png":
            im.save(tmp_path, format="PNG", optimize=False, compress_level=4)
        elif img_format == "webp":
            im.save(tmp_path, format="WEBP", quality=90, method=4)
        elif img_format == "webp_lossless":
            im.save(tmp_path, format="WEBP", lossless=True, method=4)
        else:
            raise ValueError(f"Unsupported img_format: {img_format}")
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        plt.close(fig)
