#!/usr/bin/env python3
"""
All 56 Map Renderers (45 Core + 11 Zero-Cost Derived) & Declarative Renderer Registry
for the UKMO Global 10 km HD Gallery.
"""

import datetime as dt
import math
from pathlib import Path
from typing import Callable

import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import numpy as np

from .chrome import (
    MapTemplateCache,
    _display_gradient_mag,
    _draw_streamlines,
    _draw_wind_arrows,
    _fmt_int_deg,
    _get_agg_renderer,
    _place_clean_clabels,
    _shade_masked_terrain,
    _shade_smooth_terrain_mask,
    add_coast_and_borders,
    add_land_sea_base,
    create_ukmo_figure,
    draw_mslp_hierarchy,
    draw_summary_badge,
    draw_spot_values,
    save_figure_atomic,
)
from .grid import BaseUkmoProjector, kmh_to_beaufort, precip_period_for_view
from .palettes import (
    ACCUM_PRECIP_LEVELS,
    CLOUD_COLORS,
    CLOUD_LEVELS,
    DSWE_COLORS,
    DSWE_LEVELS,
    FOG_COLORS,
    FOG_LEVELS,
    FREEZE_COLORS,
    FREEZE_LEVELS,
    GUST_BF_NOTES,
    GUST_COLORS,
    GUST_LEVELS,
    JET300_COLORS,
    JET300_LEVELS,
    LAPSE_COLORS,
    LAPSE_LEVELS,
    MLCAPE_COLORS,
    MLCAPE_LEVELS,
    MLCIN_COLORS,
    MLCIN_LEVELS,
    MLCIN_TICKS,
    PRECIP_24H_LEVELS,
    PRECIP_COLORS,
    PRECIP_LEVELS_BY_PERIOD,
    PVA_COLORS,
    PVA_LEVELS,
    RH_COLORS,
    RH_LEVELS,
    SHEAR01_LEVELS,
    SHEAR03_LEVELS,
    SHEAR06_COLORS,
    SHEAR06_LEVELS,
    SOLAR_COLORS,
    SOLAR_LEVELS,
    SWE_COLORS,
    SWE_LEVELS,
    T2M_COLORS,
    T2M_LEVELS,
    T2M_NG_COLORS,
    T2M_NG_LEVELS,
    T2M_TICKS,
    T850_COLORS,
    T850_LEVELS,
    T850_NG_COLORS,
    T850_NG_LEVELS,
    T850_TICKS,
    TADV_COLORS,
    TADV_LEVELS,
    TD2M_COLORS,
    TD2M_LEVELS,
    TD2M_NG_COLORS,
    TD2M_NG_LEVELS,
    TD2M_TICKS,
    TEND3H_COLORS,
    TEND3H_LEVELS,
    THETA_E_COLORS,
    THETA_E_LEVELS,
    THICK_850_1000_LEVELS,
    THICK_850_1000_TICKS,
    THICK_925_1000_LEVELS,
    THICK_925_1000_TICKS,
    THICK_COLORS,
    TOPO_COLORS,
    TOPO_LEVELS,
    TOPO_TICKS,
    UPPER_WIND_850_500_LEVELS,
    UPPER_WIND_COLORS,
    UPPER_WIND_LEVELS,
    VIS_COLORS,
    VIS_LEVELS,
    VORT_COLORS,
    VORT_LEVELS,
    VV_COLORS,
    VV_LEVELS,
    WIND10M_BF_NOTES,
    WIND10M_COLORS,
    WIND10M_LEVELS,
    Z500_COLORS,
    Z500_LEVELS,
    Z500_TICKS,
    Z850_COLORS,
    Z850_LEVELS,
    Z850_TICKS,
    Z925_COLORS,
    Z925_LEVELS,
    Z925_TICKS,
)

StreamCache = dict[str, tuple[list[np.ndarray], list[np.ndarray]]]


def _level_terrain_mask(
    fields: dict[str, np.ndarray], level_hpa: int,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """
    Return `(bool_mask, continuous_field, threshold)` where `continuous_field >= threshold`
    marks terrain piercing above `level_hpa` (`850` or `700`), or None if mask inputs are absent.
    """
    if level_hpa == 850:
        if "below_850_m" in fields:
            fld = fields["below_850_m"]
            return fld >= 0.0, fld, 0.0
        if "orog_m" in fields and "z850_dam" in fields:
            fld = (fields["orog_m"] - fields["z850_dam"] * np.float32(10.0)).astype(np.float32)
            return fld >= 0.0, fld, 0.0
    elif level_hpa == 700:
        if "below_700_frac" in fields:
            fld = fields["below_700_frac"]
            return fld >= 0.5, fld, 0.5
        if "vv700_cms" in fields:
            fld = (~np.isfinite(fields["vv700_cms"])).astype(np.float32)
            return fld >= 0.5, fld, 0.5
    return None


# ---------------------------------------------------------------------------
# Core Synoptic & Geopotential Renderers
# ---------------------------------------------------------------------------
def _render_geopotential_mslp(
    proj: BaseUkmoProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    field_key: str,
    level_hpa: int,
    levels: np.ndarray,
    colors: list[str],
    ticks: list[str],
    gr_cstep: float,
    ng_cstep: float,
    c_range: tuple[float, float],
    clabel_fmt: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    fig, ax = create_ukmo_figure(
        proj, logos, f"{level_hpa} hPa Geopotential (dam) & MSLP ({proj.mslp_minor_step} hPa)",
        init_dt, valid_dt, fhr, colors, ticks, "dam",
        extend="both", under_color=colors[0], over_color=colors[-1],
    )
    cmap = mcolors.ListedColormap(colors)
    cmap.set_under(colors[0])
    cmap.set_over(colors[-1])
    norm = mcolors.BoundaryNorm(levels, cmap.N)
    z_dam = fields[field_key]
    ax.contourf(proj.xx, proj.yy, z_dam, levels=levels, cmap=cmap, norm=norm, extend="both", zorder=2)

    cs_z = None
    z_s = None
    cstep = ng_cstep if proj.view_name == "north_greece_zoom" else gr_cstep
    if proj.view_name in ("greece_zoom", "north_greece_zoom"):
        z_s = proj.smooth_for_contours(z_dam, smooth_km=18.0 if proj.view_name == "north_greece_zoom" else 20.0)
        z_lvls = np.arange(c_range[0], c_range[1], cstep)
        cs_z = ax.contour(
            proj.xx, proj.yy, z_s, levels=z_lvls,
            colors="#0f172a", linewidths=0.55, linestyles="dashed", alpha=0.45, zorder=5,
        )

    add_coast_and_borders(ax, proj)
    mslp_raw = fields["mslp_hpa"]
    draw_summary_badge(
        ax, proj,
        f"Z{level_hpa}: {z_dam.min():.0f}–{z_dam.max():.0f} dam · MSLP: {mslp_raw.min():.0f}–{mslp_raw.max():.0f} hPa",
    )
    draw_mslp_hierarchy(ax, proj, mslp_raw, "white", "#e2e8f0", "white", "black")
    if cs_z is not None and z_s is not None:
        _get_agg_renderer(fig, ax)
        grad_z = _display_gradient_mag(ax, proj, z_s)
        _place_clean_clabels(
            ax, proj, cs_z, fmt=clabel_fmt, fontsize=7.2,
            color="#0f172a", stroke_color="white",
            inline=False, inline_spacing=2.5, min_tot_px=65.0, min_sep_px=52.0, same_seg_sep_px=165.0, max_per_seg=2,
            stroke_lw=2.5, zorder=12, char_count=4,
            smart_place=True, min_closed_px=95.0, same_level_sep_px=185.0,
            grad_field=grad_z, contour_step=float(cstep), exact_badges=True,
        )
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_z500_mslp(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    _render_geopotential_mslp(
        proj, logos, fields, "z500_dam", 500, Z500_LEVELS, Z500_COLORS,
        [str(t) for t in Z500_TICKS], 2.0, 1.0, (480.0, 620.0), "%d",
        init_dt, valid_dt, fhr, out_path, img_format=img_format,
    )


def render_z850_mslp(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    _render_geopotential_mslp(
        proj, logos, fields, "z850_dam", 850, Z850_LEVELS, Z850_COLORS,
        Z850_TICKS, 1.0, 0.5, (80.0, 180.0), "%g",
        init_dt, valid_dt, fhr, out_path, img_format=img_format,
    )


def render_z925(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    if proj.view_name == "north_greece_zoom":
        c_desc = "0.5 dam minor / 1 dam major, dam"
    elif proj.view_name == "greece_zoom":
        c_desc = "1 dam minor / 2 dam major, dam"
    else:
        c_desc = "2 dam minor / 4 dam major, dam"

    fig, ax = create_ukmo_figure(
        proj, logos, "925 hPa Geopotential Height (dam)",
        init_dt, valid_dt, fhr, Z925_COLORS, Z925_TICKS, "dam",
        subtitle=f"Contours: 925 hPa Geopotential Height ({c_desc})",
        extend="both", under_color=Z925_COLORS[0], over_color=Z925_COLORS[-1],
    )
    cmap = mcolors.ListedColormap(Z925_COLORS)
    cmap.set_under(Z925_COLORS[0])
    cmap.set_over(Z925_COLORS[-1])
    norm = mcolors.BoundaryNorm(Z925_LEVELS, cmap.N)

    z_dam = fields["z925_dam"]
    ax.contourf(proj.xx, proj.yy, z_dam, levels=Z925_LEVELS, cmap=cmap, norm=norm, extend="both", zorder=2)

    z925_smooth_km = {
        "euro_atlantic": 26.0, "europe_zoom": 24.0, "greece_zoom": 20.0, "north_greece_zoom": 18.0,
    }.get(proj.view_name, 20.0)
    z_s = proj.smooth_for_contours(z_dam, smooth_km=z925_smooth_km)
    if proj.view_name == "north_greece_zoom":
        minor_lvls = np.arange(16.5, 112.5, 1.0)
        major_lvls = np.arange(16.0, 112.0, 1.0)
        maj_step = 1.0
        minor_ls, minor_lw, major_lw, lbl_fs = "dashed", 0.65, 1.25, 7.8
    elif proj.view_name == "greece_zoom":
        minor_lvls = np.arange(17.0, 113.0, 2.0)
        major_lvls = np.arange(16.0, 112.0, 2.0)
        maj_step = 2.0
        minor_ls, minor_lw, major_lw, lbl_fs = "solid", 0.65, 1.25, 7.8
    else:
        minor_lvls = np.arange(18.0, 114.0, 4.0)
        major_lvls = np.arange(16.0, 112.0, 4.0)
        maj_step = 4.0
        minor_ls, minor_lw, major_lw, lbl_fs = "solid", 0.55, 1.15, 7.4

    cs_min = ax.contour(
        proj.xx, proj.yy, z_s, levels=minor_lvls,
        colors="#1e293b", linewidths=minor_lw, linestyles=minor_ls, alpha=0.52, zorder=6,
    )
    cs_min.set_path_effects([pe.withStroke(linewidth=1.4, foreground="white", alpha=0.30)])

    cs_maj = ax.contour(
        proj.xx, proj.yy, z_s, levels=major_lvls,
        colors="#0f172a", linewidths=major_lw, alpha=0.88, zorder=7,
    )
    cs_maj.set_path_effects([pe.withStroke(linewidth=2.0, foreground="white", alpha=0.40)])

    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"Z925: {z_dam.min():.0f}–{z_dam.max():.0f} dam")
    _get_agg_renderer(fig, ax)
    grad_z = _display_gradient_mag(ax, proj, z_s)
    is_synoptic = proj.view_name in ("euro_atlantic", "europe_zoom")
    _place_clean_clabels(
        ax, proj, cs_maj, fmt="%d", fontsize=lbl_fs, color="#0f172a", stroke_color="white",
        inline=False, inline_spacing=4.0, min_tot_px=65.0, min_sep_px=95.0,
        same_seg_sep_px=155.0, long_seg_px=420.0, max_per_seg=2, box_pill=True, zorder=13, char_count=3,
        smart_place=True,
        min_closed_px=125.0 if is_synoptic else 100.0,
        same_level_sep_px=220.0 if is_synoptic else 180.0,
        grad_field=grad_z, contour_step=maj_step, exact_badges=True,
    )
    save_figure_atomic(fig, out_path, img_format=img_format)


def _render_thickness(
    proj: BaseUkmoProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    field_key: str,
    layer_label: str,
    formula_label: str,
    badge_prefix: str,
    levels: np.ndarray,
    ticks: list[str],
    contour_range: tuple[float, float],
    major_steps: tuple[float, float, float],
    minor_steps: tuple[float, float, float],
    char_count: int,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    if proj.view_name == "north_greece_zoom":
        maj_step, min_step = major_steps[2], minor_steps[2]
        minor_ls, minor_lw, major_lw, lbl_fs = "dashed", 0.65, 1.25, 7.8
        c_desc = f"{maj_step:g} m major / {min_step:g} m dashed"
    elif proj.view_name == "greece_zoom":
        maj_step, min_step = major_steps[1], minor_steps[1]
        minor_ls, minor_lw, major_lw, lbl_fs = "solid", 0.65, 1.25, 7.8
        c_desc = f"{maj_step:g} m major / {min_step:g} m minor"
    else:
        maj_step, min_step = major_steps[0], minor_steps[0]
        minor_ls, minor_lw, major_lw, lbl_fs = "solid", 0.55, 1.15, 7.4
        c_desc = f"{maj_step:g} m major / {min_step:g} m minor"

    fig, ax = create_ukmo_figure(
        proj, logos, f"{layer_label} Thickness (m)",
        init_dt, valid_dt, fhr, THICK_COLORS, ticks, "m",
        subtitle=f"Hypsometric thickness {formula_label} ({c_desc})",
        extend="both", under_color=THICK_COLORS[0], over_color=THICK_COLORS[-1],
    )
    cmap = mcolors.ListedColormap(THICK_COLORS)
    cmap.set_under(THICK_COLORS[0])
    cmap.set_over(THICK_COLORS[-1])
    norm = mcolors.BoundaryNorm(levels, cmap.N)

    th = fields[field_key]
    ax.contourf(proj.xx, proj.yy, th, levels=levels, cmap=cmap, norm=norm, extend="both", zorder=2)

    th_s = proj.smooth_for_contours(th, smooth_km=13.5)
    lo, hi = contour_range
    major_lvls = np.arange(lo, hi, maj_step)
    minor_lvls = [
        float(v) for v in np.arange(lo, hi, min_step)
        if all(abs(v - m) > 1e-3 for m in major_lvls)
    ]

    if minor_lvls:
        cs_min = ax.contour(
            proj.xx, proj.yy, th_s, levels=minor_lvls,
            colors="#1e293b", linewidths=minor_lw, linestyles=minor_ls, alpha=0.52, zorder=6,
        )
        cs_min.set_path_effects([pe.withStroke(linewidth=1.4, foreground="white", alpha=0.30)])

    cs_maj = ax.contour(
        proj.xx, proj.yy, th_s, levels=major_lvls,
        colors="#0f172a", linewidths=major_lw, alpha=0.88, zorder=7,
    )
    cs_maj.set_path_effects([pe.withStroke(linewidth=2.0, foreground="white", alpha=0.40)])

    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"{badge_prefix}: {th.min():.0f}–{th.max():.0f} m")
    _place_clean_clabels(
        ax, proj, cs_maj, fmt="%d", fontsize=lbl_fs, color="#0f172a", stroke_color="white",
        inline=False, inline_spacing=4.0, min_tot_px=65.0, min_sep_px=95.0,
        same_seg_sep_px=155.0, long_seg_px=420.0, max_per_seg=2, box_pill=True, zorder=13, char_count=char_count,
    )
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_thick_850_1000(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    _render_thickness(
        proj, logos, fields, "thick_850_1000_m", "850–1000 hPa", "Z850 − Z1000", "850–1000",
        THICK_850_1000_LEVELS, THICK_850_1000_TICKS,
        (1160.0, 1490.0), (40.0, 20.0, 10.0), (20.0, 10.0, 5.0), 4,
        init_dt, valid_dt, fhr, out_path, img_format=img_format,
    )


def render_thick_925_1000(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    _render_thickness(
        proj, logos, fields, "thick_925_1000_m", "925–1000 hPa", "Z925 − Z1000", "925–1000",
        THICK_925_1000_LEVELS, THICK_925_1000_TICKS,
        (540.0, 730.0), (20.0, 10.0, 5.0), (10.0, 5.0, 2.5), 3,
        init_dt, valid_dt, fhr, out_path, img_format=img_format,
    )


def render_precip_mslp(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    accum_hours: int, init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    levels = PRECIP_LEVELS_BY_PERIOD[accum_hours]
    unit = f"mm/{accum_hours}h"
    sub = f"Masked < {levels[0]:g} {unit}"
    fig, ax = create_ukmo_figure(
        proj, logos, f"{accum_hours}-Hour Precipitation ({unit}) & MSLP ({proj.mslp_minor_step} hPa)",
        init_dt, valid_dt, fhr, PRECIP_COLORS, [str(v) for v in levels], unit,
        subtitle=sub, extend="max", over_color=PRECIP_COLORS[-1],
    )
    add_land_sea_base(ax, proj)

    pr = fields["precip_mm"]
    precip = np.ma.masked_less(pr, levels[0])
    cmap = mcolors.ListedColormap(PRECIP_COLORS)
    cmap.set_over(PRECIP_COLORS[-1])
    norm = mcolors.BoundaryNorm(levels, cmap.N)
    ax.contourf(proj.xx, proj.yy, precip, levels=levels, cmap=cmap, norm=norm, extend="max", alpha=0.88, zorder=4)

    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"Max Precip: {float(pr.max()):.1f} {unit}")
    draw_mslp_hierarchy(ax, proj, fields["mslp_hpa"], "#1e293b", "#475569", "#0f172a", "white")
    draw_spot_values(
        fig, ax, proj, pr,
        fmt_fn=lambda v: f"{v:.1f}" if v < 10.0 else f"{int(round(v))}",
        min_val=0.5,
    )
    save_figure_atomic(fig, out_path, img_format=img_format)


# ---------------------------------------------------------------------------
# Thermal, Thermodynamic & Zero-Isotherm Renderers
# ---------------------------------------------------------------------------
def _render_pressure_temp(
    proj: BaseUkmoProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    field_key: str,
    level_hpa: int,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    is_ng = proj.view_name == "north_greece_zoom"
    levels = T850_NG_LEVELS if is_ng else T850_LEVELS
    colors = T850_NG_COLORS if is_ng else T850_COLORS
    ticks = [str(int(v)) for v in levels] if is_ng else [str(t) for t in T850_TICKS]

    sub = ("1°C HD Scale · " if is_ng else "") + "Thick black line: 0 °C isotherm (freezing threshold)"
    fig, ax = create_ukmo_figure(
        proj, logos, f"{level_hpa} hPa Temperature (°C)",
        init_dt, valid_dt, fhr, colors, ticks, "°C",
        subtitle=sub, extend="both", under_color=colors[0], over_color=colors[-1],
    )
    cmap = mcolors.ListedColormap(colors)
    cmap.set_under(colors[0])
    cmap.set_over(colors[-1])
    norm = mcolors.BoundaryNorm(levels, cmap.N)

    temp = fields[field_key]
    ax.contourf(proj.xx, proj.yy, temp, levels=levels, cmap=cmap, norm=norm, extend="both", zorder=2)

    temp_s = proj.smooth_for_contours(temp, smooth_km=13.0)
    step = 1 if is_ng else (2 if proj.view_name == "greece_zoom" else 4)
    thin_lvls = [v for v in range(-32, 38, step) if v != 0]
    ax.contour(proj.xx, proj.yy, temp_s, levels=thin_lvls, colors="#111827", linewidths=0.45, alpha=0.45, zorder=6)

    cs0 = ax.contour(proj.xx, proj.yy, temp_s, levels=[0.0], colors="black", linewidths=2.1, zorder=10)
    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"T{level_hpa}: {float(temp.min()):+.1f}°C to {float(temp.max()):+.1f}°C")
    if proj.view_name in ("greece_zoom", "north_greece_zoom"):
        _place_clean_clabels(
            ax, proj, cs0, fmt={0.0: "0°C"}, fontsize=7.6, color="white", stroke_color="black",
            inline=False, min_tot_px=55.0, min_sep_px=120.0, same_seg_sep_px=220.0, max_per_seg=2,
            stroke_lw=2.6, zorder=12, char_count=3,
        )
    draw_spot_values(fig, ax, proj, temp, fmt_fn=_fmt_int_deg)
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_t850(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    _render_pressure_temp(proj, logos, fields, "t850_c", 850, init_dt, valid_dt, fhr, out_path, img_format=img_format)


def render_t925(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    _render_pressure_temp(proj, logos, fields, "t925_c", 925, init_dt, valid_dt, fhr, out_path, img_format=img_format)


def _render_screen_temp_like(
    proj: BaseUkmoProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    field_key: str,
    title: str,
    subtitle_suffix: str,
    badge_prefix: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    is_ng = proj.view_name == "north_greece_zoom"
    levels = T2M_NG_LEVELS if is_ng else T2M_LEVELS
    colors = T2M_NG_COLORS if is_ng else T2M_COLORS
    ticks = [str(int(v)) for v in levels] if is_ng else [str(t) for t in T2M_TICKS]

    sub = ("1°C HD Scale · " if is_ng else "") + subtitle_suffix
    fig, ax = create_ukmo_figure(
        proj, logos, title, init_dt, valid_dt, fhr, colors, ticks, "°C",
        subtitle=sub, extend="both", under_color=colors[0], over_color=colors[-1],
    )
    cmap = mcolors.ListedColormap(colors)
    cmap.set_under(colors[0])
    cmap.set_over(colors[-1])
    norm = mcolors.BoundaryNorm(levels, cmap.N)

    val_arr = fields[field_key]
    ax.contourf(proj.xx, proj.yy, val_arr, levels=levels, cmap=cmap, norm=norm, extend="both", zorder=2)

    val_s = proj.smooth_for_contours(val_arr, smooth_km=11.5)
    step = 2 if is_ng else 4
    thin_lvls = [v for v in range(-32, 44, step) if v != 0]
    ax.contour(proj.xx, proj.yy, val_s, levels=thin_lvls, colors="#111827", linewidths=0.42, alpha=0.42, zorder=6)

    cs0 = ax.contour(proj.xx, proj.yy, val_s, levels=[0.0], colors="black", linewidths=1.9, zorder=10)
    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"{badge_prefix}: {float(val_arr.min()):+.1f}°C to {float(val_arr.max()):+.1f}°C")
    if proj.view_name in ("greece_zoom", "north_greece_zoom"):
        _place_clean_clabels(
            ax, proj, cs0, fmt={0.0: "0°C"}, fontsize=7.6, color="white", stroke_color="black",
            inline=False, min_tot_px=55.0, min_sep_px=120.0, same_seg_sep_px=220.0, max_per_seg=2,
            stroke_lw=2.6, zorder=12, char_count=3,
        )
    draw_spot_values(fig, ax, proj, val_arr, fmt_fn=_fmt_int_deg)
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_t2m(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    _render_screen_temp_like(
        proj, logos, fields, "t2m_c",
        "Screen-Level Air Temperature (1.5 m AGL, °C)",
        "UKMO 1.5 m AGL screen height · Thick black line: 0 °C isotherm (frost threshold)",
        "1.5m Temp", init_dt, valid_dt, fhr, out_path, img_format=img_format,
    )


def render_tw2m(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    _render_screen_temp_like(
        proj, logos, fields, "tw2m_c",
        "Screen-Level Wet-Bulb Temperature (Tw 1.5 m, °C)",
        "Exact isobaric wet-bulb at 1.5 m AGL · Thick black line: 0 °C (rain/snow transition)",
        "Tw 1.5m", init_dt, valid_dt, fhr, out_path, img_format=img_format,
    )


def render_td2m(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    is_ng = proj.view_name == "north_greece_zoom"
    levels = TD2M_NG_LEVELS if is_ng else TD2M_LEVELS
    colors = TD2M_NG_COLORS if is_ng else TD2M_COLORS
    ticks = [str(int(v)) for v in levels] if is_ng else TD2M_TICKS

    sub = ("1°C HD Scale · " if is_ng else "") + "Solid black: 0 °C · Dashed crimson: 16 °C (humid/sultry boundary)"
    fig, ax = create_ukmo_figure(
        proj, logos, "Screen-Level Dewpoint Temperature (Td 1.5 m, °C)",
        init_dt, valid_dt, fhr, colors, ticks, "°C",
        subtitle=sub, extend="both", under_color=colors[0], over_color=colors[-1],
    )
    cmap = mcolors.ListedColormap(colors)
    cmap.set_under(colors[0])
    cmap.set_over(colors[-1])
    norm = mcolors.BoundaryNorm(levels, cmap.N)

    td = fields["td2m_c"]
    ax.contourf(proj.xx, proj.yy, td, levels=levels, cmap=cmap, norm=norm, extend="both", zorder=2)

    td_s = proj.smooth_for_contours(td, smooth_km=11.5)
    step = 2 if is_ng else 4
    thin_lvls = [v for v in range(-24, 30, step) if v not in (0, 16)]
    ax.contour(proj.xx, proj.yy, td_s, levels=thin_lvls, colors="#111827", linewidths=0.40, alpha=0.40, zorder=6)
    cs0 = ax.contour(proj.xx, proj.yy, td_s, levels=[0.0], colors="black", linewidths=1.8, zorder=9)
    if float(td_s.min()) < 16.0 <= float(td_s.max()):
        ax.contour(proj.xx, proj.yy, td_s, levels=[16.0], colors="#991b1b", linewidths=1.35, linestyles="dashed", zorder=9)

    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"Td 1.5m: {float(td.min()):+.1f}°C to {float(td.max()):+.1f}°C")
    if proj.view_name in ("greece_zoom", "north_greece_zoom"):
        _place_clean_clabels(
            ax, proj, cs0, fmt={0.0: "0°C"}, fontsize=7.5, color="white", stroke_color="black",
            inline=False, min_tot_px=55.0, min_sep_px=120.0, same_seg_sep_px=220.0, max_per_seg=2,
            stroke_lw=2.5, zorder=12, char_count=3,
        )
    draw_spot_values(fig, ax, proj, td, fmt_fn=_fmt_int_deg)
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_rh2m(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    fig, ax = create_ukmo_figure(
        proj, logos, "Screen-Level Relative Humidity (1.5 m AGL, %)",
        init_dt, valid_dt, fhr, RH_COLORS, [str(v) for v in RH_LEVELS], "%",
        subtitle="UKMO screen-level relative humidity · Blue contours: 70% & 90%",
        extend="min", under_color="#9a3412",
    )
    add_land_sea_base(ax, proj, sea_color="#eef4f9", land_color="#fafaf8")

    rh = np.clip(fields["rh2m_pct"], 0.0, 100.0)
    cmap = mcolors.ListedColormap(RH_COLORS)
    cmap.set_under("#9a3412")
    norm = mcolors.BoundaryNorm(RH_LEVELS, cmap.N)
    ax.contourf(proj.xx, proj.yy, rh, levels=RH_LEVELS, cmap=cmap, norm=norm, extend="min", alpha=0.88, zorder=4)

    rh_s = proj.smooth_for_contours(rh, smooth_km=12.0)
    ax.contour(proj.xx, proj.yy, rh_s, levels=[70, 90], colors="#1e3a8a", linewidths=0.55, alpha=0.48, zorder=7)

    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"RH 1.5m: {float(rh.min()):.0f}%–{float(rh.max()):.0f}% (Mean {float(rh.mean()):.0f}%)")
    draw_spot_values(fig, ax, proj, rh, fmt_fn=lambda v: f"{int(round(v))}")
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_theta_e850(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    tmask = _level_terrain_mask(fields, 850)
    has_terr = tmask is not None and bool(np.any(tmask[0]))
    below = tmask[0] if has_terr else None
    fig, ax = create_ukmo_figure(
        proj, logos, "850 hPa Equivalent Potential Temp. (θe, °C) & Z850 (dam)",
        init_dt, valid_dt, fhr, THETA_E_COLORS, [str(int(v)) for v in THETA_E_LEVELS], "°C",
        subtitle=(
            "Bolton (1980) Eq. 24+39 θe · Dark: Z850 (dam) · Grey: below terrain"
            if has_terr else "Bolton (1980) Eq. 24+39 θe · Dark contours: 850 hPa Geopotential Height (dam)"
        ),
        extend="both", under_color=THETA_E_COLORS[0], over_color=THETA_E_COLORS[-1],
        mask_swatch=("#cbd5e1", "Terrain") if has_terr else None,
    )
    cmap = mcolors.ListedColormap(THETA_E_COLORS)
    cmap.set_under(THETA_E_COLORS[0])
    cmap.set_over(THETA_E_COLORS[-1])
    norm = mcolors.BoundaryNorm(THETA_E_LEVELS, cmap.N)

    te = fields["theta_e850_c"]
    ax.contourf(proj.xx, proj.yy, te, levels=THETA_E_LEVELS, cmap=cmap, norm=norm, extend="both", zorder=2)

    z850 = fields["z850_dam"]
    z850_s = proj.smooth_masked_for_contours(z850, below, smooth_km=14.0) if below is not None else proj.smooth_for_contours(z850, smooth_km=14.0)
    z850_cs = np.ma.masked_where(below, z850_s) if below is not None else z850_s

    if proj.view_name == "north_greece_zoom":
        minor_lvls = np.arange(80.5, 180.5, 1.0)
        major_lvls = np.arange(80.0, 180.0, 1.0)
        minor_ls, minor_lw, major_lw, lbl_fs = "dashed", 0.72, 1.35, 8.2
    elif proj.view_name == "greece_zoom":
        minor_lvls = np.arange(81.0, 180.0, 2.0)
        major_lvls = np.arange(80.0, 180.0, 2.0)
        minor_ls, minor_lw, major_lw, lbl_fs = "solid", 0.72, 1.35, 8.2
    else:
        minor_lvls = np.array([])
        major_lvls = np.arange(80.0, 180.0, 4.0)
        minor_ls, minor_lw, major_lw, lbl_fs = "solid", 0.0, 1.15, 7.9

    if len(minor_lvls):
        cs_min = ax.contour(
            proj.xx, proj.yy, z850_cs, levels=minor_lvls,
            colors="#1e293b", linewidths=minor_lw, linestyles=minor_ls, alpha=0.62, zorder=7,
        )
        cs_min.set_path_effects([pe.withStroke(linewidth=1.5, foreground="white", alpha=0.25)])

    cs_maj = ax.contour(
        proj.xx, proj.yy, z850_cs, levels=major_lvls,
        colors="#0f172a", linewidths=major_lw, alpha=0.92, zorder=8,
    )
    cs_maj.set_path_effects([pe.withStroke(linewidth=2.1, foreground="white", alpha=0.36)])

    if has_terr and tmask is not None:
        _shade_smooth_terrain_mask(ax, proj, tmask[1], threshold=tmask[2], zorder=10.3)
    add_coast_and_borders(ax, proj, above_terrain=has_terr)
    te_valid = te[~below] if (below is not None and np.any(~below)) else te
    z_valid = z850[~below] if (below is not None and np.any(~below)) else z850
    draw_summary_badge(
        ax, proj,
        f"θe850: {float(te_valid.min()):+.1f}°C to {float(te_valid.max()):+.1f}°C · Z850: {float(z_valid.min()):.0f}–{float(z_valid.max()):.0f} dam",
    )
    _place_clean_clabels(
        ax, proj, cs_maj, fmt="%d", fontsize=lbl_fs, color="#0f172a", stroke_color="white",
        inline=False, inline_spacing=4.0, min_tot_px=75.0, min_sep_px=110.0,
        same_seg_sep_px=150.0, long_seg_px=420.0, max_per_seg=2, box_pill=True, zorder=13, char_count=3,
    )
    save_figure_atomic(fig, out_path, img_format=img_format)


def _render_zero_isotherm_level(
    proj: BaseUkmoProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    field_key: str,
    sfc_field_key: str,
    sfc_label: str,
    title: str,
    subtitle: str,
    badge_prefix: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    fig, ax = create_ukmo_figure(
        proj, logos, title,
        init_dt, valid_dt, fhr, FREEZE_COLORS, [str(v) for v in FREEZE_LEVELS], "m ASL",
        subtitle=subtitle,
        extend="max", over_color=FREEZE_COLORS[-1],
    )
    cmap = mcolors.ListedColormap(FREEZE_COLORS)
    cmap.set_over(FREEZE_COLORS[-1])
    norm = mcolors.BoundaryNorm(FREEZE_LEVELS, cmap.N)

    zf = fields[field_key]
    ax.contourf(proj.xx, proj.yy, zf, levels=FREEZE_LEVELS, cmap=cmap, norm=norm, extend="max", zorder=2)

    zf_s = proj.smooth_for_contours(zf, smooth_km=12.5)
    ax.contour(
        proj.xx, proj.yy, zf_s, levels=range(400, 4400, 400),
        colors="#0f172a", linewidths=0.50, alpha=0.45, zorder=5,
    )

    cs_sfc0 = None
    if sfc_field_key in fields:
        is_wide = proj.view_name in ("europe_zoom", "euro_atlantic")
        sfc_s = proj.smooth_for_contours(fields[sfc_field_key], smooth_km=20.0 if is_wide else 11.5)
        if float(sfc_s.min()) < 0.0 <= float(sfc_s.max()):
            lw = 1.05 if is_wide else 1.55
            halo_w = 1.95 if is_wide else 2.90
            dash = (0, (4.0, 2.5)) if is_wide else (0, (5.0, 2.8))
            cs_sfc0 = ax.contour(
                proj.xx, proj.yy, sfc_s, levels=[0.0],
                colors=["#be123c"], linewidths=lw, linestyles=[dash],
                alpha=0.88 if is_wide else 0.96, zorder=10,
            )
            cs_sfc0.set_path_effects([pe.withStroke(linewidth=halo_w, foreground="white", alpha=0.82 if is_wide else 0.92)])

    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"{badge_prefix}: {float(zf.min()):.0f}–{float(zf.max()):.0f} m ASL")
    if cs_sfc0 is not None and proj.view_name in ("greece_zoom", "north_greece_zoom"):
        _place_clean_clabels(
            ax, proj, cs_sfc0, fmt={0.0: sfc_label}, fontsize=7.0,
            color="#9f1239", stroke_color="white", inline=False,
            min_tot_px=65.0, min_sep_px=130.0, same_seg_sep_px=240.0, max_per_seg=2,
            stroke_lw=2.6, zorder=12, char_count=4,
        )
    draw_spot_values(
        fig, ax, proj, zf,
        fmt_fn=lambda v: f"{int(round(v / 10.0) * 10)}",
        zero_alpha=0.58, zero_scale=0.88,
    )
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_freezing_level(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    _render_zero_isotherm_level(
        proj, logos, fields, "zfreeze_m", "t2m_c", "T0°",
        "Freezing Level Altitude (0 °C Isotherm, m ASL)",
        "Highest free-atm T = 0 °C (400–1000 hPa + 1.5m) · Dashed crimson: T 1.5m = 0 °C",
        "0°C Lvl", init_dt, valid_dt, fhr, out_path, img_format=img_format,
    )


def render_wet_bulb_zero(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    _render_zero_isotherm_level(
        proj, logos, fields, "zwbz_m", "tw2m_c", "Tw0°",
        "Wet-Bulb Zero Level (Tw = 0 °C, m ASL)",
        "Highest free-atm Tw = 0 °C (const-w below terrain) · Dashed crimson: Tw 1.5m = 0 °C",
        "WBZ 0°C", init_dt, valid_dt, fhr, out_path, img_format=img_format,
    )


# ---------------------------------------------------------------------------
# Wind, Shear, Jet & Streamline Renderers
# ---------------------------------------------------------------------------
def render_wind10m(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    fig, ax = create_ukmo_figure(
        proj, logos, "10 m Wind Speed & Direction (km/h & Beaufort)", init_dt, valid_dt, fhr,
        WIND10M_COLORS, [str(v) for v in WIND10M_LEVELS], "km/h", bf_notes=WIND10M_BF_NOTES,
        extend="max", over_color=WIND10M_COLORS[-1],
    )
    cmap = mcolors.ListedColormap(WIND10M_COLORS)
    cmap.set_over(WIND10M_COLORS[-1])
    norm = mcolors.BoundaryNorm(WIND10M_LEVELS, cmap.N)

    wspd = fields["wspd10_kmh"]
    ax.contourf(proj.xx, proj.yy, wspd, levels=WIND10M_LEVELS, cmap=cmap, norm=norm, extend="max", zorder=2)

    _draw_wind_arrows(ax, proj, fields["u10_map"], fields["v10_map"], wspd, min_speed_kmh=1.0)
    add_coast_and_borders(ax, proj)
    pk = float(wspd.max())
    draw_summary_badge(ax, proj, f"Peak 10m Wind: {pk:.0f} km/h ({kmh_to_beaufort(pk)} Bf)")
    draw_spot_values(fig, ax, proj, wspd, fmt_fn=lambda v: f"{int(round(v))}", min_val=0.0, wind_speed_for_arrows=wspd)
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_gust6h_max(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    gust = fields["gust6h_kmh"]
    pk = float(gust.max())
    mn = float(gust.min())
    gust_s = proj.smooth_for_contours(gust, smooth_km=12.5) if pk >= 62.0 else None
    has_62 = gust_s is not None and bool(np.nanmin(gust_s) < 62.0 <= np.nanmax(gust_s))
    has_89 = gust_s is not None and bool(np.nanmin(gust_s) < 89.0 <= np.nanmax(gust_s))
    if has_62 and has_89:
        sub = "Dashed red lines: 62 km/h (8 Bf) & 89 km/h (10 Bf) wind gusts"
    elif has_62:
        sub = "Dashed red line: 62 km/h (8 Bf) wind gust threshold"
    elif has_89:
        sub = "Dashed red line: 89 km/h (10 Bf) wind gust threshold (all ≥ 62 km/h)"
    elif pk >= 89.0:
        sub = (
            "Local gusts ≥ 89 km/h (10 Bf) (contour smoothed below threshold)"
            if mn < 89.0 else "All domain gusts ≥ 89 km/h (10 Bf)"
        )
    elif pk >= 62.0:
        sub = (
            "Local gusts ≥ 62 km/h (8 Bf) (contour smoothed below threshold)"
            if mn < 62.0 else "All domain gusts ≥ 62 km/h (8 Bf)"
        )
    else:
        sub = "Gust threshold lines: 62 km/h (8 Bf) & 89 km/h (10 Bf) dashed (not reached)"

    title = f"6-Hour Maximum 10 m Wind Gust (km/h & Beaufort) · +{max(0, fhr - 6):03d}–{fhr:03d}h"
    fig, ax = create_ukmo_figure(
        proj, logos, title, init_dt, valid_dt, fhr,
        GUST_COLORS, [str(v) for v in GUST_LEVELS], "km/h", bf_notes=GUST_BF_NOTES,
        subtitle=sub, extend="max", over_color=GUST_COLORS[-1],
    )
    cmap = mcolors.ListedColormap(GUST_COLORS)
    cmap.set_over(GUST_COLORS[-1])
    norm = mcolors.BoundaryNorm(GUST_LEVELS, cmap.N)

    ax.contourf(proj.xx, proj.yy, gust, levels=GUST_LEVELS, cmap=cmap, norm=norm, extend="max", zorder=2)

    if gust_s is not None:
        ax.contour(
            proj.xx, proj.yy, gust_s, levels=[62.0, 89.0],
            colors="#7f1d1d", linewidths=[0.80, 1.20], linestyles="dashed", alpha=0.60, zorder=7,
        )

    add_coast_and_borders(ax, proj)
    pk = float(gust.max())
    draw_summary_badge(ax, proj, f"6h Max Gust: {pk:.0f} km/h ({kmh_to_beaufort(pk)} Bf)")
    draw_spot_values(fig, ax, proj, gust, fmt_fn=lambda v: f"{int(round(v))}", min_val=0.0)
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_jet300(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    z_step = 2 if proj.view_name in ("greece_zoom", "north_greece_zoom") else 4
    fig, ax = create_ukmo_figure(
        proj, logos, "300 hPa Jet Stream (km/h) & 500 hPa Geopotential (dam)",
        init_dt, valid_dt, fhr, JET300_COLORS, [str(v) for v in JET300_LEVELS], "km/h",
        subtitle=f"Contours: 500 hPa Geopotential (every {z_step} dam) · Arrows: 300 hPa Jet ≥ 110 km/h",
        extend="max", over_color=JET300_COLORS[-1],
    )
    add_land_sea_base(ax, proj)

    wspd300 = np.ma.masked_less(fields["wspd300_kmh"], JET300_LEVELS[0])
    cmap = mcolors.ListedColormap(JET300_COLORS)
    cmap.set_over(JET300_COLORS[-1])
    norm = mcolors.BoundaryNorm(JET300_LEVELS, cmap.N)
    ax.contourf(proj.xx, proj.yy, wspd300, levels=JET300_LEVELS, cmap=cmap, norm=norm, extend="max", alpha=0.90, zorder=4)

    z500_s = proj.smooth_for_contours(fields["z500_dam"], smooth_km=14.0)
    z_lvls = np.arange(480, 624, z_step)
    maj_step = 4 if z_step == 2 else 8
    lws = [1.30 if int(v) % maj_step == 0 else 0.78 for v in z_lvls]
    lcols = ["#0f172a" if int(v) % maj_step == 0 else "#334155" for v in z_lvls]
    cs_z = ax.contour(
        proj.xx, proj.yy, z500_s, levels=z_lvls,
        colors=lcols, linewidths=lws, alpha=0.88, zorder=7,
    )
    cs_z.set_path_effects([pe.withStroke(linewidth=2.1, foreground="white", alpha=0.52)])

    stride = (
        26 if proj.view_name == "north_greece_zoom"
        else (28 if proj.view_name == "greece_zoom" else (30 if proj.view_name == "euro_atlantic" else 34))
    )
    sub_x = proj.xx[14::stride, 14::stride]
    sub_y = proj.yy[14::stride, 14::stride]
    sub_u = fields["u300_map"][14::stride, 14::stride]
    sub_v = fields["v300_map"][14::stride, 14::stride]
    sub_s = fields["wspd300_kmh"][14::stride, 14::stride]
    mask = sub_s >= 110.0
    if np.any(mask):
        mag = np.maximum(np.hypot(sub_u[mask], sub_v[mask]), 1e-4)
        ax.quiver(
            sub_x[mask], sub_y[mask], sub_u[mask] / mag, sub_v[mask] / mag,
            color="#0f172a", scale=34.0, width=0.0022, headwidth=3.8, headlength=4.5, alpha=0.85, zorder=10,
        )

    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"Peak 300hPa Jet: {float(fields['wspd300_kmh'].max()):.0f} km/h")
    lbl_fs = 7.7 if proj.view_name in ("greece_zoom", "north_greece_zoom") else 7.3
    _place_clean_clabels(
        ax, proj, cs_z, fmt="%d", fontsize=lbl_fs, color="#0f172a", stroke_color="white",
        inline=False, inline_spacing=4.0, min_tot_px=65.0, min_sep_px=85.0,
        same_seg_sep_px=165.0, long_seg_px=400.0, max_per_seg=2, box_pill=True, zorder=13, char_count=3,
    )
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_rh_map(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    rh_key: str, title: str, wind_level_tag: str,
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path,
    img_format: str = "png8", stream_cache: StreamCache | None = None,
) -> None:
    lvl_hpa = 850 if rh_key == "rh850_pct" else (700 if rh_key == "rh700_pct" else None)
    tmask = _level_terrain_mask(fields, lvl_hpa) if lvl_hpa is not None else None
    has_terr = tmask is not None and bool(np.any(tmask[0]))
    below = tmask[0] if has_terr else None
    fig, ax = create_ukmo_figure(
        proj, logos, title, init_dt, valid_dt, fhr,
        RH_COLORS, [str(v) for v in RH_LEVELS], "%",
        subtitle=f"{lvl_hpa} hPa relative humidity & flow · Grey: below terrain" if has_terr else None,
        extend="min", under_color="#9a3412",
        mask_swatch=("#cbd5e1", "Terrain") if has_terr else None,
    )
    add_land_sea_base(ax, proj, sea_color="#eef4f9", land_color="#fafaf8")

    rh = np.clip(fields[rh_key], 0.0, 100.0)
    cmap = mcolors.ListedColormap(RH_COLORS)
    cmap.set_under("#9a3412")
    norm = mcolors.BoundaryNorm(RH_LEVELS, cmap.N)
    ax.contourf(proj.xx, proj.yy, rh, levels=RH_LEVELS, cmap=cmap, norm=norm, extend="min", alpha=0.88, zorder=4)

    rh_s = proj.smooth_masked_for_contours(rh, below, smooth_km=13.0) if below is not None else proj.smooth_for_contours(rh, smooth_km=13.0)
    rh_cs = np.ma.masked_where(below, rh_s) if below is not None else rh_s
    ax.contour(proj.xx, proj.yy, rh_cs, levels=[70, 90], colors="#1e3a8a", linewidths=0.55, alpha=0.45, zorder=7)

    uk = f"u{wind_level_tag}_map"
    vk = f"v{wind_level_tag}_map"
    if uk in fields and vk in fields:
        _draw_streamlines(
            ax, proj, fields[uk], fields[vk],
            color="#1e293b", base_lw=0.52, alpha=0.80,
            arrow_spacing_px=68.0, halo_lw=1.25, halo_alpha=0.38,
            d_seed_px=23.0, d_stop_px=9.0, min_len_px=46.0, min_arrow_sep_px=23.0, arrow_ms=5.8,
            cached_streams=stream_cache.get(wind_level_tag) if stream_cache else None,
        )

    if has_terr and tmask is not None:
        _shade_smooth_terrain_mask(ax, proj, tmask[1], threshold=tmask[2], zorder=10.3)
    add_coast_and_borders(ax, proj, above_terrain=has_terr)
    rh_valid = rh[~below] if (below is not None and np.any(~below)) else rh
    draw_summary_badge(ax, proj, f"RH: {float(rh_valid.min()):.0f}%–{float(rh_valid.max()):.0f}% (Mean {float(rh_valid.mean()):.0f}%)")
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_upper_wind_stream(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    level_hpa: int, init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path,
    img_format: str = "png8", stream_cache: StreamCache | None = None,
) -> None:
    levels = UPPER_WIND_LEVELS[level_hpa]
    title = f"{level_hpa} hPa Wind Speed (km/h) & Streamlines"
    if level_hpa == 500:
        title += " + Z500 (dam)"

    tmask = _level_terrain_mask(fields, level_hpa) if level_hpa in (850, 700) else None
    has_terr = tmask is not None and bool(np.any(tmask[0]))
    below = tmask[0] if has_terr else None
    fig, ax = create_ukmo_figure(
        proj, logos, title, init_dt, valid_dt, fhr,
        UPPER_WIND_COLORS, [str(v) for v in levels], "km/h",
        subtitle=f"{level_hpa} hPa wind speed & streamlines · Grey: below terrain" if has_terr else None,
        extend="max", over_color=UPPER_WIND_COLORS[-1],
        mask_swatch=("#cbd5e1", "Terrain") if has_terr else None,
    )
    cmap = mcolors.ListedColormap(UPPER_WIND_COLORS)
    cmap.set_over(UPPER_WIND_COLORS[-1])
    norm = mcolors.BoundaryNorm(levels, cmap.N)

    wspd = fields[f"wspd{level_hpa}_kmh"]
    ax.contourf(proj.xx, proj.yy, wspd, levels=levels, cmap=cmap, norm=norm, extend="max", zorder=2)

    cs_z = None
    if level_hpa == 500 and "z500_dam" in fields:
        z500_s = proj.smooth_for_contours(fields["z500_dam"], smooth_km=14.0)
        z_step = 8 if proj.view_name in ("europe_zoom", "euro_atlantic") else (2 if proj.view_name == "north_greece_zoom" else 4)
        cs_z = ax.contour(proj.xx, proj.yy, z500_s, levels=np.arange(480, 620, z_step), colors="#334155", linewidths=0.90, alpha=0.82, zorder=7)

    _draw_streamlines(
        ax, proj, fields[f"u{level_hpa}_map"], fields[f"v{level_hpa}_map"],
        color="#0f172a", base_lw=0.55, alpha=0.85,
        arrow_spacing_px=64.0, halo_lw=1.30, halo_alpha=0.42,
        d_seed_px=23.0, d_stop_px=9.0, min_len_px=46.0, min_arrow_sep_px=22.0, arrow_ms=6.0,
        cached_streams=stream_cache.get(str(level_hpa)) if stream_cache else None,
    )

    if has_terr and tmask is not None:
        _shade_smooth_terrain_mask(ax, proj, tmask[1], threshold=tmask[2], zorder=10.3)
    add_coast_and_borders(ax, proj, above_terrain=has_terr)
    w_valid = wspd[~below] if (below is not None and np.any(~below)) else wspd
    draw_summary_badge(ax, proj, f"Peak {level_hpa}hPa Wind: {float(w_valid.max()):.0f} km/h")
    if cs_z is not None:
        lbl_fs = 7.7 if proj.view_name in ("greece_zoom", "north_greece_zoom") else 7.3
        _place_clean_clabels(
            ax, proj, cs_z, fmt="%d", fontsize=lbl_fs, color="#0f172a", stroke_color="white",
            inline=False, inline_spacing=3.5, min_tot_px=65.0, min_sep_px=80.0,
            same_seg_sep_px=175.0, max_per_seg=2, box_pill=True, zorder=13, char_count=3,
        )
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_mean_wind_850_500(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path,
    img_format: str = "png8", stream_cache: StreamCache | None = None,
) -> None:
    levels = UPPER_WIND_850_500_LEVELS
    fig, ax = create_ukmo_figure(
        proj, logos, "850–500 hPa Mean Steering Wind (km/h) & Streamlines",
        init_dt, valid_dt, fhr, UPPER_WIND_COLORS, [str(v) for v in levels], "km/h",
        subtitle="Hydrostatic mass-weighted layer mean (50 hPa steps, 850–500 hPa)",
        extend="max", over_color=UPPER_WIND_COLORS[-1],
    )
    cmap = mcolors.ListedColormap(UPPER_WIND_COLORS)
    cmap.set_over(UPPER_WIND_COLORS[-1])
    norm = mcolors.BoundaryNorm(levels, cmap.N)

    wspd = fields["wspd_mean_850_500_kmh"]
    ax.contourf(proj.xx, proj.yy, wspd, levels=levels, cmap=cmap, norm=norm, extend="max", zorder=2)

    _draw_streamlines(
        ax, proj, fields["umean_850_500_map"], fields["vmean_850_500_map"],
        color="#0f172a", base_lw=0.55, alpha=0.85,
        arrow_spacing_px=64.0, halo_lw=1.30, halo_alpha=0.42,
        d_seed_px=23.0, d_stop_px=9.0, min_len_px=46.0, min_arrow_sep_px=22.0, arrow_ms=6.0,
        cached_streams=stream_cache.get("mean_850_500") if stream_cache else None,
    )
    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"Peak 850–500hPa Wind: {float(wspd.max()):.0f} km/h")
    save_figure_atomic(fig, out_path, img_format=img_format)


def _render_shear_layer(
    proj: BaseUkmoProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    prefix: str,
    title: str,
    subtitle: str,
    levels: list[float] | list[int],
    crit_ms: float,
    min_arrow_ms: float,
    badge_prefix: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    fig, ax = create_ukmo_figure(
        proj, logos, title, init_dt, valid_dt, fhr,
        SHEAR06_COLORS, [f"{v:g}" for v in levels], "m/s",
        subtitle=subtitle, extend="max", over_color=SHEAR06_COLORS[-1],
    )
    cmap = mcolors.ListedColormap(SHEAR06_COLORS)
    cmap.set_over(SHEAR06_COLORS[-1])
    norm = mcolors.BoundaryNorm(levels, cmap.N)

    shear_ms = fields[f"{prefix}_ms"]
    ax.contourf(proj.xx, proj.yy, shear_ms, levels=levels, cmap=cmap, norm=norm, extend="max", zorder=2)

    shear_s = proj.smooth_for_contours(shear_ms, smooth_km=13.0)
    cs_c = None
    if float(shear_s.min()) < crit_ms <= float(shear_s.max()):
        cs_c = ax.contour(
            proj.xx, proj.yy, shear_s, levels=[crit_ms],
            colors="#450a0a", linewidths=1.35, linestyles="dashed", alpha=0.82, zorder=8,
        )

    shear_kmh = shear_ms * np.float32(3.6)
    _draw_wind_arrows(
        ax, proj,
        fields[f"u{prefix}_map"] * np.float32(3.6), fields[f"v{prefix}_map"] * np.float32(3.6),
        shear_kmh, min_speed_kmh=min_arrow_ms * 3.6,
    )
    add_coast_and_borders(ax, proj)
    pk = float(shear_ms.max())
    draw_summary_badge(ax, proj, f"{badge_prefix}: {pk:.1f} m/s ({pk * 1.94384:.0f} kt)")
    if cs_c is not None and proj.view_name in ("greece_zoom", "north_greece_zoom"):
        _place_clean_clabels(
            ax, proj, cs_c, fmt={crit_ms: f"{crit_ms:g} m/s"}, fontsize=7.6, color="white", stroke_color="#450a0a",
            inline=False, min_tot_px=55.0, min_sep_px=120.0, same_seg_sep_px=220.0, max_per_seg=2,
            stroke_lw=2.6, zorder=12, char_count=6,
        )
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_shear_0_6km(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    _render_shear_layer(
        proj, logos, fields, "shear06",
        "0–6 km AGL Deep Layer Bulk Wind Shear (m/s)",
        "Vector |V(6 km AGL) − V(10 m)| · Dashed line: 20 m/s (~39 kt supercell shear threshold)",
        SHEAR06_LEVELS, 20.0, 4.0, "Peak 0–6km Shear",
        init_dt, valid_dt, fhr, out_path, img_format=img_format,
    )


def render_shear_0_1km(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    _render_shear_layer(
        proj, logos, fields, "shear01",
        "0–1 km AGL Low-Level Bulk Wind Shear (m/s)",
        "Vector |V(1 km AGL) − V(10 m)| · Dashed line: 10 m/s (~19 kt tornadic/mesocyclone threshold)",
        SHEAR01_LEVELS, 10.0, 2.5, "Peak 0–1km Shear",
        init_dt, valid_dt, fhr, out_path, img_format=img_format,
    )


def render_shear_0_3km(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    _render_shear_layer(
        proj, logos, fields, "shear03",
        "0–3 km AGL Lower-Mid Bulk Wind Shear (m/s)",
        "Vector |V(3 km AGL) − V(10 m)| · Dashed line: 15 m/s (~29 kt multicell/bow-echo threshold)",
        SHEAR03_LEVELS, 15.0, 3.5, "Peak 0–3km Shear",
        init_dt, valid_dt, fhr, out_path, img_format=img_format,
    )


# ---------------------------------------------------------------------------
# Instability, Lapse Rates, Dynamics & Advection Renderers
# ---------------------------------------------------------------------------
def render_mlcape(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    fig, ax = create_ukmo_figure(
        proj, logos, "Mixed-Layer CAPE (0–500 m, J/kg)",
        init_dt, valid_dt, fhr, MLCAPE_COLORS, [str(v) for v in MLCAPE_LEVELS], "J/kg",
        subtitle="UKMO lowest-500 m mixed parcel convective instability (masked < 25 J/kg)",
        extend="max", over_color=MLCAPE_COLORS[-1],
    )
    add_land_sea_base(ax, proj)

    cape = fields["mlcape_jkg"]
    cape_m = np.ma.masked_less(cape, MLCAPE_LEVELS[0])
    cmap = mcolors.ListedColormap(MLCAPE_COLORS)
    cmap.set_over(MLCAPE_COLORS[-1])
    norm = mcolors.BoundaryNorm(MLCAPE_LEVELS, cmap.N)
    ax.contourf(proj.xx, proj.yy, cape_m, levels=MLCAPE_LEVELS, cmap=cmap, norm=norm, extend="max", alpha=0.90, zorder=4)

    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"Peak MLCAPE: {float(cape.max()):.0f} J/kg")
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_lapse_rate(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    field_key: str, layer_tag: str, init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int,
    out_path: Path, img_format: str = "png8",
) -> None:
    base_lvl = 850 if "850" in field_key else (700 if "700" in field_key else None)
    tmask = _level_terrain_mask(fields, base_lvl) if base_lvl is not None else None
    has_terr = tmask is not None and bool(np.any(tmask[0]))
    below = tmask[0] if has_terr else None
    sub = (
        f"Dashed: 6.5 °C/km · Bold: 7.5 °C/km (steep instability) · Grey: {base_lvl} hPa below terrain"
        if has_terr
        else "Dashed: 6.5 °C/km (moist/standard) · Solid bold: 7.5 °C/km (steep convective instability)"
    )
    fig, ax = create_ukmo_figure(
        proj, logos, f"{layer_tag} Temperature Lapse Rate (°C/km)",
        init_dt, valid_dt, fhr, LAPSE_COLORS, [f"{v:g}" for v in LAPSE_LEVELS], "°C/km",
        subtitle=sub,
        extend="both", under_color=LAPSE_COLORS[0], over_color=LAPSE_COLORS[-1],
        mask_swatch=("#94a3b8", "Terrain") if has_terr else None,
    )
    cmap = mcolors.ListedColormap(LAPSE_COLORS)
    cmap.set_under(LAPSE_COLORS[0])
    cmap.set_over(LAPSE_COLORS[-1])
    norm = mcolors.BoundaryNorm(LAPSE_LEVELS, cmap.N)

    lr = fields[field_key]
    ax.contourf(proj.xx, proj.yy, lr, levels=LAPSE_LEVELS, cmap=cmap, norm=norm, extend="both", zorder=2)

    lr_s = proj.smooth_masked_for_contours(lr, below, smooth_km=14.0) if below is not None else proj.smooth_for_contours(lr, smooth_km=14.0)
    lr_cs = np.ma.masked_where(below, lr_s) if below is not None else lr_s
    lr_s_valid = lr_s[~below] if (below is not None and np.any(~below)) else lr_s
    if lr_s_valid.size:
        lo_v, hi_v = float(lr_s_valid.min()), float(lr_s_valid.max())
        if lo_v < 6.5 <= hi_v:
            ax.contour(proj.xx, proj.yy, lr_cs, levels=[6.5], colors="#1e293b", linewidths=0.85, linestyles="dashed", alpha=0.65, zorder=7)
        if lo_v < 7.5 <= hi_v:
            ax.contour(proj.xx, proj.yy, lr_cs, levels=[7.5], colors="#450a0a", linewidths=1.35, alpha=0.85, zorder=8)

    if has_terr and tmask is not None:
        _shade_smooth_terrain_mask(ax, proj, tmask[1], threshold=tmask[2], color="#94a3b8", edge_color="#475569", zorder=10.3)
    add_coast_and_borders(ax, proj, above_terrain=has_terr)
    lr_valid = lr[~below] if (below is not None and np.any(~below)) else lr
    draw_summary_badge(ax, proj, f"{layer_tag} LR: {float(lr_valid.min()):.1f}–{float(lr_valid.max()):.1f} °C/km")
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_vort_map(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    level_hpa: int, init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path,
    img_format: str = "png8", stream_cache: StreamCache | None = None,
) -> None:
    title = f"{level_hpa} hPa Relative Vorticity (10⁻⁵ s⁻¹) & Wind Streamlines"
    if level_hpa == 500:
        title += " + Z500 (dam)"

    tmask = _level_terrain_mask(fields, level_hpa) if level_hpa in (850, 700) else None
    has_terr = tmask is not None and bool(np.any(tmask[0]))
    below = tmask[0] if has_terr else None
    smooth_km = 24.0 if proj.view_name in ("euro_atlantic", "europe_zoom") else 18.0
    sub = (
        f"Dark: ζ = 0 (cyclonic + / anticyclonic −) · {level_hpa} hPa flow · Grey: terrain (~{int(smooth_km)} km)"
        if has_terr
        else f"Dark line: ζ = 0 (cyclonic + vs anticyclonic −) · {level_hpa} hPa flow (~{int(smooth_km)} km filter)"
    )
    fig, ax = create_ukmo_figure(
        proj, logos, title, init_dt, valid_dt, fhr,
        VORT_COLORS, [str(v) for v in VORT_LEVELS], "10⁻⁵ s⁻¹",
        subtitle=sub,
        extend="both", under_color=VORT_COLORS[0], over_color=VORT_COLORS[-1],
        mask_swatch=("#cbd5e1", "Terrain") if has_terr else None,
    )
    cmap = mcolors.ListedColormap(VORT_COLORS)
    cmap.set_under(VORT_COLORS[0])
    cmap.set_over(VORT_COLORS[-1])
    norm = mcolors.BoundaryNorm(VORT_LEVELS, cmap.N)

    uk, vk = f"u{level_hpa}_map", f"v{level_hpa}_map"
    if uk in fields and vk in fields:
        if below is not None:
            us = proj.smooth_masked_for_contours(fields[uk], below, smooth_km=smooth_km)
            vs = proj.smooth_masked_for_contours(fields[vk], below, smooth_km=smooth_km)
            vort_s = proj.conformal_vorticity_1e5(us, vs)
        else:
            vort_s = proj.conformal_vorticity_1e5(fields[uk], fields[vk], smooth_km=smooth_km)
    else:
        raw_v = fields[f"vort{level_hpa}_1e5"]
        vort_s = proj.smooth_masked_for_contours(raw_v, below, smooth_km=smooth_km) if below is not None else proj.smooth_for_contours(raw_v, smooth_km=smooth_km)

    ax.contourf(proj.xx, proj.yy, vort_s, levels=VORT_LEVELS, cmap=cmap, norm=norm, extend="both", zorder=2)
    vort_cs = np.ma.masked_where(below, vort_s) if below is not None else vort_s
    ax.contour(proj.xx, proj.yy, vort_cs, levels=[0.0], colors="#0f172a", linewidths=0.80, alpha=0.50, zorder=8)

    cs_z = None
    if level_hpa == 500 and "z500_dam" in fields:
        z500_s = proj.smooth_for_contours(fields["z500_dam"], smooth_km=14.0)
        z_step = 8 if proj.view_name in ("europe_zoom", "euro_atlantic") else (2 if proj.view_name == "north_greece_zoom" else 4)
        cs_z = ax.contour(proj.xx, proj.yy, z500_s, levels=np.arange(480, 620, z_step), colors="#1e293b", linewidths=0.95, alpha=0.84, zorder=9)

    if uk in fields and vk in fields:
        _draw_streamlines(
            ax, proj, fields[uk], fields[vk],
            color="#1e293b", base_lw=0.48, alpha=0.62,
            arrow_spacing_px=78.0, halo_lw=1.15, halo_alpha=0.32,
            d_seed_px=23.0, d_stop_px=9.0, min_len_px=46.0, min_arrow_sep_px=24.0, arrow_ms=5.6,
            cached_streams=stream_cache.get(str(level_hpa)) if stream_cache else None,
        )

    if has_terr and tmask is not None:
        _shade_smooth_terrain_mask(ax, proj, tmask[1], threshold=tmask[2], zorder=10.3)
    add_coast_and_borders(ax, proj, above_terrain=has_terr)
    v_valid = vort_s[~below] if (below is not None and np.any(~below)) else vort_s
    draw_summary_badge(ax, proj, f"ζ{level_hpa}: {float(v_valid.min()):+.0f} to {float(v_valid.max()):+.0f} ×10⁻⁵ s⁻¹")
    if cs_z is not None:
        lbl_fs = 7.7 if proj.view_name in ("greece_zoom", "north_greece_zoom") else 7.3
        _place_clean_clabels(
            ax, proj, cs_z, fmt="%d", fontsize=lbl_fs, color="#0f172a", stroke_color="white",
            inline=False, inline_spacing=3.5, min_tot_px=65.0, min_sep_px=80.0,
            same_seg_sep_px=175.0, max_per_seg=2, box_pill=True, zorder=13, char_count=3,
        )
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_tadv_850(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path,
    img_format: str = "png8", stream_cache: StreamCache | None = None,
) -> None:
    tmask = _level_terrain_mask(fields, 850)
    has_terr = tmask is not None and bool(np.any(tmask[0]))
    below = tmask[0] if has_terr else None
    smooth_km = 24.0 if proj.view_name in ("euro_atlantic", "europe_zoom") else 18.0
    sub = (
        f"Warm (+) / Cold (−) advection · T850 dashed · 850 hPa flow · Grey: terrain (~{int(smooth_km)} km)"
        if has_terr
        else f"Warm (+) / Cold (−) advection · Dashed T850 & 850 hPa flow (~{int(smooth_km)} km)"
    )
    fig, ax = create_ukmo_figure(
        proj, logos, "850 hPa Temperature Advection (K/h) & Isotherms",
        init_dt, valid_dt, fhr, TADV_COLORS, [f"{v:g}" for v in TADV_LEVELS], "K/h",
        subtitle=sub,
        extend="both", under_color=TADV_COLORS[0], over_color=TADV_COLORS[-1],
        mask_swatch=("#cbd5e1", "Terrain") if has_terr else None,
    )
    cmap = mcolors.ListedColormap(TADV_COLORS)
    cmap.set_under(TADV_COLORS[0])
    cmap.set_over(TADV_COLORS[-1])
    norm = mcolors.BoundaryNorm(TADV_LEVELS, cmap.N)

    t_src = fields.get("t850_free_c", fields["t850_c"])
    if "u850_map" in fields and "v850_map" in fields:
        if below is not None:
            us = proj.smooth_masked_for_contours(fields["u850_map"], below, smooth_km=smooth_km)
            vs = proj.smooth_masked_for_contours(fields["v850_map"], below, smooth_km=smooth_km)
            ts = proj.smooth_masked_for_contours(t_src, below, smooth_km=smooth_km)
            tadv_s = (proj.conformal_scalar_advection(us, vs, ts) * 3600.0).astype(np.float32)
        else:
            tadv_s = (
                proj.conformal_scalar_advection(fields["u850_map"], fields["v850_map"], t_src, smooth_km=smooth_km)
                * 3600.0
            ).astype(np.float32)
    else:
        tadv_raw = fields["tadv850_kh"]
        tadv_s = (
            proj.smooth_masked_for_contours(tadv_raw, below, smooth_km=smooth_km)
            if below is not None else proj.smooth_for_contours(tadv_raw, smooth_km=smooth_km)
        )
    ax.contourf(proj.xx, proj.yy, tadv_s, levels=TADV_LEVELS, cmap=cmap, norm=norm, extend="both", zorder=2)
    tadv_cs = np.ma.masked_where(below, tadv_s) if below is not None else tadv_s
    ax.contour(proj.xx, proj.yy, tadv_cs, levels=[0.0], colors="#475569", linewidths=0.70, alpha=0.45, zorder=6)

    t850_s = proj.smooth_masked_for_contours(t_src, below, smooth_km=13.5) if below is not None else proj.smooth_for_contours(t_src, smooth_km=13.5)
    t850_cs = np.ma.masked_where(below, t850_s) if below is not None else t850_s
    t_step = 2 if proj.view_name in ("greece_zoom", "north_greece_zoom") else 4
    cs_t = ax.contour(proj.xx, proj.yy, t850_cs, levels=range(-32, 36, t_step), colors="#0f172a", linewidths=0.65, linestyles="dashed", alpha=0.58, zorder=8)

    if "u850_map" in fields and "v850_map" in fields:
        _draw_streamlines(
            ax, proj, fields["u850_map"], fields["v850_map"],
            color="#1e293b", base_lw=0.48, alpha=0.58,
            arrow_spacing_px=78.0, halo_lw=1.15, halo_alpha=0.30,
            d_seed_px=23.0, d_stop_px=9.0, min_len_px=46.0, min_arrow_sep_px=24.0, arrow_ms=5.5,
            cached_streams=stream_cache.get("850") if stream_cache else None,
        )

    if has_terr and tmask is not None:
        _shade_smooth_terrain_mask(ax, proj, tmask[1], threshold=tmask[2], zorder=10.3)
    add_coast_and_borders(ax, proj, above_terrain=has_terr)
    t_valid = tadv_s[~below] if (below is not None and np.any(~below)) else tadv_s
    draw_summary_badge(ax, proj, f"Tadv850: {float(t_valid.min()):+.2f} to {float(t_valid.max()):+.2f} K/h")
    _place_clean_clabels(
        ax, proj, cs_t, fmt="%d°", fontsize=7.0, color="#0f172a", stroke_color="white",
        inline=False, inline_spacing=3.0, min_tot_px=65.0, min_sep_px=85.0,
        same_seg_sep_px=165.0, max_per_seg=2, stroke_lw=2.2, zorder=12, char_count=4,
    )
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_pva_500(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    if proj.view_name == "euro_atlantic":
        smooth_km = 70.0
    elif proj.view_name == "europe_zoom":
        smooth_km = 65.0
    elif proj.view_name == "greece_zoom":
        smooth_km = 40.0
    else:
        smooth_km = 35.0

    fig, ax = create_ukmo_figure(
        proj, logos, "500 hPa Absolute Vorticity Advection (PVA/NVA) + Z500 (dam)",
        init_dt, valid_dt, fhr, PVA_COLORS, [f"{v:g}" for v in PVA_LEVELS], "10⁻⁹ s⁻²",
        subtitle=f"QG −V·∇(ζ + f): PVA (+) ascent · NVA (−) subsidence (~{int(smooth_km)} km synoptic filter)",
        extend="both", under_color=PVA_COLORS[0], over_color=PVA_COLORS[-1],
    )
    cmap = mcolors.ListedColormap(PVA_COLORS)
    cmap.set_under(PVA_COLORS[0])
    cmap.set_over(PVA_COLORS[-1])
    norm = mcolors.BoundaryNorm(PVA_LEVELS, cmap.N)

    if "u500_map" in fields and "v500_map" in fields:
        pva_s = proj.conformal_abs_vort_advection_1e9(fields["u500_map"], fields["v500_map"], smooth_km=smooth_km)
    else:
        pva_s = proj.smooth_for_contours(fields["pva500_1e9"], smooth_km=smooth_km)
    ax.contourf(proj.xx, proj.yy, pva_s, levels=PVA_LEVELS, cmap=cmap, norm=norm, extend="both", zorder=2)

    z500_s = proj.smooth_for_contours(fields["z500_dam"], smooth_km=14.0)
    z_step = 4 if proj.view_name in ("europe_zoom", "euro_atlantic") else 2
    cs_z = ax.contour(proj.xx, proj.yy, z500_s, levels=np.arange(480, 624, z_step), colors="#0f172a", linewidths=1.05, alpha=0.86, zorder=9)

    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"PVA500: {float(pva_s.min()):+.1f} to {float(pva_s.max()):+.1f} ×10⁻⁹ s⁻²")
    lbl_fs = 7.7 if proj.view_name in ("greece_zoom", "north_greece_zoom") else 7.3
    _place_clean_clabels(
        ax, proj, cs_z, fmt="%d", fontsize=lbl_fs, color="#0f172a", stroke_color="white",
        inline=False, inline_spacing=3.5, min_tot_px=65.0, min_sep_px=80.0,
        same_seg_sep_px=175.0, max_per_seg=2, box_pill=True, zorder=13, char_count=3,
    )
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_mslp_tend3h(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    fig, ax = create_ukmo_figure(
        proj, logos, f"3-Hour MSLP Tendency (Isallobars, +{max(0, fhr - 3):03d}–{fhr:03d}h)",
        init_dt, valid_dt, fhr, TEND3H_COLORS, [f"{v:g}" for v in TEND3H_LEVELS], "hPa/3h",
        subtitle="Purple/Red (−): Falling pressure / deepening · Blue (+): Rising pressure / clearing",
        extend="both", under_color=TEND3H_COLORS[0], over_color=TEND3H_COLORS[-1],
    )
    cmap = mcolors.ListedColormap(TEND3H_COLORS)
    cmap.set_under(TEND3H_COLORS[0])
    cmap.set_over(TEND3H_COLORS[-1])
    norm = mcolors.BoundaryNorm(TEND3H_LEVELS, cmap.N)

    tend = fields["mslp_tend3h_hpa"]
    ax.contourf(proj.xx, proj.yy, tend, levels=TEND3H_LEVELS, cmap=cmap, norm=norm, extend="both", zorder=2)

    tend_smooth_km = {
        "euro_atlantic": 26.0, "europe_zoom": 24.0, "greece_zoom": 20.0, "north_greece_zoom": 18.0,
    }.get(proj.view_name, 20.0)
    tend_s = proj.smooth_for_contours(tend, smooth_km=tend_smooth_km)
    cstep = 1 if proj.view_name in ("greece_zoom", "north_greece_zoom") else 2
    lvls = [v for v in range(-20, 21, cstep) if v != 0]
    ax.contour(proj.xx, proj.yy, tend_s, levels=lvls, colors="#0f172a", linewidths=0.50, alpha=0.42, zorder=7)
    ax.contour(proj.xx, proj.yy, tend_s, levels=[0.0], colors="#334155", linewidths=0.80, linestyles="dashed", alpha=0.55, zorder=8)

    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"ΔMSLP 3h: {float(tend.min()):+.1f} to {float(tend.max()):+.1f} hPa")
    draw_spot_values(fig, ax, proj, tend, fmt_fn=lambda v: f"{v:+.0f}" if abs(v) >= 1.0 else "0")
    save_figure_atomic(fig, out_path, img_format=img_format)


# ---------------------------------------------------------------------------
# Orography, Clouds, Fog, Visibility, CIN, VV, Snow & Solar Renderers
# ---------------------------------------------------------------------------
def render_topography(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    fig, ax = create_ukmo_figure(
        proj, logos, "Model Topography (Surface Altitude, m ASL)",
        init_dt, valid_dt, fhr, TOPO_COLORS, TOPO_TICKS, "m ASL",
        valid_pill_override="Static Model Orography · ~10 km Grid",
        map_pill_override="UKMO HD · MODEL OROGRAPHY (~10 km)",
        extend="max", over_color="#f1f5f9",
    )
    cmap = mcolors.ListedColormap(TOPO_COLORS)
    cmap.set_over("#f1f5f9")
    norm = mcolors.BoundaryNorm(TOPO_LEVELS, cmap.N)

    orog = fields["orog_m"]
    ax.pcolormesh(proj.xx, proj.yy, orog, cmap=cmap, norm=norm, shading="nearest", zorder=2)

    if proj.view_name == "north_greece_zoom":
        r_min = math.floor(float(proj.row_sub.min())) + 0.5
        r_max = math.ceil(float(proj.row_sub.max()))
        c_min = math.floor(float(proj.col_sub.min())) + 0.5
        c_max = math.ceil(float(proj.col_sub.max()))
        ax.contour(proj.xx, proj.yy, proj.row_sub, levels=np.arange(r_min, r_max, 1.0), colors="#0f172a", linewidths=0.28, alpha=0.18, zorder=4)
        ax.contour(proj.xx, proj.yy, proj.col_sub, levels=np.arange(c_min, c_max, 1.0), colors="#0f172a", linewidths=0.28, alpha=0.18, zorder=4)

    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"Model Elev: {float(orog.min()):.0f}–{float(orog.max()):.0f} m ASL (Mean {float(orog.mean()):.0f} m)")
    draw_spot_values(fig, ax, proj, orog, fmt_fn=lambda v: f"{int(round(v))}")
    save_figure_atomic(fig, out_path, img_format=img_format)


def _render_cloud_cover(
    proj: BaseUkmoProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    field_key: str,
    title: str,
    subtitle: str,
    badge_prefix: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    masked_terrain_note: bool = False,
    img_format: str = "png8",
) -> None:
    fig, ax = create_ukmo_figure(
        proj, logos, title, init_dt, valid_dt, fhr,
        CLOUD_COLORS, [str(v) for v in CLOUD_LEVELS], "%",
        subtitle=subtitle,
        mask_swatch=("#b8b4a8", ">305m") if masked_terrain_note else None,
    )
    add_land_sea_base(ax, proj, sea_color="#7ec4eb", land_color="#ddd9c5")

    raw = fields[field_key]
    invalid = ~np.isfinite(raw)
    if masked_terrain_note:
        _shade_masked_terrain(ax, proj, invalid, color="#b8b4a8")

    cl = np.ma.masked_where(invalid | (raw < CLOUD_LEVELS[0]), np.where(invalid, 0.0, np.clip(raw, 0.0, 100.0)))
    cmap = mcolors.ListedColormap(CLOUD_COLORS)
    norm = mcolors.BoundaryNorm(CLOUD_LEVELS, cmap.N)
    ax.contourf(proj.xx, proj.yy, cl, levels=CLOUD_LEVELS, cmap=cmap, norm=norm, alpha=0.90, zorder=4)

    add_coast_and_borders(ax, proj)
    fin = raw[~invalid]
    if fin.size:
        draw_summary_badge(ax, proj, f"{badge_prefix}: {float(fin.min()):.0f}%–{float(fin.max()):.0f}% (Mean {float(fin.mean()):.0f}%)")
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_total_cloud(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    _render_cloud_cover(
        proj, logos, fields, "cloud_total_pct",
        "Total Cloud Coverage (%)",
        "All cloud layers combined · Unshaded tan/blue: clear (<5%)",
        "Total Cloud", init_dt, valid_dt, fhr, out_path, img_format=img_format,
    )


def render_low_cloud(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    _render_cloud_cover(
        proj, logos, fields, "cloud_low_pct",
        "Low Cloud Coverage (%)",
        "Low cloud layer (stratus / stratocumulus / cumulus) · Clear unshaded",
        "Low Cloud", init_dt, valid_dt, fhr, out_path, img_format=img_format,
    )


def render_medium_cloud(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    _render_cloud_cover(
        proj, logos, fields, "cloud_mid_pct",
        "Medium Cloud Coverage (%)",
        "Mid-level cloud layer (altostratus / altocumulus) · Clear unshaded",
        "Mid Cloud", init_dt, valid_dt, fhr, out_path, img_format=img_format,
    )


def render_high_cloud(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    _render_cloud_cover(
        proj, logos, fields, "cloud_high_pct",
        "High Cloud Coverage (%)",
        "High cloud layer (cirrus / cirrostratus / anvil) · Clear unshaded",
        "High Cloud", init_dt, valid_dt, fhr, out_path, img_format=img_format,
    )


def render_convective_cloud(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    _render_cloud_cover(
        proj, logos, fields, "cloud_conv_pct",
        "Total Convective Cloud Coverage (%)",
        "Cumulus / Cumulonimbus instability cloud cover",
        "Conv Cloud", init_dt, valid_dt, fhr, out_path, img_format=img_format,
    )


def render_cloud_below_1000ft(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    _render_cloud_cover(
        proj, logos, fields, "cloud_below1000ft_pct",
        "Cloud Coverage Below 1000 ft ASL (%)",
        "Surface to 1,000 ft (~305 m) ASL · Grey mask: terrain > 305 m ASL",
        "<1000ft Cloud", init_dt, valid_dt, fhr, out_path, masked_terrain_note=True, img_format=img_format,
    )


def render_fog(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    fig, ax = create_ukmo_figure(
        proj, logos, "Surface Fog Fraction (1.5 m AGL, %)",
        init_dt, valid_dt, fhr, FOG_COLORS, [str(v) for v in FOG_LEVELS], "%",
        subtitle="UKMO fog_area_fraction at screen level (1.5 m AGL) across all elevations",
    )
    add_land_sea_base(ax, proj, sea_color="#e0eef8", land_color="#f5f3ec")

    fog = np.clip(fields["fog_pct"], 0.0, 100.0)
    fog_m = np.ma.masked_less(fog, FOG_LEVELS[0])
    cmap = mcolors.ListedColormap(FOG_COLORS)
    norm = mcolors.BoundaryNorm(FOG_LEVELS, cmap.N)
    ax.contourf(proj.xx, proj.yy, fog_m, levels=FOG_LEVELS, cmap=cmap, norm=norm, alpha=0.88, zorder=4)

    add_coast_and_borders(ax, proj)
    area_50 = 100.0 * float(np.mean(fog >= 50.0))
    draw_summary_badge(ax, proj, f"Max Fog: {float(fog.max()):.0f}% · Area ≥50%: {area_50:.1f}%")
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_visibility(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    fig, ax = create_ukmo_figure(
        proj, logos, "Surface Horizontal Visibility (1.5 m AGL, km)",
        init_dt, valid_dt, fhr, VIS_COLORS, [f"{v:g}" for v in VIS_LEVELS], "km",
        subtitle="Screen visibility (1.5 m AGL) · Dashed contour: 1.0 km WMO fog limit",
        extend="max", over_color="#ffffff",
    )
    cmap = mcolors.ListedColormap(VIS_COLORS)
    cmap.set_over("#ffffff")
    norm = mcolors.BoundaryNorm(VIS_LEVELS, cmap.N)

    vis_km = fields["vis_km"]
    ax.contourf(proj.xx, proj.yy, vis_km, levels=VIS_LEVELS, cmap=cmap, norm=norm, extend="max", zorder=2)

    vis_s = proj.smooth_for_contours(vis_km, smooth_km=10.0)
    cs1 = None
    if float(vis_s.min()) < 1.0 < float(vis_s.max()):
        cs1 = ax.contour(proj.xx, proj.yy, vis_s, levels=[1.0], colors="#7f1d1d", linewidths=1.25, linestyles="dashed", zorder=8)

    add_coast_and_borders(ax, proj)
    vmin_val = float(vis_km.min())
    min_txt = f"{vmin_val * 1000.0:.0f} m" if vmin_val < 1.0 else f"{vmin_val:.1f} km"
    draw_summary_badge(ax, proj, f"Min Vis: {min_txt} · Mean: {float(vis_km.mean()):.1f} km")
    if cs1 is not None and proj.view_name in ("greece_zoom", "north_greece_zoom"):
        _place_clean_clabels(
            ax, proj, cs1, fmt={1.0: "1 km"}, fontsize=7.5, color="white", stroke_color="#7f1d1d",
            inline=False, min_tot_px=55.0, min_sep_px=120.0, same_seg_sep_px=220.0, max_per_seg=2,
            stroke_lw=2.6, zorder=12, char_count=4,
        )
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_mlcin(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    fig, ax = create_ukmo_figure(
        proj, logos, "Mixed-Layer CIN (0–500 m, J/kg)",
        init_dt, valid_dt, fhr, MLCIN_COLORS, MLCIN_TICKS, "J/kg",
        subtitle="0–500 m parcel convective inhibition (Grey: no LFC / −1000 sentinel)",
        extend="min", under_color="#6b21a8",
        mask_swatch=("#cbd5e1", "No LFC"),
    )
    add_land_sea_base(ax, proj, sea_color="#cbd5e1", land_color="#cbd5e1")

    cin = fields["mlcin_jkg"]
    invalid = ~np.isfinite(cin)
    _shade_masked_terrain(ax, proj, invalid, color="#cbd5e1", zorder=2)

    fin = cin[~invalid]
    if fin.size:
        cmap = mcolors.ListedColormap(MLCIN_COLORS)
        cmap.set_under("#6b21a8")
        norm = mcolors.BoundaryNorm(MLCIN_LEVELS, cmap.N)
        cin_m = np.ma.masked_where(invalid, cin)
        ax.contourf(proj.xx, proj.yy, cin_m, levels=MLCIN_LEVELS, cmap=cmap, norm=norm, extend="min", alpha=0.92, zorder=4)

    add_coast_and_borders(ax, proj)
    if fin.size:
        draw_summary_badge(ax, proj, f"Active MLCIN: {float(fin.min()):.0f} to {float(fin.max()):.0f} J/kg")
    else:
        draw_summary_badge(ax, proj, "All pixels no LFC (−1000 sentinel)")
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_vertical_velocity(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    level_hpa: int, init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    fig, ax = create_ukmo_figure(
        proj, logos, f"{level_hpa} hPa Vertical Velocity (cm/s)",
        init_dt, valid_dt, fhr, VV_COLORS, [str(v) for v in VV_LEVELS], "cm/s",
        subtitle="Positive (+): Ascent (lift) · Negative (−): Subsidence · Grey: below terrain",
        extend="both", under_color="#270f02", over_color="#4c1d95",
        mask_swatch=("#cbd5e1", "Terrain"),
    )
    add_land_sea_base(ax, proj, sea_color="#eff6ff", land_color="#f8fafc")

    w_cms = fields[f"vv{level_hpa}_cms"]
    invalid = ~np.isfinite(w_cms)
    _shade_masked_terrain(ax, proj, invalid)

    w_m = np.ma.masked_where(invalid, w_cms)
    cmap = mcolors.ListedColormap(VV_COLORS)
    cmap.set_under("#270f02")
    cmap.set_over("#4c1d95")
    norm = mcolors.BoundaryNorm(VV_LEVELS, cmap.N)
    ax.contourf(proj.xx, proj.yy, w_m, levels=VV_LEVELS, cmap=cmap, norm=norm, extend="both", zorder=4)

    add_coast_and_borders(ax, proj)
    fin = w_cms[~invalid]
    if fin.size:
        draw_summary_badge(ax, proj, f"w{level_hpa}: {float(fin.min()):+.1f} to {float(fin.max()):+.1f} cm/s")
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_snow_depth(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    fig, ax = create_ukmo_figure(
        proj, logos, "Snow Depth — Water Equivalent (SWE, mm)",
        init_dt, valid_dt, fhr, SWE_COLORS, [f"{v:g}" for v in SWE_LEVELS], "mm SWE",
        subtitle="Snow Water Equivalent (1 mm SWE = 1 kg/m² water) · Masked < 0.5 mm",
        extend="max", over_color="#2e0236",
    )
    add_land_sea_base(ax, proj, sea_color="#dce8f2", land_color="#efe9dc")

    swe = fields["swe_mm"]
    swe_m = np.ma.masked_less(swe, SWE_LEVELS[0])
    cmap = mcolors.ListedColormap(SWE_COLORS)
    cmap.set_over("#2e0236")
    norm = mcolors.BoundaryNorm(SWE_LEVELS, cmap.N)
    ax.contourf(proj.xx, proj.yy, swe_m, levels=SWE_LEVELS, cmap=cmap, norm=norm, extend="max", zorder=4)

    add_coast_and_borders(ax, proj)
    pk = float(swe.max())
    if pk > 2000.0:
        draw_summary_badge(ax, proj, f"Max SWE: {pk:.0f} mm (incl. glaciers/ice)")
    else:
        draw_summary_badge(ax, proj, f"Max SWE: {pk:.1f} mm")
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_dswe_24h(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    fig, ax = create_ukmo_figure(
        proj, logos, f"24-Hour Snowpack Change (ΔSWE, +{fhr - 24}h to +{fhr}h)",
        init_dt, valid_dt, fhr, DSWE_COLORS, [f"{v:g}" for v in DSWE_LEVELS], "mm SWE",
        subtitle="Blue/Purple (+): New snow accumulation · Brown/Amber (−): Snowmelt · |ΔSWE| < 0.5 mm masked",
        extend="both", under_color=DSWE_COLORS[0], over_color=DSWE_COLORS[-1],
    )
    add_land_sea_base(ax, proj, sea_color="#dce8f2", land_color="#efe9dc")

    dswe = fields["dswe_24h_mm"]
    dswe_m = np.ma.masked_where(np.abs(dswe) < 0.5, dswe)
    cmap = mcolors.ListedColormap(DSWE_COLORS)
    cmap.set_under(DSWE_COLORS[0])
    cmap.set_over(DSWE_COLORS[-1])
    norm = mcolors.BoundaryNorm(DSWE_LEVELS, cmap.N)
    ax.contourf(proj.xx, proj.yy, dswe_m, levels=DSWE_LEVELS, cmap=cmap, norm=norm, extend="both", zorder=4)

    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"24h ΔSWE: {float(dswe.min()):+.1f} to {float(dswe.max()):+.1f} mm")
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_solar(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    fig, ax = create_ukmo_figure(
        proj, logos, "Downward Solar Radiation (Surface Shortwave, W/m²)",
        init_dt, valid_dt, fhr, SOLAR_COLORS, [str(v) for v in SOLAR_LEVELS], "W/m²",
        subtitle="UKMO surface_downwelling_shortwave_flux_in_air · Night / < 5 W/m² unshaded",
        extend="max", over_color="#4a044e",
    )
    add_land_sea_base(ax, proj, sea_color="#d5e5f2", land_color="#e5e7eb")

    sol = fields["solar_wm2"]
    sol_m = np.ma.masked_less(sol, SOLAR_LEVELS[0])
    cmap = mcolors.ListedColormap(SOLAR_COLORS)
    cmap.set_over("#4a044e")
    norm = mcolors.BoundaryNorm(SOLAR_LEVELS, cmap.N)
    ax.contourf(proj.xx, proj.yy, sol_m, levels=SOLAR_LEVELS, cmap=cmap, norm=norm, extend="max", alpha=0.90, zorder=4)

    add_coast_and_borders(ax, proj)
    pk = float(sol.max())
    badge = f"Peak Solar: {pk:.0f} W/m²" if pk >= 5.0 else "Nighttime (Solar < 5 W/m²)"
    draw_summary_badge(ax, proj, badge)
    save_figure_atomic(fig, out_path, img_format=img_format)


def _render_accumulated_precip(
    proj: BaseUkmoProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    field_key: str,
    levels: list[float],
    title: str,
    subtitle: str,
    unit: str,
    badge_prefix: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    fig, ax = create_ukmo_figure(
        proj, logos, title, init_dt, valid_dt, fhr,
        PRECIP_COLORS, [f"{v:g}" for v in levels], unit,
        subtitle=subtitle, extend="max", over_color=PRECIP_COLORS[-1],
    )
    add_land_sea_base(ax, proj)

    pr = fields[field_key]
    pr_m = np.ma.masked_less(pr, levels[0])
    cmap = mcolors.ListedColormap(PRECIP_COLORS)
    cmap.set_over(PRECIP_COLORS[-1])
    norm = mcolors.BoundaryNorm(levels, cmap.N)
    ax.contourf(proj.xx, proj.yy, pr_m, levels=levels, cmap=cmap, norm=norm, extend="max", alpha=0.88, zorder=4)

    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"{badge_prefix}: {float(pr.max()):.1f} {unit}")
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_accum_precip(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    _render_accumulated_precip(
        proj, logos, fields, "accum_precip_mm", ACCUM_PRECIP_LEVELS,
        f"Total Accumulated Precipitation (0–{fhr}h, mm)",
        f"Sum of contiguous UKMO precipitation buckets from T+0h to +{fhr}h (mm)",
        "mm", "Max Accum", init_dt, valid_dt, fhr, out_path, img_format=img_format,
    )


def render_precip_24h(
    proj: BaseUkmoProjector, logos: MapTemplateCache, fields: dict[str, np.ndarray],
    init_dt: dt.datetime, valid_dt: dt.datetime, fhr: int, out_path: Path, img_format: str = "png8",
) -> None:
    _render_accumulated_precip(
        proj, logos, fields, "precip_24h_mm", PRECIP_24H_LEVELS,
        f"24-Hour Accumulated Precipitation (+{fhr - 24}h to +{fhr}h, mm/24h)",
        f"Rolling 24-hour UKMO precipitation accumulation (+{fhr - 24}h to +{fhr}h)",
        "mm/24h", "Max 24h", init_dt, valid_dt, fhr, out_path, img_format=img_format,
    )


# ---------------------------------------------------------------------------
# Declarative Renderer Registry (All 55 Forecast Slugs; topography is static)
# ---------------------------------------------------------------------------
RegistryFn = Callable[
    [BaseUkmoProjector, MapTemplateCache, dict[str, np.ndarray], dt.datetime, dt.datetime, int, Path, str, StreamCache | None],
    int | None,
]


def _wrap_simple(fn) -> RegistryFn:
    def _call(proj, logos, fields, init_dt, valid_dt, fhr, out_path, img_format, stream_cache):
        fn(proj, logos, fields, init_dt, valid_dt, fhr, out_path, img_format=img_format)
        return None
    return _call


def _wrap_stream(fn) -> RegistryFn:
    def _call(proj, logos, fields, init_dt, valid_dt, fhr, out_path, img_format, stream_cache):
        fn(proj, logos, fields, init_dt, valid_dt, fhr, out_path, img_format=img_format, stream_cache=stream_cache)
        return None
    return _call


def _call_rh(rh_key: str, title: str, wind_tag: str) -> RegistryFn:
    def _call(proj, logos, fields, init_dt, valid_dt, fhr, out_path, img_format, stream_cache):
        render_rh_map(
            proj, logos, fields, rh_key, title, wind_tag,
            init_dt, valid_dt, fhr, out_path, img_format=img_format, stream_cache=stream_cache,
        )
        return None
    return _call


def _call_wind_lvl(level_hpa: int) -> RegistryFn:
    def _call(proj, logos, fields, init_dt, valid_dt, fhr, out_path, img_format, stream_cache):
        render_upper_wind_stream(
            proj, logos, fields, level_hpa, init_dt, valid_dt, fhr, out_path,
            img_format=img_format, stream_cache=stream_cache,
        )
        return None
    return _call


def _call_vort_lvl(level_hpa: int) -> RegistryFn:
    def _call(proj, logos, fields, init_dt, valid_dt, fhr, out_path, img_format, stream_cache):
        render_vort_map(
            proj, logos, fields, level_hpa, init_dt, valid_dt, fhr, out_path,
            img_format=img_format, stream_cache=stream_cache,
        )
        return None
    return _call


def _call_vv_lvl(level_hpa: int) -> RegistryFn:
    def _call(proj, logos, fields, init_dt, valid_dt, fhr, out_path, img_format, stream_cache):
        render_vertical_velocity(proj, logos, fields, level_hpa, init_dt, valid_dt, fhr, out_path, img_format=img_format)
        return None
    return _call


def _call_lapse(field_key: str, layer_tag: str) -> RegistryFn:
    def _call(proj, logos, fields, init_dt, valid_dt, fhr, out_path, img_format, stream_cache):
        render_lapse_rate(proj, logos, fields, field_key, layer_tag, init_dt, valid_dt, fhr, out_path, img_format=img_format)
        return None
    return _call


def _call_precip_mslp(proj, logos, fields, init_dt, valid_dt, fhr, out_path, img_format, stream_cache) -> int | None:
    acc_h = precip_period_for_view(proj.view_name, fhr)
    assert acc_h is not None
    render_precip_mslp(proj, logos, fields, acc_h, init_dt, valid_dt, fhr, out_path, img_format=img_format)
    return acc_h


def _call_accum_precip(proj, logos, fields, init_dt, valid_dt, fhr, out_path, img_format, stream_cache) -> int | None:
    render_accum_precip(proj, logos, fields, init_dt, valid_dt, fhr, out_path, img_format=img_format)
    return fhr


def _call_precip_24h(proj, logos, fields, init_dt, valid_dt, fhr, out_path, img_format, stream_cache) -> int | None:
    render_precip_24h(proj, logos, fields, init_dt, valid_dt, fhr, out_path, img_format=img_format)
    return 24


RENDERER_REGISTRY: dict[str, RegistryFn] = {
    "z500_mslp": _wrap_simple(render_z500_mslp),
    "z850_mslp": _wrap_simple(render_z850_mslp),
    "z925": _wrap_simple(render_z925),
    "thick_850_1000": _wrap_simple(render_thick_850_1000),
    "thick_925_1000": _wrap_simple(render_thick_925_1000),
    "precip_mslp": _call_precip_mslp,
    "t850": _wrap_simple(render_t850),
    "t925": _wrap_simple(render_t925),
    "t2m": _wrap_simple(render_t2m),
    "theta_e850": _wrap_simple(render_theta_e850),
    "wind10m": _wrap_simple(render_wind10m),
    "gust6h_max": _wrap_simple(render_gust6h_max),
    "freezing_level": _wrap_simple(render_freezing_level),
    "wet_bulb_zero": _wrap_simple(render_wet_bulb_zero),
    "jet300": _wrap_simple(render_jet300),
    "rh_850_500": _call_rh("rh_850_500_pct", "850–500 hPa Mean Relative Humidity (%) & 850–500 hPa Streamlines", "mean_850_500"),
    "rh850": _call_rh("rh850_pct", "850 hPa Relative Humidity (%) & Wind Streamlines", "850"),
    "rh700": _call_rh("rh700_pct", "700 hPa Relative Humidity (%) & Wind Streamlines", "700"),
    "rh500": _call_rh("rh500_pct", "500 hPa Relative Humidity (%) & Wind Streamlines", "500"),
    "wind850": _call_wind_lvl(850),
    "wind700": _call_wind_lvl(700),
    "wind500": _call_wind_lvl(500),
    "wind_850_500": _wrap_stream(render_mean_wind_850_500),
    "shear_0_6km": _wrap_simple(render_shear_0_6km),
    "mlcape": _wrap_simple(render_mlcape),
    "vort850": _call_vort_lvl(850),
    "vort700": _call_vort_lvl(700),
    "vort500": _call_vort_lvl(500),
    "total_cloud": _wrap_simple(render_total_cloud),
    "low_cloud": _wrap_simple(render_low_cloud),
    "medium_cloud": _wrap_simple(render_medium_cloud),
    "high_cloud": _wrap_simple(render_high_cloud),
    "convective_cloud": _wrap_simple(render_convective_cloud),
    "cloud_below_1000ft": _wrap_simple(render_cloud_below_1000ft),
    "fog": _wrap_simple(render_fog),
    "visibility": _wrap_simple(render_visibility),
    "mlcin": _wrap_simple(render_mlcin),
    "vv850": _call_vv_lvl(850),
    "vv700": _call_vv_lvl(700),
    "vv500": _call_vv_lvl(500),
    "snow_depth": _wrap_simple(render_snow_depth),
    "solar": _wrap_simple(render_solar),
    "accum_precip": _call_accum_precip,
    "precip_24h": _call_precip_24h,
    "tw2m": _wrap_simple(render_tw2m),
    "td2m": _wrap_simple(render_td2m),
    "rh2m": _wrap_simple(render_rh2m),
    "lapse_700_500": _call_lapse("lapse_700_500_ckm", "700–500 hPa"),
    "lapse_850_500": _call_lapse("lapse_850_500_ckm", "850–500 hPa"),
    "shear_0_1km": _wrap_simple(render_shear_0_1km),
    "shear_0_3km": _wrap_simple(render_shear_0_3km),
    "tadv_850": _wrap_stream(render_tadv_850),
    "pva_500": _wrap_simple(render_pva_500),
    "mslp_tend3h": _wrap_simple(render_mslp_tend3h),
    "dswe_24h": _wrap_simple(render_dswe_24h),
}


def can_render_slug(slug: str, proj: BaseUkmoProjector, fields: dict[str, np.ndarray], fhr: int) -> bool:
    """Return True if all preconditions and required projected fields are available for `slug` at `fhr`."""
    if slug == "gust6h_max":
        return fhr >= 6 and "gust6h_kmh" in fields
    if slug == "precip_mslp":
        return precip_period_for_view(proj.view_name, fhr) is not None and "precip_mm" in fields
    if slug == "accum_precip":
        return fhr >= 1 and "accum_precip_mm" in fields
    if slug == "precip_24h":
        return fhr >= 24 and "precip_24h_mm" in fields
    if slug == "mslp_tend3h":
        return fhr >= 3 and "mslp_tend3h_hpa" in fields
    if slug == "dswe_24h":
        return fhr >= 24 and "dswe_24h_mm" in fields
    return slug in RENDERER_REGISTRY


SLUG_REQUIRED_SUB_KEYS: dict[str, tuple[str, ...]] = {
    "z500_mslp": ("z500_dam", "mslp_hpa"),
    "z850_mslp": ("z850_dam", "mslp_hpa"),
    "z925": ("z925_dam",),
    "thick_850_1000": ("thick_850_1000_m",),
    "thick_925_1000": ("thick_925_1000_m",),
    "precip_mslp": ("precip_mm", "mslp_hpa"),
    "t850": ("t850_c",),
    "t925": ("t925_c",),
    "t2m": ("t2m_c",),
    "theta_e850": ("theta_e850_c", "z850_dam", "orog_m"),
    "wind10m": ("u10", "v10"),
    "gust6h_max": ("gust6h_kmh",),
    "freezing_level": ("zfreeze_m", "t2m_c"),
    "wet_bulb_zero": ("zwbz_m", "zfreeze_m", "tw2m_c", "t2m_c"),
    "jet300": ("u300", "v300", "z500_dam"),
    "rh_850_500": ("rh_850_500_pct", "u_mean_850_500", "v_mean_850_500"),
    "rh850": ("rh850_pct", "u850", "v850", "z850_dam", "orog_m"),
    "rh700": ("rh700_pct", "u700", "v700", "vv700_cms"),
    "rh500": ("rh500_pct", "u500", "v500"),
    "wind850": ("u850", "v850", "z850_dam", "orog_m"),
    "wind700": ("u700", "v700", "vv700_cms"),
    "wind500": ("u500", "v500", "z500_dam"),
    "wind_850_500": ("u_mean_850_500", "v_mean_850_500"),
    "shear_0_6km": ("shear06_u", "shear06_v"),
    "mlcape": ("mlcape_jkg",),
    "vort850": ("u850", "v850", "z850_dam", "orog_m"),
    "vort700": ("u700", "v700", "vv700_cms"),
    "vort500": ("u500", "v500", "z500_dam"),
    "topography": ("orog_m",),
    "total_cloud": ("cloud_total_pct",),
    "low_cloud": ("cloud_low_pct",),
    "medium_cloud": ("cloud_mid_pct",),
    "high_cloud": ("cloud_high_pct",),
    "convective_cloud": ("cloud_conv_pct",),
    "cloud_below_1000ft": ("cloud_below1000ft_pct",),
    "fog": ("fog_pct",),
    "visibility": ("vis_km",),
    "mlcin": ("mlcin_jkg", "mlcape_jkg"),
    "vv850": ("vv850_cms",),
    "vv700": ("vv700_cms",),
    "vv500": ("vv500_cms",),
    "snow_depth": ("swe_mm",),
    "solar": ("solar_wm2",),
    "accum_precip": ("accum_precip_mm",),
    "precip_24h": ("precip_24h_mm",),
    "tw2m": ("tw2m_c", "t2m_c"),
    "td2m": ("td2m_c", "tw2m_c", "t2m_c"),
    "rh2m": ("rh2m_pct",),
    "lapse_700_500": ("lapse_700_500_ckm", "vv700_cms"),
    "lapse_850_500": ("lapse_850_500_ckm", "z850_dam", "orog_m"),
    "shear_0_1km": ("shear01_u", "shear01_v"),
    "shear_0_3km": ("shear03_u", "shear03_v"),
    "tadv_850": ("t850_c", "u850", "v850", "z850_dam", "orog_m"),
    "pva_500": ("u500", "v500", "z500_dam"),
    "mslp_tend3h": ("mslp_tend3h_hpa",),
    "dswe_24h": ("dswe_24h_mm",),
}

SLUG_STREAMLINE_TAG: dict[str, str] = {
    "rh850": "850", "wind850": "850", "vort850": "850", "tadv_850": "850",
    "rh700": "700", "wind700": "700", "vort700": "700",
    "rh500": "500", "wind500": "500", "vort500": "500",
    "rh_850_500": "mean_850_500", "wind_850_500": "mean_850_500",
}


def required_subgrid_keys_for_slugs(slugs: list[str] | tuple[str, ...] | set[str]) -> set[str]:
    """Return the minimal set of native subgrid field keys needed to project & render `slugs`."""
    keys: set[str] = set()
    for slug in slugs:
        keys.update(SLUG_REQUIRED_SUB_KEYS.get(slug, ()))
    return keys


def required_streamline_tags_for_slugs(slugs: list[str] | tuple[str, ...] | set[str]) -> tuple[str, ...]:
    """Return the unique ordered wind-level streamline cache tags required by `slugs`."""
    order = ("850", "700", "500", "mean_850_500")
    needed = {SLUG_STREAMLINE_TAG[s] for s in slugs if s in SLUG_STREAMLINE_TAG}
    return tuple(tag for tag in order if tag in needed)


def accum_hours_for_slug(slug: str, proj: BaseUkmoProjector, fhr: int) -> int | None:
    if slug == "precip_mslp":
        return precip_period_for_view(proj.view_name, fhr)
    if slug == "accum_precip":
        return fhr
    if slug == "precip_24h":
        return 24
    return None
