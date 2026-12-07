#!/usr/bin/env python3
"""
All Map Renderers (Shared Across NOAA AIGFS/HGEFS & ECMWF AIFS-Single/AIFS-ENS,
54 Series × 3 Regional Views + Arctic Polar Disc) for the Europe Synoptic Gallery.
"""

import datetime as dt
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

from .chrome import (
    MapTemplateCache,
    _draw_wind_arrows,
    _place_clean_clabels,
    add_coast_and_borders,
    add_land_sea_base,
    clip_artists_to_arctic_disc,
    create_map_figure,
    draw_mslp_hierarchy,
    draw_summary_badge,
    draw_z10_centers,
    save_figure_atomic,
)
from .climatology import CLIM_FOOTER_ATTR, CLIM_PERIOD_LABEL
from .grid import BaseEuropeProjector, kmh_to_beaufort
from .palettes import (
    ACCUM_PRECIP_ENS_LEVELS,
    ACCUM_PRECIP_MAIN_LEVELS,
    ACCUM_SNOW_ENS_LEVELS,
    ACCUM_SNOW_MAIN_LEVELS,
    ANOM_DIV_COLORS,
    FROST_PROB_COLORS,
    JET300_COLORS,
    JET300_LEVELS,
    MODEL_META,
    MSLP_SPREAD_LEVELS,
    PRECIP_24H_ENS_LEVELS,
    PRECIP_24H_MAIN_LEVELS,
    PRECIP_ENS_COLORS,
    PRECIP_ENS_LEVELS,
    PRECIP_MAIN_COLORS,
    PRECIP_MAIN_LEVELS,
    PROB24H_COLORS,
    PROB24H_LEVELS,
    SNOW_24H_ENS_LEVELS,
    SNOW_24H_MAIN_LEVELS,
    SNOW_6H_ENS_LEVELS,
    SNOW_6H_MAIN_LEVELS,
    SNOW_COLORS,
    SPREAD_COLORS,
    T10_COLORS,
    T10_LEVELS,
    T10_TICKS,
    T2M_COLORS,
    T2M_LEVELS,
    T2M_TICKS,
    T500_COLORS,
    T500_LEVELS,
    T500_TICKS,
    T850_COLORS,
    T850_LEVELS,
    T850_SPREAD_LEVELS,
    T850_TICKS,
    TEMP_ANOM_LEVELS,
    WIND10M_BF_NOTES,
    WIND10M_COLORS,
    WIND10M_LEVELS,
    WIND_PROB_COLORS,
    Z500_ANOM_LEVELS,
    Z500_COLORS,
    Z500_LEVELS,
    Z500_SPREAD_LEVELS,
    Z500_TICKS,
)


def _model_subtitle(model: str, role: str) -> str:
    meta = MODEL_META[model]
    if not meta["is_ens"]:
        return meta["subtitle_main"]
    return meta[f"subtitle_{role}"]


def _model_footer(model: str, init_dt: dt.datetime, footer_suffix: str = "") -> str:
    run_txt = init_dt.strftime("%d/%m/%Y %H UTC")
    base = MODEL_META[model]["footer_tpl"].format(run_txt=run_txt)
    return f"{base}{footer_suffix}" if footer_suffix else base


def _open_step_figure(
    proj: BaseEuropeProjector,
    logos: MapTemplateCache,
    title: str,
    model: str,
    role: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    colors: list[str],
    tick_labels: list[str],
    unit_label: str,
    bf_notes: list[tuple[int, str]] | None = None,
    detail_subtitle: str | None = None,
    extend: str = "neither",
    under_color: str | None = None,
    over_color: str | None = None,
    footer_suffix: str = "",
) -> tuple[plt.Figure, plt.Axes]:
    valid_pill = f"Valid: {valid_dt.strftime('%a %d %b %Y %HZ')} (+{fhr}h)"
    map_pill = f"+{fhr:03d}h · {valid_dt.strftime('%a %d %b %H:%M UTC')}"
    return create_map_figure(
        proj, logos, title, _model_subtitle(model, role), init_dt,
        valid_pill, map_pill, _model_footer(model, init_dt, footer_suffix=footer_suffix),
        colors, tick_labels, unit_label,
        bf_notes=bf_notes, detail_subtitle=detail_subtitle,
        extend=extend, under_color=under_color, over_color=over_color,
    )


def render_z500_mslp(
    proj: BaseEuropeProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    model: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    is_ens = MODEL_META[model]["is_ens"]
    title = (
        f"500 hPa Geopotential (dam) & MSLP ({proj.mslp_minor_step} hPa) — Ens. Mean"
        if is_ens else f"500 hPa Geopotential (dam) & MSLP ({proj.mslp_minor_step} hPa)"
    )
    fig, ax = _open_step_figure(
        proj, logos, title, model, "mean" if is_ens else "main",
        init_dt, valid_dt, fhr, Z500_COLORS, [str(t) for t in Z500_TICKS], "dam",
        extend="both", under_color=Z500_COLORS[0], over_color=Z500_COLORS[-1],
    )
    cmap = mcolors.ListedColormap(Z500_COLORS)
    cmap.set_under(Z500_COLORS[0])
    cmap.set_over(Z500_COLORS[-1])
    norm = mcolors.BoundaryNorm(Z500_LEVELS, cmap.N)

    z500 = fields["z500_dam"]
    ax.contourf(proj.xx, proj.yy, z500, levels=Z500_LEVELS, cmap=cmap, norm=norm, extend="both", zorder=2)

    cs_z = None
    if proj.view_name == "greece_zoom":
        z_s = proj.smooth_for_contours(z500, smooth_km=20.0)
        cs_z = ax.contour(
            proj.xx, proj.yy, z_s, levels=np.arange(480.0, 620.0, 2.0),
            colors="#0f172a", linewidths=0.58, linestyles="dashed", alpha=0.45, zorder=5,
        )

    add_coast_and_borders(ax, proj)
    mslp_raw = fields["mslp_hpa"]
    draw_summary_badge(
        ax, proj,
        f"Z500: {float(np.nanmin(z500)):.0f}–{float(np.nanmax(z500)):.0f} dam · MSLP: {float(np.nanmin(mslp_raw)):.0f}–{float(np.nanmax(mslp_raw)):.0f} hPa",
    )
    draw_mslp_hierarchy(ax, proj, mslp_raw, "white", "#e2e8f0", "white", "black")
    if cs_z is not None:
        _place_clean_clabels(
            ax, proj, cs_z, fmt="%d", fontsize=7.2, color="#0f172a", stroke_color="white",
            inline=False, inline_spacing=2.5, min_tot_px=65.0, min_sep_px=54.0, same_seg_sep_px=165.0, max_per_seg=2,
            stroke_lw=2.5, zorder=12, char_count=3,
        )
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_t850(
    proj: BaseEuropeProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    model: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    is_ens = MODEL_META[model]["is_ens"]
    is_gr = proj.view_name == "greece_zoom"
    title = "850 hPa Temperature (°C) — Ens. Mean" if is_ens else "850 hPa Temperature (°C)"
    fig, ax = _open_step_figure(
        proj, logos, title, model, "mean" if is_ens else "main",
        init_dt, valid_dt, fhr, T850_COLORS, [str(t) for t in T850_TICKS], "°C",
        detail_subtitle="Thick black line: 0 °C isotherm (freezing threshold)",
        extend="both", under_color=T850_COLORS[0], over_color=T850_COLORS[-1],
    )
    cmap = mcolors.ListedColormap(T850_COLORS)
    cmap.set_under(T850_COLORS[0])
    cmap.set_over(T850_COLORS[-1])
    norm = mcolors.BoundaryNorm(T850_LEVELS, cmap.N)

    t850 = fields["t850_c"]
    ax.contourf(proj.xx, proj.yy, t850, levels=T850_LEVELS, cmap=cmap, norm=norm, extend="both", zorder=2)

    t850_s = proj.smooth_for_contours(t850, smooth_km=20.0 if is_gr else 24.0)
    if not is_gr:
        odd2 = [lvl for lvl in range(-34, 36, 2) if lvl % 4 != 0]
        ax.contour(proj.xx, proj.yy, t850_s, levels=odd2, colors="#111827", linewidths=0.45, alpha=0.45, zorder=6)

    lbl_step = 2 if is_gr else 4
    lbl_lvls = [lvl for lvl in range(-36, 40, lbl_step) if lvl != 0]
    cs_lbl = ax.contour(proj.xx, proj.yy, t850_s, levels=lbl_lvls, colors="#111827", linewidths=0.78, alpha=0.72, zorder=7)
    cs0 = ax.contour(proj.xx, proj.yy, t850_s, levels=[0.0], colors="black", linewidths=2.1, zorder=10)

    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"T850: {float(np.nanmin(t850)):+.1f}°C to {float(np.nanmax(t850)):+.1f}°C")
    _place_clean_clabels(
        ax, proj, cs0, fmt={0.0: "0°C"} if is_gr else "%d", fontsize=7.6, color="white", stroke_color="black",
        inline=False, min_tot_px=55.0, min_sep_px=95.0, same_seg_sep_px=190.0, max_per_seg=2,
        stroke_lw=2.6, zorder=12, char_count=3,
    )
    if not is_gr:
        _place_clean_clabels(
            ax, proj, cs_lbl, fmt="%d", fontsize=7.1, color="white", stroke_color="black",
            inline=False, min_tot_px=75.0, min_sep_px=65.0, same_seg_sep_px=175.0, max_per_seg=2,
            stroke_lw=2.3, zorder=12, char_count=3,
        )
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_precip6h(
    proj: BaseEuropeProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    model: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    is_ens = MODEL_META[model]["is_ens"]
    if is_ens:
        levels, colors = PRECIP_ENS_LEVELS, PRECIP_ENS_COLORS
        title = (
            f"6-Hour Precipitation Mean (mm/6h) & MSLP ({proj.mslp_minor_step} hPa)"
            if "mslp_hpa" in fields else "6-Hour Precipitation Mean (mm/6h)"
        )
    else:
        levels, colors = PRECIP_MAIN_LEVELS, PRECIP_MAIN_COLORS
        title = f"6-Hour Precipitation (mm/6h) & MSLP ({proj.mslp_minor_step} hPa)"

    fig, ax = _open_step_figure(
        proj, logos, title, model, "mean" if is_ens else "main",
        init_dt, valid_dt, fhr, colors, [str(v) for v in levels], "mm/6h",
        detail_subtitle=f"Masked < {levels[0]:g} mm/6h",
        extend="max", over_color=colors[-1],
    )
    add_land_sea_base(ax, proj)

    pr = fields["apcp_mm"]
    apcp = np.ma.masked_less(pr, levels[0])
    cmap = mcolors.ListedColormap(colors)
    cmap.set_over(colors[-1])
    norm = mcolors.BoundaryNorm(levels, cmap.N)
    ax.contourf(proj.xx, proj.yy, apcp, levels=levels, cmap=cmap, norm=norm, extend="max", alpha=0.88, zorder=4)

    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"Max Precip: {float(np.nanmax(pr)):.1f} mm/6h")
    if "mslp_hpa" in fields:
        draw_mslp_hierarchy(ax, proj, fields["mslp_hpa"], "#1e293b", "#475569", "#0f172a", "white")

    save_figure_atomic(fig, out_path, img_format=img_format)


def render_precip24h_prob(
    proj: BaseEuropeProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    prob_key: str,
    threshold_mm: int,
    model: str,
    init_dt: dt.datetime,
    start_fhr: int,
    end_fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    start_dt = init_dt + dt.timedelta(hours=start_fhr)
    end_dt = init_dt + dt.timedelta(hours=end_fhr)
    title = f"24-Hour Precipitation Probability ≥ {threshold_mm} mm (%)"
    valid_pill = f"Win +{start_fhr:03d}–{end_fhr:03d}h · {end_dt.strftime('%d %b %Y %HZ')}"
    map_pill = f"+{start_fhr:03d}–{end_fhr:03d}h (24h) · ≥{threshold_mm} mm · {end_dt.strftime('%a %d %b %HZ')}"

    fig, ax = create_map_figure(
        proj, logos, title, _model_subtitle(model, "prob"), init_dt,
        valid_pill, map_pill, _model_footer(model, init_dt),
        PROB24H_COLORS, [str(v) for v in PROB24H_LEVELS], "%",
        detail_subtitle="Masked < 5% exceedance probability · Contours: Ensemble Mean MSLP (hPa)",
        extend="neither",
    )
    add_land_sea_base(ax, proj, sea_color="#eaf2f8", land_color="#f7f7f5")

    prob_arr = np.clip(fields[prob_key], 0.0, 100.0)
    prob = np.ma.masked_less(prob_arr, PROB24H_LEVELS[0])
    cmap = mcolors.ListedColormap(PROB24H_COLORS)
    norm = mcolors.BoundaryNorm(PROB24H_LEVELS, cmap.N, clip=True)
    ax.contourf(proj.xx, proj.yy, prob, levels=PROB24H_LEVELS, cmap=cmap, norm=norm, extend="neither", alpha=0.88, zorder=4)

    add_coast_and_borders(ax, proj)

    is_ea = proj.view_name == "euro_atlantic"
    ax.text(
        0.988, 0.011 if is_ea else 0.022,
        f"24h Window: {start_dt.strftime('%d %b %HZ')} → {end_dt.strftime('%d %b %HZ')}",
        transform=ax.transAxes,
        fontsize=6.9 if is_ea else 7.3, fontweight="semibold", color="#0f172a",
        ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.19" if is_ea else "round,pad=0.25", facecolor="white", edgecolor="#94a3b8", linewidth=0.7, alpha=0.86),
        zorder=15,
    )

    if "mslp_hpa" in fields:
        smooth_km = 22.0 if proj.view_name == "greece_zoom" else 26.0
        mslp_s = proj.smooth_for_contours(fields["mslp_hpa"], smooth_km=smooth_km)
        isobars = np.arange(920, 1075, proj.mslp_major_step)
        cs = ax.contour(proj.xx, proj.yy, mslp_s, levels=isobars, colors="#334155", linewidths=0.90, alpha=0.78, zorder=10)
        _place_clean_clabels(
            ax, proj, cs, fmt="%d", fontsize=6.8, color="#0f172a", stroke_color="white",
            inline=False, inline_spacing=3.0, min_tot_px=65.0, min_sep_px=60.0, same_seg_sep_px=165.0, max_per_seg=2,
            stroke_lw=2.4, zorder=12, char_count=4,
        )

    save_figure_atomic(fig, out_path, img_format=img_format)


def render_t2m(
    proj: BaseEuropeProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    model: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    is_ens = MODEL_META[model]["is_ens"]
    is_gr = proj.view_name == "greece_zoom"
    title = "2 m Air Temperature (°C) — Ens. Mean" if is_ens else "2 m Air Temperature (°C)"
    fig, ax = _open_step_figure(
        proj, logos, title, model, "mean" if is_ens else "main",
        init_dt, valid_dt, fhr, T2M_COLORS, [str(t) for t in T2M_TICKS], "°C",
        detail_subtitle="Thick black line: 0 °C isotherm (frost threshold)",
        extend="both", under_color=T2M_COLORS[0], over_color=T2M_COLORS[-1],
    )
    cmap = mcolors.ListedColormap(T2M_COLORS)
    cmap.set_under(T2M_COLORS[0])
    cmap.set_over(T2M_COLORS[-1])
    norm = mcolors.BoundaryNorm(T2M_LEVELS, cmap.N)

    t2m = fields["t2m_c"]
    ax.contourf(proj.xx, proj.yy, t2m, levels=T2M_LEVELS, cmap=cmap, norm=norm, extend="both", zorder=2)

    t2m_s = proj.smooth_for_contours(t2m, smooth_km=18.0 if is_gr else 20.0)
    thin_step = 2 if is_gr else 4
    thin_lvls = [lvl for lvl in range(-32, 44, thin_step) if lvl != 0]
    cs_thin = ax.contour(proj.xx, proj.yy, t2m_s, levels=thin_lvls, colors="#111827", linewidths=0.58 if not is_gr else 0.45, alpha=0.52, zorder=7)
    cs0 = ax.contour(proj.xx, proj.yy, t2m_s, levels=[0.0], colors="black", linewidths=2.0, zorder=10)

    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"2m Temp: {float(np.nanmin(t2m)):+.1f}°C to {float(np.nanmax(t2m)):+.1f}°C")
    _place_clean_clabels(
        ax, proj, cs0, fmt={0.0: "0°C"} if is_gr else "%d", fontsize=7.6, color="white", stroke_color="black",
        inline=False, min_tot_px=55.0, min_sep_px=95.0, same_seg_sep_px=190.0, max_per_seg=2,
        stroke_lw=2.6, zorder=12, char_count=3,
    )
    if not is_gr:
        _place_clean_clabels(
            ax, proj, cs_thin, fmt="%d", fontsize=7.0, color="white", stroke_color="black",
            inline=False, min_tot_px=75.0, min_sep_px=65.0, same_seg_sep_px=175.0, max_per_seg=2,
            stroke_lw=2.3, zorder=12, char_count=3,
        )
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_wind10m(
    proj: BaseEuropeProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    model: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    fig, ax = _open_step_figure(
        proj, logos, "10 m Wind Speed & Direction (km/h & Beaufort)", model, "main",
        init_dt, valid_dt, fhr, WIND10M_COLORS, [str(v) for v in WIND10M_LEVELS], "km/h",
        bf_notes=WIND10M_BF_NOTES,
        detail_subtitle="Directional arrows shown for all non-calm winds (≥ 1 km/h)",
        extend="max", over_color=WIND10M_COLORS[-1],
    )
    cmap = mcolors.ListedColormap(WIND10M_COLORS)
    cmap.set_over(WIND10M_COLORS[-1])
    norm = mcolors.BoundaryNorm(WIND10M_LEVELS, cmap.N)

    wspd = fields["wspd10_kmh"]
    ax.contourf(proj.xx, proj.yy, wspd, levels=WIND10M_LEVELS, cmap=cmap, norm=norm, extend="max", zorder=2)

    _draw_wind_arrows(ax, proj, fields["u10_map"], fields["v10_map"], wspd, min_speed_kmh=1.0)
    add_coast_and_borders(ax, proj)
    pk = float(np.nanmax(wspd))
    draw_summary_badge(ax, proj, f"Peak 10m Wind: {pk:.0f} km/h ({kmh_to_beaufort(pk)} Bf)")
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_jet300(
    proj: BaseEuropeProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    model: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    is_gr = proj.view_name == "greece_zoom"
    z_step = 2 if is_gr else 4
    maj_step = 4 if is_gr else 8

    fig, ax = _open_step_figure(
        proj, logos, "300 hPa Jet Stream (km/h) & 500 hPa Geopotential (dam)", model, "main",
        init_dt, valid_dt, fhr, JET300_COLORS, [str(v) for v in JET300_LEVELS], "km/h",
        detail_subtitle=f"Contours: Z500 (every {z_step} dam) · Arrows: 300 hPa Jet ≥ 90 km/h",
        extend="max", over_color=JET300_COLORS[-1],
    )
    add_land_sea_base(ax, proj)

    wspd300 = np.ma.masked_less(fields["wspd300_kmh"], JET300_LEVELS[0])
    cmap = mcolors.ListedColormap(JET300_COLORS)
    cmap.set_over(JET300_COLORS[-1])
    norm = mcolors.BoundaryNorm(JET300_LEVELS, cmap.N)
    ax.contourf(proj.xx, proj.yy, wspd300, levels=JET300_LEVELS, cmap=cmap, norm=norm, extend="max", alpha=0.90, zorder=4)

    z500_s = proj.smooth_for_contours(fields["z500_dam"], smooth_km=24.0)
    z_lvls = np.arange(480, 624, z_step)
    lws = [1.25 if int(v) % maj_step == 0 else 0.72 for v in z_lvls]
    lcols = ["#0f172a" if int(v) % maj_step == 0 else "#334155" for v in z_lvls]
    cs_z = ax.contour(proj.xx, proj.yy, z500_s, levels=z_lvls, colors=lcols, linewidths=lws, alpha=0.86, zorder=7)
    cs_z.set_path_effects([pe.withStroke(linewidth=2.0, foreground="white", alpha=0.52)])

    stride = proj.quiver_stride_jet
    sub_x = proj.xx[14::stride, 14::stride]
    sub_y = proj.yy[14::stride, 14::stride]
    sub_u = fields["u300_map"][14::stride, 14::stride]
    sub_v = fields["v300_map"][14::stride, 14::stride]
    sub_s = fields["wspd300_kmh"][14::stride, 14::stride]
    mask = sub_s >= 90.0
    if np.any(mask):
        mag = np.maximum(np.hypot(sub_u[mask], sub_v[mask]), 1e-4)
        ax.quiver(
            sub_x[mask], sub_y[mask], sub_u[mask] / mag, sub_v[mask] / mag,
            pivot="middle", color="#0f172a", edgecolor="white", linewidth=0.28,
            scale=34.0, width=0.0022, headwidth=3.8, headlength=4.4, alpha=0.88, zorder=10,
        )

    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"Peak 300 hPa Jet: {float(np.nanmax(fields['wspd300_kmh'])):.0f} km/h")
    _place_clean_clabels(
        ax, proj, cs_z, fmt="%d", fontsize=6.9, color="#0f172a", stroke_color="white",
        inline=False, inline_spacing=3.0, min_tot_px=70.0, min_sep_px=65.0, same_seg_sep_px=175.0, max_per_seg=2,
        stroke_lw=2.3, zorder=12, char_count=3,
    )
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_z500_spread(
    proj: BaseEuropeProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    model: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    is_gr = proj.view_name == "greece_zoom"
    z_step = 4 if is_gr else 6
    fig, ax = _open_step_figure(
        proj, logos, "500 hPa Geopotential Spread (dam) & Mean Contours", model, "spread",
        init_dt, valid_dt, fhr, SPREAD_COLORS, [str(v) for v in Z500_SPREAD_LEVELS], "dam",
        detail_subtitle=f"Shading: Ensemble Std. Dev. (≥ {Z500_SPREAD_LEVELS[0]:g} dam) · Contours: Mean Z500 (every {z_step} dam)",
        extend="max", over_color=SPREAD_COLORS[-1],
    )
    add_land_sea_base(ax, proj, sea_color="#edf3f8", land_color="#f7f7f5")

    spr_arr = fields["z500_spr_dam"]
    spr = np.ma.masked_less(spr_arr, Z500_SPREAD_LEVELS[0])
    cmap = mcolors.ListedColormap(SPREAD_COLORS)
    cmap.set_over(SPREAD_COLORS[-1])
    norm = mcolors.BoundaryNorm(Z500_SPREAD_LEVELS, cmap.N)
    ax.contourf(proj.xx, proj.yy, spr, levels=Z500_SPREAD_LEVELS, cmap=cmap, norm=norm, extend="max", alpha=0.88, zorder=4)

    z_s = proj.smooth_for_contours(fields["z500_dam"], smooth_km=24.0)
    z_lvls = np.arange(480, 624, z_step)
    cs = ax.contour(proj.xx, proj.yy, z_s, levels=z_lvls, colors="#1e293b", linewidths=1.0, zorder=10)
    cs.set_path_effects([pe.withStroke(linewidth=1.9, foreground="white", alpha=0.45)])

    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"Z500 Spread: {float(np.nanmin(spr_arr)):.1f}–{float(np.nanmax(spr_arr)):.1f} dam")
    _place_clean_clabels(
        ax, proj, cs, fmt="%d", fontsize=7.0, color="#0f172a", stroke_color="white",
        inline=False, inline_spacing=3.0, min_tot_px=65.0, min_sep_px=62.0, same_seg_sep_px=170.0, max_per_seg=2,
        stroke_lw=2.4, zorder=12, char_count=3,
    )
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_t850_spread(
    proj: BaseEuropeProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    model: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    is_gr = proj.view_name == "greece_zoom"
    t_step = 2 if is_gr else 4
    fig, ax = _open_step_figure(
        proj, logos, "850 hPa Temperature Spread (°C) & Mean Isotherms", model, "spread",
        init_dt, valid_dt, fhr, SPREAD_COLORS, [str(v) for v in T850_SPREAD_LEVELS], "Δ°C",
        detail_subtitle=f"Shading: Ensemble Std. Dev. (≥ {T850_SPREAD_LEVELS[0]:g} °C) · Contours: Mean T850 (every {t_step} °C, bold 0 °C)",
        extend="max", over_color=SPREAD_COLORS[-1],
    )
    add_land_sea_base(ax, proj, sea_color="#edf3f8", land_color="#f7f7f5")

    spr_arr = fields["t850_spr_c"]
    spr = np.ma.masked_less(spr_arr, T850_SPREAD_LEVELS[0])
    cmap = mcolors.ListedColormap(SPREAD_COLORS)
    cmap.set_over(SPREAD_COLORS[-1])
    norm = mcolors.BoundaryNorm(T850_SPREAD_LEVELS, cmap.N)
    ax.contourf(proj.xx, proj.yy, spr, levels=T850_SPREAD_LEVELS, cmap=cmap, norm=norm, extend="max", alpha=0.88, zorder=4)

    t_s = proj.smooth_for_contours(fields["t850_c"], smooth_km=24.0)
    t_lvls = [lvl for lvl in range(-32, 36, t_step) if lvl != 0]
    cs = ax.contour(proj.xx, proj.yy, t_s, levels=t_lvls, colors="#334155", linewidths=0.85, linestyles="solid", zorder=10)
    cs0 = ax.contour(proj.xx, proj.yy, t_s, levels=[0.0], colors="#0f172a", linewidths=1.65, zorder=10)

    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"T850 Spread: {float(np.nanmin(spr_arr)):.1f}–{float(np.nanmax(spr_arr)):.1f} °C")
    _place_clean_clabels(
        ax, proj, cs0, fmt={0.0: "0°C"} if is_gr else "%d", fontsize=7.2, color="#0f172a", stroke_color="white",
        inline=False, min_tot_px=55.0, min_sep_px=95.0, same_seg_sep_px=190.0, max_per_seg=2,
        stroke_lw=2.5, zorder=12, char_count=3,
    )
    if not is_gr:
        _place_clean_clabels(
            ax, proj, cs, fmt="%d", fontsize=6.8, color="#0f172a", stroke_color="white",
            inline=False, min_tot_px=65.0, min_sep_px=60.0, same_seg_sep_px=170.0, max_per_seg=2,
            stroke_lw=2.3, zorder=12, char_count=3,
        )
    save_figure_atomic(fig, out_path, img_format=img_format)


# ---------------------------------------------------------------------------
# New Parameters: 24h & Total Precip, T500, MSLP Spread, Probs, Polar Vortex, Anomalies
# ---------------------------------------------------------------------------
def render_precip24h(
    proj: BaseEuropeProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    model: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    is_ens = MODEL_META[model]["is_ens"]
    levels = PRECIP_24H_ENS_LEVELS if is_ens else PRECIP_24H_MAIN_LEVELS
    colors = PRECIP_ENS_COLORS if is_ens else PRECIP_MAIN_COLORS
    start_fhr = max(0, fhr - 24)
    start_dt = init_dt + dt.timedelta(hours=start_fhr)
    title = (
        f"24-Hour Accumulated Precipitation Mean (mm/24h) · +{start_fhr:03d}–{fhr:03d}h"
        if is_ens
        else f"24-Hour Accumulated Precipitation (mm/24h) · +{start_fhr:03d}–{fhr:03d}h"
    )
    valid_pill = f"Win +{start_fhr:03d}–{fhr:03d}h · {valid_dt.strftime('%d %b %Y %HZ')}"
    map_pill = f"+{start_fhr:03d}–{fhr:03d}h (24h) · {valid_dt.strftime('%a %d %b %HZ')}"

    fig, ax = create_map_figure(
        proj, logos, title, _model_subtitle(model, "mean" if is_ens else "main"), init_dt,
        valid_pill, map_pill, _model_footer(model, init_dt),
        colors, [str(v) for v in levels], "mm/24h",
        detail_subtitle=f"Masked < {levels[0]:g} mm/24h · Pure precipitation accumulation",
        extend="max", over_color=colors[-1],
    )
    add_land_sea_base(ax, proj)

    pr = fields["precip24h_mm"]
    precip = np.ma.masked_less(pr, levels[0])
    cmap = mcolors.ListedColormap(colors)
    cmap.set_over(colors[-1])
    norm = mcolors.BoundaryNorm(levels, cmap.N)
    ax.contourf(proj.xx, proj.yy, precip, levels=levels, cmap=cmap, norm=norm, extend="max", alpha=0.88, zorder=4)

    add_coast_and_borders(ax, proj)
    win_txt = f"{start_dt.strftime('%d %b %HZ')} → {valid_dt.strftime('%d %b %HZ')}"
    badge_txt = f"Max: {float(np.nanmax(pr)):.1f} mm/24h · {win_txt}" if proj.view_name == "greece_zoom" else f"24h Window: {win_txt}"
    is_ea = proj.view_name == "euro_atlantic"
    ax.text(
        0.988, 0.011 if is_ea else 0.022, badge_txt,
        transform=ax.transAxes,
        fontsize=6.9 if is_ea else 7.1, fontweight="semibold", color="#0f172a",
        ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.19" if is_ea else "round,pad=0.26", facecolor="white", edgecolor="#94a3b8", linewidth=0.75, alpha=0.86),
        zorder=15,
    )
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_accum_precip(
    proj: BaseEuropeProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    model: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    is_ens = MODEL_META[model]["is_ens"]
    levels = ACCUM_PRECIP_ENS_LEVELS if is_ens else ACCUM_PRECIP_MAIN_LEVELS
    colors = PRECIP_ENS_COLORS if is_ens else PRECIP_MAIN_COLORS
    title = (
        f"Total Accumulated Precipitation Mean (mm) · 000–{fhr:03d}h"
        if is_ens
        else f"Total Accumulated Precipitation (mm) · 000–{fhr:03d}h"
    )
    fig, ax = _open_step_figure(
        proj, logos, title, model, "mean" if is_ens else "main",
        init_dt, valid_dt, fhr, colors, [str(v) for v in levels], "mm",
        detail_subtitle=f"Cumulative total precipitation 0 → +{fhr}h · Masked < {levels[0]:g} mm",
        extend="max", over_color=colors[-1],
    )
    add_land_sea_base(ax, proj)

    pr = fields["accum_precip_mm"]
    precip = np.ma.masked_less(pr, levels[0])
    cmap = mcolors.ListedColormap(colors)
    cmap.set_over(colors[-1])
    norm = mcolors.BoundaryNorm(levels, cmap.N)
    ax.contourf(proj.xx, proj.yy, precip, levels=levels, cmap=cmap, norm=norm, extend="max", alpha=0.88, zorder=4)

    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"Max Total (0–{fhr}h): {float(np.nanmax(pr)):.1f} mm")
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_t500(
    proj: BaseEuropeProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    model: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    is_ens = MODEL_META[model]["is_ens"]
    is_gr = proj.view_name == "greece_zoom"
    z_step = 2 if is_gr else 4
    maj_step = 4 if is_gr else 8
    title = "500 hPa Temperature (°C) & Geopotential (dam) — Ens. Mean" if is_ens else "500 hPa Temperature (°C) & Geopotential (dam)"
    fig, ax = _open_step_figure(
        proj, logos, title, model, "mean" if is_ens else "main",
        init_dt, valid_dt, fhr, T500_COLORS, [str(t) for t in T500_TICKS], "°C",
        detail_subtitle=f"Solid contours: Z500 (every {z_step} dam) · Dashed black: -30 °C upper cold pool",
        extend="both", under_color=T500_COLORS[0], over_color=T500_COLORS[-1],
    )
    cmap = mcolors.ListedColormap(T500_COLORS)
    cmap.set_under(T500_COLORS[0])
    cmap.set_over(T500_COLORS[-1])
    norm = mcolors.BoundaryNorm(T500_LEVELS, cmap.N)

    t500 = fields["t500_c"]
    ax.contourf(proj.xx, proj.yy, t500, levels=T500_LEVELS, cmap=cmap, norm=norm, extend="both", zorder=2)

    t500_s = proj.smooth_for_contours(t500, smooth_km=20.0 if is_gr else 24.0)
    cs_m30 = None
    if float(np.nanmin(t500_s)) < -30.0 <= float(np.nanmax(t500_s)):
        cs_m30 = ax.contour(
            proj.xx, proj.yy, t500_s, levels=[-30.0],
            colors="#0f172a", linewidths=1.55, linestyles="dashed", zorder=9,
        )
        cs_m30.set_path_effects([pe.withStroke(linewidth=2.5, foreground="white", alpha=0.65)])

    z500_s = proj.smooth_for_contours(fields["z500_dam"], smooth_km=20.0 if is_gr else 24.0)
    z_lvls = np.arange(480, 624, z_step)
    lws = [1.30 if int(v) % maj_step == 0 else 0.72 for v in z_lvls]
    lcols = ["#0f172a" if int(v) % maj_step == 0 else "#334155" for v in z_lvls]
    cs_z = ax.contour(proj.xx, proj.yy, z500_s, levels=z_lvls, colors=lcols, linewidths=lws, alpha=0.88, zorder=8)
    cs_z.set_path_effects([pe.withStroke(linewidth=2.0, foreground="white", alpha=0.45)])

    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"T500: {float(np.nanmin(t500)):+.1f}°C to {float(np.nanmax(t500)):+.1f}°C")
    _place_clean_clabels(
        ax, proj, cs_z, fmt="%d", fontsize=7.0, color="#0f172a", stroke_color="white",
        inline=False, inline_spacing=3.0, min_tot_px=65.0, min_sep_px=62.0, same_seg_sep_px=170.0, max_per_seg=2,
        stroke_lw=2.4, zorder=12, char_count=3,
    )
    if cs_m30 is not None:
        _place_clean_clabels(
            ax, proj, cs_m30, fmt={-30.0: "-30°"}, fontsize=7.0, color="white", stroke_color="#0f172a",
            inline=False, min_tot_px=55.0, min_sep_px=110.0, same_seg_sep_px=200.0, max_per_seg=2,
            stroke_lw=2.4, zorder=12, char_count=4,
        )
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_mslp_spread(
    proj: BaseEuropeProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    model: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    fig, ax = _open_step_figure(
        proj, logos, "Mean Sea Level Pressure Spread (hPa) & Mean Isobars", model, "spread",
        init_dt, valid_dt, fhr, SPREAD_COLORS, [str(v) for v in MSLP_SPREAD_LEVELS], "hPa",
        detail_subtitle=f"Shading: MSLP Ensemble Std. Dev. (≥ {MSLP_SPREAD_LEVELS[0]:g} hPa) · Contours: Mean MSLP ({proj.mslp_major_step} hPa)",
        extend="max", over_color=SPREAD_COLORS[-1],
    )
    add_land_sea_base(ax, proj, sea_color="#edf3f8", land_color="#f7f7f5")

    spr_arr = fields["mslp_spr_hpa"]
    spr = np.ma.masked_less(spr_arr, MSLP_SPREAD_LEVELS[0])
    cmap = mcolors.ListedColormap(SPREAD_COLORS)
    cmap.set_over(SPREAD_COLORS[-1])
    norm = mcolors.BoundaryNorm(MSLP_SPREAD_LEVELS, cmap.N)
    ax.contourf(proj.xx, proj.yy, spr, levels=MSLP_SPREAD_LEVELS, cmap=cmap, norm=norm, extend="max", alpha=0.88, zorder=4)

    mslp_s = proj.smooth_for_contours(fields["mslp_hpa"], smooth_km=22.0 if proj.view_name == "greece_zoom" else 26.0)
    isobars = np.arange(920, 1075, proj.mslp_major_step)
    cs = ax.contour(proj.xx, proj.yy, mslp_s, levels=isobars, colors="#1e293b", linewidths=1.05, zorder=10)
    cs.set_path_effects([pe.withStroke(linewidth=1.9, foreground="white", alpha=0.45)])

    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"MSLP Spread: {float(np.nanmin(spr_arr)):.1f}–{float(np.nanmax(spr_arr)):.1f} hPa")
    _place_clean_clabels(
        ax, proj, cs, fmt="%d", fontsize=7.0, color="#0f172a", stroke_color="white",
        inline=False, inline_spacing=3.0, min_tot_px=65.0, min_sep_px=60.0, same_seg_sep_px=165.0, max_per_seg=2,
        stroke_lw=2.4, zorder=12, char_count=4,
    )
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_frost_prob(
    proj: BaseEuropeProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    model: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    fig, ax = _open_step_figure(
        proj, logos, "2 m Frost Probability (T2m < 0 °C, %)", model, "prob",
        init_dt, valid_dt, fhr, FROST_PROB_COLORS, [str(v) for v in PROB24H_LEVELS], "%",
        detail_subtitle="51-member ensemble probability T2m < 0 °C (masked < 5%) · Dashed: Mean T2m = 0 °C",
        extend="neither",
    )
    add_land_sea_base(ax, proj, sea_color="#eef2f5", land_color="#f6f5f1")

    prob_arr = np.clip(fields["prob_frost_pct"], 0.0, 100.0)
    prob = np.ma.masked_less(prob_arr, PROB24H_LEVELS[0])
    cmap = mcolors.ListedColormap(FROST_PROB_COLORS)
    norm = mcolors.BoundaryNorm(PROB24H_LEVELS, cmap.N, clip=True)
    ax.contourf(proj.xx, proj.yy, prob, levels=PROB24H_LEVELS, cmap=cmap, norm=norm, extend="neither", alpha=0.88, zorder=4)

    if "t2m_c" in fields:
        t2m_s = proj.smooth_for_contours(fields["t2m_c"], smooth_km=18.0 if proj.view_name == "greece_zoom" else 20.0)
        if float(np.nanmin(t2m_s)) < 0.0 <= float(np.nanmax(t2m_s)):
            cs0 = ax.contour(proj.xx, proj.yy, t2m_s, levels=[0.0], colors="#0f172a", linewidths=1.35, linestyles="dashed", zorder=10)
            cs0.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white", alpha=0.70)])

    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"Max Frost Prob: {float(np.nanmax(prob_arr)):.0f}%")
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_wind10m_prob(
    proj: BaseEuropeProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    prob_key: str,
    threshold_kmh: int,
    threshold_ms_label: str,
    model: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    fig, ax = _open_step_figure(
        proj, logos, f"10 m Wind Speed Probability > {threshold_kmh} km/h ({threshold_ms_label}) (%)",
        model, "prob", init_dt, valid_dt, fhr,
        WIND_PROB_COLORS, [str(v) for v in PROB24H_LEVELS], "%",
        detail_subtitle=f"Masked < 5% exceedance probability · Contours: Ensemble Mean MSLP ({proj.mslp_major_step} hPa)",
        extend="neither",
    )
    add_land_sea_base(ax, proj, sea_color="#eaf2f8", land_color="#f7f7f5")

    prob_arr = np.clip(fields[prob_key], 0.0, 100.0)
    prob = np.ma.masked_less(prob_arr, PROB24H_LEVELS[0])
    cmap = mcolors.ListedColormap(WIND_PROB_COLORS)
    norm = mcolors.BoundaryNorm(PROB24H_LEVELS, cmap.N, clip=True)
    ax.contourf(proj.xx, proj.yy, prob, levels=PROB24H_LEVELS, cmap=cmap, norm=norm, extend="neither", alpha=0.88, zorder=4)

    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"Max Wind >{threshold_kmh} Prob: {float(np.nanmax(prob_arr)):.0f}%")
    if "mslp_hpa" in fields:
        mslp_s = proj.smooth_for_contours(fields["mslp_hpa"], smooth_km=22.0 if proj.view_name == "greece_zoom" else 26.0)
        cs = ax.contour(
            proj.xx, proj.yy, mslp_s, levels=np.arange(920, 1075, proj.mslp_major_step),
            colors="#334155", linewidths=0.90, alpha=0.78, zorder=10,
        )
        _place_clean_clabels(
            ax, proj, cs, fmt="%d", fontsize=6.8, color="#0f172a", stroke_color="white",
            inline=False, inline_spacing=3.0, min_tot_px=65.0, min_sep_px=60.0, same_seg_sep_px=165.0, max_per_seg=2,
            stroke_lw=2.4, zorder=12, char_count=4,
        )
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_polar_vortex_10hpa(
    proj: BaseEuropeProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    model: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    fig, ax = _open_step_figure(
        proj, logos, "10 hPa Stratospheric Polar Vortex — Temp (°C), Geopotential (dam) & Wind",
        model, "main", init_dt, valid_dt, fhr,
        T10_COLORS, [str(t) for t in T10_TICKS], "°C",
        detail_subtitle="Northern Hemisphere (20°N–90°N) · Z10 (32 dam) · 10 hPa Wind (3 tiers ≥ 30/90/160 km/h)",
        extend="both", under_color=T10_COLORS[0], over_color=T10_COLORS[-1],
    )
    disc_mask = getattr(proj, "disc_mask", np.hypot(proj.xx, proj.yy) <= 1.005)
    t10_raw = fields["t10_c"]
    t10_masked = np.ma.masked_where(~disc_mask, t10_raw)

    cmap = mcolors.ListedColormap(T10_COLORS)
    cmap.set_under(T10_COLORS[0])
    cmap.set_over(T10_COLORS[-1])
    norm = mcolors.BoundaryNorm(T10_LEVELS, cmap.N)
    ax.contourf(proj.xx, proj.yy, t10_masked, levels=T10_LEVELS, cmap=cmap, norm=norm, extend="both", zorder=2)

    z10_s = proj.smooth_for_contours(fields["z10_dam"], smooth_km=42.0)
    z10_masked = np.ma.masked_where(~disc_mask, z10_s)
    z_lvls = np.arange(2600, 3400, 32)
    cs_z = ax.contour(proj.xx, proj.yy, z10_masked, levels=z_lvls, colors="#0f172a", linewidths=1.15, alpha=0.88, zorder=9)
    cs_z.set_path_effects([pe.withStroke(linewidth=2.0, foreground="white", alpha=0.50)])

    # WMO SSW reference 60 deg N latitude ring
    if hasattr(proj, "lat60_ring"):
        ring60 = proj.lat60_ring
        ax.plot(ring60[:, 0], ring60[:, 1], color="#0f2942", linestyle="--", linewidth=0.82, alpha=0.55, zorder=8)
        idx_lbl = 162  # ~18W (clear Atlantic/rim gap away from 0E meridian & cities)
        ax.text(
            float(ring60[idx_lbl, 0]), float(ring60[idx_lbl, 1]), "60°N",
            fontsize=5.8, fontweight="bold", color="#0f2942", ha="center", va="center",
            path_effects=[pe.withStroke(linewidth=1.9, foreground="white")], zorder=12,
        )

    stride = proj.quiver_stride_jet
    sub_x = proj.xx[16::stride, 16::stride]
    sub_y = proj.yy[16::stride, 16::stride]
    sub_u = fields["u10hpa_map"][16::stride, 16::stride]
    sub_v = fields["v10hpa_map"][16::stride, 16::stride]
    sub_s = fields["wspd10hpa_kmh"][16::stride, 16::stride]
    sub_r = np.hypot(sub_x, sub_y)
    # 3-tier wind arrows (30-90 moderate, 90-160 strong, >=160 km/h polar-night jet core)
    tier_specs = [
        ((sub_s >= 30.0) & (sub_s < 90.0) & (sub_r <= 0.96), 42.0, 0.0015, 0.58),
        ((sub_s >= 90.0) & (sub_s < 160.0) & (sub_r <= 0.96), 34.0, 0.0021, 0.82),
        ((sub_s >= 160.0) & (sub_r <= 0.96), 27.0, 0.0028, 0.95),
    ]
    for mask_t, scale_t, width_t, alpha_t in tier_specs:
        if np.any(mask_t):
            mag = np.maximum(np.hypot(sub_u[mask_t], sub_v[mask_t]), 1e-4)
            ax.quiver(
                sub_x[mask_t], sub_y[mask_t], sub_u[mask_t] / mag, sub_v[mask_t] / mag,
                pivot="middle", color="#0f172a", edgecolor="white", linewidth=0.25,
                scale=scale_t, width=width_t, headwidth=3.6, headlength=4.2, alpha=alpha_t, zorder=10,
            )

    add_coast_and_borders(ax, proj, coast_lw=0.72, border_lw=0.45)

    z_in = fields["z10_dam"][disc_mask]
    w_in = fields["wspd10hpa_kmh"][disc_mask]
    ssw_parts = [f"Z10 min: {float(np.nanmin(z_in)):.0f} dam", f"Max: {float(np.nanmax(w_in)):.0f} km/h"]
    if "_ssw_u60_ms" in fields:
        ssw_parts.append(f"ū60°N: {float(fields['_ssw_u60_ms']):+.0f} m/s")
    if "_ssw_tcap_c" in fields:
        ssw_parts.append(f"T̄cap: {float(fields['_ssw_tcap_c']):.0f}°C")
    draw_summary_badge(ax, proj, " · ".join(ssw_parts))

    draw_z10_centers(ax, proj, z10_s, fields["z10_dam"], disc_mask)
    _place_clean_clabels(
        ax, proj, cs_z, fmt="%d", fontsize=6.9, color="#0f172a", stroke_color="white",
        inline=False, inline_spacing=3.0, min_tot_px=65.0, min_sep_px=75.0, same_seg_sep_px=180.0, max_per_seg=2,
        stroke_lw=2.3, zorder=12, char_count=4,
    )
    clip_artists_to_arctic_disc(ax, proj)
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_temp_anom(
    proj: BaseEuropeProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    var_level: str,
    model: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    is_ens = MODEL_META[model]["is_ens"]
    is_gr = proj.view_name == "greece_zoom"
    if var_level == "850":
        anom_key, raw_key = "t850_anom_c", "t850_c"
        title_base = "850 hPa Temperature Anomaly (°C)"
        sub_iso = "Dashed black: 0 °C isotherm"
        badge_lbl = "T850 Anom"
    elif var_level == "2m":
        anom_key, raw_key = "t2m_anom_c", "t2m_c"
        title_base = "2 m Temperature Anomaly (°C)"
        sub_iso = "Dashed black: 0 °C isotherm"
        badge_lbl = "T2m Anom"
    else:
        raise ValueError(f"Unsupported var_level for render_temp_anom: {var_level!r}")

    title = f"{title_base} — Ens. Mean" if is_ens else title_base
    fig, ax = _open_step_figure(
        proj, logos, title, model, "mean" if is_ens else "main",
        init_dt, valid_dt, fhr, ANOM_DIV_COLORS, [f"{v:+d}" if v != 0 else "0" for v in TEMP_ANOM_LEVELS], "Δ°C",
        detail_subtitle=f"Anomaly vs ERA5 {CLIM_PERIOD_LABEL} (6-hourly climatology) · {sub_iso}",
        extend="both", under_color=ANOM_DIV_COLORS[0], over_color=ANOM_DIV_COLORS[-1],
        footer_suffix=f" · {CLIM_FOOTER_ATTR}",
    )
    cmap = mcolors.ListedColormap(ANOM_DIV_COLORS)
    cmap.set_under(ANOM_DIV_COLORS[0])
    cmap.set_over(ANOM_DIV_COLORS[-1])
    norm = mcolors.BoundaryNorm(TEMP_ANOM_LEVELS, cmap.N)

    anom = fields[anom_key]
    ax.contourf(proj.xx, proj.yy, anom, levels=TEMP_ANOM_LEVELS, cmap=cmap, norm=norm, extend="both", zorder=2)

    cs0 = None
    if raw_key in fields:
        raw_s = proj.smooth_for_contours(fields[raw_key], smooth_km=18.0 if is_gr else 22.0)
        if float(np.nanmin(raw_s)) < 0.0 <= float(np.nanmax(raw_s)):
            cs0 = ax.contour(proj.xx, proj.yy, raw_s, levels=[0.0], colors="#0f172a", linewidths=1.45, linestyles="dashed", zorder=9)
            cs0.set_path_effects([pe.withStroke(linewidth=2.3, foreground="white", alpha=0.65)])

    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"{badge_lbl}: {float(np.nanmin(anom)):+.1f} to {float(np.nanmax(anom)):+.1f} °C")
    if cs0 is not None:
        _place_clean_clabels(
            ax, proj, cs0, fmt={0.0: "0°C"}, fontsize=7.0, color="#0f172a", stroke_color="white",
            inline=False, min_tot_px=55.0, min_sep_px=100.0, same_seg_sep_px=190.0, max_per_seg=2,
            stroke_lw=2.4, zorder=12, char_count=3,
        )
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_z500_anom(
    proj: BaseEuropeProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    model: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    is_ens = MODEL_META[model]["is_ens"]
    is_gr = proj.view_name == "greece_zoom"
    z_step = 4 if is_gr else 8
    title = "500 hPa Geopotential Anomaly (dam) — Ens. Mean" if is_ens else "500 hPa Geopotential Anomaly (dam)"
    fig, ax = _open_step_figure(
        proj, logos, title, model, "mean" if is_ens else "main",
        init_dt, valid_dt, fhr, ANOM_DIV_COLORS, [f"{v:+d}" for v in Z500_ANOM_LEVELS], "Δdam",
        detail_subtitle=f"Anomaly vs ERA5 {CLIM_PERIOD_LABEL} (6-hourly climatology) · Contours: Z500 (every {z_step} dam)",
        extend="both", under_color=ANOM_DIV_COLORS[0], over_color=ANOM_DIV_COLORS[-1],
        footer_suffix=f" · {CLIM_FOOTER_ATTR}",
    )
    cmap = mcolors.ListedColormap(ANOM_DIV_COLORS)
    cmap.set_under(ANOM_DIV_COLORS[0])
    cmap.set_over(ANOM_DIV_COLORS[-1])
    norm = mcolors.BoundaryNorm(Z500_ANOM_LEVELS, cmap.N)

    anom = fields["z500_anom_dam"]
    ax.contourf(proj.xx, proj.yy, anom, levels=Z500_ANOM_LEVELS, cmap=cmap, norm=norm, extend="both", zorder=2)

    z_s = proj.smooth_for_contours(fields["z500_dam"], smooth_km=20.0 if is_gr else 24.0)
    cs = ax.contour(proj.xx, proj.yy, z_s, levels=np.arange(480, 624, z_step), colors="#1e293b", linewidths=1.05, zorder=9)
    cs.set_path_effects([pe.withStroke(linewidth=1.9, foreground="white", alpha=0.50)])

    add_coast_and_borders(ax, proj)
    draw_summary_badge(ax, proj, f"Z500 Anom: {float(np.nanmin(anom)):+.1f} to {float(np.nanmax(anom)):+.1f} dam")
    _place_clean_clabels(
        ax, proj, cs, fmt="%d", fontsize=7.0, color="#0f172a", stroke_color="white",
        inline=False, inline_spacing=3.0, min_tot_px=65.0, min_sep_px=62.0, same_seg_sep_px=170.0, max_per_seg=2,
        stroke_lw=2.4, zorder=12, char_count=3,
    )
    save_figure_atomic(fig, out_path, img_format=img_format)


# ---------------------------------------------------------------------------
# ECMWF AIFS Snowfall Water Equivalent (Pure Shading: No MSLP, No Spot Numbers)
# ---------------------------------------------------------------------------
def _render_snowfall(
    proj: BaseEuropeProjector,
    logos: MapTemplateCache,
    sf_arr: np.ndarray,
    levels: list[float],
    title: str,
    model: str,
    init_dt: dt.datetime,
    valid_pill: str,
    map_pill: str,
    detail_subtitle: str,
    badge_text: str | None,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    is_ens = MODEL_META[model]["is_ens"]
    fig, ax = create_map_figure(
        proj, logos, title, _model_subtitle(model, "mean" if is_ens else "main"), init_dt,
        valid_pill, map_pill, _model_footer(model, init_dt),
        SNOW_COLORS, [str(v) for v in levels], "mm SWE",
        detail_subtitle=detail_subtitle,
        extend="max", over_color=SNOW_COLORS[-1],
    )
    add_land_sea_base(ax, proj, sea_color="#eef2f5", land_color="#f6f5f1")

    sf = np.ma.masked_less(sf_arr, levels[0])
    cmap = mcolors.ListedColormap(SNOW_COLORS)
    cmap.set_over(SNOW_COLORS[-1])
    norm = mcolors.BoundaryNorm(levels, cmap.N)
    ax.contourf(proj.xx, proj.yy, sf, levels=levels, cmap=cmap, norm=norm, extend="max", alpha=0.90, zorder=4)

    add_coast_and_borders(ax, proj)
    if badge_text:
        is_ea = proj.view_name == "euro_atlantic"
        ax.text(
            0.988, 0.011 if is_ea else 0.022, badge_text,
            transform=ax.transAxes,
            fontsize=6.9 if is_ea else 7.1, fontweight="semibold", color="#0f172a",
            ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.19" if is_ea else "round,pad=0.26", facecolor="white", edgecolor="#94a3b8", linewidth=0.75, alpha=0.86),
            zorder=15,
        )
    save_figure_atomic(fig, out_path, img_format=img_format)


def render_snow6h(
    proj: BaseEuropeProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    model: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    is_ens = MODEL_META[model]["is_ens"]
    levels = SNOW_6H_ENS_LEVELS if is_ens else SNOW_6H_MAIN_LEVELS
    start_fhr = max(0, fhr - 6)
    title = "6-Hour Snowfall SWE (mm/6h) — Ens. Mean" if is_ens else "6-Hour Snowfall SWE (mm/6h)"
    valid_pill = f"Valid: {valid_dt.strftime('%a %d %b %Y %HZ')} (+{fhr}h)"
    map_pill = f"+{start_fhr:03d}–{fhr:03d}h (6h) · {valid_dt.strftime('%a %d %b %H:%M UTC')}"
    sf_arr = fields["snow6h_mm"]
    badge = f"Max Snow: {float(np.nanmax(sf_arr)):.1f} mm SWE/6h" if proj.view_name == "greece_zoom" else None
    detail = f"Snowfall Water Equivalent (1 mm SWE ≈ 1 cm @ 10:1 ratio) · Masked < {levels[0]:g} mm"
    _render_snowfall(proj, logos, sf_arr, levels, title, model, init_dt, valid_pill, map_pill, detail, badge, out_path, img_format)


def render_snow24h(
    proj: BaseEuropeProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    model: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    is_ens = MODEL_META[model]["is_ens"]
    levels = SNOW_24H_ENS_LEVELS if is_ens else SNOW_24H_MAIN_LEVELS
    start_fhr = max(0, fhr - 24)
    start_dt = init_dt + dt.timedelta(hours=start_fhr)
    title = (
        f"24-Hour Snowfall SWE Mean (mm/24h) · +{start_fhr:03d}–{fhr:03d}h"
        if is_ens else f"24-Hour Snowfall SWE (mm/24h) · +{start_fhr:03d}–{fhr:03d}h"
    )
    valid_pill = f"Win +{start_fhr:03d}–{fhr:03d}h · {valid_dt.strftime('%d %b %Y %HZ')}"
    map_pill = f"+{start_fhr:03d}–{fhr:03d}h (24h) · {valid_dt.strftime('%a %d %b %HZ')}"
    sf_arr = fields["snow24h_mm"]
    win_txt = f"{start_dt.strftime('%d %b %HZ')} → {valid_dt.strftime('%d %b %HZ')}"
    badge = f"Max: {float(np.nanmax(sf_arr)):.1f} mm SWE · {win_txt}" if proj.view_name == "greece_zoom" else f"24h Window: {win_txt}"
    detail = f"Snowfall Water Equivalent (1 mm SWE ≈ 1 cm @ 10:1 ratio) · Masked < {levels[0]:g} mm"
    _render_snowfall(proj, logos, sf_arr, levels, title, model, init_dt, valid_pill, map_pill, detail, badge, out_path, img_format)


def render_accum_snow(
    proj: BaseEuropeProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    model: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    out_path: Path,
    img_format: str = "png8",
) -> None:
    is_ens = MODEL_META[model]["is_ens"]
    levels = ACCUM_SNOW_ENS_LEVELS if is_ens else ACCUM_SNOW_MAIN_LEVELS
    title = (
        f"Total Accumulated Snowfall SWE Mean (mm) · 000–{fhr:03d}h"
        if is_ens else f"Total Accumulated Snowfall SWE (mm) · 000–{fhr:03d}h"
    )
    valid_pill = f"Valid: {valid_dt.strftime('%a %d %b %Y %HZ')} (+{fhr}h)"
    map_pill = f"+{fhr:03d}h · {valid_dt.strftime('%a %d %b %H:%M UTC')}"
    sf_arr = fields["accum_snow_mm"]
    badge = f"Max Total (0–{fhr}h): {float(np.nanmax(sf_arr)):.1f} mm SWE" if proj.view_name == "greece_zoom" else None
    detail = f"Cumulative Snowfall Water Equivalent 0 → +{fhr}h (1 mm ≈ 1 cm @ 10:1) · Masked < {levels[0]:g} mm"
    _render_snowfall(proj, logos, sf_arr, levels, title, model, init_dt, valid_pill, map_pill, detail, badge, out_path, img_format)
