#!/usr/bin/env python3
"""
Declarative Map Product Registry for the Europe Synoptic Gallery (54 Series).
Maps every slug to its NH source keys, projected dependencies, view scope, cadence, and renderer.
"""

from dataclasses import dataclass
from typing import Any

from .renderers import (
    render_accum_precip,
    render_accum_snow,
    render_frost_prob,
    render_jet300,
    render_mslp_spread,
    render_polar_vortex_10hpa,
    render_precip24h,
    render_precip24h_prob,
    render_precip6h,
    render_snow24h,
    render_snow6h,
    render_t2m,
    render_t500,
    render_t850,
    render_t850_spread,
    render_temp_anom,
    render_wind10m,
    render_wind10m_prob,
    render_z500_anom,
    render_z500_mslp,
    render_z500_spread,
)


@dataclass(frozen=True)
class MapSpec:
    slug: str
    nh_keys: frozenset[str]       # NH cache arrays needed to compute/render this slug
    proj_keys: frozenset[str]     # Projected field keys read by the renderer
    min_fhr: int = 0
    step_div: int = 6
    polar_only: bool = False
    kind: str = "standard"        # "standard" | "precip_prob" | "wind_prob"
    renderer: Any = None


def _r_t850_anom(p, l, pf, m, idt, vdt, fh, op, img_format="png8"):
    return render_temp_anom(p, l, pf, "850", m, idt, vdt, fh, op, img_format=img_format)


def _r_t2m_anom(p, l, pf, m, idt, vdt, fh, op, img_format="png8"):
    return render_temp_anom(p, l, pf, "2m", m, idt, vdt, fh, op, img_format=img_format)


AIGFS_SPECS: tuple[MapSpec, ...] = (
    MapSpec("z500_mslp", frozenset({"z500_dam", "mslp_hpa"}), frozenset({"z500_dam", "mslp_hpa"}), renderer=render_z500_mslp),
    MapSpec("t500", frozenset({"t500_c", "z500_dam"}), frozenset({"t500_c", "z500_dam"}), renderer=render_t500),
    MapSpec("t850", frozenset({"t850_c"}), frozenset({"t850_c"}), renderer=render_t850),
    MapSpec("t2m", frozenset({"t2m_c"}), frozenset({"t2m_c"}), renderer=render_t2m),
    MapSpec("precip6h_mslp", frozenset({"apcp_mm", "mslp_hpa"}), frozenset({"apcp_mm", "mslp_hpa"}), min_fhr=6, renderer=render_precip6h),
    MapSpec("precip24h", frozenset({"apcp_cum_mm"}), frozenset({"precip24h_mm"}), min_fhr=24, renderer=render_precip24h),
    MapSpec("accum_precip", frozenset({"apcp_cum_mm"}), frozenset({"accum_precip_mm"}), min_fhr=6, renderer=render_accum_precip),
    MapSpec("wind10m", frozenset({"u10", "v10"}), frozenset({"u10_map", "v10_map", "wspd10_kmh"}), renderer=render_wind10m),
    MapSpec("jet300", frozenset({"u300", "v300", "z500_dam"}), frozenset({"u300_map", "v300_map", "wspd300_kmh", "z500_dam"}), renderer=render_jet300),
)

HGEFS_SPECS: tuple[MapSpec, ...] = (
    MapSpec("z500_mslp_mean", frozenset({"z500_dam", "mslp_hpa"}), frozenset({"z500_dam", "mslp_hpa"}), renderer=render_z500_mslp),
    MapSpec("t500_mean", frozenset({"t500_c", "z500_dam"}), frozenset({"t500_c", "z500_dam"}), renderer=render_t500),
    MapSpec("t850_mean", frozenset({"t850_c"}), frozenset({"t850_c"}), renderer=render_t850),
    MapSpec("t2m_mean", frozenset({"t2m_c"}), frozenset({"t2m_c"}), renderer=render_t2m),
    MapSpec("precip6h_mean", frozenset({"apcp_mm", "mslp_hpa"}), frozenset({"apcp_mm", "mslp_hpa"}), min_fhr=6, renderer=render_precip6h),
    MapSpec("precip24h_mean", frozenset({"apcp_mm"}), frozenset({"precip24h_mm"}), min_fhr=24, renderer=render_precip24h),
    MapSpec("accum_precip_mean", frozenset({"apcp_mm"}), frozenset({"accum_precip_mm"}), min_fhr=6, renderer=render_accum_precip),
    MapSpec("z500_spread", frozenset({"z500_spr_dam", "z500_dam"}), frozenset({"z500_spr_dam", "z500_dam"}), renderer=render_z500_spread),
    MapSpec("t850_spread", frozenset({"t850_spr_c", "t850_c"}), frozenset({"t850_spr_c", "t850_c"}), renderer=render_t850_spread),
    MapSpec("mslp_spread", frozenset({"mslp_spr_hpa", "mslp_hpa"}), frozenset({"mslp_spr_hpa", "mslp_hpa"}), renderer=render_mslp_spread),
)

AIFS_SINGLE_SPECS: tuple[MapSpec, ...] = (
    MapSpec("z500_mslp", frozenset({"z500_dam", "mslp_hpa"}), frozenset({"z500_dam", "mslp_hpa"}), renderer=render_z500_mslp),
    MapSpec("t500", frozenset({"t500_c", "z500_dam"}), frozenset({"t500_c", "z500_dam"}), renderer=render_t500),
    MapSpec("t850", frozenset({"t850_c"}), frozenset({"t850_c"}), renderer=render_t850),
    MapSpec("t2m", frozenset({"t2m_c"}), frozenset({"t2m_c"}), renderer=render_t2m),
    MapSpec("precip6h_mslp", frozenset({"tp_cum_mm", "mslp_hpa"}), frozenset({"apcp_mm", "mslp_hpa"}), min_fhr=6, renderer=render_precip6h),
    MapSpec("precip24h", frozenset({"tp_cum_mm"}), frozenset({"precip24h_mm"}), min_fhr=24, renderer=render_precip24h),
    MapSpec("accum_precip", frozenset({"tp_cum_mm"}), frozenset({"accum_precip_mm"}), min_fhr=6, renderer=render_accum_precip),
    MapSpec("snow6h", frozenset({"sf_cum_mm"}), frozenset({"snow6h_mm"}), min_fhr=6, renderer=render_snow6h),
    MapSpec("snow24h", frozenset({"sf_cum_mm"}), frozenset({"snow24h_mm"}), min_fhr=24, renderer=render_snow24h),
    MapSpec("accum_snow", frozenset({"sf_cum_mm"}), frozenset({"accum_snow_mm"}), min_fhr=6, renderer=render_accum_snow),
    MapSpec("wind10m", frozenset({"u10", "v10"}), frozenset({"u10_map", "v10_map", "wspd10_kmh"}), renderer=render_wind10m),
    MapSpec("jet300", frozenset({"u300", "v300", "z500_dam"}), frozenset({"u300_map", "v300_map", "wspd300_kmh", "z500_dam"}), renderer=render_jet300),
    MapSpec("polar_vortex_10hpa", frozenset({"t10_c", "z10_dam", "u10hpa", "v10hpa"}), frozenset({"t10_c", "z10_dam", "u10hpa_map", "v10hpa_map", "wspd10hpa_kmh"}), polar_only=True, renderer=render_polar_vortex_10hpa),
    MapSpec("z500_anom", frozenset({"z500_dam"}), frozenset({"z500_anom_dam", "z500_dam"}), renderer=render_z500_anom),
    MapSpec("t850_anom", frozenset({"t850_c"}), frozenset({"t850_anom_c", "t850_c"}), renderer=_r_t850_anom),
    MapSpec("t2m_anom", frozenset({"t2m_c"}), frozenset({"t2m_anom_c", "t2m_c"}), renderer=_r_t2m_anom),
)

AIFS_ENS_SPECS: tuple[MapSpec, ...] = (
    MapSpec("z500_mslp_mean", frozenset({"z500_dam", "mslp_hpa"}), frozenset({"z500_dam", "mslp_hpa"}), renderer=render_z500_mslp),
    MapSpec("t500_mean", frozenset({"t500_c", "z500_dam"}), frozenset({"t500_c", "z500_dam"}), renderer=render_t500),
    MapSpec("t850_mean", frozenset({"t850_c"}), frozenset({"t850_c"}), renderer=render_t850),
    MapSpec("t2m_mean", frozenset({"t2m_c"}), frozenset({"t2m_c"}), renderer=render_t2m),
    MapSpec("precip6h_mean", frozenset({"tp_cum_mean_mm", "mslp_hpa"}), frozenset({"apcp_mm", "mslp_hpa"}), min_fhr=6, renderer=render_precip6h),
    MapSpec("precip24h_mean", frozenset({"tp_cum_mean_mm"}), frozenset({"precip24h_mm"}), min_fhr=24, renderer=render_precip24h),
    MapSpec("accum_precip_mean", frozenset({"tp_cum_mean_mm"}), frozenset({"accum_precip_mm"}), min_fhr=6, renderer=render_accum_precip),
    MapSpec("snow6h_mean", frozenset({"sf_cum_mean_mm"}), frozenset({"snow6h_mm"}), min_fhr=6, renderer=render_snow6h),
    MapSpec("snow24h_mean", frozenset({"sf_cum_mean_mm"}), frozenset({"snow24h_mm"}), min_fhr=24, renderer=render_snow24h),
    MapSpec("accum_snow_mean", frozenset({"sf_cum_mean_mm"}), frozenset({"accum_snow_mm"}), min_fhr=6, renderer=render_accum_snow),
    MapSpec("z500_spread", frozenset({"z500_spr_dam", "z500_dam"}), frozenset({"z500_spr_dam", "z500_dam"}), renderer=render_z500_spread),
    MapSpec("t850_spread", frozenset({"t850_spr_c", "t850_c"}), frozenset({"t850_spr_c", "t850_c"}), renderer=render_t850_spread),
    MapSpec("mslp_spread", frozenset({"mslp_spr_hpa", "mslp_hpa"}), frozenset({"mslp_spr_hpa", "mslp_hpa"}), renderer=render_mslp_spread),
    MapSpec("precip24h_prob", frozenset({"prob_ge1_pct", "prob_ge10_pct", "prob_ge25_pct", "prob_ge50_pct", "mslp_hpa"}), frozenset({"prob_ge1_pct", "prob_ge10_pct", "prob_ge25_pct", "prob_ge50_pct", "mslp_hpa"}), min_fhr=24, step_div=12, kind="precip_prob", renderer=render_precip24h_prob),
    MapSpec("frost_prob", frozenset({"prob_frost_pct", "t2m_c"}), frozenset({"prob_frost_pct", "t2m_c"}), min_fhr=12, step_div=12, renderer=render_frost_prob),
    MapSpec("wind10m_prob", frozenset({"prob_w10_10_pct", "prob_w10_15_pct", "mslp_hpa"}), frozenset({"prob_w10_10_pct", "prob_w10_15_pct", "mslp_hpa"}), min_fhr=12, step_div=12, kind="wind_prob", renderer=render_wind10m_prob),
    MapSpec("z500_anom_mean", frozenset({"z500_dam"}), frozenset({"z500_anom_dam", "z500_dam"}), renderer=render_z500_anom),
    MapSpec("t850_anom_mean", frozenset({"t850_c"}), frozenset({"t850_anom_c", "t850_c"}), renderer=_r_t850_anom),
    MapSpec("t2m_anom_mean", frozenset({"t2m_c"}), frozenset({"t2m_anom_c", "t2m_c"}), renderer=_r_t2m_anom),
)

MODEL_SPECS: dict[str, tuple[MapSpec, ...]] = {
    "aigfs": AIGFS_SPECS,
    "hgefs": HGEFS_SPECS,
    "aifs-single": AIFS_SINGLE_SPECS,
    "aifs-ens": AIFS_ENS_SPECS,
}


def required_nh_keys_for_specs(
    specs: tuple[MapSpec, ...], fhr: int, allowed_slugs: set[str] | None = None,
) -> set[str]:
    """Return minimal NH array keys required at `fhr` given active `allowed_slugs`."""
    keys: set[str] = set()
    for sp in specs:
        if allowed_slugs is not None and sp.slug not in allowed_slugs:
            continue
        if fhr < sp.min_fhr or fhr % sp.step_div != 0:
            continue
        keys.update(sp.nh_keys)
    return keys


def required_proj_keys_for_view(
    specs: tuple[MapSpec, ...], fhr: int, is_polar: bool, allowed_slugs: set[str] | None = None,
) -> set[str]:
    """Return minimal projected grid keys for regional vs arctic_polar view."""
    keys: set[str] = set()
    for sp in specs:
        if sp.polar_only != is_polar:
            continue
        if allowed_slugs is not None and sp.slug not in allowed_slugs:
            continue
        if fhr < sp.min_fhr or fhr % sp.step_div != 0:
            continue
        keys.update(sp.proj_keys)
    return keys
