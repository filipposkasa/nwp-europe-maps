#!/usr/bin/env python3
"""
Automated 3-View 19-Map Europe Synoptic Gallery Generator — NOAA AIGFS & HGEFS
------------------------------------------------------------------------------
Sources (NOAA NCEP NOMADS, 0.25 deg, U.S. Public Domain, $0.00 cost):
  - NOAA AIGFS (Main Run, 9 maps): f000..f384 (16 days, 6-hourly)
  - NOAA HGEFS (62-member Ensemble Mean & Spread, 10 maps): f000..f240 (10 days, 6-hourly)

Produces 3 views (`europe_zoom`, `euro_atlantic`, `greece_zoom`) from a single NOMADS download per step.
"""

import argparse
import datetime as dt
import logging
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import requests
from requests.adapters import HTTPAdapter

from europe_maps import (
    AIGFS_SLUGS,
    AIGFS_SPECS,
    BaseEuropeProjector,
    HGEFS_SLUGS,
    HGEFS_SPECS,
    MODEL_MAX_FHR,
    MODEL_SPECS,
    MapTemplateCache,
    NH_N_ROWS,
    add_common_gallery_args,
    atomic_savez,
    build_projectors,
    clean_model_cache,
    coalesce_byte_ranges,
    decode_grib_to_nh,
    extract_range_slice,
    image_ext_for_format,
    merge_atomic_savez,
    normalize_view_arg,
    project_step_fields,
    prune_old_runs,
    required_nh_keys_for_specs,
    required_proj_keys_for_view,
    should_render,
    write_manifests,
)

logger = logging.getLogger("europe_maps.noaa")

AIGFS_BASE = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/aigfs/prod"
HGEFS_BASE = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/hgefs/prod"


@dataclass
class IdxRecord:
    rec_no: int
    start: int
    end: int | None
    var: str
    level: str
    fcst: str
    raw_line: str


def build_grib_url(model: str, ymd: str, cyc: str, kind: str, fhr: int) -> str:
    if model == "aigfs":
        return f"{AIGFS_BASE}/aigfs.{ymd}/{cyc}/model/atmos/grib2/aigfs.t{cyc}z.{kind}.f{fhr:03d}.grib2"
    if model == "hgefs":
        return f"{HGEFS_BASE}/hgefs.{ymd}/{cyc}/ensstat/products/atmos/grib2/hgefs.t{cyc}z.{kind}.f{fhr:03d}.grib2"
    raise ValueError(f"Unknown NOAA model: {model}")


def parse_idx(idx_text: str) -> list[IdxRecord]:
    parsed: list[tuple[int, int, str, str, str, str]] = []
    for line in idx_text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(":")
        if len(parts) < 6:
            continue
        parsed.append((int(parts[0]), int(parts[1]), parts[3], parts[4], parts[5], line))

    records: list[IdxRecord] = []
    for idx, (rec_no, start, var, level, fcst, raw_line) in enumerate(parsed):
        end = parsed[idx + 1][1] - 1 if idx + 1 < len(parsed) else None
        records.append(IdxRecord(rec_no=rec_no, start=start, end=end, var=var, level=level, fcst=fcst, raw_line=raw_line))
    return records


def select_record(records: list[IdxRecord], var: str, level: str, fcst_exact: str | None = None) -> IdxRecord:
    """Find first matching record (critical for AIGFS f006 APCP where records 5 & 6 share text)."""
    for rec in records:
        if rec.var == var and rec.level == level:
            if fcst_exact is None or rec.fcst == fcst_exact:
                return rec
    raise KeyError(f"Record not found in .idx: var={var}, level={level}, fcst={fcst_exact}")


def select_cumulative_apcp_record(records: list[IdxRecord], fhr: int) -> IdxRecord:
    """Select the `0 -> fhr` cumulative APCP record from AIGFS `.sfc.fNNN.grib2.idx`."""
    apcp_recs = [rec for rec in records if rec.var == "APCP" and rec.level == "surface"]
    if not apcp_recs:
        raise KeyError(f"No APCP:surface records found for f{fhr:03d}")
    if fhr == 6:
        return apcp_recs[1] if len(apcp_recs) >= 2 else apcp_recs[0]

    candidates = [f"0-{fhr} hour acc fcst"]
    if fhr % 24 == 0:
        candidates.append(f"0-{fhr // 24} day acc fcst")
    for cand in candidates:
        for rec in apcp_recs:
            if rec.fcst == cand:
                return rec
    if len(apcp_recs) >= 2 and apcp_recs[1].fcst.startswith("0-"):
        return apcp_recs[1]
    raise KeyError(f"Cumulative APCP record (0-{fhr}h) not found in .idx: {[r.fcst for r in apcp_recs]}")


def http_get_with_retry(
    session: requests.Session,
    url: str,
    headers: dict[str, str] | None = None,
    timeout: int = 45,
    max_retries: int = 4,
) -> requests.Response:
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = session.get(url, headers=headers, timeout=timeout)
            if resp.status_code in (200, 206):
                return resp
            if resp.status_code in (403, 404):
                raise FileNotFoundError(f"HTTP {resp.status_code} at {url}")
            last_exc = RuntimeError(f"HTTP {resp.status_code} at {url}")
        except FileNotFoundError:
            raise
        except Exception as exc:
            last_exc = exc
        if attempt < max_retries:
            sleep_s = min(30.0, 2.5 * (2**attempt))
            logger.warning("[retry %d/%d] %s -> %s; sleeping %.1fs", attempt + 1, max_retries, url, last_exc, sleep_s)
            time.sleep(sleep_s)
    assert last_exc is not None
    raise last_exc


def _fetch_selected_idx_targets(
    session: requests.Session,
    grib_url: str,
    targets: list[tuple[str, IdxRecord]],
    zero_fill_keys: set[str] | None = None,
) -> dict[str, np.ndarray]:
    if not targets:
        return {}
    zf = zero_fill_keys or set()
    groups = coalesce_byte_ranges(targets, lambda item: item[1].start, lambda item: item[1].end)

    results: dict[str, np.ndarray] = {}
    for group in groups:
        g_start = group[0][1].start
        g_end = group[-1][1].end
        range_hdr = f"bytes={g_start}-{g_end}" if g_end is not None else f"bytes={g_start}-"
        resp = http_get_with_retry(session, grib_url, headers={"Range": range_hdr}, timeout=60)
        buf = resp.content

        for out_key, rec in group:
            msg_bytes = extract_range_slice(
                resp.status_code, buf, g_start, g_end, rec.start, rec.end, verify_grib=True,
            )
            fill_val = 0.0 if out_key in zf else float("nan")
            results[out_key] = decode_grib_to_nh(msg_bytes, fill_value=fill_val)
        time.sleep(0.18)

    return results


def fetch_coalesced_records(
    session: requests.Session,
    grib_url: str,
    wanted_specs: list[tuple[str, str, str, str | None]],
    zero_fill_keys: set[str] | None = None,
) -> dict[str, np.ndarray]:
    """Download only requested GRIB2 records via .idx byte ranges (coalesced per contiguous run)."""
    if not wanted_specs:
        return {}
    idx_resp = http_get_with_retry(session, grib_url + ".idx", timeout=25)
    records = parse_idx(idx_resp.text)
    targets: list[tuple[str, IdxRecord]] = [
        (out_key, select_record(records, var, level, fcst_exact))
        for out_key, var, level, fcst_exact in wanted_specs
    ]
    return _fetch_selected_idx_targets(session, grib_url, targets, zero_fill_keys=zero_fill_keys)


def _required_noaa_keys(model: str, fhr: int, allowed_slugs: set[str] | None = None) -> set[str]:
    return required_nh_keys_for_specs(MODEL_SPECS[model], fhr, allowed_slugs)


def _fetch_aigfs_apcp_cum(
    session: requests.Session, ymd: str, cyc: str, step: int, cache_dir: Path, cache_only: bool = False,
) -> np.ndarray:
    if step <= 0:
        return np.zeros((NH_N_ROWS, 1440), dtype=np.float32)

    full_cache = cache_dir / f"nh_aigfs_{ymd}_{cyc}z_f{step:03d}.npz"
    if full_cache.exists():
        with np.load(full_cache, allow_pickle=False) as loaded:
            if "apcp_cum_mm" in loaded.files:
                return loaded["apcp_cum_mm"]

    apcp_cache = cache_dir / f"nh_aigfs_apcp_{ymd}_{cyc}z_f{step:03d}.npz"
    if apcp_cache.exists():
        with np.load(apcp_cache, allow_pickle=False) as loaded:
            return loaded["apcp_cum_mm"]

    if cache_only:
        raise FileNotFoundError(f"Missing local AIGFS cumulative APCP cache in --cache-only mode: {apcp_cache}")

    grib_url = build_grib_url("aigfs", ymd, cyc, "sfc", step)
    idx_resp = http_get_with_retry(session, grib_url + ".idx", timeout=25)
    recs = parse_idx(idx_resp.text)
    rec = select_cumulative_apcp_record(recs, step)
    raw = _fetch_selected_idx_targets(session, grib_url, [("apcp_cum", rec)], zero_fill_keys={"apcp_cum"})
    cum_mm = np.clip(raw["apcp_cum"], 0.0, None).astype(np.float32)
    atomic_savez(apcp_cache, compressed=False, apcp_cum_mm=cum_mm)
    return cum_mm


def _fetch_hgefs_apcp_6h(
    session: requests.Session, ymd: str, cyc: str, step: int, cache_dir: Path, cache_only: bool = False,
) -> np.ndarray:
    if step <= 0:
        return np.zeros((NH_N_ROWS, 1440), dtype=np.float32)

    full_cache = cache_dir / f"nh_hgefs_{ymd}_{cyc}z_f{step:03d}.npz"
    if full_cache.exists():
        with np.load(full_cache, allow_pickle=False) as loaded:
            if "apcp_mm" in loaded.files:
                return loaded["apcp_mm"]

    apcp_cache = cache_dir / f"nh_hgefs_apcp6h_{ymd}_{cyc}z_f{step:03d}.npz"
    if apcp_cache.exists():
        with np.load(apcp_cache, allow_pickle=False) as loaded:
            return loaded["apcp_mm"]

    if cache_only:
        raise FileNotFoundError(f"Missing local HGEFS 6h APCP cache in --cache-only mode: {apcp_cache}")

    grib_url = build_grib_url("hgefs", ymd, cyc, "sfc.avg", step)
    raw = fetch_coalesced_records(
        session, grib_url,
        [("apcp", "APCP", "surface", f"{step - 6}-{step} hour acc fcst")],
        zero_fill_keys={"apcp"},
    )
    apcp_mm = np.clip(raw["apcp"], 0.0, None).astype(np.float32)
    atomic_savez(apcp_cache, compressed=False, apcp_mm=apcp_mm)
    return apcp_mm


def fetch_raw_nh_fields(
    session: requests.Session,
    model: str,
    ymd: str,
    cyc: str,
    fhr: int,
    cache_dir: Path,
    cache_only: bool = False,
    allowed_slugs: set[str] | None = None,
) -> dict[str, np.ndarray]:
    """Download once (selectively missing keys) and cache NH grids shared by all views."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"nh_{model}_{ymd}_{cyc}z_f{fhr:03d}.npz"
    needed = _required_noaa_keys(model, fhr, allowed_slugs)

    existing: dict[str, np.ndarray] = {}
    if cache_file.exists():
        with np.load(cache_file, allow_pickle=False) as loaded:
            existing = {k: loaded[k] for k in loaded.files}

    missing = needed - set(existing.keys())
    if missing:
        if cache_only:
            raise FileNotFoundError(f"Missing local cache/keys {sorted(missing)} in --cache-only mode: {cache_file}")

        fcst_apcp = f"{fhr - 6}-{fhr} hour acc fcst" if fhr >= 6 else None
        new_fields: dict[str, np.ndarray] = {}

        if model == "aigfs":
            sfc_url = build_grib_url("aigfs", ymd, cyc, "sfc", fhr)
            need_sfc = bool(missing & {"u10", "v10", "t2m_c", "mslp_hpa", "apcp_mm", "apcp_cum_mm"})
            if need_sfc:
                sfc_recs = parse_idx(http_get_with_retry(session, sfc_url + ".idx", timeout=25).text)
                sfc_targets: list[tuple[str, IdxRecord]] = []
                if {"u10", "v10"} & missing:
                    sfc_targets.append(("u10", select_record(sfc_recs, "UGRD", "10 m above ground", None)))
                    sfc_targets.append(("v10", select_record(sfc_recs, "VGRD", "10 m above ground", None)))
                if "t2m_c" in missing:
                    sfc_targets.append(("t2m", select_record(sfc_recs, "TMP", "2 m above ground", None)))
                if "mslp_hpa" in missing:
                    sfc_targets.append(("prmsl", select_record(sfc_recs, "PRMSL", "mean sea level", None)))
                if fhr >= 6 and "apcp_mm" in missing:
                    sfc_targets.append(("apcp", select_record(sfc_recs, "APCP", "surface", fcst_apcp)))
                if fhr >= 6 and "apcp_cum_mm" in missing:
                    sfc_targets.append(("apcp_cum", select_cumulative_apcp_record(sfc_recs, fhr)))
                raw_sfc = _fetch_selected_idx_targets(session, sfc_url, sfc_targets, zero_fill_keys={"apcp", "apcp_cum"})
                if "prmsl" in raw_sfc:
                    new_fields["mslp_hpa"] = (raw_sfc["prmsl"] / 100.0).astype(np.float32)
                if "t2m" in raw_sfc:
                    new_fields["t2m_c"] = (raw_sfc["t2m"] - 273.15).astype(np.float32)
                if "u10" in raw_sfc:
                    new_fields["u10"] = raw_sfc["u10"]
                    new_fields["v10"] = raw_sfc["v10"]
                if "apcp" in raw_sfc:
                    new_fields["apcp_mm"] = np.clip(raw_sfc["apcp"], 0.0, None).astype(np.float32)
                if "apcp_cum" in raw_sfc:
                    new_fields["apcp_cum_mm"] = np.clip(raw_sfc["apcp_cum"], 0.0, None).astype(np.float32)

            pres_specs: list[tuple[str, str, str, str | None]] = []
            if "z500_dam" in missing:
                pres_specs.append(("z500", "HGT", "500 mb", None))
            if "t500_c" in missing:
                pres_specs.append(("t500", "TMP", "500 mb", None))
            if "t850_c" in missing:
                pres_specs.append(("t850", "TMP", "850 mb", None))
            if {"u300", "v300"} & missing:
                pres_specs.append(("u300", "UGRD", "300 mb", None))
                pres_specs.append(("v300", "VGRD", "300 mb", None))
            if pres_specs:
                raw_pres = fetch_coalesced_records(session, build_grib_url("aigfs", ymd, cyc, "pres", fhr), pres_specs)
                if "z500" in raw_pres:
                    new_fields["z500_dam"] = (raw_pres["z500"] / 10.0).astype(np.float32)
                if "t500" in raw_pres:
                    new_fields["t500_c"] = (raw_pres["t500"] - 273.15).astype(np.float32)
                if "t850" in raw_pres:
                    new_fields["t850_c"] = (raw_pres["t850"] - 273.15).astype(np.float32)
                if "u300" in raw_pres:
                    new_fields["u300"] = raw_pres["u300"]
                    new_fields["v300"] = raw_pres["v300"]

        elif model == "hgefs":
            sfc_avg_specs: list[tuple[str, str, str, str | None]] = []
            if "mslp_hpa" in missing:
                sfc_avg_specs.append(("prmsl", "PRMSL", "mean sea level", None))
            if "t2m_c" in missing:
                sfc_avg_specs.append(("t2m", "TMP", "2 m above ground", None))
            if fhr >= 6 and "apcp_mm" in missing:
                sfc_avg_specs.append(("apcp", "APCP", "surface", fcst_apcp))

            sfc_spr_specs = [("prmsl_spr", "PRMSL", "mean sea level", None)] if "mslp_spr_hpa" in missing else []
            pres_avg_specs: list[tuple[str, str, str, str | None]] = []
            if "z500_dam" in missing:
                pres_avg_specs.append(("z500", "HGT", "500 mb", None))
            if "t500_c" in missing:
                pres_avg_specs.append(("t500", "TMP", "500 mb", None))
            if "t850_c" in missing:
                pres_avg_specs.append(("t850", "TMP", "850 mb", None))

            pres_spr_specs: list[tuple[str, str, str, str | None]] = []
            if "z500_spr_dam" in missing:
                pres_spr_specs.append(("z500_spr", "HGT", "500 mb", None))
            if "t850_spr_c" in missing:
                pres_spr_specs.append(("t850_spr", "TMP", "850 mb", None))

            if sfc_avg_specs:
                raw_sfc = fetch_coalesced_records(
                    session, build_grib_url("hgefs", ymd, cyc, "sfc.avg", fhr), sfc_avg_specs, zero_fill_keys={"apcp"},
                )
                if "prmsl" in raw_sfc:
                    new_fields["mslp_hpa"] = (raw_sfc["prmsl"] / 100.0).astype(np.float32)
                if "t2m" in raw_sfc:
                    new_fields["t2m_c"] = (raw_sfc["t2m"] - 273.15).astype(np.float32)
                if "apcp" in raw_sfc:
                    new_fields["apcp_mm"] = np.clip(raw_sfc["apcp"], 0.0, None).astype(np.float32)

            if sfc_spr_specs:
                raw_sspr = fetch_coalesced_records(session, build_grib_url("hgefs", ymd, cyc, "sfc.spr", fhr), sfc_spr_specs)
                new_fields["mslp_spr_hpa"] = np.clip(raw_sspr["prmsl_spr"] / 100.0, 0.0, None).astype(np.float32)

            if pres_avg_specs:
                raw_pavg = fetch_coalesced_records(session, build_grib_url("hgefs", ymd, cyc, "pres.avg", fhr), pres_avg_specs)
                if "z500" in raw_pavg:
                    new_fields["z500_dam"] = (raw_pavg["z500"] / 10.0).astype(np.float32)
                if "t500" in raw_pavg:
                    new_fields["t500_c"] = (raw_pavg["t500"] - 273.15).astype(np.float32)
                if "t850" in raw_pavg:
                    new_fields["t850_c"] = (raw_pavg["t850"] - 273.15).astype(np.float32)

            if pres_spr_specs:
                raw_pspr = fetch_coalesced_records(session, build_grib_url("hgefs", ymd, cyc, "pres.spr", fhr), pres_spr_specs)
                if "z500_spr" in raw_pspr:
                    new_fields["z500_spr_dam"] = np.clip(raw_pspr["z500_spr"] / 10.0, 0.0, None).astype(np.float32)
                if "t850_spr" in raw_pspr:
                    # HGEFS TMP spread is already delta °C (std dev in K == delta °C) — NEVER subtract 273.15
                    new_fields["t850_spr_c"] = np.clip(raw_pspr["t850_spr"], 0.0, None).astype(np.float32)
        else:
            raise ValueError(f"Unsupported NOAA model: {model}")

        nh_fields = merge_atomic_savez(cache_file, new_fields, compressed=False)
    else:
        nh_fields = existing

    if model == "aigfs" and fhr >= 6 and "apcp_cum_mm" in nh_fields:
        nh_fields["accum_precip_mm"] = nh_fields["apcp_cum_mm"]
        if fhr == 24 and (allowed_slugs is None or "precip24h" in allowed_slugs):
            nh_fields["precip24h_mm"] = nh_fields["apcp_cum_mm"]
        elif fhr > 24 and (allowed_slugs is None or "precip24h" in allowed_slugs):
            prev_cum = _fetch_aigfs_apcp_cum(session, ymd, cyc, fhr - 24, cache_dir, cache_only=cache_only)
            nh_fields["precip24h_mm"] = np.clip(nh_fields["apcp_cum_mm"] - prev_cum, 0.0, None).astype(np.float32)

    return nh_fields


def is_run_ready(session: requests.Session, model: str, ymd: str, cyc: str, max_fhr: int) -> bool:
    kind = "sfc" if model == "aigfs" else "pres.spr"
    idx_url = build_grib_url(model, ymd, cyc, kind, max_fhr) + ".idx"
    try:
        resp = session.get(idx_url, timeout=15)
        return resp.status_code == 200 and len(resp.text) > 50
    except Exception:
        return False


def resolve_cycle(
    session: requests.Session,
    model: str,
    date_arg: str | None,
    cycle_arg: str | None,
    max_fhr: int,
    auto_target: bool,
) -> tuple[str, str]:
    now_utc = dt.datetime.now(dt.timezone.utc)
    if date_arg and cycle_arg:
        cyc_norm = f"{int(cycle_arg):02d}"
        if cyc_norm not in ("00", "06", "12", "18"):
            raise ValueError(f"Unsupported cycle {cycle_arg!r}; expected 00, 06, 12, or 18.")
        return date_arg, cyc_norm

    if auto_target:
        offset_h = 4.25 if model == "aigfs" else 6.5
        cand_dt = now_utc - dt.timedelta(hours=offset_h)
        cyc_hr = (cand_dt.hour // 6) * 6
        target_dt = cand_dt.replace(hour=cyc_hr, minute=0, second=0, microsecond=0)
        return target_dt.strftime("%Y%m%d"), f"{target_dt.hour:02d}"

    base_hr = (now_utc.hour // 6) * 6
    anchor = now_utc.replace(hour=base_hr, minute=0, second=0, microsecond=0)
    for step_back in range(0, 9):
        cand = anchor - dt.timedelta(hours=6 * step_back)
        ymd = cand.strftime("%Y%m%d")
        cyc = f"{cand.hour:02d}"
        if is_run_ready(session, model, ymd, cyc, max_fhr):
            return ymd, cyc
    raise RuntimeError(f"Could not find an available {model.upper()} cycle up to f{max_fhr:03d} in the last 48h")


def wait_for_cycle(
    session: requests.Session,
    model: str,
    ymd: str,
    cyc: str,
    max_fhr: int,
    poll_seconds: int,
    timeout_minutes: int,
) -> None:
    deadline = time.time() + timeout_minutes * 60.0
    while True:
        if is_run_ready(session, model, ymd, cyc, max_fhr):
            logger.info("[%s] Run %s %sZ (up to f%03d) is READY on NOMADS.", model.upper(), ymd, cyc, max_fhr)
            return
        remaining = deadline - time.time()
        if remaining <= 0:
            raise TimeoutError(f"Timed out waiting for {model.upper()} {ymd} {cyc}Z (f{max_fhr:03d})")
        sleep_s = min(float(poll_seconds), remaining)
        logger.info("[%s] %s %sZ not yet complete on NOMADS; polling again in %.0fs...", model.upper(), ymd, cyc, sleep_s)
        time.sleep(sleep_s)


# ---------------------------------------------------------------------------
# Step Rendering & Multiprocessing Worker Pool
# ---------------------------------------------------------------------------
_WORKER_STATE: dict[str, Any] = {}


def _init_render_worker(view_arg: str, include_prefectures: bool) -> None:
    _WORKER_STATE["projectors"] = build_projectors(view_arg, include_prefectures=include_prefectures)
    _WORKER_STATE["logos"] = MapTemplateCache()


def _render_view_step(
    proj: BaseEuropeProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    model: str,
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    view_model_dir: Path,
    img_format: str,
    allowed_slugs: set[str] | None,
    skip_existing: bool,
) -> tuple[list[str], int]:
    ext = image_ext_for_format(img_format)
    fname = f"f{fhr:03d}{ext}"
    present_slugs: list[str] = []
    rendered_new = 0

    for spec in MODEL_SPECS[model]:
        if fhr < spec.min_fhr or fhr % spec.step_div != 0:
            continue
        if allowed_slugs is not None and spec.slug not in allowed_slugs:
            continue
        if not spec.proj_keys.issubset(fields.keys()):
            continue
        out_path = view_model_dir / spec.slug / fname
        if should_render(spec.slug, out_path, allowed_slugs, skip_existing):
            spec.renderer(proj, logos, fields, model, init_dt, valid_dt, fhr, out_path, img_format=img_format)
            rendered_new += 1
        if out_path.exists():
            present_slugs.append(spec.slug)

    return present_slugs, rendered_new


def _load_step_nh_for_render(
    cache_file: Path,
    model: str,
    ymd: str,
    cyc: str,
    fhr: int,
    cache_dir: Path,
    acc_path: Path | None,
) -> dict[str, np.ndarray]:
    if not cache_file.exists():
        return {}
    with np.load(cache_file, allow_pickle=False) as loaded:
        nh_fields = {k: loaded[k] for k in loaded.files}

    if model == "aigfs" and fhr >= 6 and "apcp_cum_mm" in nh_fields:
        nh_fields["accum_precip_mm"] = nh_fields["apcp_cum_mm"]
        if fhr == 24:
            nh_fields["precip24h_mm"] = nh_fields["apcp_cum_mm"]
        elif fhr > 24:
            prev_path = cache_dir / f"nh_aigfs_{ymd}_{cyc}z_f{fhr - 24:03d}.npz"
            prev_cum = None
            if prev_path.exists():
                with np.load(prev_path, allow_pickle=False) as pl:
                    prev_cum = pl["apcp_cum_mm"] if "apcp_cum_mm" in pl.files else None
            if prev_cum is None:
                ap_p = cache_dir / f"nh_aigfs_apcp_{ymd}_{cyc}z_f{fhr - 24:03d}.npz"
                if ap_p.exists():
                    with np.load(ap_p, allow_pickle=False) as al:
                        prev_cum = al["apcp_cum_mm"]
            if prev_cum is not None:
                nh_fields["precip24h_mm"] = np.clip(nh_fields["apcp_cum_mm"] - prev_cum, 0.0, None).astype(np.float32)

    if model == "hgefs" and acc_path is not None and acc_path.exists():
        with np.load(acc_path, allow_pickle=False) as al:
            for k in al.files:
                nh_fields[k] = al[k]

    return nh_fields


def _render_step_from_cache(
    projectors: dict[str, BaseEuropeProjector],
    logos: MapTemplateCache,
    cache_file: Path,
    acc_path: Path | None,
    model: str,
    ymd: str,
    cyc: str,
    init_dt: dt.datetime,
    fhr: int,
    cache_dir: Path,
    run_dir: Path,
    img_format: str,
    allowed_slugs: set[str] | None,
    skip_existing: bool,
) -> tuple[int, dict[str, list[str]], int]:
    nh_fields = _load_step_nh_for_render(cache_file, model, ymd, cyc, fhr, cache_dir, acc_path)
    proj_keys = required_proj_keys_for_view(MODEL_SPECS[model], fhr, is_polar=False, allowed_slugs=allowed_slugs)
    valid_dt = init_dt + dt.timedelta(hours=fhr)
    per_view: dict[str, list[str]] = {}
    new_cnt = 0
    for vname, proj in projectors.items():
        proj_fields = project_step_fields(proj, nh_fields, keys=proj_keys)
        present_slugs, rendered_new = _render_view_step(
            proj, logos, proj_fields, model, init_dt, valid_dt, fhr,
            run_dir / vname / model, img_format, allowed_slugs, skip_existing,
        )
        per_view[vname] = present_slugs
        new_cnt += rendered_new
    return fhr, per_view, new_cnt


def _worker_render_step(args_tuple: tuple[Any, ...]) -> tuple[int, dict[str, list[str]], int]:
    cache_file, acc_path, model, ymd, cyc, init_dt, fhr, cache_dir, run_dir, img_format, allowed_slugs, skip_existing = args_tuple
    return _render_step_from_cache(
        _WORKER_STATE["projectors"],
        _WORKER_STATE["logos"],
        cache_file, acc_path, model, ymd, cyc, init_dt, fhr, cache_dir, run_dir, img_format, allowed_slugs, skip_existing,
    )


def _has_complete_local_caches(
    cache_dir: Path,
    model: str,
    ymd: str,
    cyc: str,
    fhrs: list[int],
    allowed_slugs: set[str] | None = None,
) -> bool:
    if not cache_dir.is_dir():
        return False
    for fhr in fhrs:
        req = _required_noaa_keys(model, fhr, allowed_slugs)
        if req:
            p = cache_dir / f"nh_{model}_{ymd}_{cyc}z_f{fhr:03d}.npz"
            if not p.exists():
                return False
            with np.load(p, allow_pickle=False) as ld:
                if not req.issubset(ld.files):
                    return False
        if model == "aigfs" and fhr > 24 and (allowed_slugs is None or "precip24h" in allowed_slugs):
            prev = fhr - 24
            p_prev = cache_dir / f"nh_aigfs_{ymd}_{cyc}z_f{prev:03d}.npz"
            ap_prev = cache_dir / f"nh_aigfs_apcp_{ymd}_{cyc}z_f{prev:03d}.npz"
            ok_prev = False
            if p_prev.exists():
                with np.load(p_prev, allow_pickle=False) as ld:
                    ok_prev = "apcp_cum_mm" in ld.files
            if not ok_prev and not ap_prev.exists():
                return False
    need_hgefs_acc = model == "hgefs" and (
        allowed_slugs is None or bool({"precip24h_mean", "accum_precip_mean"} & allowed_slugs)
    )
    if need_hgefs_acc:
        need_fhrs = [f for f in fhrs if f >= 6]
        if need_fhrs:
            all_acc_ok = True
            for f in need_fhrs:
                ap = cache_dir / f"nh_hgefs_acc_{ymd}_{cyc}z_f{f:03d}.npz"
                if not ap.exists():
                    all_acc_ok = False
                    break
                with np.load(ap, allow_pickle=False) as ld:
                    if "accum_precip_mm" not in ld.files or (f >= 24 and "precip24h_mm" not in ld.files):
                        all_acc_ok = False
                        break
            if not all_acc_ok:
                for step in range(6, max(need_fhrs) + 1, 6):
                    p_full = cache_dir / f"nh_hgefs_{ymd}_{cyc}z_f{step:03d}.npz"
                    p_ap6 = cache_dir / f"nh_hgefs_apcp6h_{ymd}_{cyc}z_f{step:03d}.npz"
                    has_ap = p_ap6.exists()
                    if not has_ap and p_full.exists():
                        with np.load(p_full, allow_pickle=False) as ld:
                            has_ap = "apcp_mm" in ld.files
                    if not has_ap:
                        return False
    return True


def process_model(
    session: requests.Session,
    projectors: dict[str, BaseEuropeProjector] | None,
    logos: MapTemplateCache | None,
    model: str,
    ymd: str,
    cyc: str,
    fhrs: list[int],
    out_root: Path,
    view_arg: str = "all",
    include_prefectures: bool = True,
    workers: int = 1,
    img_format: str = "png8",
    only_slugs: list[str] | None = None,
    skip_existing: bool = False,
    cache_only: bool = False,
) -> dict[str, Any]:
    init_dt = dt.datetime.strptime(f"{ymd}{cyc}", "%Y%m%d%H").replace(tzinfo=dt.timezone.utc)
    run_tag = f"{ymd}_{cyc}z"
    run_dir = out_root / run_tag
    cache_dir = out_root / "cache" / run_tag
    ext = image_ext_for_format(img_format)

    base_slugs = AIGFS_SLUGS if model == "aigfs" else HGEFS_SLUGS
    allowed_slugs = set(only_slugs) if only_slugs is not None else None
    active_slugs = [s for s in base_slugs if allowed_slugs is None or s in allowed_slugs]

    if projectors is not None:
        view_names = list(projectors.keys())
    else:
        nv = normalize_view_arg(view_arg)
        view_names = ["europe_zoom", "euro_atlantic", "greece_zoom"] if nv == "all" else [nv]

    views_manifest: dict[str, dict[str, list[dict[str, Any]]]] = {
        vname: {slug: [] for slug in active_slugs} for vname in view_names
    }

    logger.info(
        "=== Processing NOAA %s run %s (%d steps, views=%s, workers=%d, format=%s) ===",
        model.upper(), run_tag, len(fhrs), view_names, workers, img_format,
    )

    need_hgefs_acc = model == "hgefs" and (
        allowed_slugs is None or bool({"precip24h_mean", "accum_precip_mean"} & allowed_slugs)
    )
    all_hgefs_acc_cached = False
    if need_hgefs_acc:
        need_acc_fhrs = [f for f in fhrs if f >= 6]
        all_hgefs_acc_cached = bool(need_acc_fhrs)
        for f in need_acc_fhrs:
            ap = cache_dir / f"nh_hgefs_acc_{ymd}_{cyc}z_f{f:03d}.npz"
            if not ap.exists():
                all_hgefs_acc_cached = False
                break
            with np.load(ap, allow_pickle=False) as ld:
                if "accum_precip_mm" not in ld.files or (f >= 24 and "precip24h_mm" not in ld.files):
                    all_hgefs_acc_cached = False
                    break

    hgefs_cum_sum = np.zeros((NH_N_ROWS, 1440), dtype=np.float64)
    hgefs_win6_ring: dict[int, np.ndarray] = {}
    hgefs_acc_step = 0

    def _ensure_hgefs_acc_step(fhr_val: int, nh_step: dict[str, np.ndarray]) -> Path | None:
        nonlocal hgefs_acc_step
        if not need_hgefs_acc or fhr_val < 6:
            return None
        acc_p = cache_dir / f"nh_hgefs_acc_{ymd}_{cyc}z_f{fhr_val:03d}.npz"
        if all_hgefs_acc_cached and acc_p.exists():
            return acc_p
        while hgefs_acc_step < fhr_val:
            nxt = hgefs_acc_step + 6
            if nxt == fhr_val and "apcp_mm" in nh_step:
                ap6 = nh_step["apcp_mm"]
            else:
                ap6 = _fetch_hgefs_apcp_6h(session, ymd, cyc, nxt, cache_dir, cache_only=cache_only)
            hgefs_cum_sum[...] += ap6
            hgefs_win6_ring[nxt] = ap6
            hgefs_win6_ring.pop(nxt - 24, None)
            hgefs_acc_step = nxt
        if not acc_p.exists():
            payload: dict[str, np.ndarray] = {"accum_precip_mm": np.clip(hgefs_cum_sum, 0.0, None).astype(np.float32)}
            if fhr_val >= 24:
                p24 = sum((hgefs_win6_ring[s] for s in (fhr_val - 18, fhr_val - 12, fhr_val - 6, fhr_val)), np.zeros((NH_N_ROWS, 1440), dtype=np.float32))
                payload["precip24h_mm"] = np.clip(p24, 0.0, None).astype(np.float32)
            atomic_savez(acc_p, compressed=False, **payload)
        return acc_p

    def _record_step(fhr_val: int, per_view: dict[str, list[str]], new_cnt: int, idx_num: int) -> None:
        valid_dt = init_dt + dt.timedelta(hours=fhr_val)
        fname = f"f{fhr_val:03d}{ext}"
        for vname, slugs_present in per_view.items():
            for slug in slugs_present:
                views_manifest[vname][slug].append({
                    "fhr": fhr_val,
                    "valid_utc": valid_dt.strftime("%Y-%m-%dT%H:%MZ"),
                    "path": f"{run_tag}/{vname}/{model}/{slug}/{fname}",
                })
        total_present = sum(len(s) for s in per_view.values())
        logger.info(
            "  [%d/%d] %s f%03d (%s) -> %d maps (%d rendered)",
            idx_num, len(fhrs), model.upper(), fhr_val, valid_dt.strftime("%Y-%m-%d %HZ"), total_present, new_cnt,
        )

    sorted_fhrs = sorted(fhrs)
    if workers <= 1 or len(sorted_fhrs) <= 1:
        if projectors is None:
            projectors = build_projectors(view_arg, include_prefectures=include_prefectures)
        if logos is None:
            logos = MapTemplateCache()
        for idx, fhr in enumerate(sorted_fhrs, start=1):
            nh_step = fetch_raw_nh_fields(
                session, model, ymd, cyc, fhr, cache_dir, cache_only=cache_only, allowed_slugs=allowed_slugs,
            )
            acc_p = _ensure_hgefs_acc_step(fhr, nh_step)
            cache_file = cache_dir / f"nh_{model}_{ymd}_{cyc}z_f{fhr:03d}.npz"
            fhr_val, per_view, new_cnt = _render_step_from_cache(
                projectors, logos, cache_file, acc_p, model, ymd, cyc, init_dt, fhr, cache_dir, run_dir,
                img_format, allowed_slugs, skip_existing,
            )
            _record_step(fhr_val, per_view, new_cnt, idx)
    else:
        ctx = mp.get_context("spawn")
        completed_count = 0
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=ctx,
            initializer=_init_render_worker,
            initargs=(view_arg, include_prefectures),
        ) as pool:
            pending: list[Any] = []
            for fhr in sorted_fhrs:
                nh_step = fetch_raw_nh_fields(
                    session, model, ymd, cyc, fhr, cache_dir, cache_only=cache_only, allowed_slugs=allowed_slugs,
                )
                acc_p = _ensure_hgefs_acc_step(fhr, nh_step)
                cache_file = cache_dir / f"nh_{model}_{ymd}_{cyc}z_f{fhr:03d}.npz"
                job = (
                    cache_file, acc_p, model, ymd, cyc, init_dt, fhr,
                    cache_dir, run_dir, img_format, allowed_slugs, skip_existing,
                )
                pending.append(pool.submit(_worker_render_step, job))

            for fut in as_completed(pending):
                completed_count += 1
                fhr_val, per_view, new_cnt = fut.result()
                _record_step(fhr_val, per_view, new_cnt, completed_count)

        for vname in views_manifest:
            for slug in views_manifest[vname]:
                views_manifest[vname][slug].sort(key=lambda item: item["fhr"])

    return {
        "model": model,
        "run_tag": run_tag,
        "init_utc": init_dt.strftime("%Y-%m-%dT%H:%MZ"),
        "max_fhr": max(fhrs) if fhrs else 0,
        "views": views_manifest,
    }


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="Generate 3-View 19-Map NOAA gallery (AIGFS up to 384h & HGEFS up to 240h)."
    )
    parser.add_argument("--model", choices=["aigfs", "hgefs", "both"], default="both")
    add_common_gallery_args(
        parser,
        default_max_fhr_help="Max forecast hour (default: native full horizon — AIGFS 384h, HGEFS 240h)",
        view_choices=["all", "both", "europe_zoom", "euro_atlantic", "greece_zoom", "europe", "greece"],
    )
    args = parser.parse_args()

    if args.cache_only and not (args.date and args.cycle):
        raise ValueError("--cache-only requires explicit --date YYYYMMDD and --cycle 00|06|12|18.")

    only_slugs: list[str] | None = None
    allowed_set: set[str] | None = None
    valid_all_slugs = set(AIGFS_SLUGS) | set(HGEFS_SLUGS)
    if args.only_slugs:
        raw_slugs = [s.strip() for s in args.only_slugs.split(",") if s.strip()]
        invalid = [s for s in raw_slugs if s not in valid_all_slugs]
        if invalid:
            raise ValueError(f"Unknown --only-slugs values: {invalid}. Valid slugs: {sorted(valid_all_slugs)}")
        only_slugs = raw_slugs
        allowed_set = set(only_slugs)

    models = ["aigfs", "hgefs"] if args.model == "both" else [args.model]
    workers = max(1, int(args.workers))
    include_prefectures = not args.no_prefectures

    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=12, pool_maxsize=12)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "Europe-NWP-Gallery/1.0"})

    projectors: dict[str, BaseEuropeProjector] | None = None
    logos: MapTemplateCache | None = None
    if workers <= 1:
        logger.info("Initializing projectors (%s) & Natural Earth 50m/10m assets...", args.view)
        projectors = build_projectors(args.view, include_prefectures=include_prefectures)
        logos = MapTemplateCache()
    else:
        logger.info("Using %d spawn workers for projectors (%s)...", workers, args.view)

    processed_pairs: list[tuple[str, str]] = []
    for m in models:
        native_max = MODEL_MAX_FHR[m]
        model_max_fhr = native_max if args.max_fhr is None else min(args.max_fhr, native_max)
        if args.only_fhrs:
            fhrs = sorted({int(x.strip()) for x in args.only_fhrs.split(",") if x.strip()})
            fhrs = [f for f in fhrs if 0 <= f <= model_max_fhr]
        else:
            fhrs = list(range(0, model_max_fhr + 1, args.step_fhr))
        if not fhrs:
            raise ValueError(f"No forecast hours matched for {m} up to {model_max_fhr}h.")

        check_max_fhr = max(fhrs)
        ymd, cyc = resolve_cycle(
            session, m, args.date, args.cycle, check_max_fhr,
            auto_target=args.auto_target_cycle,
        )
        run_tag = f"{ymd}_{cyc}z"
        cache_dir = args.out_root / "cache" / run_tag
        explicit_run = bool(args.date and args.cycle)

        if args.cache_only:
            logger.info("[%s] --cache-only mode for %s (skipping NOMADS readiness check).", m.upper(), run_tag)
        elif explicit_run and _has_complete_local_caches(cache_dir, m, ymd, cyc, fhrs, allowed_slugs=allowed_set):
            logger.info("[%s] Using complete local cache for %s (skipping NOMADS readiness check).", m.upper(), run_tag)
        elif args.wait:
            wait_for_cycle(session, m, ymd, cyc, check_max_fhr, args.poll_seconds, args.wait_timeout_minutes)
        elif not is_run_ready(session, m, ymd, cyc, check_max_fhr):
            raise FileNotFoundError(
                f"{m.upper()} run {ymd} {cyc}Z (f{check_max_fhr:03d}) is not ready on NOMADS yet; pass --wait to poll."
            )

        payload = process_model(
            session, projectors, logos, m, ymd, cyc, fhrs, args.out_root,
            view_arg=args.view,
            include_prefectures=include_prefectures,
            workers=workers,
            img_format=args.format,
            only_slugs=only_slugs,
            skip_existing=args.skip_existing,
            cache_only=args.cache_only,
        )
        write_manifests(
            args.out_root, run_tag, payload,
            update_latest=not args.no_update_latest,
            force_latest=args.force_latest,
        )
        processed_pairs.append((run_tag, m))

    if args.clean_cache:
        for rt, m in processed_pairs:
            removed = clean_model_cache(args.out_root, rt, m)
            logger.info("Cleaned %d %s cache files in cache/%s.", removed, m, rt)

    if args.keep_runs is not None:
        prune_old_runs(args.out_root, args.keep_runs)


if __name__ == "__main__":
    main()
