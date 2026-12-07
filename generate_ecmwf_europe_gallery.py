#!/usr/bin/env python3
"""
Automated Europe & Arctic Polar Synoptic Gallery Generator — ECMWF AIFS Single v2 & AIFS-ENS v2
-------------------------------------------------------------------------------------------------
Sources (ECMWF Open Data via GCS / data.ecmwf.int / AWS S3 byte-range mirrors, CC BY 4.0, $0.00 cost):
  - ECMWF AIFS Single v2 (Main Run, 16 maps): 0h..360h (15 days, 0.25 deg, 6-hourly)
  - ECMWF AIFS-ENS v2 (51-member Ensemble, 19 maps): 0h..360h (15 days, 0.25 deg, 6-hourly / 12-hourly probs)
      * `-ep.grib2` stream (240h + 360h: Mean, Spread, Anomalies, Frost/Wind/24h Precip Probabilities)
      * `-cf/-pf` streaming byte-range `tp` & `sf` across 51 members for 6h / 24h / Total Rain & Snowfall SWE

Produces 3 regional views (`europe_zoom`, `euro_atlantic`, `greece_zoom`) plus the dedicated
circular `arctic_polar` (20N-90N) disc for `polar_vortex_10hpa`.
"""

import argparse
import datetime as dt
import json
import logging
import multiprocessing as mp
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import requests
from requests.adapters import HTTPAdapter

from europe_maps import (
    AIFS_ENS_ALL_SLUGS,
    AIFS_ENS_EP_SLUGS,
    AIFS_ENS_PRECIP_TP_SLUGS,
    AIFS_ENS_SNOW_SF_SLUGS,
    AIFS_ENS_SPECS,
    AIFS_ENS_TP_SLUGS,
    AIFS_SINGLE_SLUGS,
    AIFS_SINGLE_SPECS,
    ArcticPolarProjector,
    BaseEuropeProjector,
    MODEL_MAX_FHR,
    MapTemplateCache,
    NH_N_ROWS,
    PROB_THRESHOLDS,
    WIND_PROB_THRESHOLDS,
    add_common_gallery_args,
    atomic_savez,
    build_arctic_projector,
    build_projectors,
    clean_model_cache,
    coalesce_byte_ranges,
    decode_grib_to_nh,
    extract_range_slice,
    get_era5_climatology,
    image_ext_for_format,
    merge_atomic_savez,
    normalize_view_arg,
    project_step_fields,
    prune_old_runs,
    render_precip6h,
    required_nh_keys_for_specs,
    required_proj_keys_for_view,
    should_render,
    write_manifests,
)

logger = logging.getLogger("europe_maps.ecmwf")

ECMWF_MIRRORS = [
    "https://storage.googleapis.com/ecmwf-open-data",
    "https://data.ecmwf.int/forecasts",
    "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
]

_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        sess.headers.update({"User-Agent": "Europe-NWP-Gallery/1.0"})
        _THREAD_LOCAL.session = sess
    return sess


def ecmwf_get_range(
    rel_path: str,
    byte_range: tuple[int, int] | None = None,
    timeout: int = 45,
    max_rounds: int = 3,
    verify_grib: bool = False,
) -> tuple[int, bytes]:
    """Fetch full file or byte range [start, end] across ECMWF mirrors with HTTP status & failover."""
    sess = _get_session()
    headers = {"Accept-Encoding": "identity"}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"

    last_exc: Exception | None = None
    seen_404 = 0
    for round_idx in range(max_rounds):
        for base in ECMWF_MIRRORS:
            url = f"{base}/{rel_path}"
            try:
                resp = sess.get(url, headers=headers, timeout=timeout)
                if resp.status_code in (200, 206):
                    data = resp.content
                    cl = resp.headers.get("Content-Length")
                    if cl is not None and len(data) != int(cl):
                        last_exc = RuntimeError(f"Short read from {url}: got {len(data)} of {cl} bytes")
                        continue
                    if verify_grib and (len(data) < 8 or data[:4] != b"GRIB" or data[-4:] != b"7777"):
                        last_exc = RuntimeError(f"Corrupt GRIB slice at {url}")
                        continue
                    return resp.status_code, data
                if resp.status_code in (403, 404):
                    seen_404 += 1
                    last_exc = FileNotFoundError(f"HTTP {resp.status_code} at {url}")
                    continue
                last_exc = RuntimeError(f"HTTP {resp.status_code} at {url}")
            except Exception as exc:
                last_exc = exc
        if seen_404 == len(ECMWF_MIRRORS) * (round_idx + 1):
            raise FileNotFoundError(f"Not found on any ECMWF mirror: {rel_path}")
        time.sleep(min(12.0, 1.5 * (2**round_idx)))

    assert last_exc is not None
    raise last_exc


def ecmwf_get(
    rel_path: str,
    byte_range: tuple[int, int] | None = None,
    timeout: int = 45,
    max_rounds: int = 3,
    verify_grib: bool = False,
) -> bytes:
    """Backward-compatible helper returning bytes payload from `ecmwf_get_range`."""
    _, data = ecmwf_get_range(
        rel_path, byte_range=byte_range, timeout=timeout, max_rounds=max_rounds, verify_grib=verify_grib,
    )
    return data


def ecmwf_exists(rel_path: str) -> bool:
    sess = _get_session()
    for base in ECMWF_MIRRORS:
        url = f"{base}/{rel_path}"
        try:
            resp = sess.head(url, timeout=12)
            if resp.status_code == 200:
                return True
        except Exception:
            continue
    return False


def parse_ecmwf_index(idx_text: str) -> list[dict[str, Any]]:
    """
    Parse ECMWF `.index` JSONL and compute `_true_offset` so multi-stream
    concatenated files (`-ep.grib2`, where `_offset` resets at each stream) decode cleanly.
    """
    records = [json.loads(line) for line in idx_text.splitlines() if line.strip()]
    part_base = 0
    prev_raw_end = 0
    for rec in records:
        off = int(rec["_offset"])
        ln = int(rec["_length"])
        if off < prev_raw_end:
            part_base += prev_raw_end
        rec["_true_offset"] = part_base + off
        prev_raw_end = off + ln
    return records


def select_ecmwf_record(
    records: list[dict[str, Any]],
    param: str,
    levtype: str | None = None,
    levelist: str | int | None = None,
    rec_type: str | None = None,
    step: str | int | None = None,
) -> dict[str, Any]:
    for rec in records:
        if rec.get("param") != param:
            continue
        if levtype is not None and rec.get("levtype") != levtype:
            continue
        if levelist is not None and str(rec.get("levelist")) != str(levelist):
            continue
        if rec_type is not None and rec.get("type") != rec_type:
            continue
        if step is not None and str(rec.get("step")) != str(step):
            continue
        return rec
    raise KeyError(
        f"ECMWF index record missing: param={param}, levtype={levtype}, levelist={levelist}, type={rec_type}, step={step}"
    )


def fetch_coalesced_ecmwf_records(
    grib_rel_path: str,
    targets: list[tuple[str, dict[str, Any]]],
    zero_fill_keys: set[str] | None = None,
) -> dict[str, np.ndarray]:
    """Fetch selected ECMWF records with contiguous byte-range coalescing, 200/206 handling & GRIB verification."""
    if not targets:
        return {}
    zf = zero_fill_keys or set()
    groups = coalesce_byte_ranges(
        targets,
        lambda item: int(item[1]["_true_offset"]),
        lambda item: int(item[1]["_true_offset"]) + int(item[1]["_length"]) - 1,
    )

    out: dict[str, np.ndarray] = {}
    for group in groups:
        g_start = int(group[0][1]["_true_offset"])
        last = group[-1][1]
        g_end = int(last["_true_offset"]) + int(last["_length"]) - 1
        status_code, buf = ecmwf_get_range(grib_rel_path, byte_range=(g_start, g_end), timeout=60, verify_grib=False)
        for out_key, rec in group:
            rec_start = int(rec["_true_offset"])
            rec_end = rec_start + int(rec["_length"]) - 1
            msg_bytes = extract_range_slice(
                status_code, buf, g_start, g_end, rec_start, rec_end, verify_grib=True,
            )
            fill_val = 0.0 if (out_key in zf or out_key.startswith("prob_")) else float("nan")
            out[out_key] = decode_grib_to_nh(msg_bytes, fill_value=fill_val)
    return out


# ---------------------------------------------------------------------------
# Path Builders & Cycle Resolution
# ---------------------------------------------------------------------------
def oper_rel(ymd: str, cyc: str, step: int, ext: str) -> str:
    return f"{ymd}/{cyc}z/aifs-single/0p25/oper/{ymd}{cyc}0000-{step}h-oper-fc.{ext}"


def ep_rel(ymd: str, cyc: str, ep_tag: str, ext: str) -> str:
    return f"{ymd}/{cyc}z/aifs-ens/0p25/enfo/{ymd}{cyc}0000-{ep_tag}-enfo-ep.{ext}"


def member_rel(ymd: str, cyc: str, step: int, tag: str, ext: str) -> str:
    return f"{ymd}/{cyc}z/aifs-ens/0p25/enfo/{ymd}{cyc}0000-{step}h-enfo-{tag}.{ext}"


def is_ecmwf_ready(model: str, ymd: str, cyc: str, max_fhr: int, ens_part: str = "both") -> bool:
    if model == "aifs-single":
        return ecmwf_exists(oper_rel(ymd, cyc, max_fhr, "index"))
    if model == "aifs-ens":
        ok_ep = True
        ok_tp = True
        if ens_part in ("both", "ep"):
            ok_ep = ecmwf_exists(ep_rel(ymd, cyc, "240h", "index"))
            if ok_ep and max_fhr > 240:
                ok_ep = ecmwf_exists(ep_rel(ymd, cyc, "360h", "index"))
        if ens_part in ("both", "tp", "sf"):
            ok_tp = (
                ecmwf_exists(member_rel(ymd, cyc, max_fhr, "cf", "index"))
                and ecmwf_exists(member_rel(ymd, cyc, max_fhr, "pf", "index"))
            )
        return ok_ep and ok_tp
    raise ValueError(f"Unsupported ECMWF model: {model}")


def resolve_ecmwf_cycle(
    model: str,
    date_arg: str | None,
    cycle_arg: str | None,
    max_fhr: int,
    auto_target: bool,
    ens_part: str,
) -> tuple[str, str]:
    if date_arg and cycle_arg:
        cyc_norm = f"{int(cycle_arg):02d}"
        if cyc_norm not in ("00", "06", "12", "18"):
            raise ValueError(f"Unsupported cycle {cycle_arg!r}; expected 00, 06, 12, or 18.")
        return date_arg, cyc_norm

    now_utc = dt.datetime.now(dt.timezone.utc)
    if auto_target:
        offset_h = 5.5 if model == "aifs-single" else (8.25 if ens_part in ("both", "ep") else 7.75)
        cand_dt = now_utc - dt.timedelta(hours=offset_h)
        cyc_hr = (cand_dt.hour // 6) * 6
        target_dt = cand_dt.replace(hour=cyc_hr, minute=0, second=0, microsecond=0)
        return target_dt.strftime("%Y%m%d"), f"{target_dt.hour:02d}"

    base_hr = (now_utc.hour // 6) * 6
    anchor = now_utc.replace(hour=base_hr, minute=0, second=0, microsecond=0)
    for step_back in range(0, 12):
        cand = anchor - dt.timedelta(hours=6 * step_back)
        ymd = cand.strftime("%Y%m%d")
        cyc = f"{cand.hour:02d}"
        if is_ecmwf_ready(model, ymd, cyc, max_fhr, ens_part):
            return ymd, cyc
    raise RuntimeError(f"Could not find an available ECMWF {model} cycle up to {max_fhr}h")


def wait_for_ecmwf_cycle(
    model: str, ymd: str, cyc: str, max_fhr: int, poll_seconds: int, timeout_minutes: int, ens_part: str,
) -> None:
    deadline = time.time() + timeout_minutes * 60.0
    while True:
        if is_ecmwf_ready(model, ymd, cyc, max_fhr, ens_part):
            logger.info("[%s] Run %s %sZ (up to %dh, part=%s) is READY on ECMWF mirrors.", model, ymd, cyc, max_fhr, ens_part)
            return
        remaining = deadline - time.time()
        if remaining <= 0:
            raise TimeoutError(f"Timed out waiting for {model} {ymd} {cyc}Z ({max_fhr}h)")
        sleep_s = min(float(poll_seconds), remaining)
        logger.info("[%s] %s %sZ not yet complete; polling again in %.0fs...", model, ymd, cyc, sleep_s)
        time.sleep(sleep_s)


# ---------------------------------------------------------------------------
# Required Cache Keys
# ---------------------------------------------------------------------------
def _required_aifs_single_keys(fhr: int, allowed_slugs: set[str] | None = None) -> set[str]:
    return required_nh_keys_for_specs(AIFS_SINGLE_SPECS, fhr, allowed_slugs)


def _required_aifs_ens_ep_keys(fhr: int, allowed_slugs: set[str] | None = None) -> set[str]:
    ep_specs = tuple(sp for sp in AIFS_ENS_SPECS if sp.slug in AIFS_ENS_EP_SLUGS)
    keys = required_nh_keys_for_specs(ep_specs, fhr, allowed_slugs)
    if fhr >= 6 and allowed_slugs is not None and "precip6h_mean" in allowed_slugs:
        keys.add("mslp_hpa")
    return keys


# ---------------------------------------------------------------------------
# ECMWF AIFS Single v2 Fetcher (Selective + Cumulative tp/sf)
# ---------------------------------------------------------------------------
def _fetch_aifs_single_accum_var(
    ymd: str, cyc: str, step: int, param: str, cache_dir: Path, cache_only: bool = False,
) -> np.ndarray:
    """Fetch cumulative `tp` (`tp_cum_mm`) or `sf` (`sf_cum_mm`) for AIFS-Single at `step`."""
    if step <= 0:
        return np.zeros((NH_N_ROWS, 1440), dtype=np.float32)

    key = "tp_cum_mm" if param == "tp" else "sf_cum_mm"
    full_cache = cache_dir / f"nh_aifs-single_{ymd}_{cyc}z_f{step:03d}.npz"
    if full_cache.exists():
        with np.load(full_cache, allow_pickle=False) as loaded:
            if key in loaded.files:
                return loaded[key]

    var_cache = cache_dir / f"nh_aifs-single_{param}_{ymd}_{cyc}z_f{step:03d}.npz"
    if var_cache.exists():
        with np.load(var_cache, allow_pickle=False) as loaded:
            if key in loaded.files:
                return loaded[key]

    if cache_only:
        raise FileNotFoundError(f"Missing local {param} cache in --cache-only mode: {var_cache}")

    idx_bytes = ecmwf_get(oper_rel(ymd, cyc, step, "index"), timeout=25)
    recs = parse_ecmwf_index(idx_bytes.decode("utf-8"))
    rec = select_ecmwf_record(recs, param, levtype="sfc")
    raw = fetch_coalesced_ecmwf_records(oper_rel(ymd, cyc, step, "grib2"), [(param, rec)], zero_fill_keys={param})
    arr_mm = np.clip(raw[param], 0.0, None).astype(np.float32)
    atomic_savez(var_cache, compressed=False, **{key: arr_mm})
    return arr_mm


def fetch_aifs_single_nh(
    ymd: str,
    cyc: str,
    fhr: int,
    cache_dir: Path,
    cache_only: bool = False,
    allowed_slugs: set[str] | None = None,
) -> dict[str, np.ndarray]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"nh_aifs-single_{ymd}_{cyc}z_f{fhr:03d}.npz"
    needed = _required_aifs_single_keys(fhr, allowed_slugs)

    existing: dict[str, np.ndarray] = {}
    if cache_file.exists():
        with np.load(cache_file, allow_pickle=False) as loaded:
            existing = {k: loaded[k] for k in loaded.files}

    missing = needed - set(existing.keys())
    if missing:
        if cache_only:
            raise FileNotFoundError(f"Missing local cache/keys {sorted(missing)} in --cache-only mode: {cache_file}")
        idx_bytes = ecmwf_get(oper_rel(ymd, cyc, fhr, "index"), timeout=25)
        recs = parse_ecmwf_index(idx_bytes.decode("utf-8"))
        targets: list[tuple[str, dict[str, Any]]] = []
        if "z500_dam" in missing:
            targets.append(("z500", select_ecmwf_record(recs, "z", levtype="pl", levelist=500)))
        if "t500_c" in missing:
            targets.append(("t500", select_ecmwf_record(recs, "t", levtype="pl", levelist=500)))
        if "t850_c" in missing:
            targets.append(("t850", select_ecmwf_record(recs, "t", levtype="pl", levelist=850)))
        if {"u300", "v300"} & missing:
            targets.append(("u300", select_ecmwf_record(recs, "u", levtype="pl", levelist=300)))
            targets.append(("v300", select_ecmwf_record(recs, "v", levtype="pl", levelist=300)))
        if "t10_c" in missing:
            targets.append(("t10", select_ecmwf_record(recs, "t", levtype="pl", levelist=10)))
        if "z10_dam" in missing:
            targets.append(("z10", select_ecmwf_record(recs, "z", levtype="pl", levelist=10)))
        if {"u10hpa", "v10hpa"} & missing:
            targets.append(("u10hpa", select_ecmwf_record(recs, "u", levtype="pl", levelist=10)))
            targets.append(("v10hpa", select_ecmwf_record(recs, "v", levtype="pl", levelist=10)))
        if "mslp_hpa" in missing:
            targets.append(("msl", select_ecmwf_record(recs, "msl", levtype="sfc")))
        if "t2m_c" in missing:
            targets.append(("t2m", select_ecmwf_record(recs, "2t", levtype="sfc")))
        if {"u10", "v10"} & missing:
            targets.append(("u10", select_ecmwf_record(recs, "10u", levtype="sfc")))
            targets.append(("v10", select_ecmwf_record(recs, "10v", levtype="sfc")))
        if fhr >= 6 and "tp_cum_mm" in missing:
            targets.append(("tp", select_ecmwf_record(recs, "tp", levtype="sfc")))
        if fhr >= 6 and "sf_cum_mm" in missing:
            targets.append(("sf", select_ecmwf_record(recs, "sf", levtype="sfc")))

        raw = fetch_coalesced_ecmwf_records(oper_rel(ymd, cyc, fhr, "grib2"), targets, zero_fill_keys={"tp", "sf"})
        new_fields: dict[str, np.ndarray] = {}
        if "z500" in raw:
            new_fields["z500_dam"] = (raw["z500"] / 98.0665).astype(np.float32)
        if "msl" in raw:
            new_fields["mslp_hpa"] = (raw["msl"] / 100.0).astype(np.float32)
        if "t500" in raw:
            new_fields["t500_c"] = (raw["t500"] - 273.15).astype(np.float32)
        if "t850" in raw:
            new_fields["t850_c"] = (raw["t850"] - 273.15).astype(np.float32)
        if "t2m" in raw:
            new_fields["t2m_c"] = (raw["t2m"] - 273.15).astype(np.float32)
        if "u10" in raw:
            new_fields["u10"] = raw["u10"]
            new_fields["v10"] = raw["v10"]
        if "u300" in raw:
            new_fields["u300"] = raw["u300"]
            new_fields["v300"] = raw["v300"]
        if "t10" in raw:
            new_fields["t10_c"] = (raw["t10"] - 273.15).astype(np.float32)
        if "z10" in raw:
            new_fields["z10_dam"] = (raw["z10"] / 98.0665).astype(np.float32)
        if "u10hpa" in raw:
            new_fields["u10hpa"] = raw["u10hpa"]
            new_fields["v10hpa"] = raw["v10hpa"]
        if "tp" in raw:
            new_fields["tp_cum_mm"] = np.clip(raw["tp"], 0.0, None).astype(np.float32)
        if "sf" in raw:
            new_fields["sf_cum_mm"] = np.clip(raw["sf"], 0.0, None).astype(np.float32)

        nh_fields = merge_atomic_savez(cache_file, new_fields, compressed=False)
    else:
        nh_fields = existing

    _derive_aifs_single_accum(nh_fields, ymd, cyc, fhr, cache_dir, allowed_slugs, cache_only=cache_only)
    return nh_fields


def _derive_aifs_single_accum(
    nh_fields: dict[str, np.ndarray],
    ymd: str,
    cyc: str,
    fhr: int,
    cache_dir: Path,
    allowed_slugs: set[str] | None,
    cache_only: bool,
) -> None:
    if fhr < 6:
        return
    if "tp_cum_mm" in nh_fields:
        nh_fields["accum_precip_mm"] = nh_fields["tp_cum_mm"]
        if allowed_slugs is None or "precip6h_mslp" in allowed_slugs:
            tp_prev = _fetch_aifs_single_accum_var(ymd, cyc, fhr - 6, "tp", cache_dir, cache_only=cache_only)
            nh_fields["apcp_mm"] = np.clip(nh_fields["tp_cum_mm"] - tp_prev, 0.0, None).astype(np.float32)
        if fhr >= 24 and (allowed_slugs is None or "precip24h" in allowed_slugs):
            tp_prev24 = _fetch_aifs_single_accum_var(ymd, cyc, fhr - 24, "tp", cache_dir, cache_only=cache_only)
            nh_fields["precip24h_mm"] = np.clip(nh_fields["tp_cum_mm"] - tp_prev24, 0.0, None).astype(np.float32)

    if "sf_cum_mm" in nh_fields:
        nh_fields["accum_snow_mm"] = nh_fields["sf_cum_mm"]
        if allowed_slugs is None or "snow6h" in allowed_slugs:
            sf_prev = _fetch_aifs_single_accum_var(ymd, cyc, fhr - 6, "sf", cache_dir, cache_only=cache_only)
            nh_fields["snow6h_mm"] = np.clip(nh_fields["sf_cum_mm"] - sf_prev, 0.0, None).astype(np.float32)
        if fhr >= 24 and (allowed_slugs is None or "snow24h" in allowed_slugs):
            sf_prev24 = _fetch_aifs_single_accum_var(ymd, cyc, fhr - 24, "sf", cache_dir, cache_only=cache_only)
            nh_fields["snow24h_mm"] = np.clip(nh_fields["sf_cum_mm"] - sf_prev24, 0.0, None).astype(np.float32)


# ---------------------------------------------------------------------------
# ECMWF AIFS-ENS v2 Fetchers (-ep.grib2 & 51-member tp/sf)
# ---------------------------------------------------------------------------
def _load_ep_indexes(ymd: str, cyc: str, max_fhr: int) -> dict[str, tuple[str, list[dict[str, Any]]]]:
    tags = ["240h"] + (["360h"] if max_fhr > 240 else [])
    loaded: dict[str, tuple[str, list[dict[str, Any]]]] = {}
    for tag in tags:
        idx_rel = ep_rel(ymd, cyc, tag, "index")
        grib_rel = ep_rel(ymd, cyc, tag, "grib2")
        recs = parse_ecmwf_index(ecmwf_get(idx_rel, timeout=30).decode("utf-8"))
        loaded[tag] = (grib_rel, recs)
    return loaded


def fetch_aifs_ens_ep_nh(
    ep_indexes: dict[str, tuple[str, list[dict[str, Any]]]] | None,
    ymd: str,
    cyc: str,
    fhr: int,
    cache_dir: Path,
    cache_only: bool = False,
    allowed_slugs: set[str] | None = None,
) -> dict[str, np.ndarray]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"nh_aifs-ens_ep_{ymd}_{cyc}z_f{fhr:03d}.npz"
    needed = _required_aifs_ens_ep_keys(fhr, allowed_slugs)

    existing: dict[str, np.ndarray] = {}
    if cache_file.exists():
        with np.load(cache_file, allow_pickle=False) as loaded:
            existing = {k: loaded[k] for k in loaded.files}

    missing = needed - set(existing.keys())
    if not missing:
        return existing

    if cache_only or ep_indexes is None:
        raise FileNotFoundError(f"Missing local ep cache/keys {sorted(missing)} in --cache-only mode: {cache_file}")

    tag = "360h" if fhr > 240 else "240h"
    grib_rel, recs = ep_indexes[tag]
    targets: list[tuple[str, dict[str, Any]]] = []
    if "z500_dam" in missing:
        targets.append(("z500_em", select_ecmwf_record(recs, "z", levtype="pl", levelist=500, rec_type="em", step=fhr)))
    if "mslp_hpa" in missing:
        targets.append(("msl_em", select_ecmwf_record(recs, "msl", levtype="sfc", rec_type="em", step=fhr)))
    if "mslp_spr_hpa" in missing:
        targets.append(("msl_es", select_ecmwf_record(recs, "msl", levtype="sfc", rec_type="es", step=fhr)))
    if "t500_c" in missing:
        targets.append(("t500_em", select_ecmwf_record(recs, "t", levtype="pl", levelist=500, rec_type="em", step=fhr)))
    if "t850_c" in missing:
        targets.append(("t850_em", select_ecmwf_record(recs, "t", levtype="pl", levelist=850, rec_type="em", step=fhr)))
    if "t2m_c" in missing:
        targets.append(("t2m_em", select_ecmwf_record(recs, "2t", levtype="sfc", rec_type="em", step=fhr)))
    if "z500_spr_dam" in missing:
        targets.append(("z500_es", select_ecmwf_record(recs, "z", levtype="pl", levelist=500, rec_type="es", step=fhr)))
    if "t850_spr_c" in missing:
        targets.append(("t850_es", select_ecmwf_record(recs, "t", levtype="pl", levelist=850, rec_type="es", step=fhr)))

    if fhr >= 12 and fhr % 12 == 0:
        if "prob_frost_pct" in missing:
            targets.append(("prob_frost", select_ecmwf_record(recs, "2tl273", levtype="sfc", rec_type="ep", step=str(fhr))))
        if "prob_w10_10_pct" in missing:
            targets.append(("prob_w10_10", select_ecmwf_record(recs, "10spg10", levtype="sfc", rec_type="ep", step=str(fhr))))
        if "prob_w10_15_pct" in missing:
            targets.append(("prob_w10_15", select_ecmwf_record(recs, "10spg15", levtype="sfc", rec_type="ep", step=str(fhr))))

    if fhr >= 24 and fhr % 12 == 0:
        win_step = f"{fhr - 24}-{fhr}"
        prob_map = (
            ("prob_ge1_pct", "tpg1"),
            ("prob_ge10_pct", "tpg10"),
            ("prob_ge25_pct", "tpg25"),
            ("prob_ge50_pct", "tpg50"),
        )
        for cache_key, param in prob_map:
            if cache_key in missing:
                targets.append((f"prob_{param}", select_ecmwf_record(recs, param, levtype="sfc", rec_type="ep", step=win_step)))

    raw = fetch_coalesced_ecmwf_records(grib_rel, targets)
    new_fields: dict[str, np.ndarray] = {}
    if "z500_em" in raw:
        new_fields["z500_dam"] = (raw["z500_em"] / 98.0665).astype(np.float32)
    if "msl_em" in raw:
        new_fields["mslp_hpa"] = (raw["msl_em"] / 100.0).astype(np.float32)
    if "msl_es" in raw:
        new_fields["mslp_spr_hpa"] = np.clip(raw["msl_es"] / 100.0, 0.0, None).astype(np.float32)
    if "t500_em" in raw:
        new_fields["t500_c"] = (raw["t500_em"] - 273.15).astype(np.float32)
    if "t850_em" in raw:
        new_fields["t850_c"] = (raw["t850_em"] - 273.15).astype(np.float32)
    if "t2m_em" in raw:
        new_fields["t2m_c"] = (raw["t2m_em"] - 273.15).astype(np.float32)
    if "z500_es" in raw:
        new_fields["z500_spr_dam"] = np.clip(raw["z500_es"] / 98.0665, 0.0, None).astype(np.float32)
    if "t850_es" in raw:
        # AIFS-ENS t850 spread is std dev in K == delta °C — NEVER subtract 273.15
        new_fields["t850_spr_c"] = np.clip(raw["t850_es"], 0.0, None).astype(np.float32)
    if "prob_frost" in raw:
        new_fields["prob_frost_pct"] = np.clip(raw["prob_frost"], 0.0, 100.0).astype(np.float32)
    if "prob_w10_10" in raw:
        new_fields["prob_w10_10_pct"] = np.clip(raw["prob_w10_10"], 0.0, 100.0).astype(np.float32)
    if "prob_w10_15" in raw:
        new_fields["prob_w10_15_pct"] = np.clip(raw["prob_w10_15"], 0.0, 100.0).astype(np.float32)
    for src_k, dst_k in (
        ("prob_tpg1", "prob_ge1_pct"),
        ("prob_tpg10", "prob_ge10_pct"),
        ("prob_tpg25", "prob_ge25_pct"),
        ("prob_tpg50", "prob_ge50_pct"),
    ):
        if src_k in raw:
            new_fields[dst_k] = np.clip(raw[src_k], 0.0, 100.0).astype(np.float32)

    return merge_atomic_savez(cache_file, new_fields, compressed=False)


def _fetch_one_member_var(grib_rel: str, offset: int, length: int) -> np.ndarray:
    end = offset + length - 1
    status_code, buf = ecmwf_get_range(grib_rel, byte_range=(offset, end), timeout=45, verify_grib=False)
    msg_bytes = extract_range_slice(status_code, buf, offset, end, offset, end, verify_grib=True)
    return decode_grib_to_nh(msg_bytes, fill_value=0.0)


def fetch_aifs_ens_member_vars_nh(
    ymd: str,
    cyc: str,
    step: int,
    params: tuple[str, ...],
    cache_dir: Path,
    cache_only: bool = False,
) -> dict[str, np.ndarray]:
    """
    Compute 51-member ensemble mean cumulative `tp` (`kg/m^2 == mm`) and/or `sf` (`mm SWE`)
    for `step`, sharing a single `-cf/-pf.index` download per step when both are requested.
    """
    out: dict[str, np.ndarray] = {}
    if step <= 0:
        zeros = np.zeros((NH_N_ROWS, 1440), dtype=np.float32)
        return {p: zeros for p in params}

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_paths: dict[str, tuple[Path, str]] = {
        "tp": (cache_dir / f"nh_aifs-ens_tp_{ymd}_{cyc}z_f{step:03d}.npz", "tp_cum_mean_mm"),
        "sf": (cache_dir / f"nh_aifs-ens_sf_{ymd}_{cyc}z_f{step:03d}.npz", "sf_cum_mean_mm"),
    }

    missing_params: list[str] = []
    for p in params:
        cp, key = cache_paths[p]
        if cp.exists():
            with np.load(cp, allow_pickle=False) as loaded:
                if key in loaded.files:
                    out[p] = loaded[key]
                    continue
        missing_params.append(p)

    if not missing_params:
        return out

    if cache_only:
        raise FileNotFoundError(f"Missing local {missing_params} cache in --cache-only mode for step {step}h")

    cf_idx_rel = member_rel(ymd, cyc, step, "cf", "index")
    pf_idx_rel = member_rel(ymd, cyc, step, "pf", "index")
    cf_grib_rel = member_rel(ymd, cyc, step, "cf", "grib2")
    pf_grib_rel = member_rel(ymd, cyc, step, "pf", "grib2")

    cf_recs = parse_ecmwf_index(ecmwf_get(cf_idx_rel, timeout=30).decode("utf-8"))
    pf_recs = parse_ecmwf_index(ecmwf_get(pf_idx_rel, timeout=45).decode("utf-8"))

    jobs: list[tuple[str, str, int, int]] = []
    for p in missing_params:
        cf_hit = [r for r in cf_recs if r.get("param") == p and r.get("levtype") == "sfc"]
        pf_hit = [r for r in pf_recs if r.get("param") == p and r.get("levtype") == "sfc"]
        if len(cf_hit) != 1 or len(pf_hit) < 50:
            raise RuntimeError(f"Expected 1 cf + 50 pf `{p}` records at step {step}h, got {len(cf_hit)} + {len(pf_hit)}")
        jobs.append((p, cf_grib_rel, int(cf_hit[0]["_true_offset"]), int(cf_hit[0]["_length"])))
        for r in pf_hit:
            jobs.append((p, pf_grib_rel, int(r["_true_offset"]), int(r["_length"])))

    sums = {p: np.zeros((NH_N_ROWS, 1440), dtype=np.float64) for p in missing_params}
    counts = {p: 0 for p in missing_params}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(_fetch_one_member_var, gr, off, ln): p for p, gr, off, ln in jobs}
        for fut in as_completed(futs):
            p = futs[fut]
            sums[p] += fut.result()
            counts[p] += 1

    for p in missing_params:
        mean_arr = np.clip(sums[p] / float(counts[p]), 0.0, None).astype(np.float32)
        cp, key = cache_paths[p]
        atomic_savez(cp, compressed=False, **{key: mean_arr})
        out[p] = mean_arr

    return out


def fetch_aifs_ens_tp_mean_nh(
    ymd: str, cyc: str, step: int, cache_dir: Path, cache_only: bool = False,
) -> np.ndarray:
    """Backward-compatible wrapper returning 51-member `tp` mean cumulative precipitation (mm)."""
    return fetch_aifs_ens_member_vars_nh(ymd, cyc, step, ("tp",), cache_dir, cache_only=cache_only)["tp"]


def fetch_aifs_ens_sf_mean_nh(
    ymd: str, cyc: str, step: int, cache_dir: Path, cache_only: bool = False,
) -> np.ndarray:
    """Return 51-member `sf` mean cumulative snowfall water equivalent (mm SWE)."""
    return fetch_aifs_ens_member_vars_nh(ymd, cyc, step, ("sf",), cache_dir, cache_only=cache_only)["sf"]


# ---------------------------------------------------------------------------
# Multiprocessing Worker Helpers
# ---------------------------------------------------------------------------
_WORKER_STATE: dict[str, Any] = {}


def _init_render_worker(view_arg: str, include_prefectures: bool, want_arctic: bool) -> None:
    nv = normalize_view_arg(view_arg)
    if nv == "arctic_polar":
        _WORKER_STATE["projectors"] = {}
        _WORKER_STATE["arctic_proj"] = build_arctic_projector()
    else:
        _WORKER_STATE["projectors"] = build_projectors(view_arg, include_prefectures=include_prefectures)
        _WORKER_STATE["arctic_proj"] = build_arctic_projector() if want_arctic else None
    _WORKER_STATE["logos"] = MapTemplateCache()


def _attach_era5_anomalies(
    nh_fields: dict[str, np.ndarray],
    valid_dt: dt.datetime,
    allowed_slugs: set[str] | None,
    anom_slugs: tuple[str, str, str],
) -> None:
    z_slug, t8_slug, t2_slug = anom_slugs
    want_z = (allowed_slugs is None or z_slug in allowed_slugs) and ("z500_dam" in nh_fields)
    want_t8 = (allowed_slugs is None or t8_slug in allowed_slugs) and ("t850_c" in nh_fields)
    want_t2 = (allowed_slugs is None or t2_slug in allowed_slugs) and ("t2m_c" in nh_fields)
    if not (want_z or want_t8 or want_t2):
        return
    clim = get_era5_climatology()
    if want_z:
        nh_fields["z500_anom_dam"] = (nh_fields["z500_dam"] - clim.get_clim_nh("z500_dam", valid_dt)).astype(np.float32)
    if want_t8:
        nh_fields["t850_anom_c"] = (nh_fields["t850_c"] - clim.get_clim_nh("t850_c", valid_dt)).astype(np.float32)
    if want_t2:
        nh_fields["t2m_anom_c"] = (nh_fields["t2m_c"] - clim.get_clim_nh("t2m_c", valid_dt)).astype(np.float32)


def _load_aifs_single_step_nh(
    ymd: str, cyc: str, valid_dt: dt.datetime, fhr: int, cache_dir: Path, allowed_slugs: set[str] | None,
) -> dict[str, np.ndarray]:
    cache_file = cache_dir / f"nh_aifs-single_{ymd}_{cyc}z_f{fhr:03d}.npz"
    if not cache_file.exists():
        return {}
    with np.load(cache_file, allow_pickle=False) as loaded:
        nh_fields = {k: loaded[k] for k in loaded.files}
    _derive_aifs_single_accum(nh_fields, ymd, cyc, fhr, cache_dir, allowed_slugs, cache_only=True)
    _attach_era5_anomalies(nh_fields, valid_dt, allowed_slugs, ("z500_anom", "t850_anom", "t2m_anom"))
    return nh_fields


def _render_aifs_single_step(
    projectors: dict[str, BaseEuropeProjector],
    arctic_proj: ArcticPolarProjector | None,
    logos: MapTemplateCache,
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
    valid_dt = init_dt + dt.timedelta(hours=fhr)
    nh_fields = _load_aifs_single_step_nh(ymd, cyc, valid_dt, fhr, cache_dir, allowed_slugs)
    ext = image_ext_for_format(img_format)
    fname = f"f{fhr:03d}{ext}"

    per_view: dict[str, list[str]] = {}
    new_cnt = 0

    reg_specs = [sp for sp in AIFS_SINGLE_SPECS if not sp.polar_only and fhr >= sp.min_fhr and fhr % sp.step_div == 0]
    reg_proj_keys = required_proj_keys_for_view(AIFS_SINGLE_SPECS, fhr, is_polar=False, allowed_slugs=allowed_slugs)

    for vname, proj in projectors.items():
        if vname == "arctic_polar":
            continue
        vdir = run_dir / vname / "aifs-single"
        pf = project_step_fields(proj, nh_fields, keys=reg_proj_keys)
        present: list[str] = []
        for sp in reg_specs:
            if allowed_slugs is not None and sp.slug not in allowed_slugs:
                continue
            if not sp.proj_keys.issubset(pf.keys()):
                continue
            out_p = vdir / sp.slug / fname
            if should_render(sp.slug, out_p, allowed_slugs, skip_existing):
                sp.renderer(proj, logos, pf, "aifs-single", init_dt, valid_dt, fhr, out_p, img_format=img_format)
                new_cnt += 1
            if out_p.exists():
                present.append(sp.slug)
        per_view[vname] = present

    if arctic_proj is not None and (allowed_slugs is None or "polar_vortex_10hpa" in allowed_slugs):
        polar_spec = next(sp for sp in AIFS_SINGLE_SPECS if sp.polar_only)
        if polar_spec.nh_keys.issubset(nh_fields.keys()):
            polar_keys = required_proj_keys_for_view(AIFS_SINGLE_SPECS, fhr, is_polar=True, allowed_slugs=allowed_slugs)
            pf_arc = project_step_fields(arctic_proj, nh_fields, keys=polar_keys)
            out_pv = run_dir / "arctic_polar" / "aifs-single" / "polar_vortex_10hpa" / fname
            if should_render("polar_vortex_10hpa", out_pv, allowed_slugs, skip_existing):
                polar_spec.renderer(arctic_proj, logos, pf_arc, "aifs-single", init_dt, valid_dt, fhr, out_pv, img_format=img_format)
                new_cnt += 1
            if out_pv.exists():
                per_view["arctic_polar"] = ["polar_vortex_10hpa"]

    return fhr, per_view, new_cnt


def _worker_aifs_single(args_tuple: tuple[Any, ...]) -> tuple[int, dict[str, list[str]], int]:
    ymd, cyc, init_dt, fhr, cache_dir, run_dir, img_format, allowed_slugs, skip_existing = args_tuple
    return _render_aifs_single_step(
        _WORKER_STATE["projectors"], _WORKER_STATE["arctic_proj"], _WORKER_STATE["logos"],
        ymd, cyc, init_dt, fhr, cache_dir, run_dir, img_format, allowed_slugs, skip_existing,
    )


def _render_aifs_ens_ep_step(
    projectors: dict[str, BaseEuropeProjector],
    logos: MapTemplateCache,
    ymd: str,
    cyc: str,
    init_dt: dt.datetime,
    fhr: int,
    cache_dir: Path,
    run_dir: Path,
    img_format: str,
    allowed_slugs: set[str] | None,
    skip_existing: bool,
) -> tuple[int, dict[str, Any], int]:
    valid_dt = init_dt + dt.timedelta(hours=fhr)
    ep_cache = cache_dir / f"nh_aifs-ens_ep_{ymd}_{cyc}z_f{fhr:03d}.npz"
    if not ep_cache.exists():
        return fhr, {}, 0
    with np.load(ep_cache, allow_pickle=False) as loaded:
        nh_ep = {k: loaded[k] for k in loaded.files}

    _attach_era5_anomalies(nh_ep, valid_dt, allowed_slugs, ("z500_anom_mean", "t850_anom_mean", "t2m_anom_mean"))

    # Refresh precip6h_mean with MSLP isobars when 51-member tp cache exists
    nh_precip6h_apcp: np.ndarray | None = None
    tp_curr_mtime = 0.0
    if fhr >= 6 and (allowed_slugs is None or "precip6h_mean" in allowed_slugs):
        tp_curr_path = cache_dir / f"nh_aifs-ens_tp_{ymd}_{cyc}z_f{fhr:03d}.npz"
        tp_prev_path = cache_dir / f"nh_aifs-ens_tp_{ymd}_{cyc}z_f{fhr - 6:03d}.npz"
        if tp_curr_path.exists() and (fhr == 6 or tp_prev_path.exists()):
            tp_curr = fetch_aifs_ens_tp_mean_nh(ymd, cyc, fhr, cache_dir, cache_only=True)
            tp_prev = fetch_aifs_ens_tp_mean_nh(ymd, cyc, fhr - 6, cache_dir, cache_only=True)
            nh_precip6h_apcp = np.clip(tp_curr - tp_prev, 0.0, None).astype(np.float32)
            tp_curr_mtime = max(ep_cache.stat().st_mtime, tp_curr_path.stat().st_mtime)

    ext = image_ext_for_format(img_format)
    fname = f"f{fhr:03d}{ext}"
    per_view: dict[str, Any] = {}
    new_cnt = 0

    ep_std_specs = [
        sp for sp in AIFS_ENS_SPECS
        if sp.slug in AIFS_ENS_EP_SLUGS and sp.kind == "standard" and fhr >= sp.min_fhr and fhr % sp.step_div == 0
    ]
    ep_proj_keys = required_proj_keys_for_view(
        tuple(sp for sp in AIFS_ENS_SPECS if sp.slug in AIFS_ENS_EP_SLUGS), fhr, is_polar=False, allowed_slugs=allowed_slugs,
    )
    if nh_precip6h_apcp is not None:
        ep_proj_keys.add("mslp_hpa")

    for vname, proj in projectors.items():
        if vname == "arctic_polar":
            continue
        vdir = run_dir / vname / "aifs-ens"
        pf = project_step_fields(proj, nh_ep, keys=ep_proj_keys)
        view_info: dict[str, Any] = {"slugs": [], "prob_thrs": [], "wind_thrs": [], "refreshed_precip6h": False}

        for sp in ep_std_specs:
            if allowed_slugs is not None and sp.slug not in allowed_slugs:
                continue
            if not sp.proj_keys.issubset(pf.keys()):
                continue
            out_p = vdir / sp.slug / fname
            if should_render(sp.slug, out_p, allowed_slugs, skip_existing):
                sp.renderer(proj, logos, pf, "aifs-ens", init_dt, valid_dt, fhr, out_p, img_format=img_format)
                new_cnt += 1
            if out_p.exists():
                view_info["slugs"].append(sp.slug)

        if fhr >= 24 and fhr % 12 == 0 and "prob_ge1_pct" in pf and (allowed_slugs is None or "precip24h_prob" in allowed_slugs):
            start_fhr = fhr - 24
            prob_sp = next(sp for sp in AIFS_ENS_SPECS if sp.slug == "precip24h_prob")
            for prob_field_key, (_, thr_slug, thr_mm) in zip(
                ("prob_ge1_pct", "prob_ge10_pct", "prob_ge25_pct", "prob_ge50_pct"), PROB_THRESHOLDS
            ):
                if prob_field_key not in pf:
                    continue
                out_p = vdir / "precip24h_prob" / thr_slug / fname
                if should_render("precip24h_prob", out_p, allowed_slugs, skip_existing):
                    prob_sp.renderer(
                        proj, logos, pf, prob_field_key, thr_mm,
                        "aifs-ens", init_dt, start_fhr, fhr, out_p, img_format=img_format,
                    )
                    new_cnt += 1
                if out_p.exists():
                    view_info["prob_thrs"].append(thr_slug)

        if fhr >= 12 and fhr % 12 == 0 and "prob_w10_10_pct" in pf and (allowed_slugs is None or "wind10m_prob" in allowed_slugs):
            wind_sp = next(sp for sp in AIFS_ENS_SPECS if sp.slug == "wind10m_prob")
            for prob_field_key, (_, thr_slug, thr_kmh, thr_ms_lbl) in zip(
                ("prob_w10_10_pct", "prob_w10_15_pct"), WIND_PROB_THRESHOLDS
            ):
                if prob_field_key not in pf:
                    continue
                out_p = vdir / "wind10m_prob" / thr_slug / fname
                if should_render("wind10m_prob", out_p, allowed_slugs, skip_existing):
                    wind_sp.renderer(
                        proj, logos, pf, prob_field_key, thr_kmh, thr_ms_lbl,
                        "aifs-ens", init_dt, valid_dt, fhr, out_p, img_format=img_format,
                    )
                    new_cnt += 1
                if out_p.exists():
                    view_info["wind_thrs"].append(thr_slug)

        if nh_precip6h_apcp is not None and "mslp_hpa" in pf:
            out_p6 = vdir / "precip6h_mean" / fname
            up_to_date = skip_existing and out_p6.exists() and out_p6.stat().st_mtime >= tp_curr_mtime
            if not up_to_date:
                pf_p6 = project_step_fields(proj, {"apcp_mm": nh_precip6h_apcp}, keys={"apcp_mm"})
                pf_p6["mslp_hpa"] = pf["mslp_hpa"]
                render_precip6h(proj, logos, pf_p6, "aifs-ens", init_dt, valid_dt, fhr, out_p6, img_format=img_format)
                new_cnt += 1
            if out_p6.exists():
                view_info["refreshed_precip6h"] = True

        per_view[vname] = view_info

    return fhr, per_view, new_cnt


def _worker_aifs_ens_ep(args_tuple: tuple[Any, ...]) -> tuple[int, dict[str, Any], int]:
    ymd, cyc, init_dt, fhr, cache_dir, run_dir, img_format, allowed_slugs, skip_existing = args_tuple
    return _render_aifs_ens_ep_step(
        _WORKER_STATE["projectors"], _WORKER_STATE["logos"],
        ymd, cyc, init_dt, fhr, cache_dir, run_dir, img_format, allowed_slugs, skip_existing,
    )


def _render_aifs_ens_tp_step(
    projectors: dict[str, BaseEuropeProjector],
    logos: MapTemplateCache,
    ymd: str,
    cyc: str,
    init_dt: dt.datetime,
    fhr: int,
    cache_dir: Path,
    run_dir: Path,
    img_format: str,
    allowed_slugs: set[str] | None,
    skip_existing: bool,
    active_tp_slugs: set[str],
) -> tuple[int, dict[str, list[str]], int]:
    nh_precip: dict[str, np.ndarray] = {}

    if {"precip6h_mean", "precip24h_mean", "accum_precip_mean"} & active_tp_slugs:
        tp_curr = fetch_aifs_ens_tp_mean_nh(ymd, cyc, fhr, cache_dir, cache_only=True)
        if "accum_precip_mean" in active_tp_slugs:
            nh_precip["accum_precip_mm"] = tp_curr
        if "precip6h_mean" in active_tp_slugs:
            tp_prev = fetch_aifs_ens_tp_mean_nh(ymd, cyc, fhr - 6, cache_dir, cache_only=True)
            nh_precip["apcp_mm"] = np.clip(tp_curr - tp_prev, 0.0, None).astype(np.float32)
        if fhr >= 24 and "precip24h_mean" in active_tp_slugs:
            tp_prev24 = fetch_aifs_ens_tp_mean_nh(ymd, cyc, fhr - 24, cache_dir, cache_only=True)
            nh_precip["precip24h_mm"] = np.clip(tp_curr - tp_prev24, 0.0, None).astype(np.float32)

    if {"snow6h_mean", "snow24h_mean", "accum_snow_mean"} & active_tp_slugs:
        sf_curr = fetch_aifs_ens_sf_mean_nh(ymd, cyc, fhr, cache_dir, cache_only=True)
        if "accum_snow_mean" in active_tp_slugs:
            nh_precip["accum_snow_mm"] = sf_curr
        if "snow6h_mean" in active_tp_slugs:
            sf_prev = fetch_aifs_ens_sf_mean_nh(ymd, cyc, fhr - 6, cache_dir, cache_only=True)
            nh_precip["snow6h_mm"] = np.clip(sf_curr - sf_prev, 0.0, None).astype(np.float32)
        if fhr >= 24 and "snow24h_mean" in active_tp_slugs:
            sf_prev24 = fetch_aifs_ens_sf_mean_nh(ymd, cyc, fhr - 24, cache_dir, cache_only=True)
            nh_precip["snow24h_mm"] = np.clip(sf_curr - sf_prev24, 0.0, None).astype(np.float32)

    if "precip6h_mean" in active_tp_slugs:
        ep_cache = cache_dir / f"nh_aifs-ens_ep_{ymd}_{cyc}z_f{fhr:03d}.npz"
        if ep_cache.exists():
            with np.load(ep_cache, allow_pickle=False) as ep_loaded:
                if "mslp_hpa" in ep_loaded.files:
                    nh_precip["mslp_hpa"] = ep_loaded["mslp_hpa"]

    valid_dt = init_dt + dt.timedelta(hours=fhr)
    ext = image_ext_for_format(img_format)
    fname = f"f{fhr:03d}{ext}"
    per_view: dict[str, list[str]] = {}
    new_cnt = 0

    tp_specs = [sp for sp in AIFS_ENS_SPECS if sp.slug in active_tp_slugs and fhr >= sp.min_fhr]
    tp_proj_keys = required_proj_keys_for_view(tuple(tp_specs), fhr, is_polar=False, allowed_slugs=allowed_slugs)

    for vname, proj in projectors.items():
        if vname == "arctic_polar":
            continue
        vdir = run_dir / vname / "aifs-ens"
        pf = project_step_fields(proj, nh_precip, keys=tp_proj_keys)
        present: list[str] = []
        for sp in tp_specs:
            # Handle precip6h_mean cleanly with or without cached MSLP
            need_keys = (sp.proj_keys - {"mslp_hpa"}) if sp.slug == "precip6h_mean" else sp.proj_keys
            if not need_keys.issubset(pf.keys()):
                continue
            out_p = vdir / sp.slug / fname
            if should_render(sp.slug, out_p, allowed_slugs, skip_existing):
                sp.renderer(proj, logos, pf, "aifs-ens", init_dt, valid_dt, fhr, out_p, img_format=img_format)
                new_cnt += 1
            if out_p.exists():
                present.append(sp.slug)
        per_view[vname] = present

    return fhr, per_view, new_cnt


def _worker_aifs_ens_tp(args_tuple: tuple[Any, ...]) -> tuple[int, dict[str, list[str]], int]:
    ymd, cyc, init_dt, fhr, cache_dir, run_dir, img_format, allowed_slugs, skip_existing, active_tp_slugs = args_tuple
    return _render_aifs_ens_tp_step(
        _WORKER_STATE["projectors"], _WORKER_STATE["logos"],
        ymd, cyc, init_dt, fhr, cache_dir, run_dir, img_format, allowed_slugs, skip_existing, active_tp_slugs,
    )


def _view_names_for_arg(projectors: dict[str, BaseEuropeProjector] | None, view_arg: str) -> list[str]:
    nv = normalize_view_arg(view_arg)
    if nv == "arctic_polar":
        return []
    if projectors is not None:
        return [v for v in projectors.keys() if v != "arctic_polar"]
    return ["europe_zoom", "euro_atlantic", "greece_zoom"] if nv == "all" else [nv]


def _has_complete_aifs_single_cache(
    cache_dir: Path, ymd: str, cyc: str, fhrs: list[int], allowed_slugs: set[str] | None = None,
) -> bool:
    if not cache_dir.is_dir():
        return False
    need_tp_prev6 = allowed_slugs is None or "precip6h_mslp" in allowed_slugs
    need_tp_prev24 = allowed_slugs is None or "precip24h" in allowed_slugs
    need_sf_prev6 = allowed_slugs is None or "snow6h" in allowed_slugs
    need_sf_prev24 = allowed_slugs is None or "snow24h" in allowed_slugs

    def _has_var(step: int, param: str, key: str) -> bool:
        if step <= 0:
            return True
        p_full = cache_dir / f"nh_aifs-single_{ymd}_{cyc}z_f{step:03d}.npz"
        if p_full.exists():
            with np.load(p_full, allow_pickle=False) as ld:
                if key in ld.files:
                    return True
        p_var = cache_dir / f"nh_aifs-single_{param}_{ymd}_{cyc}z_f{step:03d}.npz"
        if p_var.exists():
            with np.load(p_var, allow_pickle=False) as ld:
                if key in ld.files:
                    return True
        return False

    for fhr in fhrs:
        req = _required_aifs_single_keys(fhr, allowed_slugs)
        if req:
            p = cache_dir / f"nh_aifs-single_{ymd}_{cyc}z_f{fhr:03d}.npz"
            if not p.exists():
                return False
            with np.load(p, allow_pickle=False) as ld:
                if not req.issubset(ld.files):
                    return False
        if fhr > 6 and need_tp_prev6 and not _has_var(fhr - 6, "tp", "tp_cum_mm"):
            return False
        if fhr > 24 and need_tp_prev24 and not _has_var(fhr - 24, "tp", "tp_cum_mm"):
            return False
        if fhr > 6 and need_sf_prev6 and not _has_var(fhr - 6, "sf", "sf_cum_mm"):
            return False
        if fhr > 24 and need_sf_prev24 and not _has_var(fhr - 24, "sf", "sf_cum_mm"):
            return False
    return True


def _has_complete_aifs_ens_cache(
    cache_dir: Path, ymd: str, cyc: str, fhrs: list[int], ens_part: str, allowed_slugs: set[str] | None = None,
) -> bool:
    if not cache_dir.is_dir():
        return False
    if ens_part in ("both", "ep"):
        for fhr in fhrs:
            req = _required_aifs_ens_ep_keys(fhr, allowed_slugs)
            if req:
                p = cache_dir / f"nh_aifs-ens_ep_{ymd}_{cyc}z_f{fhr:03d}.npz"
                if not p.exists():
                    return False
                with np.load(p, allow_pickle=False) as ld:
                    if not req.issubset(ld.files):
                        return False

    if ens_part in ("both", "tp", "sf"):
        scope = AIFS_ENS_SNOW_SF_SLUGS if ens_part == "sf" else AIFS_ENS_TP_SLUGS
        active = set(scope) if allowed_slugs is None else (set(scope) & allowed_slugs)
        for fhr in [f for f in fhrs if f >= 6]:
            if {"precip6h_mean", "precip24h_mean", "accum_precip_mean"} & active:
                if not (cache_dir / f"nh_aifs-ens_tp_{ymd}_{cyc}z_f{fhr:03d}.npz").exists():
                    return False
                if fhr > 6 and "precip6h_mean" in active and not (cache_dir / f"nh_aifs-ens_tp_{ymd}_{cyc}z_f{fhr - 6:03d}.npz").exists():
                    return False
                if fhr > 24 and "precip24h_mean" in active and not (cache_dir / f"nh_aifs-ens_tp_{ymd}_{cyc}z_f{fhr - 24:03d}.npz").exists():
                    return False
            if {"snow6h_mean", "snow24h_mean", "accum_snow_mean"} & active:
                if not (cache_dir / f"nh_aifs-ens_sf_{ymd}_{cyc}z_f{fhr:03d}.npz").exists():
                    return False
                if fhr > 6 and "snow6h_mean" in active and not (cache_dir / f"nh_aifs-ens_sf_{ymd}_{cyc}z_f{fhr - 6:03d}.npz").exists():
                    return False
                if fhr > 24 and "snow24h_mean" in active and not (cache_dir / f"nh_aifs-ens_sf_{ymd}_{cyc}z_f{fhr - 24:03d}.npz").exists():
                    return False
    return True


# ---------------------------------------------------------------------------
# Model Orchestrators
# ---------------------------------------------------------------------------
def process_aifs_single(
    projectors: dict[str, BaseEuropeProjector] | None,
    arctic_proj: ArcticPolarProjector | None,
    logos: MapTemplateCache | None,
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

    allowed_slugs = set(only_slugs) if only_slugs is not None else None
    reg_slugs = [s for s in AIFS_SINGLE_SLUGS if s != "polar_vortex_10hpa" and (allowed_slugs is None or s in allowed_slugs)]
    view_names = _view_names_for_arg(projectors, view_arg)
    nv = normalize_view_arg(view_arg)
    want_arctic = nv in ("all", "arctic_polar") and (allowed_slugs is None or "polar_vortex_10hpa" in allowed_slugs)

    views_manifest: dict[str, dict[str, list[dict[str, Any]]]] = {
        vname: {slug: [] for slug in reg_slugs} for vname in view_names
    }
    if want_arctic:
        views_manifest["arctic_polar"] = {"polar_vortex_10hpa": []}

    logger.info(
        "=== Processing ECMWF AIFS Single v2 run %s (%d steps, views=%s, workers=%d, format=%s) ===",
        run_tag, len(fhrs), list(views_manifest.keys()), workers, img_format,
    )

    def _prefetch_single(fhr_val: int) -> None:
        nh = fetch_aifs_single_nh(
            ymd, cyc, fhr_val, cache_dir, cache_only=cache_only, allowed_slugs=allowed_slugs,
        )
        # Ensure previous accum steps exist before worker pool renders in cache_only=True
        if fhr_val > 6 and (allowed_slugs is None or "precip6h_mslp" in allowed_slugs) and "tp_cum_mm" in nh:
            _fetch_aifs_single_accum_var(ymd, cyc, fhr_val - 6, "tp", cache_dir, cache_only=cache_only)
        if fhr_val > 24 and (allowed_slugs is None or "precip24h" in allowed_slugs) and "tp_cum_mm" in nh:
            _fetch_aifs_single_accum_var(ymd, cyc, fhr_val - 24, "tp", cache_dir, cache_only=cache_only)
        if fhr_val > 6 and (allowed_slugs is None or "snow6h" in allowed_slugs) and "sf_cum_mm" in nh:
            _fetch_aifs_single_accum_var(ymd, cyc, fhr_val - 6, "sf", cache_dir, cache_only=cache_only)
        if fhr_val > 24 and (allowed_slugs is None or "snow24h" in allowed_slugs) and "sf_cum_mm" in nh:
            _fetch_aifs_single_accum_var(ymd, cyc, fhr_val - 24, "sf", cache_dir, cache_only=cache_only)

    def _record_step(fhr_val: int, per_view: dict[str, list[str]], new_cnt: int, idx_num: int) -> None:
        valid_dt = init_dt + dt.timedelta(hours=fhr_val)
        fname = f"f{fhr_val:03d}{ext}"
        for vname, slugs_present in per_view.items():
            for slug in slugs_present:
                views_manifest[vname][slug].append({
                    "fhr": fhr_val,
                    "valid_utc": valid_dt.strftime("%Y-%m-%dT%H:%MZ"),
                    "path": f"{run_tag}/{vname}/aifs-single/{slug}/{fname}",
                })
        total_present = sum(len(s) for s in per_view.values())
        logger.info(
            "  [%d/%d] AIFS-SINGLE f%03d (%s) -> %d maps (%d rendered)",
            idx_num, len(fhrs), fhr_val, valid_dt.strftime("%Y-%m-%d %HZ"), total_present, new_cnt,
        )

    if workers <= 1 or len(fhrs) <= 1:
        if projectors is None:
            projectors = {} if nv == "arctic_polar" else build_projectors(view_arg, include_prefectures=include_prefectures)
        if logos is None:
            logos = MapTemplateCache()
        if want_arctic and arctic_proj is None:
            arctic_proj = build_arctic_projector()
        eff_arctic = arctic_proj if want_arctic else None
        for idx, fhr in enumerate(fhrs, start=1):
            _prefetch_single(fhr)
            fhr_val, per_view, new_cnt = _render_aifs_single_step(
                projectors, eff_arctic, logos, ymd, cyc, init_dt, fhr, cache_dir, run_dir,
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
            initargs=(view_arg, include_prefectures, want_arctic),
        ) as pool:
            pending: list[Any] = []
            for fhr in fhrs:
                _prefetch_single(fhr)
                job = (ymd, cyc, init_dt, fhr, cache_dir, run_dir, img_format, allowed_slugs, skip_existing)
                pending.append(pool.submit(_worker_aifs_single, job))

            for fut in as_completed(pending):
                completed_count += 1
                fhr_val, per_view, new_cnt = fut.result()
                _record_step(fhr_val, per_view, new_cnt, completed_count)

        for vname in views_manifest:
            for slug in views_manifest[vname]:
                views_manifest[vname][slug].sort(key=lambda item: item["fhr"])

    return {
        "model": "aifs-single",
        "run_tag": run_tag,
        "init_utc": init_dt.strftime("%Y-%m-%dT%H:%MZ"),
        "max_fhr": max(fhrs) if fhrs else 0,
        "views": views_manifest,
    }


def _ep_cache_has_keys(path: Path, fhr: int, allowed_slugs: set[str] | None = None) -> bool:
    if not path.exists():
        return False
    with np.load(path, allow_pickle=False) as ld:
        return _required_aifs_ens_ep_keys(fhr, allowed_slugs).issubset(ld.files)


def process_aifs_ens(
    projectors: dict[str, BaseEuropeProjector] | None,
    logos: MapTemplateCache | None,
    ymd: str,
    cyc: str,
    fhrs: list[int],
    max_fhr: int,
    ens_part: str,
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

    allowed_slugs = set(only_slugs) if only_slugs is not None else None
    nv = normalize_view_arg(view_arg)
    view_names = _view_names_for_arg(projectors, view_arg)
    views_manifest: dict[str, dict[str, Any]] = {vname: {} for vname in view_names}

    if not view_names:
        return {
            "model": "aifs-ens",
            "run_tag": run_tag,
            "init_utc": init_dt.strftime("%Y-%m-%dT%H:%MZ"),
            "max_fhr": max(fhrs) if fhrs else 0,
            "views": views_manifest,
        }

    # --- Stream A: -ep.grib2 (Mean, Spread, Anomalies, Frost/Wind/24h Precip Probabilities) ---
    if ens_part in ("both", "ep"):
        logger.info(
            "=== Processing ECMWF AIFS-ENS v2 [-ep] run %s (%d steps, views=%s, workers=%d, format=%s) ===",
            run_tag, len(fhrs), view_names, workers, img_format,
        )
        for vname in view_names:
            for slug in AIFS_ENS_EP_SLUGS:
                if allowed_slugs is not None and slug not in allowed_slugs:
                    continue
                if slug == "precip24h_prob":
                    views_manifest[vname]["precip24h_prob"] = {
                        "thresholds": {thr_slug: [] for _, thr_slug, _ in PROB_THRESHOLDS}
                    }
                elif slug == "wind10m_prob":
                    views_manifest[vname]["wind10m_prob"] = {
                        "thresholds": {thr_slug: [] for _, thr_slug, _, _ in WIND_PROB_THRESHOLDS}
                    }
                else:
                    views_manifest[vname][slug] = []

        need_remote_ep = not cache_only and any(
            not _ep_cache_has_keys(cache_dir / f"nh_aifs-ens_ep_{ymd}_{cyc}z_f{fhr:03d}.npz", fhr, allowed_slugs)
            for fhr in fhrs
        )
        ep_indexes = _load_ep_indexes(ymd, cyc, max(fhrs) if fhrs else max_fhr) if need_remote_ep else None

        def _record_ep_step(fhr_val: int, per_view: dict[str, Any], new_cnt: int, idx_num: int) -> None:
            valid_dt = init_dt + dt.timedelta(hours=fhr_val)
            fname = f"f{fhr_val:03d}{ext}"
            start_fhr = fhr_val - 24
            total_present = 0
            for vname, vinfo in per_view.items():
                for slug in vinfo["slugs"]:
                    views_manifest[vname][slug].append({
                        "fhr": fhr_val,
                        "valid_utc": valid_dt.strftime("%Y-%m-%dT%H:%MZ"),
                        "path": f"{run_tag}/{vname}/aifs-ens/{slug}/{fname}",
                    })
                    total_present += 1
                for thr_slug in vinfo["prob_thrs"]:
                    views_manifest[vname]["precip24h_prob"]["thresholds"][thr_slug].append({
                        "fhr": fhr_val,
                        "start_fhr": start_fhr,
                        "end_fhr": fhr_val,
                        "valid_utc": valid_dt.strftime("%Y-%m-%dT%H:%MZ"),
                        "path": f"{run_tag}/{vname}/aifs-ens/precip24h_prob/{thr_slug}/{fname}",
                    })
                    total_present += 1
                for thr_slug in vinfo["wind_thrs"]:
                    views_manifest[vname]["wind10m_prob"]["thresholds"][thr_slug].append({
                        "fhr": fhr_val,
                        "valid_utc": valid_dt.strftime("%Y-%m-%dT%H:%MZ"),
                        "path": f"{run_tag}/{vname}/aifs-ens/wind10m_prob/{thr_slug}/{fname}",
                    })
                    total_present += 1
                if vinfo["refreshed_precip6h"]:
                    views_manifest[vname].setdefault("precip6h_mean", []).append({
                        "fhr": fhr_val,
                        "valid_utc": valid_dt.strftime("%Y-%m-%dT%H:%MZ"),
                        "path": f"{run_tag}/{vname}/aifs-ens/precip6h_mean/{fname}",
                    })
                    total_present += 1
            logger.info(
                "  [%d/%d] AIFS-ENS [-ep] f%03d (%s) -> %d maps (%d rendered)",
                idx_num, len(fhrs), fhr_val, valid_dt.strftime("%Y-%m-%d %HZ"), total_present, new_cnt,
            )

        if workers <= 1 or len(fhrs) <= 1:
            if projectors is None:
                projectors = {} if nv == "arctic_polar" else build_projectors(view_arg, include_prefectures=include_prefectures)
            if logos is None:
                logos = MapTemplateCache()
            for idx, fhr in enumerate(fhrs, start=1):
                fetch_aifs_ens_ep_nh(
                    ep_indexes, ymd, cyc, fhr, cache_dir, cache_only=cache_only, allowed_slugs=allowed_slugs,
                )
                fhr_val, per_view, new_cnt = _render_aifs_ens_ep_step(
                    projectors, logos, ymd, cyc, init_dt, fhr, cache_dir, run_dir,
                    img_format, allowed_slugs, skip_existing,
                )
                _record_ep_step(fhr_val, per_view, new_cnt, idx)
        else:
            ctx = mp.get_context("spawn")
            completed_count = 0
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=ctx,
                initializer=_init_render_worker,
                initargs=(view_arg, include_prefectures, False),
            ) as pool:
                pending: list[Any] = []
                for fhr in fhrs:
                    fetch_aifs_ens_ep_nh(
                        ep_indexes, ymd, cyc, fhr, cache_dir, cache_only=cache_only, allowed_slugs=allowed_slugs,
                    )
                    job = (ymd, cyc, init_dt, fhr, cache_dir, run_dir, img_format, allowed_slugs, skip_existing)
                    pending.append(pool.submit(_worker_aifs_ens_ep, job))

                for fut in as_completed(pending):
                    completed_count += 1
                    fhr_val, per_view, new_cnt = fut.result()
                    _record_ep_step(fhr_val, per_view, new_cnt, completed_count)

            for vname in views_manifest:
                for slug, sec in views_manifest[vname].items():
                    if isinstance(sec, list):
                        sec.sort(key=lambda item: item["fhr"])
                    elif isinstance(sec, dict) and "thresholds" in sec:
                        sort_k = "end_fhr" if slug == "precip24h_prob" else "fhr"
                        for thr_list in sec["thresholds"].values():
                            thr_list.sort(key=lambda item: item[sort_k])

    # --- Stream B: 51-member byte-range `tp` & `sf` stream ---
    stream_b_scope = AIFS_ENS_SNOW_SF_SLUGS if ens_part == "sf" else AIFS_ENS_TP_SLUGS
    active_tp_list = [s for s in stream_b_scope if allowed_slugs is None or s in allowed_slugs]
    active_tp_set = set(active_tp_list)
    want_tp_stream = ens_part in ("both", "tp", "sf") and bool(active_tp_set)

    if want_tp_stream:
        tp_fhrs = [f for f in fhrs if f >= 6]
        logger.info(
            "=== Processing ECMWF AIFS-ENS v2 [51-member tp/sf] run %s (%d precip/snow steps) ===",
            run_tag, len(tp_fhrs),
        )
        for vname in view_names:
            for slug in active_tp_list:
                views_manifest[vname][slug] = []

        need_tp = bool(set(AIFS_ENS_PRECIP_TP_SLUGS) & active_tp_set)
        need_sf = bool(set(AIFS_ENS_SNOW_SF_SLUGS) & active_tp_set)
        cur_params = tuple([p for p, ok in (("tp", need_tp), ("sf", need_sf)) if ok])
        p6_params = tuple([p for p, s in (("tp", "precip6h_mean"), ("sf", "snow6h_mean")) if s in active_tp_set])
        p24_params = tuple([p for p, s in (("tp", "precip24h_mean"), ("sf", "snow24h_mean")) if s in active_tp_set])

        def _record_tp_step(fhr_val: int, per_view: dict[str, list[str]], new_cnt: int, idx_num: int) -> None:
            valid_dt = init_dt + dt.timedelta(hours=fhr_val)
            fname = f"f{fhr_val:03d}{ext}"
            total_present = 0
            for vname, slugs_present in per_view.items():
                for slug in slugs_present:
                    views_manifest[vname][slug].append({
                        "fhr": fhr_val,
                        "valid_utc": valid_dt.strftime("%Y-%m-%dT%H:%MZ"),
                        "path": f"{run_tag}/{vname}/aifs-ens/{slug}/{fname}",
                    })
                    total_present += 1
            logger.info(
                "  [%d/%d] AIFS-ENS [51m tp/sf] f%03d (%s) -> %d maps (%d rendered)",
                idx_num, len(tp_fhrs), fhr_val, valid_dt.strftime("%Y-%m-%d %HZ"), total_present, new_cnt,
            )

        def _prefetch_tp_deps(fhr: int) -> None:
            fetch_aifs_ens_member_vars_nh(ymd, cyc, fhr, cur_params, cache_dir, cache_only=cache_only)
            if fhr > 6 and p6_params:
                fetch_aifs_ens_member_vars_nh(ymd, cyc, fhr - 6, p6_params, cache_dir, cache_only=cache_only)
            if fhr > 24 and p24_params:
                fetch_aifs_ens_member_vars_nh(ymd, cyc, fhr - 24, p24_params, cache_dir, cache_only=cache_only)

        if workers <= 1 or len(tp_fhrs) <= 1:
            if projectors is None:
                projectors = {} if nv == "arctic_polar" else build_projectors(view_arg, include_prefectures=include_prefectures)
            if logos is None:
                logos = MapTemplateCache()
            for idx, fhr in enumerate(tp_fhrs, start=1):
                _prefetch_tp_deps(fhr)
                fhr_val, per_view, new_cnt = _render_aifs_ens_tp_step(
                    projectors, logos, ymd, cyc, init_dt, fhr, cache_dir, run_dir,
                    img_format, allowed_slugs, skip_existing, active_tp_set,
                )
                _record_tp_step(fhr_val, per_view, new_cnt, idx)
        else:
            ctx = mp.get_context("spawn")
            completed_count = 0
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=ctx,
                initializer=_init_render_worker,
                initargs=(view_arg, include_prefectures, False),
            ) as pool:
                pending_tp: list[Any] = []
                for fhr in tp_fhrs:
                    _prefetch_tp_deps(fhr)
                    job = (ymd, cyc, init_dt, fhr, cache_dir, run_dir, img_format, allowed_slugs, skip_existing, active_tp_set)
                    pending_tp.append(pool.submit(_worker_aifs_ens_tp, job))

                for fut in as_completed(pending_tp):
                    completed_count += 1
                    fhr_val, per_view, new_cnt = fut.result()
                    _record_tp_step(fhr_val, per_view, new_cnt, completed_count)

            for vname in view_names:
                for slug in active_tp_list:
                    if slug in views_manifest[vname]:
                        views_manifest[vname][slug].sort(key=lambda item: item["fhr"])

    return {
        "model": "aifs-ens",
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
        description="Generate Europe & Arctic Polar gallery (ECMWF AIFS Single v2 & AIFS-ENS v2 up to 360h, CC BY 4.0)."
    )
    parser.add_argument("--model", choices=["aifs-single", "aifs-ens", "both"], default="both")
    parser.add_argument(
        "--ens-part",
        choices=["both", "ep", "tp", "sf"],
        default="both",
        help="For aifs-ens: `ep` (-ep.grib2 mean/spread/prob/anom), `tp` (51-member precip+snow), `sf` (snow only), or `both`",
    )
    add_common_gallery_args(
        parser,
        default_max_fhr_help="Max forecast hour (default: native full horizon 360h)",
        view_choices=["all", "both", "europe_zoom", "euro_atlantic", "greece_zoom", "arctic_polar", "europe", "greece"],
    )
    args = parser.parse_args()

    if args.cache_only and not (args.date and args.cycle):
        raise ValueError("--cache-only requires explicit --date YYYYMMDD and --cycle 00|06|12|18.")

    only_slugs: list[str] | None = None
    allowed_set: set[str] | None = None
    valid_all_slugs = set(AIFS_SINGLE_SLUGS) | set(AIFS_ENS_ALL_SLUGS)
    if args.only_slugs:
        raw_slugs = [s.strip() for s in args.only_slugs.split(",") if s.strip()]
        invalid = [s for s in raw_slugs if s not in valid_all_slugs]
        if invalid:
            raise ValueError(f"Unknown --only-slugs values: {invalid}. Valid slugs: {sorted(valid_all_slugs)}")
        only_slugs = raw_slugs
        allowed_set = set(only_slugs)

    models = ["aifs-single", "aifs-ens"] if args.model == "both" else [args.model]
    workers = max(1, int(args.workers))
    include_prefectures = not args.no_prefectures
    nv = normalize_view_arg(args.view)
    want_arctic_for_single = (
        "aifs-single" in models
        and nv in ("all", "arctic_polar")
        and (only_slugs is None or "polar_vortex_10hpa" in only_slugs)
    )

    projectors: dict[str, BaseEuropeProjector] | None = None
    arctic_proj: ArcticPolarProjector | None = None
    logos: MapTemplateCache | None = None
    if workers <= 1:
        logger.info("Initializing projectors (%s) & Natural Earth 50m/10m assets...", args.view)
        if nv == "arctic_polar":
            projectors = {}
            arctic_proj = build_arctic_projector()
        else:
            projectors = build_projectors(args.view, include_prefectures=include_prefectures)
            arctic_proj = build_arctic_projector() if want_arctic_for_single else None
        logos = MapTemplateCache()
    else:
        logger.info("Using %d spawn workers for projectors (%s)...", workers, args.view)

    processed_pairs: list[tuple[str, str, str]] = []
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
        part = args.ens_part if m == "aifs-ens" else "both"
        ymd, cyc = resolve_ecmwf_cycle(
            m, args.date, args.cycle, check_max_fhr,
            auto_target=args.auto_target_cycle, ens_part=part,
        )
        run_tag = f"{ymd}_{cyc}z"
        cache_dir = args.out_root / "cache" / run_tag
        explicit_run = bool(args.date and args.cycle)

        has_local = (
            _has_complete_aifs_single_cache(cache_dir, ymd, cyc, fhrs, allowed_slugs=allowed_set)
            if m == "aifs-single"
            else _has_complete_aifs_ens_cache(cache_dir, ymd, cyc, fhrs, part, allowed_slugs=allowed_set)
        )
        if args.cache_only:
            logger.info("[%s] --cache-only mode for %s (skipping ECMWF readiness check).", m, run_tag)
        elif explicit_run and has_local:
            logger.info("[%s] Using complete local cache for %s (skipping ECMWF readiness check).", m, run_tag)
        elif args.wait:
            wait_for_ecmwf_cycle(m, ymd, cyc, check_max_fhr, args.poll_seconds, args.wait_timeout_minutes, part)
        elif not is_ecmwf_ready(m, ymd, cyc, check_max_fhr, part):
            raise FileNotFoundError(
                f"{m} run {ymd} {cyc}Z ({check_max_fhr}h, part={part}) is not ready on ECMWF Open Data yet; pass --wait to poll."
            )

        if m == "aifs-single":
            payload = process_aifs_single(
                projectors, arctic_proj, logos, ymd, cyc, fhrs, args.out_root,
                view_arg=args.view,
                include_prefectures=include_prefectures,
                workers=workers,
                img_format=args.format,
                only_slugs=only_slugs,
                skip_existing=args.skip_existing,
                cache_only=args.cache_only,
            )
        else:
            payload = process_aifs_ens(
                projectors, logos, ymd, cyc, fhrs, check_max_fhr, part, args.out_root,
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
        processed_pairs.append((run_tag, m, part))

    if args.clean_cache:
        for rt, m, part in processed_pairs:
            if m == "aifs-ens" and part == "ep":
                removed = clean_model_cache(args.out_root, rt, m, subprefix="ep")
            elif m == "aifs-ens" and part == "sf":
                removed = clean_model_cache(args.out_root, rt, m, subprefix="sf")
            elif m == "aifs-ens" and part == "tp":
                removed = (
                    clean_model_cache(args.out_root, rt, m, subprefix="tp")
                    + clean_model_cache(args.out_root, rt, m, subprefix="sf")
                )
            else:
                removed = clean_model_cache(args.out_root, rt, m)
            logger.info("Cleaned %d %s cache files in cache/%s.", removed, m, rt)

    if args.keep_runs is not None:
        prune_old_runs(args.out_root, args.keep_runs)


if __name__ == "__main__":
    main()
