#!/usr/bin/env python3
"""
Shared File I/O, HTTP Byte-Range Slicing/Coalescing, Safe Cache Cleanup,
and CLI Argument Helpers for the Europe Synoptic Gallery.
"""

import argparse
import os
import threading
from pathlib import Path
from typing import Any, Callable, TypeVar

import numpy as np

from .chrome import SUPPORTED_IMG_FORMATS
from .grid import DEFAULT_OUT_ROOT

T = TypeVar("T")


def atomic_savez(path: Path, compressed: bool = False, **arrays: Any) -> None:
    """Atomically write an `.npz` cache file (uncompressed by default for fast local scratch I/O)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.tmp.{os.getpid()}.{threading.get_ident()}.npz")
    try:
        if compressed:
            np.savez_compressed(tmp_path, **arrays)
        else:
            np.savez(tmp_path, **arrays)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def merge_atomic_savez(path: Path, new_arrays: dict[str, np.ndarray], compressed: bool = False) -> dict[str, np.ndarray]:
    """Merge `new_arrays` onto existing cached `.npz` arrays so partial `--only-slugs` runs preserve prior keys."""
    merged: dict[str, np.ndarray] = {}
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as loaded:
                for k in loaded.files:
                    merged[k] = loaded[k]
        except Exception:
            merged = {}
    merged.update(new_arrays)
    atomic_savez(path, compressed=compressed, **merged)
    return merged


def default_worker_count() -> int:
    """Scale default render workers safely against MemAvailable minus ~900 MB headroom (~1.0 GB per spawn worker)."""
    cpus = os.cpu_count() or 1
    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
        for line in meminfo.splitlines():
            if line.startswith("MemAvailable:"):
                avail_mb = int(line.split()[1]) // 1024
                return max(1, min(4, cpus, (avail_mb - 900) // 1000))
    except Exception:
        pass
    return 1


def should_render(slug: str, out_path: Path, allowed_slugs: set[str] | None, skip_existing: bool) -> bool:
    if allowed_slugs is not None and slug not in allowed_slugs:
        return False
    if skip_existing and out_path.exists() and out_path.stat().st_size > 0:
        return False
    return True


def coalesce_byte_ranges(
    items: list[T],
    get_start: Callable[[T], int],
    get_end: Callable[[T], int | None],
) -> list[list[T]]:
    """Sort byte-range items by start offset and merge strictly contiguous byte runs."""
    if not items:
        return []
    ordered = sorted(items, key=get_start)
    groups: list[list[T]] = []
    for item in ordered:
        if not groups:
            groups.append([item])
            continue
        prev_end = get_end(groups[-1][-1])
        if prev_end is not None and get_start(item) == prev_end + 1:
            groups[-1].append(item)
        else:
            groups.append([item])
    return groups


def extract_range_slice(
    status_code: int,
    buf: bytes,
    g_start: int,
    g_end: int | None,
    rec_start: int,
    rec_end: int | None,
    verify_grib: bool = True,
) -> bytes:
    """
    Safely slice a single GRIB record from either a `206 Partial Content` range payload
    or a full-file `200 OK` fallback payload (if an upstream mirror/proxy ignores `Range`),
    verifying exact length and `GRIB...7777` framing when requested.
    """
    if status_code == 206:
        rel_start = rec_start - g_start
        rel_end = (rec_end - g_start) + 1 if rec_end is not None else None
    elif status_code == 200:
        rel_start = rec_start
        rel_end = (rec_end + 1) if rec_end is not None else None
    else:
        raise RuntimeError(f"Unexpected HTTP status {status_code} for byte-range slice")

    if rel_start < 0 or rel_start >= len(buf):
        raise RuntimeError(f"Invalid slice start={rel_start} for buffer len={len(buf)} (HTTP {status_code})")

    if rel_end is not None:
        if rel_end > len(buf):
            raise RuntimeError(
                f"Truncated HTTP {status_code} response: needed byte {rel_end}, got {len(buf)}"
            )
        msg = buf[rel_start:rel_end]
        expected_len = (rec_end - rec_start) + 1  # type: ignore[operator]
        if len(msg) != expected_len:
            raise RuntimeError(f"Slice length mismatch: expected {expected_len}, got {len(msg)}")
    else:
        msg = buf[rel_start:]

    if verify_grib and (len(msg) < 8 or msg[:4] != b"GRIB" or msg[-4:] != b"7777"):
        raise RuntimeError(f"Corrupt GRIB2 framing in extracted slice (len={len(msg)})")

    return msg


def clean_model_cache(out_root: Path, run_tag: str, model: str, subprefix: str | None = None) -> int:
    """
    Delete ONLY `nh_<model>_*.npz` (or `nh_<model>_<subprefix>_*.npz` when `subprefix`
    is set, e.g. `'ep'`, `'tp'`, `'sf'`) cache files for `<run_tag>`, preserving sibling
    model/stream caches during overlapping cron runs, and remove `<run_tag>` cache dir
    only if empty.
    """
    cache_dir = out_root / "cache" / run_tag
    if not cache_dir.is_dir():
        return 0
    prefix = f"nh_{model}_{subprefix}_" if subprefix else f"nh_{model}_"
    removed = 0
    for p in list(cache_dir.iterdir()):
        if p.is_file() and p.name.startswith(prefix) and p.name.endswith(".npz"):
            try:
                p.unlink()
                removed += 1
            except OSError:
                pass
    try:
        cache_dir.rmdir()  # Only succeeds when empty
    except OSError:
        pass
    return removed


def add_common_gallery_args(
    parser: argparse.ArgumentParser,
    default_max_fhr_help: str,
    view_choices: list[str],
) -> None:
    """Register shared CLI options across NOAA and ECMWF Europe gallery generators."""
    parser.add_argument("--view", choices=view_choices, default="all")
    parser.add_argument("--date", type=str, default=None, help="Run date YYYYMMDD (UTC)")
    parser.add_argument("--cycle", type=str, default=None, help="Run cycle: 00, 06, 12, or 18")
    parser.add_argument("--auto-latest", action="store_true", help="Auto-detect newest available run upstream")
    parser.add_argument("--auto-target-cycle", action="store_true", help="Compute expected cycle for cron and wait if --wait is set")
    parser.add_argument("--max-fhr", type=int, default=None, help=default_max_fhr_help)
    parser.add_argument("--step-fhr", type=int, default=6, help="Forecast step in hours (default: 6)")
    parser.add_argument("--only-fhrs", type=str, default=None, help="Comma-separated fhrs for testing (e.g. 0,24,120)")
    parser.add_argument("--only-slugs", type=str, default=None, help="Comma-separated map slugs to render")
    parser.add_argument("--workers", type=int, default=default_worker_count(), help="Worker processes for rendering")
    parser.add_argument("--format", choices=list(SUPPORTED_IMG_FORMATS), default="png8", help="Image format (default: png8)")
    parser.add_argument("--skip-existing", action="store_true", help="Skip rendering outputs that already exist")
    parser.add_argument("--clean-cache", action="store_true", help="Delete this model's cache/<run_tag>/nh_<model>_*.npz after completion")
    parser.add_argument("--keep-runs", type=int, default=None, help="Keep only newest N YYYYMMDD_CCz directories")
    parser.add_argument("--no-prefectures", action="store_true", help="Disable Greek prefecture borders on greece_zoom")
    parser.add_argument("--no-update-latest", action="store_true", help="Do not update latest_<model>.json")
    parser.add_argument("--force-latest", action="store_true", help="Overwrite latest_<model>.json even if backfilling")
    parser.add_argument("--cache-only", action="store_true", help="Render strictly from local cache (requires --date and --cycle)")
    parser.add_argument("--wait", action="store_true", help="Poll upstream until run reaches horizon")
    parser.add_argument("--poll-seconds", type=int, default=180, help="Seconds between readiness checks when --wait is set")
    parser.add_argument("--wait-timeout-minutes", type=int, default=180, help="Max wait minutes before failing")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
