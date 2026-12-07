#!/usr/bin/env python3
"""
Automated 4-View UKMO Global 10 km HD Gallery Generator (`00Z` & `12Z` ONLY)
---------------------------------------------------------------------------------
Source: Met Office Unified Model Global Deterministic 10 km (`gl_det`, AWS S3 `eu-west-2`)
License: British Crown copyright, the Met Office, CC BY-SA 4.0 ($0.00 cost)

Schedules & Views (ALL 4 views render the full 56-map UKMO HD parameter suite: 55 forecast maps + static model topography):
  1. `europe_zoom` (1600x1450 px, 2 hPa MSLP, 56 maps):
     - Every 3h from 0h to 72h, every 6h from 78h to 144h (37 steps + static model topography)
  2. `euro_atlantic` (1600x1180 px, 5 hPa MSLP Polar Stereographic verbatim template, 56 maps):
     - Every 3h from 0h to 72h, every 6h from 78h to 144h (37 steps + static model topography)
  3. `greece_zoom` & `north_greece_zoom` (1600x1450 px, 1 hPa MSLP, 56 maps, 1:10m vectors):
     - Every 1h from 0h to 48h, every 3h from 51h to 96h, every 6h from 102h to 120h (69 steps + static model topography)

Bandwidth & Speed Optimization:
  - HTTP byte-range chunk reading on HDF5-backed NetCDF4 files (downloading only
    the widest required `[128 x 128]` chunks and slicing Europe & Greece in RAM).
  - Thread-local HTTP session pooling, O(1) incremental precipitation accumulation,
    cached 4-level streamlines with PolyCollection darts, spawn multiprocessing,
    and atomic PNG-8 / PNG / WebP image output.
"""

import argparse
import atexit
import datetime as dt
import gc
import io
import logging
import math
import multiprocessing
import os
import re
import shutil
import threading
import time
import zlib
from collections import OrderedDict, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, as_completed, wait
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from scipy.ndimage import gaussian_filter

from ukmo_hd import (
    ALL_SLUGS,
    DEFAULT_OUT_ROOT,
    EA_COL_END,
    EA_COL_START,
    EA_CX_END,
    EA_CX_START,
    EA_CY_END,
    EA_CY_START,
    EA_LAT0,
    EA_NX,
    EA_NY,
    EA_ROW_END,
    EA_ROW_START,
    EU_COL_END,
    EU_COL_START,
    EU_CX_END,
    EU_CX_START,
    EU_CY_END,
    EU_CY_START,
    EU_IN_EA_C0,
    EU_IN_EA_C1,
    EU_IN_EA_R0,
    EU_IN_EA_R1,
    EU_LAT0,
    EU_NX,
    EU_NY,
    EU_ROW_END,
    EU_ROW_START,
    GR_COL_END,
    GR_COL_START,
    GR_CX_END,
    GR_CX_START,
    GR_CY_END,
    GR_CY_START,
    GR_IN_EA_C0,
    GR_IN_EA_C1,
    GR_IN_EA_R0,
    GR_IN_EA_R1,
    GR_IN_EU_C0,
    GR_IN_EU_C1,
    GR_IN_EU_R0,
    GR_IN_EU_R1,
    GR_LAT0,
    GR_NX,
    GR_NY,
    GR_ROW_END,
    GR_ROW_START,
    RENDERER_REGISTRY,
    SUPPORTED_IMG_FORMATS,
    UKMO_CHUNK,
    UKMO_DLAT,
    UKMO_DLON,
    BaseUkmoProjector,
    MapTemplateCache,
    accum_hours_for_slug,
    build_projectors,
    can_render_slug,
    compute_streamline_cache,
    default_europe_fhrs,
    default_greece_fhrs,
    image_ext_for_format,
    precip_period_for_view,
    project_ukmo_fields,
    render_topography,
    required_streamline_tags_for_slugs,
    required_subgrid_keys_for_slugs,
    write_ukmo_manifest,
)

logger = logging.getLogger("ukmo_hd")

UKMO_S3_BASE = "https://met-office-atmospheric-model-data.s3.eu-west-2.amazonaws.com/global-deterministic-10km"
CACHE_SCHEMA_VERSION = 4

# 21 pressure levels (top-down 150..1000 hPa in Pa) covering 0-6 km AGL shear even over 6367 m peaks & 850-500 50 hPa steering
ALL_PL_LEVELS_PA = [
    15000.0, 17500.0, 20000.0, 25000.0, 30000.0, 35000.0, 40000.0, 45000.0,
    50000.0, 55000.0, 60000.0, 65000.0, 70000.0, 75000.0, 80000.0, 85000.0,
    90000.0, 92500.0, 95000.0, 97500.0, 100000.0,
]
FREEZE_LEVELS_PA = [p for p in ALL_PL_LEVELS_PA if p >= 40000.0]
ALL_PL_WIND_PA = list(ALL_PL_LEVELS_PA)
VV_LEVELS_PA = [85000.0, 70000.0, 50000.0]
FREEZE_SLICE_IDX = [i for i, p in enumerate(ALL_PL_LEVELS_PA) if p >= 40000.0]
GR_PL_RH_SLICE_IDX = [i for i, p in enumerate(FREEZE_LEVELS_PA) if 50000.0 <= p <= 85000.0]
RH_850_500_LEVELS_PA = [FREEZE_LEVELS_PA[i] for i in GR_PL_RH_SLICE_IDX]

BASE_CACHE_REQUIRED = {
    "z500_dam", "z850_dam", "z925_dam", "thick_850_1000_m", "thick_925_1000_m",
    "mslp_hpa", "t850_c", "t925_c", "t2m_c", "tw2m_c",
    "u10", "v10", "u300", "v300", "u500", "v500", "u700", "v700", "u850", "v850",
    "zfreeze_m", "zwbz_m", "rh850_pct", "rh700_pct", "rh500_pct", "rh_850_500_pct",
}
PREV_CACHE_REQUIRED = BASE_CACHE_REQUIRED | {
    "mlcape_jkg", "theta_e850_c", "vort850_1e5", "vort700_1e5", "vort500_1e5",
    "u_mean_850_500", "v_mean_850_500", "shear06_u", "shear06_v",
}
EXTRA_CACHE_REQUIRED = {
    "cloud_total_pct", "cloud_low_pct", "cloud_mid_pct", "cloud_high_pct",
    "cloud_conv_pct", "cloud_below1000ft_pct", "fog_pct", "vis_km",
    "mlcin_jkg", "vv850_cms", "vv700_cms", "vv500_cms",
    "swe_mm", "solar_wm2",
}
V2_DERIVED_REQUIRED = {
    "td2m_c", "rh2m_pct",
    "lapse_700_500_ckm", "lapse_850_500_ckm",
    "shear01_u", "shear01_v", "shear03_u", "shear03_v",
    "tadv850_kh", "pva500_1e9",
}
ALL_CACHE_REQUIRED = PREV_CACHE_REQUIRED | EXTRA_CACHE_REQUIRED | V2_DERIVED_REQUIRED
SUBGRID_LAT0 = {"ea": EA_LAT0, "eu": EU_LAT0, "gr": GR_LAT0}

SUBGRID_SPECS: dict[str, dict[str, int]] = {
    "ea": {
        "cy0": EA_CY_START, "cy1": EA_CY_END, "cx0": EA_CX_START, "cx1": EA_CX_END,
        "r0": EA_ROW_START, "r1": EA_ROW_END, "c0": EA_COL_START, "c1": EA_COL_END,
        "ny": EA_NY, "nx": EA_NX,
    },
    "eu": {
        "cy0": EU_CY_START, "cy1": EU_CY_END, "cx0": EU_CX_START, "cx1": EU_CX_END,
        "r0": EU_ROW_START, "r1": EU_ROW_END, "c0": EU_COL_START, "c1": EU_COL_END,
        "ny": EU_NY, "nx": EU_NX,
    },
    "gr": {
        "cy0": GR_CY_START, "cy1": GR_CY_END, "cx0": GR_CX_START, "cx1": GR_CX_END,
        "r0": GR_ROW_START, "r1": GR_ROW_END, "c0": GR_COL_START, "c1": GR_COL_END,
        "ny": GR_NY, "nx": GR_NX,
    },
}

STREAMLINE_SLUGS = {
    "rh_850_500", "rh850", "rh700", "rh500",
    "wind850", "wind700", "wind500", "wind_850_500",
    "vort850", "vort700", "vort500", "tadv_850",
}

_THREAD_LOCAL = threading.local()
_SESSIONS_LOCK = threading.Lock()
_ALL_SESSIONS: list[requests.Session] = []


# ---------------------------------------------------------------------------
# Thread-Local Session Pool & Atomic Cache Serialization
# ---------------------------------------------------------------------------
def _new_session() -> requests.Session:
    sess = requests.Session()
    adapter = HTTPAdapter(pool_connections=12, pool_maxsize=12)
    sess.mount("https://", adapter)
    sess.headers.update({"User-Agent": "UKMO-HD-Gallery/1.0"})
    return sess


def _get_thread_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = _new_session()
        _THREAD_LOCAL.session = sess
        with _SESSIONS_LOCK:
            _ALL_SESSIONS.append(sess)
    return sess


def _close_all_sessions() -> None:
    with _SESSIONS_LOCK:
        for sess in _ALL_SESSIONS:
            try:
                sess.close()
            except Exception:
                pass
        _ALL_SESSIONS.clear()


atexit.register(_close_all_sessions)


def _atomic_savez(path: Path, **arrays: Any) -> None:
    """Write compressed `.npz` atomically via an open binary temp file + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        with open(tmp_path, "wb") as fh:
            np.savez_compressed(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Fast Paged HTTP Range File & HDF5 Chunk Coalescer
# ---------------------------------------------------------------------------
class PagedHttpRangeFile(io.RawIOBase):
    """Seekable read-only file-like object over HTTP `Range` with bounded 256 KB LRU page cache."""

    def __init__(
        self,
        session: requests.Session,
        url: str,
        page_size: int = 262144,
        timeout: int = 45,
        max_pages: int = 64,
    ) -> None:
        self.session = session
        self.url = url
        self.page_size = page_size
        self.timeout = timeout
        self.max_pages = max(1, int(max_pages))
        self._pos = 0
        self._size: int | None = None
        self._pages: OrderedDict[int, bytes] = OrderedDict()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def _ensure_size(self) -> int:
        if self._size is None:
            self._fetch_page(0)
        assert self._size is not None
        return self._size

    def _cache_page(self, page_idx: int, data: bytes) -> None:
        self._pages[page_idx] = data
        self._pages.move_to_end(page_idx)
        while len(self._pages) > self.max_pages:
            self._pages.popitem(last=False)

    def _fetch_page(self, page_idx: int) -> bytes:
        cached = self._pages.get(page_idx)
        if cached is not None:
            self._pages.move_to_end(page_idx)
            return cached
        start = page_idx * self.page_size
        end = start + self.page_size - 1
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                resp = self.session.get(
                    self.url,
                    headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                    timeout=self.timeout,
                )
                if resp.status_code == 206:
                    cr = resp.headers.get("Content-Range", "")
                    if cr:
                        if not cr.lower().startswith(f"bytes {start}-"):
                            raise RuntimeError(f"Unexpected Content-Range '{cr}' (wanted start {start}) at {self.url}")
                        if "/" in cr:
                            tot_str = cr.rsplit("/", 1)[1].strip()
                            if tot_str.isdigit():
                                self._size = int(tot_str)
                    data = resp.content
                    if self._size is not None:
                        if start >= self._size:
                            return b""
                        expected_len = min(self.page_size, self._size - start)
                        if len(data) != expected_len:
                            raise RuntimeError(
                                f"Truncated HTTP 206 page ({len(data)} != {expected_len}) at {self.url}"
                            )
                    elif len(data) > self.page_size or (len(data) == 0 and start == 0):
                        raise RuntimeError(f"Unexpected HTTP 206 page length {len(data)} at {self.url}")
                    self._cache_page(page_idx, data)
                    return data
                if resp.status_code == 200:
                    full_body = resp.content
                    self._size = len(full_body)
                    if start >= self._size:
                        return b""
                    data = full_body[start : end + 1]
                    self._cache_page(page_idx, data)
                    return data
                if resp.status_code == 416:
                    cr = resp.headers.get("Content-Range", "")
                    if "/" in cr:
                        tot_str = cr.rsplit("/", 1)[1].strip()
                        if tot_str.isdigit():
                            self._size = int(tot_str)
                    return b""
                if resp.status_code in (403, 404):
                    raise FileNotFoundError(f"HTTP {resp.status_code} at {self.url}")
                last_exc = RuntimeError(f"HTTP {resp.status_code} at {self.url}")
            except FileNotFoundError:
                raise
            except Exception as exc:
                last_exc = exc
            time.sleep(min(10.0, 1.5 * (2**attempt)))
        assert last_exc is not None
        raise last_exc

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_SET:
            self._pos = max(0, offset)
        elif whence == os.SEEK_CUR:
            self._pos = max(0, self._pos + offset)
        elif whence == os.SEEK_END:
            self._pos = max(0, self._ensure_size() + offset)
        else:
            raise ValueError(f"Invalid whence: {whence}")
        return self._pos

    def readinto(self, b: bytearray | memoryview) -> int:
        mv = memoryview(b).cast("B")
        n = len(mv)
        if n == 0:
            return 0
        if self._size is not None and self._pos >= self._size:
            return 0
        out_off = 0
        while out_off < n:
            if self._size is not None and self._pos >= self._size:
                break
            p_idx = self._pos // self.page_size
            p_off = self._pos % self.page_size
            page = self._fetch_page(p_idx)
            if p_off >= len(page):
                break
            take = min(n - out_off, len(page) - p_off)
            mv[out_off : out_off + take] = page[p_off : p_off + take]
            self._pos += take
            out_off += take
            if len(page) < self.page_size:
                break
        return out_off

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = max(0, self._ensure_size() - self._pos)
        buf = bytearray(size)
        n = self.readinto(buf)
        return bytes(buf[:n])


def _coalesce_and_fetch_chunks(
    session: requests.Session,
    url: str,
    chunk_infos: list[tuple[tuple[int, int, int], int, int]],
    gap_limit: int = 65536,
    max_span: int = 8 * 1024 * 1024,
) -> dict[tuple[int, int, int], bytes]:
    """Coalesce nearby HDF5 chunk byte offsets into minimal HTTP Range requests."""
    if not chunk_infos:
        return {}
    ordered = sorted(chunk_infos, key=lambda x: x[1])
    groups: list[list[tuple[tuple[int, int, int], int, int]]] = []
    for item in ordered:
        if not groups:
            groups.append([item])
            continue
        g_start = groups[-1][0][1]
        prev_end = groups[-1][-1][1] + groups[-1][-1][2]
        cand_end = item[1] + item[2]
        if (item[1] - prev_end) <= gap_limit and (cand_end - g_start) <= max_span:
            groups[-1].append(item)
        else:
            groups.append([item])

    raw_chunks: dict[tuple[int, int, int], bytes] = {}
    for grp in groups:
        g_start = grp[0][1]
        g_end = grp[-1][1] + grp[-1][2] - 1
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                resp = session.get(
                    url,
                    headers={"Range": f"bytes={g_start}-{g_end}", "Accept-Encoding": "identity"},
                    timeout=60,
                )
                expected_len = g_end - g_start + 1
                if resp.status_code == 206:
                    cr = resp.headers.get("Content-Range", "")
                    if cr and not cr.lower().startswith(f"bytes {g_start}-"):
                        raise RuntimeError(f"Unexpected Content-Range '{cr}' (wanted start {g_start}) at {url}")
                    buf = resp.content
                    if len(buf) < expected_len:
                        raise RuntimeError(
                            f"Truncated HTTP 206 chunk span ({len(buf)} < {expected_len}) at {url}"
                        )
                    for key, off, ln in grp:
                        rel = off - g_start
                        chunk_b = buf[rel : rel + ln]
                        if len(chunk_b) != ln:
                            raise RuntimeError(f"Short chunk slice ({len(chunk_b)} != {ln}) at {url}")
                        raw_chunks[key] = chunk_b
                    break
                if resp.status_code == 200:
                    # Server ignored Range header and sent full entity starting at byte 0
                    buf = resp.content
                    if len(buf) < g_end + 1:
                        raise RuntimeError(
                            f"Truncated HTTP 200 full body ({len(buf)} < {g_end + 1}) at {url}"
                        )
                    for key, off, ln in grp:
                        chunk_b = buf[off : off + ln]
                        if len(chunk_b) != ln:
                            raise RuntimeError(f"Short chunk slice ({len(chunk_b)} != {ln}) at {url}")
                        raw_chunks[key] = chunk_b
                    break
                last_exc = RuntimeError(f"HTTP {resp.status_code} chunk range at {url}")
            except Exception as exc:
                last_exc = exc
            time.sleep(min(10.0, 1.5 * (2**attempt)))
        else:
            assert last_exc is not None
            raise last_exc
    return raw_chunks


def _read_h5_dataset_subgrid(
    f: h5py.File,
    session: requests.Session | None,
    url: str | None,
    var_name: str,
    subgrid: str,
    level_pa_list: list[float] | None = None,
) -> np.ndarray:
    sp = SUBGRID_SPECS[subgrid]
    ny, nx = sp["ny"], sp["nx"]
    ds = f[var_name]
    chunks = ds.chunks
    dtype = np.dtype(ds.dtype)
    is_3d = ds.ndim == 3

    if is_3d:
        assert level_pa_list is not None
        pressures = [float(p) for p in f["pressure"][:]]
        p_idxs = [pressures.index(float(lp)) for lp in level_pa_list]
    else:
        p_idxs = [0]

    fill_val = float(ds.fillvalue) if ds.fillvalue is not None else np.nan
    clean_fill_nan = math.isfinite(fill_val) and abs(fill_val) > 1e20

    # Strict guard on fast direct compressed-chunk path:
    # only bypass h5py filter pipeline when dataset is unshuffled little-endian float32 gzip with no CF packing.
    fast_ok = (
        session is not None
        and url is not None
        and chunks is not None
        and chunks[-2:] == (UKMO_CHUNK, UKMO_CHUNK)
        and dtype == np.dtype("<f4")
        and ds.compression == "gzip"
        and not bool(ds.shuffle)
        and not bool(ds.fletcher32)
        and ds.scaleoffset is None
        and "scale_factor" not in ds.attrs
        and "add_offset" not in ds.attrs
    )

    if fast_ok:
        assert session is not None and url is not None
        chunk_reqs: list[tuple[tuple[int, int, int], int, int]] = []
        sparse_keys: set[tuple[int, int, int]] = set()
        fallback_needed = False

        for li, pi in enumerate(p_idxs):
            for cy in range(sp["cy0"], sp["cy1"]):
                for cx in range(sp["cx0"], sp["cx1"]):
                    coord = (pi, cy * UKMO_CHUNK, cx * UKMO_CHUNK) if is_3d else (cy * UKMO_CHUNK, cx * UKMO_CHUNK)
                    info = ds.id.get_chunk_info_by_coord(coord)
                    if info.byte_offset is None or info.size == 0:
                        sparse_keys.add((li, cy, cx))
                    elif info.filter_mask != 0:
                        fallback_needed = True
                        break
                    else:
                        chunk_reqs.append(((li, cy, cx), int(info.byte_offset), int(info.size)))
                if fallback_needed:
                    break
            if fallback_needed:
                break

        if not fallback_needed:
            expected_bytes = UKMO_CHUNK * UKMO_CHUNK * 4
            out = np.empty((len(p_idxs), ny, nx), dtype=np.float32) if is_3d else np.empty((ny, nx), dtype=np.float32)
            raw_map = _coalesce_and_fetch_chunks(session, url, chunk_reqs)
            sparse_fill = np.nan if clean_fill_nan else fill_val
            for li in range(len(p_idxs)):
                for cy in range(sp["cy0"], sp["cy1"]):
                    ry = (cy - sp["cy0"]) * UKMO_CHUNK
                    for cx in range(sp["cx0"], sp["cx1"]):
                        rx = (cx - sp["cx0"]) * UKMO_CHUNK
                        key = (li, cy, cx)
                        if key in sparse_keys:
                            block = np.full((UKMO_CHUNK, UKMO_CHUNK), sparse_fill, dtype=np.float32)
                        else:
                            decomp = zlib.decompress(raw_map[key])
                            if len(decomp) != expected_bytes:
                                fallback_needed = True
                                break
                            block = np.frombuffer(decomp, dtype="<f4").reshape(UKMO_CHUNK, UKMO_CHUNK)
                            if clean_fill_nan and np.any(block == fill_val):
                                block = np.where(block == fill_val, np.nan, block).astype(np.float32)
                        if is_3d:
                            out[li, ry : ry + UKMO_CHUNK, rx : rx + UKMO_CHUNK] = block
                        else:
                            out[ry : ry + UKMO_CHUNK, rx : rx + UKMO_CHUNK] = block
                    if fallback_needed:
                        break
                if fallback_needed:
                    break
            if not fallback_needed:
                return out

    # Safe generic h5py hyperslab fallback (handles shuffle, fletcher32, packing, arbitrary chunking)
    if is_3d:
        out = np.empty((len(p_idxs), ny, nx), dtype=np.float32)
        for li, pi in enumerate(p_idxs):
            out[li] = np.asarray(ds[pi, sp["r0"] : sp["r1"], sp["c0"] : sp["c1"]], dtype=np.float32)
    else:
        out = np.asarray(ds[sp["r0"] : sp["r1"], sp["c0"] : sp["c1"]], dtype=np.float32)

    if clean_fill_nan:
        out = np.where(out == fill_val, np.nan, out).astype(np.float32)
    if "scale_factor" in ds.attrs:
        out = (out * float(np.asarray(ds.attrs["scale_factor"]).flat[0])).astype(np.float32)
    if "add_offset" in ds.attrs:
        out = (out + float(np.asarray(ds.attrs["add_offset"]).flat[0])).astype(np.float32)
    return out


def read_ukmo_nc_subgrid(
    session: requests.Session,
    url: str,
    var_name: str,
    subgrid: str,
    level_pa_list: list[float] | None = None,
) -> np.ndarray:
    """
    Download ONLY the Euro-Atlantic (`768x1408`), Europe (`640x896`), or Greece (`256x256`) HDF5 chunks.
    Returns float32 `(ny, nx)` for 2D variables or `(len(level_pa_list), ny, nx)` for 3D pressure variables.
    """
    with PagedHttpRangeFile(session, url) as hf:
        with h5py.File(hf, "r") as f:
            return _read_h5_dataset_subgrid(f, session, url, var_name, subgrid, level_pa_list)


def _read_vv_masked_cms(session: requests.Session, url: str, subgrid: str) -> np.ndarray:
    """Read 850/700/500 hPa upward air velocity (`cm/s`) in one HDF5 open, masking below-surface-pressure points."""
    with PagedHttpRangeFile(session, url) as hf:
        with h5py.File(hf, "r") as f:
            w_ms = _read_h5_dataset_subgrid(f, session, url, "upward_air_velocity", subgrid, VV_LEVELS_PA)
            fl = _read_h5_dataset_subgrid(f, session, url, "flag", subgrid, VV_LEVELS_PA)
    return np.where(fl > 0.5, np.nan, w_ms * 100.0).astype(np.float32)


# ---------------------------------------------------------------------------
# URL Builders, Readiness & Strict 00Z/12Z Cycle Resolution
# ---------------------------------------------------------------------------
def build_ukmo_url(ymd: str, cyc: str, fhr: int, param: str) -> str:
    init_dt = dt.datetime.strptime(f"{ymd}{cyc}", "%Y%m%d%H").replace(tzinfo=dt.timezone.utc)
    valid_dt = init_dt + dt.timedelta(hours=fhr)
    init_tag = init_dt.strftime("%Y%m%dT%H00Z")
    valid_tag = valid_dt.strftime("%Y%m%dT%H00Z")
    return f"{UKMO_S3_BASE}/{init_tag}/{valid_tag}-PT{fhr:04d}H00M-{param}.nc"


def is_ukmo_ready(session: requests.Session, ymd: str, cyc: str, check_fhr: int) -> bool:
    if cyc not in ("00", "12"):
        return False
    probe_params = [
        "pressure_at_mean_sea_level",
        "geopotential_height_on_pressure_levels",
        "wind_vertical_velocity_on_pressure_levels",
        "CIN_mixed_layer_lowest_500m",
        "radiation_flux_in_shortwave_total_downward_at_surface",
    ]
    if check_fhr >= 1:
        probe_params.append("precipitation_accumulation-PT01H" if check_fhr <= 54 else "precipitation_accumulation-PT03H")
    if check_fhr >= 54 and check_fhr % 6 == 0:
        probe_params.append("wind_gust_at_10m_max-PT06H")

    for param in probe_params:
        url = build_ukmo_url(ymd, cyc, check_fhr, param)
        try:
            r = session.head(url, timeout=15)
            if r.status_code != 200:
                return False
        except Exception:
            return False
    return True


def resolve_ukmo_cycle(
    session: requests.Session,
    date_arg: str | None,
    cycle_arg: str | None,
    check_fhr: int,
    auto_target: bool,
) -> tuple[str, str]:
    if bool(date_arg) != bool(cycle_arg):
        raise ValueError("Both --date YYYYMMDD and --cycle 00|12 must be provided together.")
    if date_arg and cycle_arg:
        cyc = f"{int(cycle_arg):02d}"
        if cyc not in ("00", "12"):
            raise ValueError(f"UKMO HD supports ONLY 00Z and 12Z runs (got --cycle {cycle_arg}).")
        return date_arg, cyc

    now_utc = dt.datetime.now(dt.timezone.utc)
    if auto_target:
        # 00Z and 12Z typically finish by ~T+6h30m; find expected 12-hourly anchor
        cand_dt = now_utc - dt.timedelta(hours=6.5)
        cyc_hr = 12 if cand_dt.hour >= 12 else 0
        target_dt = cand_dt.replace(hour=cyc_hr, minute=0, second=0, microsecond=0)
        return target_dt.strftime("%Y%m%d"), f"{target_dt.hour:02d}"

    base_hr = 12 if now_utc.hour >= 12 else 0
    anchor = now_utc.replace(hour=base_hr, minute=0, second=0, microsecond=0)
    for step_back in range(0, 6):
        cand = anchor - dt.timedelta(hours=12 * step_back)
        ymd = cand.strftime("%Y%m%d")
        cyc = f"{cand.hour:02d}"
        if is_ukmo_ready(session, ymd, cyc, check_fhr):
            return ymd, cyc
    raise RuntimeError(f"Could not find an available UKMO 00Z/12Z cycle up to PT{check_fhr:04d}H00M on AWS S3")


def wait_for_ukmo_cycle(
    session: requests.Session, ymd: str, cyc: str, check_fhr: int, poll_seconds: int, timeout_minutes: int,
) -> None:
    deadline = time.time() + timeout_minutes * 60.0
    while True:
        if is_ukmo_ready(session, ymd, cyc, check_fhr):
            logger.info("[UKMO-HD] Run %s %sZ (PT%04dH00M) is READY on AWS S3.", ymd, cyc, check_fhr)
            return
        remaining = deadline - time.time()
        if remaining <= 0:
            raise TimeoutError(f"Timed out waiting for UKMO-HD {ymd} {cyc}Z (f{check_fhr:03d})")
        sleep_s = min(float(poll_seconds), remaining)
        logger.info("[UKMO-HD] %s %sZ not yet complete; polling again in %.0fs...", ymd, cyc, sleep_s)
        time.sleep(sleep_s)


# ---------------------------------------------------------------------------
# Meteorological & Mathematical Computations
# ---------------------------------------------------------------------------
def _wspd_wdir_to_uv(wspd_ms: np.ndarray, wdir_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rad = np.radians(wdir_deg)
    u = (-wspd_ms * np.sin(rad)).astype(np.float32)
    v = (-wspd_ms * np.cos(rad)).astype(np.float32)
    return u, v


def compute_relative_vorticity_1e5(u: np.ndarray, v: np.ndarray, lat0_deg: float) -> np.ndarray:
    """Compute exact spherical relative vorticity (10^-5 s^-1) on the native lon-lat subgrid."""
    ny = u.shape[0]
    lat_deg = lat0_deg + np.arange(ny, dtype=np.float64) * UKMO_DLAT
    lat_rad = np.radians(np.clip(lat_deg, -88.5, 88.5))[:, None]
    cos_phi = np.cos(lat_rad)
    dlat_rad = math.radians(UKMO_DLAT)
    dlon_rad = math.radians(UKMO_DLON)

    dv_dlon = np.gradient(v.astype(np.float64), dlon_rad, axis=1)
    du_cos_dlat = np.gradient(u.astype(np.float64) * cos_phi, dlat_rad, axis=0)
    zeta = (dv_dlon - du_cos_dlat) / (6371000.0 * cos_phi)
    zeta = np.where(np.abs(lat_deg[:, None]) > 88.5, 0.0, zeta)
    return (zeta * 1e5).astype(np.float32)


def compute_horizontal_advection(
    u: np.ndarray, v: np.ndarray, scalar: np.ndarray, lat0_deg: float,
) -> np.ndarray:
    """Compute exact spherical horizontal advection `-V · grad(scalar)` (units/s) on native lon-lat grid."""
    ny = scalar.shape[0]
    lat_deg = lat0_deg + np.arange(ny, dtype=np.float64) * UKMO_DLAT
    lat_rad = np.radians(np.clip(lat_deg, -88.5, 88.5))[:, None]
    cos_phi = np.cos(lat_rad)
    dlat_rad = math.radians(UKMO_DLAT)
    dlon_rad = math.radians(UKMO_DLON)

    s64 = scalar.astype(np.float64)
    ds_dlon = np.gradient(s64, dlon_rad, axis=1)
    ds_dlat = np.gradient(s64, dlat_rad, axis=0)
    adv = -(u.astype(np.float64) * ds_dlon / (6371000.0 * cos_phi) + v.astype(np.float64) * ds_dlat / 6371000.0)
    return np.where(np.abs(lat_deg[:, None]) > 88.5, 0.0, adv).astype(np.float32)


def compute_theta_e_bolton_c(t_c: np.ndarray, rh_pct: np.ndarray, p_hpa: float = 850.0) -> np.ndarray:
    """Compute equivalent potential temperature (degC) via exact Bolton (1980) Eq. 24 + Eq. 39."""
    tc = np.asarray(t_c, dtype=np.float64)
    tk = tc + 273.15
    rh_frac = np.clip(np.asarray(rh_pct, dtype=np.float64) / 100.0, 0.005, 1.0)

    es = 6.112 * np.exp((17.67 * tc) / (tc + 243.5))
    e = np.minimum(rh_frac * es, 0.98 * p_hpa)
    r = 0.62198 * e / np.maximum(p_hpa - e, 10.0)
    tl = 1.0 / (1.0 / np.maximum(tk - 55.0, 5.0) - np.log(rh_frac) / 2840.0) + 55.0
    th_dl = tk * np.power(1000.0 / np.maximum(p_hpa - e, 10.0), 0.2854) * np.power(tk / tl, 0.28 * r)
    theta_e_k = th_dl * np.exp((3036.0 / tl - 1.78) * r * (1.0 + 0.448 * r))
    return (theta_e_k - 273.15).astype(np.float32)


def compute_dewpoint_c(t_c: np.ndarray, rh_frac: np.ndarray) -> np.ndarray:
    """Compute dewpoint temperature (degC) consistent with Alduchov & Eskridge (1996) Magnus coefficients."""
    tc = np.asarray(t_c, dtype=np.float64)
    rh = np.clip(np.asarray(rh_frac, dtype=np.float64), 0.005, 1.0)
    gamma = (17.625 * tc) / (243.04 + tc) + np.log(rh)
    td = (243.04 * gamma) / (17.625 - gamma)
    return np.minimum(td, tc).astype(np.float32)


def compute_lapse_rate_ckm(
    t_lo_k: np.ndarray, z_lo_m: np.ndarray, t_hi_k: np.ndarray, z_hi_m: np.ndarray,
) -> np.ndarray:
    """Compute environmental temperature lapse rate `-dT/dz` (degC/km) between two levels."""
    dz_km = np.maximum((z_hi_m.astype(np.float64) - z_lo_m.astype(np.float64)) / 1000.0, 0.05)
    return (-(t_hi_k.astype(np.float64) - t_lo_k.astype(np.float64)) / dz_km).astype(np.float32)


def compute_trapezoidal_pressure_weights(
    levels_pa: list[float],
    p_min_pa: float = 50000.0,
    p_max_pa: float = 85000.0,
) -> tuple[list[int], np.ndarray]:
    """Return `(selected_indices, normalized_weights)` for hydrostatic trapezoidal integration across `[p_min, p_max]`."""
    idxs = [i for i, p in enumerate(levels_pa) if p_min_pa <= p <= p_max_pa]
    pairs = sorted(((levels_pa[i], i) for i in idxs), key=lambda x: x[0])
    p_vals = np.asarray([p for p, _ in pairs], dtype=np.float64)
    weights = np.zeros(len(pairs), dtype=np.float64)
    for k in range(len(pairs) - 1):
        dp = p_vals[k + 1] - p_vals[k]
        weights[k] += 0.5 * dp
        weights[k + 1] += 0.5 * dp
    weights /= np.maximum(weights.sum(), 1.0)
    return [i for _, i in pairs], weights


def _above_ground_trapezoidal_weights(
    p_vals: np.ndarray,
    z_sel: np.ndarray,
    orog_m: np.ndarray,
) -> np.ndarray:
    """
    Compute exact per-column normalized hydrostatic trapezoidal pressure weights
    strictly over above-ground levels (`z_sel[k] >= orog_m`). Falls back to the
    highest pressure level (`k = 0`) if fewer than two levels lie above terrain.
    """
    n_levs, ny, nx = z_sel.shape
    valid = z_sel.astype(np.float64) >= orog_m.astype(np.float64)[None, :, :]
    w = np.zeros((n_levs, ny, nx), dtype=np.float64)
    for k in range(n_levs - 1):
        dp = float(p_vals[k + 1] - p_vals[k])
        both = valid[k] & valid[k + 1]
        if np.any(both):
            half_dp = 0.5 * dp
            w[k] += np.where(both, half_dp, 0.0)
            w[k + 1] += np.where(both, half_dp, 0.0)
    w_sum = w.sum(axis=0)
    fallback = w_sum <= 0.0
    if np.any(fallback):
        # Single above-ground level (usually highest, k=0) or peak above top of layer
        for k in range(n_levs):
            take = fallback & valid[k]
            if np.any(take):
                w[k] = np.where(take, 1.0, w[k])
                fallback = fallback & ~take
        if np.any(fallback):
            w[0] = np.where(fallback, 1.0, w[0])
        w_sum = w.sum(axis=0)
    return w / np.maximum(w_sum, 1e-12)[None, :, :]


def compute_mass_weighted_mean_scalar(
    cube: np.ndarray,
    levels_pa: list[float],
    p_min_pa: float = 50000.0,
    p_max_pa: float = 85000.0,
    z_cube: np.ndarray | None = None,
    orog_m: np.ndarray | None = None,
) -> np.ndarray:
    """Compute hydrostatic trapezoidal pressure-weighted mean of a 3D scalar cube (excluding underground levels if `z_cube`/`orog_m` given)."""
    sel_idxs, weights = compute_trapezoidal_pressure_weights(levels_pa, p_min_pa, p_max_pa)
    sel = np.stack([cube[i] for i in sel_idxs], axis=0).astype(np.float64)
    if z_cube is not None and orog_m is not None:
        p_vals = np.asarray([levels_pa[i] for i in sel_idxs], dtype=np.float64)
        z_sel = np.stack([z_cube[i] for i in sel_idxs], axis=0)
        w3d = _above_ground_trapezoidal_weights(p_vals, z_sel, orog_m)
        return np.sum(w3d * sel, axis=0).astype(np.float32)
    return np.tensordot(weights, sel, axes=(0, 0)).astype(np.float32)


def compute_mass_weighted_mean_wind(
    u_cube: np.ndarray,
    v_cube: np.ndarray,
    levels_pa: list[float],
    p_min_pa: float = 50000.0,
    p_max_pa: float = 85000.0,
    z_cube: np.ndarray | None = None,
    orog_m: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute hydrostatic trapezoidal pressure-weighted mean `(u, v)` across `[p_min_pa, p_max_pa]` (excluding underground levels if `z_cube`/`orog_m` given)."""
    sel_idxs, weights = compute_trapezoidal_pressure_weights(levels_pa, p_min_pa, p_max_pa)
    sel_u = np.stack([u_cube[i] for i in sel_idxs], axis=0).astype(np.float64)
    sel_v = np.stack([v_cube[i] for i in sel_idxs], axis=0).astype(np.float64)
    if z_cube is not None and orog_m is not None:
        p_vals = np.asarray([levels_pa[i] for i in sel_idxs], dtype=np.float64)
        z_sel = np.stack([z_cube[i] for i in sel_idxs], axis=0)
        w3d = _above_ground_trapezoidal_weights(p_vals, z_sel, orog_m)
        return np.sum(w3d * sel_u, axis=0).astype(np.float32), np.sum(w3d * sel_v, axis=0).astype(np.float32)
    u_mean = np.tensordot(weights, sel_u, axes=(0, 0)).astype(np.float32)
    v_mean = np.tensordot(weights, sel_v, axes=(0, 0)).astype(np.float32)
    return u_mean, v_mean


def compute_shear_0_6km_uv(
    z_cube: np.ndarray,
    u_cube: np.ndarray,
    v_cube: np.ndarray,
    u10: np.ndarray,
    v10: np.ndarray,
    orog_m: np.ndarray,
    target_agl_m: float = 6000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate `(u, v)` linearly in geometric height to `orog_m + target_agl_m` and subtract 10 m wind."""
    z_target = orog_m.astype(np.float32) + np.float32(target_agl_m)
    n_levs, ny, nx = z_cube.shape
    u6 = np.empty((ny, nx), dtype=np.float32)
    v6 = np.empty((ny, nx), dtype=np.float32)
    filled = np.zeros((ny, nx), dtype=bool)

    # ALL_PL_LEVELS_PA is top-down (150..1000 hPa), so z increases as k decreases.
    for k in range(n_levs - 1, 0, -1):
        z_lo = z_cube[k]
        z_hi = z_cube[k - 1]
        m = (~filled) & (z_lo <= z_target) & (z_target <= z_hi)
        if np.any(m):
            frac = (z_target[m] - z_lo[m]) / np.maximum(z_hi[m] - z_lo[m], np.float32(1.0))
            u6[m] = u_cube[k, m] + frac * (u_cube[k - 1, m] - u_cube[k, m])
            v6[m] = v_cube[k, m] + frac * (v_cube[k - 1, m] - v_cube[k, m])
            filled[m] = True

    rem = ~filled
    if np.any(rem):
        above_top = rem & (z_target > z_cube[0])
        u6[above_top] = u_cube[0, above_top]
        v6[above_top] = v_cube[0, above_top]
        below_bot = rem & (~above_top)
        u6[below_bot] = u_cube[-1, below_bot]
        v6[below_bot] = v_cube[-1, below_bot]

    return (u6 - u10).astype(np.float32), (v6 - v10).astype(np.float32)


def _scan_free_atm_zero_m(
    z_m: np.ndarray,
    val_c: np.ndarray,
    sfc_c: np.ndarray,
    orog_m: np.ndarray,
    sea_lvl_c: np.ndarray,
) -> np.ndarray:
    """
    Free-atmosphere top-down highest `0 degC` crossing (m ASL, WMO/ECMWF convention):
      1. Scan 400..1000 hPa top-down (including subsurface pressure levels for continuous synoptics).
      2. If `val[1000] <= 0` and `z[1000] > orog + 1.5` (sea/lowlands under high pressure):
         interpolate toward real `(orog + 1.5, sfc_c)` if `sfc_c > 0`, else `0.0 m`.
      3. If `val[1000] <= 0` and `0 < z[1000] <= orog + 1.5` (subsurface `1000 hPa` under hills):
         interpolate toward virtual sea-level `(0.0, sea_lvl_c)` if `sea_lvl_c > 0`, else `0.0 m`.
      4. If `val[400] > 0`: return `z[400]`. Clamped to `[0.0, 8000.0] m ASL`.
    """
    tc = np.asarray(val_c, dtype=np.float64)
    z64 = np.asarray(z_m, dtype=np.float64)
    oro64 = np.asarray(orog_m, dtype=np.float64)
    sf64 = np.asarray(sfc_c, dtype=np.float64)
    sea64 = np.asarray(sea_lvl_c, dtype=np.float64)

    n_levs, ny, nx = tc.shape
    z_out = np.zeros((ny, nx), dtype=np.float64)
    found = np.zeros((ny, nx), dtype=bool)

    for k in range(n_levs - 1):
        skip_sub_sea = ((z64[k] > oro64 + 1.5) | (z64[k] <= 0.0)) & (z64[k + 1] <= 0.0) & (sf64 > 0.0)
        m = (~found) & (~skip_sub_sea) & (tc[k] <= 0.0) & (tc[k + 1] > 0.0)
        if np.any(m):
            denom = np.maximum(tc[k + 1, m] - tc[k, m], 1e-4)
            frac = (0.0 - tc[k, m]) / denom
            z_out[m] = z64[k, m] + frac * (z64[k + 1, m] - z64[k, m])
            found[m] = True

    rem = ~found
    low_sfc = rem & (z64[-1] > oro64 + 1.5) & (tc[-1] <= 0.0) & (sf64 > 0.0)
    if np.any(low_sfc):
        denom = np.maximum(sf64[low_sfc] - tc[-1, low_sfc], 1e-4)
        frac = (0.0 - tc[-1, low_sfc]) / denom
        z_out[low_sfc] = z64[-1, low_sfc] + frac * ((oro64[low_sfc] + 1.5) - z64[-1, low_sfc])
        found[low_sfc] = True

    rem = ~found
    ug_sea = rem & (z64[-1] <= oro64 + 1.5) & (z64[-1] > 0.0) & (tc[-1] <= 0.0) & (sea64 > 0.0)
    if np.any(ug_sea):
        denom = np.maximum(sea64[ug_sea] - tc[-1, ug_sea], 1e-4)
        frac = (0.0 - tc[-1, ug_sea]) / denom
        z_out[ug_sea] = z64[-1, ug_sea] + frac * (0.0 - z64[-1, ug_sea])
        found[ug_sea] = True

    rem = ~found
    deep_low_sfc = rem & (z64[-1] <= 0.0) & (sf64 > 0.0)
    if np.any(deep_low_sfc):
        z_sfc = oro64 + 1.5
        for k in range(n_levs - 1, -1, -1):
            m = deep_low_sfc & (~found) & (z64[k] > z_sfc) & (tc[k] <= 0.0)
            if np.any(m):
                denom = np.maximum(sf64[m] - tc[k, m], 1e-4)
                frac = (0.0 - tc[k, m]) / denom
                z_out[m] = z64[k, m] + frac * (z_sfc[m] - z64[k, m])
                found[m] = True

    warm_top = (~found) & (tc[0] > 0.0)
    if np.any(warm_top):
        z_out[warm_top] = z64[0, warm_top]

    return np.clip(np.nan_to_num(z_out, nan=0.0), 0.0, 8000.0).astype(np.float32)


def _compute_subsurface_const_w_rh(
    z_m: np.ndarray,
    t_k: np.ndarray,
    rh_frac: np.ndarray,
    orog_m: np.ndarray,
    levels_pa: list[float],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Preserve authentic UKMO `RH` at above-ground levels (`z >= orog_m`), and replace
    subsurface levels (`z < orog_m`) with constant-mixing-ratio `w_base` from the
    lowest above-ground pressure level to prevent artificial moisture inflation under mountains.
    Returns `(rh_cw_cube_float32, w_base_float64)`.
    """
    n_levs, ny, nx = t_k.shape
    p_hpa_3d = (np.asarray(levels_pa, dtype=np.float64) / 100.0)[:, None, None]
    tc_3d = t_k.astype(np.float64) - 273.15
    rh_clip = np.clip(rh_frac.astype(np.float64), 0.005, 1.0)

    eps = 0.62198
    es_3d = 6.1094 * np.exp(17.625 * tc_3d / (tc_3d + 243.04))
    e_3d = np.minimum(rh_clip * es_3d, 0.99 * p_hpa_3d)
    w_3d = eps * e_3d / np.maximum(p_hpa_3d - e_3d, 1.0)

    above = z_m.astype(np.float64) >= orog_m.astype(np.float64)[None, :, :]
    k_base = np.where(above, np.arange(n_levs)[:, None, None], -1).max(axis=0)
    k_safe = np.clip(k_base, 0, n_levs - 1)
    yy, xx = np.indices((ny, nx))
    w_base = w_3d[k_safe, yy, xx]

    e_cw = (w_base[None, :, :] * p_hpa_3d) / (eps + w_base[None, :, :])
    rh_cw = np.clip(e_cw / np.maximum(es_3d, 1e-6), 0.005, 1.0)
    return np.where(above, rh_clip, rh_cw).astype(np.float32), w_base


def compute_freezing_level_m(
    z_m: np.ndarray,
    t_k: np.ndarray,
    t2m_c: np.ndarray,
    orog_m: np.ndarray,
    lapse_k_per_m: float = 0.0065,
) -> np.ndarray:
    """
    Compute free-atmosphere top-down 0 degC altitude (m ASL) across 400–1000 hPa,
    with real `1.5 m` node over lowlands/sea (`z_1000 > orog + 1.5`) and virtual
    ICAO sea-level `(0 m, t0_c)` node under hills where `1000 hPa` is subsurface.
    """
    t_c = t_k.astype(np.float64) - 273.15
    t0_c = t_c[-1] + lapse_k_per_m * z_m[-1].astype(np.float64)
    return _scan_free_atm_zero_m(z_m, t_c, t2m_c, orog_m, t0_c)


def compute_wet_bulb_c(t_k: np.ndarray, rh_frac: np.ndarray, p_pa: np.ndarray) -> np.ndarray:
    """
    Compute exact isobaric psychrometric wet-bulb temperature (degC) solving
    `Lv(Tw)*(ws(Tw) - w) - (cpd + cpv*w)*(T - Tw) = 0` via damped Newton-Raphson.
    """
    tc = np.asarray(t_k, dtype=np.float64) - 273.15
    rh = np.clip(np.asarray(rh_frac, dtype=np.float64), 0.005, 1.0)
    p_hpa = np.maximum(np.asarray(p_pa, dtype=np.float64) / 100.0, 50.0)

    eps = 0.62198
    es_tc = 6.1094 * np.exp(17.625 * tc / (tc + 243.04))
    e_hpa = np.minimum(rh * es_tc, 0.99 * p_hpa)
    w = eps * e_hpa / np.maximum(p_hpa - e_hpa, 1.0)
    ln_r = np.log(np.maximum(e_hpa / 6.1094, 1e-10))
    td = 243.04 * ln_r / (17.625 - ln_r)
    tw = 0.5 * (tc + td)

    cpm = 1005.0 + 1850.0 * w
    for _ in range(8):
        lv = 2.501e6 - 2370.0 * tw
        esw = 6.1094 * np.exp(17.625 * tw / (tw + 243.04))
        denom_p = np.maximum(p_hpa - esw, 1.0)
        ws = eps * esw / denom_p
        des = esw * (17.625 * 243.04) / ((tw + 243.04) ** 2)
        dws = (eps * p_hpa / (denom_p * denom_p)) * des
        fn = lv * (ws - w) - cpm * (tc - tw)
        dfn = lv * dws - 2370.0 * (ws - w) + cpm
        tw = np.clip(tw - fn / np.maximum(dfn, 1e-6), td - 1.0, tc)
    return tw.astype(np.float32)


def compute_surface_pressure_pa(
    z_m: np.ndarray,
    t_k: np.ndarray,
    mslp_hpa: np.ndarray,
    orog_m: np.ndarray,
) -> np.ndarray:
    """Compute surface pressure (Pa) at `orog_m` from log-linear pressure interpolation and MSLP."""
    p_sfc = np.empty_like(orog_m, dtype=np.float32)
    low_mask = orog_m <= z_m[-1]
    if np.any(low_mask):
        t_bot = np.maximum(t_k[-1, low_mask], 200.0)
        p_sfc[low_mask] = (mslp_hpa[low_mask] * 100.0) * np.exp(
            -9.80665 * orog_m[low_mask] / (287.058 * t_bot)
        )

    rem = ~low_mask
    if np.any(rem):
        ln_p_levels = np.log(np.asarray(FREEZE_LEVELS_PA, dtype=np.float32))
        filled = ~rem
        for k in range(len(FREEZE_LEVELS_PA) - 1):
            in_layer = (~filled) & (z_m[k] >= orog_m) & (orog_m >= z_m[k + 1])
            if np.any(in_layer):
                dz = np.maximum(z_m[k, in_layer] - z_m[k + 1, in_layer], 1e-2)
                frac = np.clip((orog_m[in_layer] - z_m[k + 1, in_layer]) / dz, 0.0, 1.0)
                p_sfc[in_layer] = np.exp(ln_p_levels[k + 1] + frac * (ln_p_levels[k] - ln_p_levels[k + 1]))
                filled[in_layer] = True
        if np.any(~filled):
            p_sfc[~filled] = float(FREEZE_LEVELS_PA[0])

    return np.clip(p_sfc, 30000.0, 108000.0).astype(np.float32)


def compute_wet_bulb_zero_m(
    z_m: np.ndarray,
    t_k: np.ndarray,
    rh_frac: np.ndarray,
    t2m_c: np.ndarray,
    rh2m_frac: np.ndarray,
    mslp_hpa: np.ndarray,
    orog_m: np.ndarray,
    zfreeze_m: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute free-atmosphere Wet-Bulb Zero Level (`Tw = 0 degC`, m ASL) using
    constant-mixing-ratio (`const-w`) moisture below terrain, exact `MSLP` virtual
    sea-level node when `1000 hPa` is subsurface, real `1.5 m` screen node over
    lowlands/sea, and enforce `0 <= WBZ <= Freezing Level`. Returns `(zwbz_m, tw2m_c)`.
    """
    p_3d = np.asarray(FREEZE_LEVELS_PA, dtype=np.float32)[:, None, None]
    rh_cw_cube, w_base = _compute_subsurface_const_w_rh(z_m, t_k, rh_frac, orog_m, FREEZE_LEVELS_PA)
    tw_cube_c = compute_wet_bulb_c(t_k, rh_cw_cube, p_3d)
    p_sfc_pa = compute_surface_pressure_pa(z_m, t_k, mslp_hpa, orog_m)
    tw2m_c = compute_wet_bulb_c(t2m_c + np.float32(273.15), rh2m_frac, p_sfc_pa)

    tw0_c = np.full(orog_m.shape, -999.0, dtype=np.float64)
    ug_m = (z_m[-1].astype(np.float64) <= orog_m.astype(np.float64) + 1.5) & (z_m[-1].astype(np.float64) > 0.0) & (tw_cube_c[-1] <= 0.0)
    if np.any(ug_m):
        t0_c = (t_k[-1, ug_m].astype(np.float64) - 273.15) + 0.0065 * z_m[-1, ug_m].astype(np.float64)
        p0_hpa = np.maximum(mslp_hpa[ug_m].astype(np.float64), 500.0)
        es0 = 6.1094 * np.exp(17.625 * t0_c / (t0_c + 243.04))
        e0 = (w_base[ug_m] * p0_hpa) / (0.62198 + w_base[ug_m])
        rh0 = np.clip(e0 / np.maximum(es0, 1e-6), 0.005, 1.0)
        tw0_c[ug_m] = compute_wet_bulb_c(t0_c + 273.15, rh0, p0_hpa * 100.0).astype(np.float64)

    zwbz_m = _scan_free_atm_zero_m(z_m, tw_cube_c, tw2m_c, orog_m, tw0_c)
    if zfreeze_m is not None:
        zwbz_m = np.minimum(zwbz_m, zfreeze_m).astype(np.float32)
    return zwbz_m, tw2m_c.astype(np.float32)


def _clean_mlcin_array(raw_cin: np.ndarray, mlcape_jkg: np.ndarray) -> np.ndarray:
    """Preserve real `< -1000 J/kg` CIN when `MLCAPE > 0`, while mapping the `-1000` no-LFC sentinel to `NaN`."""
    no_lfc = (~np.isfinite(raw_cin)) | (np.abs(raw_cin) > 1e6) | (
        np.isclose(raw_cin, -1000.0, atol=0.5) & (mlcape_jkg <= 0.0)
    )
    return np.where(no_lfc, np.nan, np.minimum(raw_cin, 0.0)).astype(np.float32)


def _slice_subgrid(arr: np.ndarray, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    if np.ndim(arr) == 0:
        return arr
    return np.ascontiguousarray(arr[..., r0:r1, c0:c1], dtype=arr.dtype)


def _slice_ea_to_eu(arr: np.ndarray) -> np.ndarray:
    return _slice_subgrid(arr, EU_IN_EA_R0, EU_IN_EA_R1, EU_IN_EA_C0, EU_IN_EA_C1)


def _slice_ea_to_gr(arr: np.ndarray) -> np.ndarray:
    return _slice_subgrid(arr, GR_IN_EA_R0, GR_IN_EA_R1, GR_IN_EA_C0, GR_IN_EA_C1)


def _slice_eu_to_gr(arr: np.ndarray) -> np.ndarray:
    return _slice_subgrid(arr, GR_IN_EU_R0, GR_IN_EU_R1, GR_IN_EU_C0, GR_IN_EU_C1)


# ---------------------------------------------------------------------------
# Cache-Deduplicated Orography, Gust, Prev-Step & O(1) Precip Accumulator
# ---------------------------------------------------------------------------
def fetch_orography_subgrid(session: requests.Session, ymd: str, cyc: str, subgrid: str, cache_dir: Path) -> np.ndarray:
    cache_dir.mkdir(parents=True, exist_ok=True)
    ea_cf = cache_dir / f"orography_ea_{ymd}_{cyc}z.npz"
    if subgrid in ("eu", "gr") and ea_cf.exists():
        with np.load(ea_cf, allow_pickle=False) as ld:
            raw_ea = ld["orog_m"]
        return (_slice_ea_to_eu(raw_ea) if subgrid == "eu" else _slice_ea_to_gr(raw_ea)).copy()
    if subgrid == "gr":
        eu_cf = cache_dir / f"orography_eu_{ymd}_{cyc}z.npz"
        if eu_cf.exists():
            with np.load(eu_cf, allow_pickle=False) as ld:
                return _slice_eu_to_gr(ld["orog_m"]).copy()

    cf = cache_dir / f"orography_{subgrid}_{ymd}_{cyc}z.npz"
    if cf.exists():
        with np.load(cf, allow_pickle=False) as ld:
            return ld["orog_m"]

    url = build_ukmo_url(ymd, cyc, 0, "height_of_orography")
    orog = read_ukmo_nc_subgrid(session, url, "surface_altitude", subgrid)
    _atomic_savez(cf, orog_m=orog)
    return orog


def fetch_orography_gr(session: requests.Session, ymd: str, cyc: str, cache_dir: Path) -> np.ndarray:
    return fetch_orography_subgrid(session, ymd, cyc, "gr", cache_dir)


def _fetch_raw_var_subgrid(
    ymd: str,
    cyc: str,
    step: int,
    pt_tag: str,
    prefix: str,
    arr_key: str,
    param_prefix: str,
    var_name: str,
    scale: float,
    subgrid: str,
    cache_dir: Path,
) -> np.ndarray:
    """Shared deduplicated subgrid cache/slice/fetch helper for PT{01,03,06}H precip and gust files."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    ea_cf = cache_dir / f"{prefix}_{pt_tag}_ea_{ymd}_{cyc}z_f{step:03d}.npz"
    if subgrid in ("eu", "gr") and ea_cf.exists():
        with np.load(ea_cf, allow_pickle=False) as ld:
            raw_ea = ld[arr_key]
        return (_slice_ea_to_eu(raw_ea) if subgrid == "eu" else _slice_ea_to_gr(raw_ea)).copy()

    if subgrid == "gr":
        eu_cf = cache_dir / f"{prefix}_{pt_tag}_eu_{ymd}_{cyc}z_f{step:03d}.npz"
        if eu_cf.exists():
            with np.load(eu_cf, allow_pickle=False) as ld:
                return _slice_eu_to_gr(ld[arr_key]).copy()

    sub_cf = cache_dir / f"{prefix}_{pt_tag}_{subgrid}_{ymd}_{cyc}z_f{step:03d}.npz"
    if sub_cf.exists():
        with np.load(sub_cf, allow_pickle=False) as ld:
            return ld[arr_key]

    param = f"{param_prefix}-{pt_tag}"
    url = build_ukmo_url(ymd, cyc, step, param)
    arr_raw = read_ukmo_nc_subgrid(_get_thread_session(), url, var_name, subgrid)
    arr_scaled = np.clip(arr_raw * scale, 0.0, None).astype(np.float32)
    _atomic_savez(sub_cf, **{arr_key: arr_scaled})
    return arr_scaled


def _fetch_raw_precip_subgrid(
    ymd: str, cyc: str, step: int, pt_tag: str, subgrid: str, cache_dir: Path,
) -> np.ndarray:
    return _fetch_raw_var_subgrid(
        ymd, cyc, step, pt_tag, "precip", "mm",
        "precipitation_accumulation", "lwe_thickness_of_precipitation_amount", 1000.0, subgrid, cache_dir,
    )


def _fetch_raw_gust_subgrid(
    ymd: str, cyc: str, step: int, pt_tag: str, subgrid: str, cache_dir: Path,
) -> np.ndarray:
    return _fetch_raw_var_subgrid(
        ymd, cyc, step, pt_tag, "gust", "kmh",
        "wind_gust_at_10m_max", "wind_speed_of_gust", 3.6, subgrid, cache_dir,
    )


def _gust_pt01h_cached(ymd: str, cyc: str, step: int, subgrid: str, cache_dir: Path) -> bool:
    candidates = [cache_dir / f"gust_PT01H_ea_{ymd}_{cyc}z_f{step:03d}.npz"]
    if subgrid in ("eu", "gr"):
        candidates.append(cache_dir / f"gust_PT01H_eu_{ymd}_{cyc}z_f{step:03d}.npz")
    if subgrid == "gr":
        candidates.append(cache_dir / f"gust_PT01H_gr_{ymd}_{cyc}z_f{step:03d}.npz")
    return any(p.exists() for p in candidates)


def get_gust6h_max_kmh(
    ymd: str, cyc: str, fhr: int, subgrid: str, cache_dir: Path,
) -> np.ndarray:
    """Compute exact 6-hour rolling maximum 10 m wind gust (km/h) for any fhr >= 6, reusing cached PT01H when present."""
    if fhr >= 54 and fhr % 6 == 0:
        return _fetch_raw_gust_subgrid(ymd, cyc, fhr, "PT06H", subgrid, cache_dir)
    if 6 <= fhr <= 48 and fhr % 3 == 0:
        pt01_jobs = [(h, "PT01H") for h in range(fhr - 5, fhr + 1)]
        if all(_gust_pt01h_cached(ymd, cyc, h, subgrid, cache_dir) for h, _ in pt01_jobs):
            jobs = pt01_jobs
        else:
            jobs = [(fhr - 3, "PT03H"), (fhr, "PT03H")]
    elif fhr >= 6 and fhr % 3 == 0:
        jobs = [(fhr - 3, "PT03H"), (fhr, "PT03H")]
    elif 6 <= fhr <= 48:
        jobs = [(h, "PT01H") for h in range(fhr - 5, fhr + 1)]
    else:
        raise ValueError(f"Unsupported fhr={fhr} for 6h max gust")

    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        parts = list(pool.map(lambda jb: _fetch_raw_gust_subgrid(ymd, cyc, jb[0], jb[1], subgrid, cache_dir), jobs))
    return np.maximum.reduce(parts).astype(np.float32)


class PrecipAccumulator:
    """
    O(1)-per-step incremental precipitation accumulator over contiguous UKMO
    `PT01H` (`1..54h`) and `PT03H` (`57..144h`) buckets with rolling 24h RAM window.
    """

    def __init__(
        self,
        ymd: str,
        cyc: str,
        cache_dir: Path,
        ea_max_fhr: int,
        eu_max_fhr: int,
        gr_max_fhr: int,
    ) -> None:
        self.ymd = ymd
        self.cyc = cyc
        self.cache_dir = cache_dir
        self.ea_max_fhr = ea_max_fhr
        self.eu_max_fhr = eu_max_fhr
        self.gr_max_fhr = gr_max_fhr

        self._cursor_h = 0
        self._cum: dict[str, np.ndarray] = {}
        self._recent: deque[tuple[int, int, str, np.ndarray]] = deque()
        # Compact 256x256 (0.25 MB) hourly Greece slices preserved when collapsing aligned 3h ea/eu triplets
        self._recent_gr_1h: deque[tuple[int, int, np.ndarray]] = deque()
        self._recent_gr_hours: set[int] = set()

    def _widest_for_bucket(self, b_end: int) -> str | None:
        if self.ea_max_fhr >= b_end:
            return "ea"
        if self.eu_max_fhr >= b_end:
            return "eu"
        if self.gr_max_fhr >= b_end:
            return "gr"
        return None

    @staticmethod
    def _slice_to(arr: np.ndarray, src: str, dst: str) -> np.ndarray:
        if src == dst:
            return arr
        if src == "ea" and dst == "eu":
            return _slice_ea_to_eu(arr)
        if src == "ea" and dst == "gr":
            return _slice_ea_to_gr(arr)
        if src == "eu" and dst == "gr":
            return _slice_eu_to_gr(arr)
        raise ValueError(f"Cannot slice {src} -> {dst}")

    def _collapse_completed_3h_triplets(self) -> None:
        """Collapse aligned 3-hour `ea`/`eu` hourly triplets into single 3h arrays (~70 MB RAM saved on `ea`)."""
        items = list(self._recent)
        out: list[tuple[int, int, str, np.ndarray]] = []
        i = 0
        n = len(items)
        changed = False
        while i < n:
            if i + 2 < n:
                s0, e0, w0, a0 = items[i]
                s1, e1, w1, a1 = items[i + 1]
                s2, e2, w2, a2 = items[i + 2]
                if (
                    w0 in ("ea", "eu") and w0 == w1 == w2
                    and (s0 % 3 == 0)
                    and (e0 == s0 + 1) and (s1 == e0) and (e1 == s1 + 1) and (s2 == e1) and (e2 == s2 + 1)
                ):
                    if self.gr_max_fhr > s0:
                        for hs, he, arr_h in ((s0, e0, a0), (s1, e1, a1), (s2, e2, a2)):
                            if hs not in self._recent_gr_hours:
                                self._recent_gr_1h.append((hs, he, self._slice_to(arr_h, w0, "gr").copy()))
                                self._recent_gr_hours.add(hs)
                    summed = (a0 + a1 + a2).astype(np.float32)
                    out.append((s0, e2, w0, summed))
                    i += 3
                    changed = True
                    continue
            out.append(items[i])
            i += 1
        if changed:
            self._recent = deque(out)

    def _trim_recent(self, cutoff: int) -> None:
        while self._recent and self._recent[0][1] <= cutoff:
            self._recent.popleft()
        while self._recent_gr_1h and self._recent_gr_1h[0][1] <= cutoff:
            hs, _, _ = self._recent_gr_1h.popleft()
            self._recent_gr_hours.discard(hs)

    def advance_to(self, target_fhr: int, batch_size: int = 8) -> None:
        if target_fhr <= self._cursor_h:
            return

        pending: list[tuple[int, int, str, str]] = []
        h = self._cursor_h
        while h < target_fhr:
            if h < 54:
                b_start, b_end, pt = h, h + 1, "PT01H"
                h += 1
            else:
                b_start, b_end, pt = h, h + 3, "PT03H"
                h += 3
            wsub = self._widest_for_bucket(b_end)
            if wsub is not None:
                pending.append((b_start, b_end, pt, wsub))

        cutoff = max(0, target_fhr - 24)
        bs = max(1, int(batch_size))
        if pending:
            with ThreadPoolExecutor(max_workers=min(bs, len(pending))) as pool:
                for off in range(0, len(pending), bs):
                    batch = pending[off : off + bs]
                    futs = [
                        pool.submit(_fetch_raw_precip_subgrid, self.ymd, self.cyc, b_end, pt, wsub, self.cache_dir)
                        for _, b_end, pt, wsub in batch
                    ]
                    for (b_start, b_end, _, wsub), fut in zip(batch, futs):
                        arr = fut.result()
                        if wsub not in self._cum:
                            if wsub == "eu" and "ea" in self._cum:
                                self._cum[wsub] = _slice_ea_to_eu(self._cum["ea"]).copy()
                                self._cum[wsub] += arr
                            elif wsub == "gr" and "ea" in self._cum:
                                self._cum[wsub] = _slice_ea_to_gr(self._cum["ea"]).copy()
                                self._cum[wsub] += arr
                            elif wsub == "gr" and "eu" in self._cum:
                                self._cum[wsub] = _slice_eu_to_gr(self._cum["eu"]).copy()
                                self._cum[wsub] += arr
                            else:
                                self._cum[wsub] = arr.copy()
                        else:
                            self._cum[wsub] += arr
                        # Also propagate to narrower subgrid accumulators if already initialized
                        for narrow in ("eu", "gr"):
                            if narrow != wsub and narrow in self._cum:
                                self._cum[narrow] += self._slice_to(arr, wsub, narrow)
                        if b_end > cutoff:
                            self._recent.append((b_start, b_end, wsub, arr))
                    self._collapse_completed_3h_triplets()
                    self._trim_recent(cutoff)

        self._cursor_h = h
        self._trim_recent(cutoff)

    def get_accum_total(self, subgrid: str, fhr: int) -> np.ndarray:
        self.advance_to(fhr)
        if subgrid in self._cum:
            return np.clip(self._cum[subgrid], 0.0, None).astype(np.float32)
        if subgrid == "eu" and "ea" in self._cum:
            return np.clip(_slice_ea_to_eu(self._cum["ea"]), 0.0, None).astype(np.float32)
        if subgrid == "gr":
            if "ea" in self._cum:
                return np.clip(_slice_ea_to_gr(self._cum["ea"]), 0.0, None).astype(np.float32)
            if "eu" in self._cum:
                return np.clip(_slice_eu_to_gr(self._cum["eu"]), 0.0, None).astype(np.float32)
        raise RuntimeError(f"PrecipAccumulator missing subgrid {subgrid} at f{fhr:03d}")

    def get_window_precip(self, subgrid: str, start_h: int, end_h: int) -> np.ndarray:
        self.advance_to(end_h)
        sp = SUBGRID_SPECS[subgrid]
        total = np.zeros((sp["ny"], sp["nx"]), dtype=np.float32)
        covered_hrs: set[int] = set()
        for b_start, b_end, wsub, arr in self._recent:
            if b_start >= start_h and b_end <= end_h:
                total += self._slice_to(arr, wsub, subgrid)
                covered_hrs.update(range(b_start, b_end))
        if subgrid == "gr" and len(covered_hrs) < max(0, end_h - start_h):
            for b_start, b_end, gr_arr in self._recent_gr_1h:
                if b_start >= start_h and b_end <= end_h and b_start not in covered_hrs:
                    total += gr_arr
                    covered_hrs.add(b_start)
        return np.clip(total, 0.0, None).astype(np.float32)


def _load_cached_2d_field(
    ymd: str, cyc: str, fhr: int, field_key: str, subgrid: str, cache_dir: Path,
) -> np.ndarray | None:
    for src in ("ea", "eu", "gr"):
        if src == "eu" and subgrid == "ea":
            continue
        if src == "gr" and subgrid in ("ea", "eu"):
            continue
        cf = cache_dir / f"nh_ukmo_{src}_{ymd}_{cyc}z_f{fhr:03d}.npz"
        if cf.exists():
            with np.load(cf, allow_pickle=False) as loaded:
                if field_key in loaded.files:
                    arr = loaded[field_key]
                    if src == subgrid:
                        return arr.astype(np.float32)
                    if src == "ea" and subgrid == "eu":
                        return _slice_ea_to_eu(arr).astype(np.float32)
                    if src == "ea" and subgrid == "gr":
                        return _slice_ea_to_gr(arr).astype(np.float32)
                    if src == "eu" and subgrid == "gr":
                        return _slice_eu_to_gr(arr).astype(np.float32)
    return None


def _fetch_prev_2d_nc_subgrid(
    ymd: str, cyc: str, fhr: int, param: str, var_name: str, scale: float,
    prefix: str, cache_key: str, subgrid: str, cache_dir: Path,
) -> np.ndarray | None:
    cached = _load_cached_2d_field(ymd, cyc, fhr, cache_key, subgrid, cache_dir)
    if cached is not None:
        return cached
    for src in ("ea", "eu", "gr"):
        if src == "eu" and subgrid == "ea":
            continue
        if src == "gr" and subgrid in ("ea", "eu"):
            continue
        aux_cf = cache_dir / f"{prefix}_{src}_{ymd}_{cyc}z_f{fhr:03d}.npz"
        if aux_cf.exists():
            with np.load(aux_cf, allow_pickle=False) as ld:
                arr = ld[cache_key]
            if src == subgrid:
                return arr
            if src == "ea" and subgrid == "eu":
                return _slice_ea_to_eu(arr).copy()
            if src == "ea" and subgrid == "gr":
                return _slice_ea_to_gr(arr).copy()
            return _slice_eu_to_gr(arr).copy()
    url = build_ukmo_url(ymd, cyc, fhr, param)
    try:
        raw = read_ukmo_nc_subgrid(_get_thread_session(), url, var_name, subgrid)
    except FileNotFoundError:
        return None
    arr = (raw * scale).astype(np.float32)
    _atomic_savez(cache_dir / f"{prefix}_{subgrid}_{ymd}_{cyc}z_f{fhr:03d}.npz", **{cache_key: arr})
    return arr


def get_prev_mslp_hpa(ymd: str, cyc: str, fhr: int, subgrid: str, cache_dir: Path) -> np.ndarray | None:
    if fhr < 0:
        return None
    return _fetch_prev_2d_nc_subgrid(
        ymd, cyc, fhr, "pressure_at_mean_sea_level", "air_pressure_at_sea_level",
        1.0 / 100.0, "aux_mslp", "mslp_hpa", subgrid, cache_dir,
    )


def get_prev_swe_mm(ymd: str, cyc: str, fhr: int, subgrid: str, cache_dir: Path) -> np.ndarray | None:
    if fhr < 0:
        return None
    arr = _fetch_prev_2d_nc_subgrid(
        ymd, cyc, fhr, "snow_depth_water_equivalent", "lwe_thickness_of_surface_snow_amount",
        1000.0, "aux_swe", "swe_mm", subgrid, cache_dir,
    )
    return np.clip(arr, 0.0, None).astype(np.float32) if arr is not None else None


# ---------------------------------------------------------------------------
# Subgrid Field Assembly & Cache Upgrade
# ---------------------------------------------------------------------------
def _populate_derived_scientific_fields(
    out: dict[str, np.ndarray],
    subgrid: str,
    z_all_cube: np.ndarray,
    t_freeze_cube: np.ndarray,
    u_all_cube: np.ndarray,
    v_all_cube: np.ndarray,
    mlcape_jkg: np.ndarray,
    orog_m: np.ndarray,
) -> dict[str, np.ndarray]:
    """Attach MLCAPE, Bolton theta-e, spherical vorticity, advection, lapse rates, and 0-1/0-3/0-6 km shear."""
    lat0_deg = SUBGRID_LAT0[subgrid]
    u_mean_850_500, v_mean_850_500 = compute_mass_weighted_mean_wind(
        u_all_cube, v_all_cube, ALL_PL_WIND_PA, 50000.0, 85000.0, z_cube=z_all_cube, orog_m=orog_m,
    )
    shear01_u, shear01_v = compute_shear_0_6km_uv(
        z_all_cube, u_all_cube, v_all_cube, out["u10"], out["v10"], orog_m, 1000.0,
    )
    shear03_u, shear03_v = compute_shear_0_6km_uv(
        z_all_cube, u_all_cube, v_all_cube, out["u10"], out["v10"], orog_m, 3000.0,
    )
    shear06_u, shear06_v = compute_shear_0_6km_uv(
        z_all_cube, u_all_cube, v_all_cube, out["u10"], out["v10"], orog_m, 6000.0,
    )

    z_freeze_cube = z_all_cube[FREEZE_SLICE_IDX]
    ip_500 = FREEZE_LEVELS_PA.index(50000.0)
    ip_700 = FREEZE_LEVELS_PA.index(70000.0)
    ip_850 = FREEZE_LEVELS_PA.index(85000.0)

    vort500_1e5 = compute_relative_vorticity_1e5(out["u500"], out["v500"], lat0_deg)
    vort500_s = gaussian_filter(vort500_1e5.astype(np.float64), sigma=1.5) * 1e-5
    lat_deg = lat0_deg + np.arange(vort500_s.shape[0], dtype=np.float64) * UKMO_DLAT
    f_cor = (2.0 * 7.292115e-5 * np.sin(np.radians(np.clip(lat_deg, -88.5, 88.5))))[:, None]
    pva500_1e9 = (compute_horizontal_advection(out["u500"], out["v500"], vort500_s + f_cor, lat0_deg) * 1e9).astype(np.float32)
    tadv850_kh = (compute_horizontal_advection(out["u850"], out["v850"], out["t850_c"], lat0_deg) * 3600.0).astype(np.float32)

    out.update({
        "mlcape_jkg": np.clip(mlcape_jkg, 0.0, None).astype(np.float32),
        "theta_e850_c": compute_theta_e_bolton_c(out["t850_c"], out["rh850_pct"], p_hpa=850.0),
        "vort850_1e5": compute_relative_vorticity_1e5(out["u850"], out["v850"], lat0_deg),
        "vort700_1e5": compute_relative_vorticity_1e5(out["u700"], out["v700"], lat0_deg),
        "vort500_1e5": vort500_1e5,
        "u_mean_850_500": u_mean_850_500,
        "v_mean_850_500": v_mean_850_500,
        "shear01_u": shear01_u,
        "shear01_v": shear01_v,
        "shear03_u": shear03_u,
        "shear03_v": shear03_v,
        "shear06_u": shear06_u,
        "shear06_v": shear06_v,
        "lapse_700_500_ckm": compute_lapse_rate_ckm(
            t_freeze_cube[ip_700], z_freeze_cube[ip_700], t_freeze_cube[ip_500], z_freeze_cube[ip_500]
        ),
        "lapse_850_500_ckm": compute_lapse_rate_ckm(
            t_freeze_cube[ip_850], z_freeze_cube[ip_850], t_freeze_cube[ip_500], z_freeze_cube[ip_500]
        ),
        "tadv850_kh": tadv850_kh,
        "pva500_1e9": pva500_1e9,
        "_schema_version": np.int32(CACHE_SCHEMA_VERSION),
    })
    return out


def _build_step_subgrid_fields(
    subgrid: str,
    z_cube: np.ndarray,
    t_cube: np.ndarray,
    rh_raw_cube: np.ndarray,
    wspd10: np.ndarray,
    wdir10: np.ndarray,
    wspd_pl_cube: np.ndarray,
    wdir_pl_cube: np.ndarray,
    mslp_pa: np.ndarray,
    t2m_k: np.ndarray,
    rh2m_raw: np.ndarray,
    mlcape_jkg: np.ndarray,
    orog_m: np.ndarray,
) -> dict[str, np.ndarray]:
    """Assemble the unified field dictionary for all 56 UKMO maps on `ea`, `eu`, or `gr`."""
    z_freeze_cube = z_cube[FREEZE_SLICE_IDX]
    ip_500_f = FREEZE_LEVELS_PA.index(50000.0)
    ip_700_f = FREEZE_LEVELS_PA.index(70000.0)
    ip_850_f = FREEZE_LEVELS_PA.index(85000.0)
    ip_925_f = FREEZE_LEVELS_PA.index(92500.0)
    ip_1000_f = FREEZE_LEVELS_PA.index(100000.0)

    u_pl_cube, v_pl_cube = _wspd_wdir_to_uv(wspd_pl_cube, wdir_pl_cube)
    ip_300_w = ALL_PL_WIND_PA.index(30000.0)
    ip_500_w = ALL_PL_WIND_PA.index(50000.0)
    ip_700_w = ALL_PL_WIND_PA.index(70000.0)
    ip_850_w = ALL_PL_WIND_PA.index(85000.0)

    u10, v10 = _wspd_wdir_to_uv(wspd10, wdir10)
    rh_frac_cube = np.clip(rh_raw_cube, 0.005, 1.0).astype(np.float32)
    rh_pct_cube = np.clip(rh_raw_cube * 100.0, 0.0, 100.0).astype(np.float32)
    mslp_hpa = (mslp_pa / 100.0).astype(np.float32)
    t2m_c = (t2m_k - 273.15).astype(np.float32)
    rh2m_frac = np.clip(rh2m_raw, 0.005, 1.0).astype(np.float32)
    rh2m_pct = np.clip(rh2m_raw * 100.0, 0.0, 100.0).astype(np.float32)
    td2m_c = compute_dewpoint_c(t2m_c, rh2m_frac)

    zfreeze_m = compute_freezing_level_m(z_freeze_cube, t_cube, t2m_c, orog_m)
    zwbz_m, tw2m_c = compute_wet_bulb_zero_m(
        z_freeze_cube, t_cube, rh_frac_cube, t2m_c, rh2m_frac, mslp_hpa, orog_m, zfreeze_m=zfreeze_m
    )
    rh_850_500_pct = np.clip(
        compute_mass_weighted_mean_scalar(
            rh_pct_cube[GR_PL_RH_SLICE_IDX], RH_850_500_LEVELS_PA, 50000.0, 85000.0,
            z_cube=z_freeze_cube[GR_PL_RH_SLICE_IDX], orog_m=orog_m,
        ),
        0.0, 100.0,
    ).astype(np.float32)

    out = {
        "z500_dam": (z_freeze_cube[ip_500_f] / 10.0).astype(np.float32),
        "z850_dam": (z_freeze_cube[ip_850_f] / 10.0).astype(np.float32),
        "z925_dam": (z_freeze_cube[ip_925_f] / 10.0).astype(np.float32),
        "thick_850_1000_m": (z_freeze_cube[ip_850_f] - z_freeze_cube[ip_1000_f]).astype(np.float32),
        "thick_925_1000_m": (z_freeze_cube[ip_925_f] - z_freeze_cube[ip_1000_f]).astype(np.float32),
        "mslp_hpa": mslp_hpa,
        "t850_c": (t_cube[ip_850_f] - 273.15).astype(np.float32),
        "t925_c": (t_cube[ip_925_f] - 273.15).astype(np.float32),
        "t2m_c": t2m_c,
        "tw2m_c": tw2m_c,
        "td2m_c": td2m_c,
        "rh2m_pct": rh2m_pct,
        "u10": u10, "v10": v10,
        "u300": u_pl_cube[ip_300_w], "v300": v_pl_cube[ip_300_w],
        "u500": u_pl_cube[ip_500_w], "v500": v_pl_cube[ip_500_w],
        "u700": u_pl_cube[ip_700_w], "v700": v_pl_cube[ip_700_w],
        "u850": u_pl_cube[ip_850_w], "v850": v_pl_cube[ip_850_w],
        "zfreeze_m": zfreeze_m,
        "zwbz_m": zwbz_m,
        "rh850_pct": rh_pct_cube[ip_850_f],
        "rh700_pct": rh_pct_cube[ip_700_f],
        "rh500_pct": rh_pct_cube[ip_500_f],
        "rh_850_500_pct": rh_850_500_pct,
    }
    return _populate_derived_scientific_fields(
        out, subgrid, z_cube, t_cube, u_pl_cube, v_pl_cube, mlcape_jkg, orog_m,
    )


def _download_extra_fields(
    ymd: str, cyc: str, fhr: int, subgrid: str, mlcape_jkg: np.ndarray,
) -> dict[str, np.ndarray]:
    """Download clouds, fog, visibility, MLCIN, 850/700/500 vertical velocity, SWE, and solar radiation."""
    def _dl(param: str, var_name: str) -> np.ndarray:
        url = build_ukmo_url(ymd, cyc, fhr, param)
        return read_ukmo_nc_subgrid(_get_thread_session(), url, var_name, subgrid)

    def _dl_vv() -> np.ndarray:
        url = build_ukmo_url(ymd, cyc, fhr, "wind_vertical_velocity_on_pressure_levels")
        return _read_vv_masked_cms(_get_thread_session(), url, subgrid)

    with ThreadPoolExecutor(max_workers=6) as pool:
        tasks = {
            "cloud_total": pool.submit(_dl, "cloud_amount_of_total_cloud", "cloud_area_fraction"),
            "cloud_low": pool.submit(_dl, "cloud_amount_of_low_cloud", "low_type_cloud_area_fraction"),
            "cloud_mid": pool.submit(_dl, "cloud_amount_of_medium_cloud", "medium_type_cloud_area_fraction"),
            "cloud_high": pool.submit(_dl, "cloud_amount_of_high_cloud", "high_type_cloud_area_fraction"),
            "cloud_conv": pool.submit(_dl, "cloud_amount_of_total_convective_cloud", "convective_cloud_area_fraction"),
            "cloud_1000ft": pool.submit(
                _dl,
                "cloud_amount_below_1000ft_ASL",
                "cloud_area_fraction_assuming_only_consider_surface_to_1000_feet_asl",
            ),
            "fog": pool.submit(_dl, "fog_fraction_at_screen_level", "fog_area_fraction"),
            "vis_m": pool.submit(_dl, "visibility_at_screen_level", "visibility_in_air"),
            "mlcin": pool.submit(_dl, "CIN_mixed_layer_lowest_500m", "atmosphere_convective_inhibition"),
            "vv_cube": pool.submit(_dl_vv),
            "swe_m": pool.submit(_dl, "snow_depth_water_equivalent", "lwe_thickness_of_surface_snow_amount"),
            "solar": pool.submit(
                _dl,
                "radiation_flux_in_shortwave_total_downward_at_surface",
                "surface_downwelling_shortwave_flux_in_air",
            ),
        }
        raw = {k: fut.result() for k, fut in tasks.items()}

    vv = raw["vv_cube"]
    c1000 = raw["cloud_1000ft"]
    c1000_pct = np.where(np.isnan(c1000), np.nan, np.clip(c1000 * 100.0, 0.0, 100.0)).astype(np.float32)
    return {
        "cloud_total_pct": np.clip(raw["cloud_total"] * 100.0, 0.0, 100.0).astype(np.float32),
        "cloud_low_pct": np.clip(raw["cloud_low"] * 100.0, 0.0, 100.0).astype(np.float32),
        "cloud_mid_pct": np.clip(raw["cloud_mid"] * 100.0, 0.0, 100.0).astype(np.float32),
        "cloud_high_pct": np.clip(raw["cloud_high"] * 100.0, 0.0, 100.0).astype(np.float32),
        "cloud_conv_pct": np.clip(raw["cloud_conv"] * 100.0, 0.0, 100.0).astype(np.float32),
        "cloud_below1000ft_pct": c1000_pct,
        "fog_pct": np.clip(raw["fog"] * 100.0, 0.0, 100.0).astype(np.float32),
        "vis_km": np.clip(raw["vis_m"] / 1000.0, 0.0, None).astype(np.float32),
        "mlcin_jkg": _clean_mlcin_array(raw["mlcin"], mlcape_jkg),
        "vv850_cms": vv[0].astype(np.float32),
        "vv700_cms": vv[1].astype(np.float32),
        "vv500_cms": vv[2].astype(np.float32),
        "swe_mm": np.clip(raw["swe_m"] * 1000.0, 0.0, None).astype(np.float32),
        "solar_wm2": np.clip(raw["solar"], 0.0, None).astype(np.float32),
    }


def _download_subgrid_fields(
    ymd: str, cyc: str, fhr: int, subgrid: str, orog_m: np.ndarray,
) -> dict[str, np.ndarray]:
    def _dl(param: str, var_name: str, levels: list[float] | None = None) -> np.ndarray:
        url = build_ukmo_url(ymd, cyc, fhr, param)
        return read_ukmo_nc_subgrid(_get_thread_session(), url, var_name, subgrid, levels)

    with ThreadPoolExecutor(max_workers=6) as pool:
        tasks = {
            "mslp": pool.submit(_dl, "pressure_at_mean_sea_level", "air_pressure_at_sea_level"),
            "t2m": pool.submit(_dl, "temperature_at_screen_level", "air_temperature"),
            "rh2m": pool.submit(_dl, "relative_humidity_at_screen_level", "relative_humidity"),
            "wspd10": pool.submit(_dl, "wind_speed_at_10m", "wind_speed"),
            "wdir10": pool.submit(_dl, "wind_direction_at_10m", "wind_from_direction"),
            "mlcape": pool.submit(_dl, "CAPE_mixed_layer_lowest_500m", "atmosphere_convective_available_potential_energy"),
            "z_cube": pool.submit(_dl, "geopotential_height_on_pressure_levels", "geopotential_height", ALL_PL_LEVELS_PA),
            "t_cube": pool.submit(_dl, "temperature_on_pressure_levels", "air_temperature", FREEZE_LEVELS_PA),
            "rh_cube": pool.submit(_dl, "relative_humidity_on_pressure_levels", "relative_humidity", FREEZE_LEVELS_PA),
            "wspd_pl": pool.submit(_dl, "wind_speed_on_pressure_levels", "wind_speed", ALL_PL_WIND_PA),
            "wdir_pl": pool.submit(_dl, "wind_direction_on_pressure_levels", "wind_from_direction", ALL_PL_WIND_PA),
        }
        raw = {k: fut.result() for k, fut in tasks.items()}

    out = _build_step_subgrid_fields(
        subgrid, raw["z_cube"], raw["t_cube"], raw["rh_cube"],
        raw["wspd10"], raw["wdir10"], raw["wspd_pl"], raw["wdir_pl"],
        raw["mslp"], raw["t2m"], raw["rh2m"], raw["mlcape"], orog_m,
    )
    out.update(_download_extra_fields(ymd, cyc, fhr, subgrid, out["mlcape_jkg"]))
    return out


def _upgrade_cached_subgrid_fields(
    ymd: str, cyc: str, fhr: int, subgrid: str, orog_m: np.ndarray, existing: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """
    Upgrade a v1/partial cache to v2 without re-downloading cloud/fog/vis/vv/swe/solar
    when `EXTRA_CACHE_REQUIRED` is already present.
    """
    upgraded = dict(existing)

    def _dl(param: str, var_name: str, levels: list[float] | None = None) -> np.ndarray:
        url = build_ukmo_url(ymd, cyc, fhr, param)
        return read_ukmo_nc_subgrid(_get_thread_session(), url, var_name, subgrid, levels)

    schema_ver = int(np.asarray(upgraded.get("_schema_version", 1)).flat[0])
    has_all_prev = PREV_CACHE_REQUIRED.issubset(upgraded.keys())
    has_all_extra = EXTRA_CACHE_REQUIRED.issubset(upgraded.keys())

    # Fast v3 -> v4 upgrade: recompute only above-ground 850-500 hPa layer means (8 pressure levels)
    if schema_ver == 3 and ALL_CACHE_REQUIRED.issubset(upgraded.keys()):
        with ThreadPoolExecutor(max_workers=4) as pool:
            f_z = pool.submit(_dl, "geopotential_height_on_pressure_levels", "geopotential_height", RH_850_500_LEVELS_PA)
            f_rh = pool.submit(_dl, "relative_humidity_on_pressure_levels", "relative_humidity", RH_850_500_LEVELS_PA)
            f_ws = pool.submit(_dl, "wind_speed_on_pressure_levels", "wind_speed", RH_850_500_LEVELS_PA)
            f_wd = pool.submit(_dl, "wind_direction_on_pressure_levels", "wind_from_direction", RH_850_500_LEVELS_PA)
            z_850_500 = f_z.result()
            rh_850_500_pct_cube = np.clip(f_rh.result() * 100.0, 0.0, 100.0).astype(np.float32)
            u_850_500, v_850_500 = _wspd_wdir_to_uv(f_ws.result(), f_wd.result())
        rh_850_500_pct = np.clip(
            compute_mass_weighted_mean_scalar(
                rh_850_500_pct_cube, RH_850_500_LEVELS_PA, 50000.0, 85000.0,
                z_cube=z_850_500, orog_m=orog_m,
            ),
            0.0, 100.0,
        ).astype(np.float32)
        u_mean_850_500, v_mean_850_500 = compute_mass_weighted_mean_wind(
            u_850_500, v_850_500, RH_850_500_LEVELS_PA, 50000.0, 85000.0,
            z_cube=z_850_500, orog_m=orog_m,
        )
        upgraded.update({
            "rh_850_500_pct": rh_850_500_pct,
            "u_mean_850_500": u_mean_850_500,
            "v_mean_850_500": v_mean_850_500,
            "_schema_version": np.int32(CACHE_SCHEMA_VERSION),
        })
        return upgraded

    # Fast v2 -> v4 upgrade: recompute FL/WBZ (+ Tw2m) and above-ground 850-500 hPa layer means
    if schema_ver == 2 and ALL_CACHE_REQUIRED.issubset(upgraded.keys()):
        with ThreadPoolExecutor(max_workers=5) as pool:
            f_z = pool.submit(_dl, "geopotential_height_on_pressure_levels", "geopotential_height", FREEZE_LEVELS_PA)
            f_t = pool.submit(_dl, "temperature_on_pressure_levels", "air_temperature", FREEZE_LEVELS_PA)
            f_rh = pool.submit(_dl, "relative_humidity_on_pressure_levels", "relative_humidity", FREEZE_LEVELS_PA)
            f_ws = pool.submit(_dl, "wind_speed_on_pressure_levels", "wind_speed", RH_850_500_LEVELS_PA)
            f_wd = pool.submit(_dl, "wind_direction_on_pressure_levels", "wind_from_direction", RH_850_500_LEVELS_PA)
            z_freeze_cube = f_z.result()
            t_cube = f_t.result()
            rh_raw_cube = f_rh.result()
            u_850_500, v_850_500 = _wspd_wdir_to_uv(f_ws.result(), f_wd.result())
        rh_frac_cube = np.clip(rh_raw_cube, 0.005, 1.0).astype(np.float32)
        rh_pct_cube = np.clip(rh_raw_cube * 100.0, 0.0, 100.0).astype(np.float32)
        t2m_c = upgraded["t2m_c"]
        rh2m_frac = np.clip(upgraded["rh2m_pct"] / 100.0, 0.005, 1.0).astype(np.float32)
        mslp_hpa = upgraded["mslp_hpa"]
        zfreeze_m = compute_freezing_level_m(z_freeze_cube, t_cube, t2m_c, orog_m)
        zwbz_m, tw2m_c = compute_wet_bulb_zero_m(
            z_freeze_cube, t_cube, rh_frac_cube, t2m_c, rh2m_frac, mslp_hpa, orog_m, zfreeze_m=zfreeze_m
        )
        z_850_500 = z_freeze_cube[GR_PL_RH_SLICE_IDX]
        rh_850_500_pct = np.clip(
            compute_mass_weighted_mean_scalar(
                rh_pct_cube[GR_PL_RH_SLICE_IDX], RH_850_500_LEVELS_PA, 50000.0, 85000.0,
                z_cube=z_850_500, orog_m=orog_m,
            ),
            0.0, 100.0,
        ).astype(np.float32)
        u_mean_850_500, v_mean_850_500 = compute_mass_weighted_mean_wind(
            u_850_500, v_850_500, RH_850_500_LEVELS_PA, 50000.0, 85000.0,
            z_cube=z_850_500, orog_m=orog_m,
        )
        upgraded.update({
            "zfreeze_m": zfreeze_m,
            "zwbz_m": zwbz_m,
            "tw2m_c": tw2m_c,
            "rh_850_500_pct": rh_850_500_pct,
            "u_mean_850_500": u_mean_850_500,
            "v_mean_850_500": v_mean_850_500,
            "_schema_version": np.int32(CACHE_SCHEMA_VERSION),
        })
        return upgraded

    need_v2_recompute = schema_ver < CACHE_SCHEMA_VERSION or not V2_DERIVED_REQUIRED.issubset(upgraded.keys())

    if not has_all_prev or need_v2_recompute:
        with ThreadPoolExecutor(max_workers=6) as pool:
            f_z = pool.submit(_dl, "geopotential_height_on_pressure_levels", "geopotential_height", ALL_PL_LEVELS_PA)
            f_t = pool.submit(_dl, "temperature_on_pressure_levels", "air_temperature", FREEZE_LEVELS_PA)
            f_rh = pool.submit(_dl, "relative_humidity_on_pressure_levels", "relative_humidity", FREEZE_LEVELS_PA)
            f_ws = pool.submit(_dl, "wind_speed_on_pressure_levels", "wind_speed", ALL_PL_WIND_PA)
            f_wd = pool.submit(_dl, "wind_direction_on_pressure_levels", "wind_from_direction", ALL_PL_WIND_PA)
            f_rh2m = pool.submit(_dl, "relative_humidity_at_screen_level", "relative_humidity")
            f_cape = None if "mlcape_jkg" in upgraded else pool.submit(
                _dl, "CAPE_mixed_layer_lowest_500m", "atmosphere_convective_available_potential_energy"
            )
            z_cube = f_z.result()
            t_cube = f_t.result()
            rh_raw_cube = f_rh.result()
            u_pl_cube, v_pl_cube = _wspd_wdir_to_uv(f_ws.result(), f_wd.result())
            rh2m_raw = f_rh2m.result()
            mlcape = upgraded["mlcape_jkg"] if f_cape is None else f_cape.result()

        z_freeze_cube = z_cube[FREEZE_SLICE_IDX]
        ip_500 = FREEZE_LEVELS_PA.index(50000.0)
        ip_700 = FREEZE_LEVELS_PA.index(70000.0)
        ip_850 = FREEZE_LEVELS_PA.index(85000.0)
        rh_frac_cube = np.clip(rh_raw_cube, 0.005, 1.0).astype(np.float32)
        rh_pct_cube = np.clip(rh_raw_cube * 100.0, 0.0, 100.0).astype(np.float32)
        rh2m_frac = np.clip(rh2m_raw, 0.005, 1.0).astype(np.float32)
        t2m_c = upgraded["t2m_c"]
        mslp_hpa = upgraded["mslp_hpa"]

        zfreeze_m = compute_freezing_level_m(z_freeze_cube, t_cube, t2m_c, orog_m)
        zwbz_m, tw2m_c = compute_wet_bulb_zero_m(
            z_freeze_cube, t_cube, rh_frac_cube, t2m_c, rh2m_frac, mslp_hpa, orog_m, zfreeze_m=zfreeze_m
        )
        upgraded.update({
            "zfreeze_m": zfreeze_m,
            "zwbz_m": zwbz_m,
            "tw2m_c": tw2m_c,
            "td2m_c": compute_dewpoint_c(t2m_c, rh2m_frac),
            "rh2m_pct": np.clip(rh2m_raw * 100.0, 0.0, 100.0).astype(np.float32),
            "rh850_pct": rh_pct_cube[ip_850],
            "rh700_pct": rh_pct_cube[ip_700],
            "rh500_pct": rh_pct_cube[ip_500],
            "rh_850_500_pct": np.clip(
                compute_mass_weighted_mean_scalar(
                    rh_pct_cube[GR_PL_RH_SLICE_IDX], RH_850_500_LEVELS_PA, 50000.0, 85000.0,
                    z_cube=z_freeze_cube[GR_PL_RH_SLICE_IDX], orog_m=orog_m,
                ),
                0.0, 100.0,
            ).astype(np.float32),
        })
        upgraded = _populate_derived_scientific_fields(
            upgraded, subgrid, z_cube, t_cube, u_pl_cube, v_pl_cube, mlcape, orog_m
        )

    if not has_all_extra:
        upgraded.update(_download_extra_fields(ymd, cyc, fhr, subgrid, upgraded["mlcape_jkg"]))
    elif schema_ver < CACHE_SCHEMA_VERSION and "mlcin_jkg" in upgraded:
        upgraded["mlcin_jkg"] = _clean_mlcin_array(upgraded["mlcin_jkg"], upgraded["mlcape_jkg"])

    upgraded["_schema_version"] = np.int32(CACHE_SCHEMA_VERSION)
    return upgraded


def _is_v2_cache_complete(files: list[str], npz_obj: Any) -> bool:
    if "_schema_version" not in files:
        return False
    ver = int(np.asarray(npz_obj["_schema_version"]).flat[0])
    return ver >= CACHE_SCHEMA_VERSION and ALL_CACHE_REQUIRED.issubset(files)


def _populate_step_aux_fields(
    ymd: str,
    cyc: str,
    fhr: int,
    view_name: str,
    subgrid: str,
    fields: dict[str, np.ndarray],
    cache_dir: Path,
    precip_acc: PrecipAccumulator | None,
    need_gust: bool = True,
    need_tend3h: bool = True,
    need_dswe24: bool = True,
) -> None:
    if fhr > 0:
        if precip_acc is not None:
            acc_h = precip_period_for_view(view_name, fhr)
            assert acc_h is not None
            fields["precip_mm"] = precip_acc.get_window_precip(subgrid, fhr - acc_h, fhr)
            fields["accum_precip_mm"] = precip_acc.get_accum_total(subgrid, fhr)
            if fhr >= 24:
                fields["precip_24h_mm"] = precip_acc.get_window_precip(subgrid, fhr - 24, fhr)
        if need_gust and fhr >= 6:
            fields["gust6h_kmh"] = get_gust6h_max_kmh(ymd, cyc, fhr, subgrid, cache_dir)
    if need_tend3h and fhr >= 3:
        prev_mslp = get_prev_mslp_hpa(ymd, cyc, fhr - 3, subgrid, cache_dir)
        if prev_mslp is not None:
            fields["mslp_tend3h_hpa"] = (fields["mslp_hpa"] - prev_mslp).astype(np.float32)
    if need_dswe24 and fhr >= 24 and "swe_mm" in fields:
        prev_swe = get_prev_swe_mm(ymd, cyc, fhr - 24, subgrid, cache_dir)
        if prev_swe is not None:
            fields["dswe_24h_mm"] = (fields["swe_mm"] - prev_swe).astype(np.float32)


def fetch_multi_step_subgrids(
    ymd: str,
    cyc: str,
    fhr: int,
    want_ea: bool,
    want_eu: bool,
    want_gr: bool,
    orog_ea: np.ndarray | None,
    orog_eu: np.ndarray | None,
    orog_gr: np.ndarray | None,
    cache_dir: Path,
    precip_acc: PrecipAccumulator | None = None,
    need_gust: bool = True,
    need_tend3h: bool = True,
    need_dswe24: bool = True,
) -> tuple[dict[str, np.ndarray] | None, dict[str, np.ndarray] | None, dict[str, np.ndarray] | None]:
    """
    Download/upgrade only needed HDF5 byte-range chunks for `fhr` and cache regional `.npz` files.
    Deduplicated: when `ea` (or `eu`) is present/fetched as v2, narrower subgrids (`eu`, `gr`)
    are sliced strictly in RAM without writing duplicate `.npz` files to disk.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    loaded_map: dict[str, dict[str, np.ndarray] | None] = {"ea": None, "eu": None, "gr": None}
    v2_ready: dict[str, bool] = {"ea": False, "eu": False, "gr": False}

    ea_cf = cache_dir / f"nh_ukmo_ea_{ymd}_{cyc}z_f{fhr:03d}.npz"
    if ea_cf.exists():
        with np.load(ea_cf, allow_pickle=False) as loaded:
            ea_dict = {k: loaded[k] for k in loaded.files}
            if _is_v2_cache_complete(loaded.files, ea_dict):
                loaded_map["ea"] = ea_dict
                v2_ready["ea"] = True
            elif want_ea:
                loaded_map["ea"] = ea_dict

    if want_ea and not v2_ready["ea"]:
        assert orog_ea is not None
        prev_ea = loaded_map["ea"]
        if prev_ea is not None and BASE_CACHE_REQUIRED.issubset(prev_ea.keys()):
            loaded_map["ea"] = _upgrade_cached_subgrid_fields(ymd, cyc, fhr, "ea", orog_ea, prev_ea)
        else:
            loaded_map["ea"] = _download_subgrid_fields(ymd, cyc, fhr, "ea", orog_ea)
        _atomic_savez(ea_cf, **loaded_map["ea"])
        v2_ready["ea"] = True

    if want_eu:
        if v2_ready["ea"] and loaded_map["ea"] is not None:
            loaded_map["eu"] = {k: _slice_ea_to_eu(v) for k, v in loaded_map["ea"].items()}
            v2_ready["eu"] = True
        else:
            eu_cf = cache_dir / f"nh_ukmo_eu_{ymd}_{cyc}z_f{fhr:03d}.npz"
            if eu_cf.exists():
                with np.load(eu_cf, allow_pickle=False) as loaded:
                    eu_dict = {k: loaded[k] for k in loaded.files}
                    if _is_v2_cache_complete(loaded.files, eu_dict):
                        loaded_map["eu"] = eu_dict
                        v2_ready["eu"] = True
                    else:
                        loaded_map["eu"] = eu_dict
            if not v2_ready["eu"]:
                assert orog_eu is not None
                prev_eu = loaded_map["eu"]
                if prev_eu is not None and BASE_CACHE_REQUIRED.issubset(prev_eu.keys()):
                    loaded_map["eu"] = _upgrade_cached_subgrid_fields(ymd, cyc, fhr, "eu", orog_eu, prev_eu)
                else:
                    loaded_map["eu"] = _download_subgrid_fields(ymd, cyc, fhr, "eu", orog_eu)
                _atomic_savez(eu_cf, **loaded_map["eu"])
                v2_ready["eu"] = True

    if want_gr:
        if v2_ready["ea"] and loaded_map["ea"] is not None:
            loaded_map["gr"] = {k: _slice_ea_to_gr(v) for k, v in loaded_map["ea"].items()}
            v2_ready["gr"] = True
        elif v2_ready["eu"] and loaded_map["eu"] is not None:
            loaded_map["gr"] = {k: _slice_eu_to_gr(v) for k, v in loaded_map["eu"].items()}
            v2_ready["gr"] = True
        else:
            gr_cf = cache_dir / f"nh_ukmo_gr_{ymd}_{cyc}z_f{fhr:03d}.npz"
            if gr_cf.exists():
                with np.load(gr_cf, allow_pickle=False) as loaded:
                    gr_dict = {k: loaded[k] for k in loaded.files}
                    if _is_v2_cache_complete(loaded.files, gr_dict):
                        loaded_map["gr"] = gr_dict
                        v2_ready["gr"] = True
                    else:
                        loaded_map["gr"] = gr_dict
            if not v2_ready["gr"]:
                assert orog_gr is not None
                prev_gr = loaded_map["gr"]
                if prev_gr is not None and BASE_CACHE_REQUIRED.issubset(prev_gr.keys()):
                    loaded_map["gr"] = _upgrade_cached_subgrid_fields(ymd, cyc, fhr, "gr", orog_gr, prev_gr)
                else:
                    loaded_map["gr"] = _download_subgrid_fields(ymd, cyc, fhr, "gr", orog_gr)
                _atomic_savez(gr_cf, **loaded_map["gr"])
                v2_ready["gr"] = True

    if precip_acc is not None or need_gust or need_tend3h or need_dswe24:
        if want_ea and loaded_map["ea"] is not None:
            _populate_step_aux_fields(
                ymd, cyc, fhr, "euro_atlantic", "ea", loaded_map["ea"], cache_dir,
                precip_acc, need_gust=need_gust, need_tend3h=need_tend3h, need_dswe24=need_dswe24,
            )
        if want_eu and loaded_map["eu"] is not None:
            _populate_step_aux_fields(
                ymd, cyc, fhr, "europe_zoom", "eu", loaded_map["eu"], cache_dir,
                precip_acc, need_gust=need_gust, need_tend3h=need_tend3h, need_dswe24=need_dswe24,
            )
        if want_gr and loaded_map["gr"] is not None:
            _populate_step_aux_fields(
                ymd, cyc, fhr, "greece_zoom", "gr", loaded_map["gr"], cache_dir,
                precip_acc, need_gust=need_gust, need_tend3h=need_tend3h, need_dswe24=need_dswe24,
            )

    if want_ea and loaded_map["ea"] is not None and orog_ea is not None:
        loaded_map["ea"]["orog_m"] = orog_ea
    if want_eu and loaded_map["eu"] is not None and orog_eu is not None:
        loaded_map["eu"]["orog_m"] = orog_eu
    if want_gr and loaded_map["gr"] is not None and orog_gr is not None:
        loaded_map["gr"]["orog_m"] = orog_gr

    return (
        loaded_map["ea"] if want_ea else None,
        loaded_map["eu"] if want_eu else None,
        loaded_map["gr"] if want_gr else None,
    )


# ---------------------------------------------------------------------------
# View Rendering Driver & Multiprocess Worker Pool
# ---------------------------------------------------------------------------
_WORKER_PROJECTORS: dict[str, BaseUkmoProjector] = {}
_WORKER_LOGOS: MapTemplateCache | None = None


def _init_render_worker(view_arg: str, include_prefectures: bool) -> None:
    global _WORKER_PROJECTORS, _WORKER_LOGOS
    _WORKER_PROJECTORS = build_projectors(view_arg, include_prefectures=include_prefectures)
    _WORKER_LOGOS = MapTemplateCache()


def _render_step_maps(
    proj: BaseUkmoProjector,
    logos: MapTemplateCache,
    fields: dict[str, np.ndarray],
    init_dt: dt.datetime,
    valid_dt: dt.datetime,
    fhr: int,
    view_dir: Path,
    img_format: str = "png8",
    target_slugs: list[str] | None = None,
    skip_existing: bool = False,
) -> list[tuple[str, int | None, bool]]:
    ext = image_ext_for_format(img_format)
    fname = f"f{fhr:03d}{ext}"
    slug_list = [s for s in (target_slugs or ALL_SLUGS) if s != "topography"]

    to_render: list[tuple[str, Path, int | None]] = []
    skipped: list[tuple[str, int | None, bool]] = []
    for slug in slug_list:
        if not can_render_slug(slug, proj, fields, fhr):
            continue
        out_path = view_dir / slug / fname
        acc_h = accum_hours_for_slug(slug, proj, fhr)
        if skip_existing and out_path.exists() and out_path.stat().st_size > 0:
            skipped.append((slug, acc_h, False))
        else:
            to_render.append((slug, out_path, acc_h))

    if not to_render:
        return skipped

    stream_tags = required_streamline_tags_for_slugs([s for s, _, _ in to_render])
    stream_cache = compute_streamline_cache(proj, fields, levels=stream_tags) if stream_tags else None

    rendered: list[tuple[str, int | None, bool]] = list(skipped)
    for slug, out_path, _ in to_render:
        acc_h = RENDERER_REGISTRY[slug](proj, logos, fields, init_dt, valid_dt, fhr, out_path, img_format, stream_cache)
        rendered.append((slug, acc_h, True))
    return rendered


def _execute_step_render_job(
    projectors: dict[str, BaseUkmoProjector],
    logos: MapTemplateCache,
    ymd: str,
    cyc: str,
    fhr: int,
    want_ea: bool,
    want_eu: bool,
    want_gr: bool,
    aux_path: Path | None,
    ea_sub: dict[str, np.ndarray] | None,
    eu_sub: dict[str, np.ndarray] | None,
    gr_sub: dict[str, np.ndarray] | None,
    out_root: Path,
    cache_dir: Path,
    img_format: str,
    target_slugs: list[str] | None,
    skip_existing: bool,
) -> tuple[int, dict[str, list[tuple[str, int | None]]], int]:
    init_dt = dt.datetime.strptime(f"{ymd}{cyc}", "%Y%m%d%H").replace(tzinfo=dt.timezone.utc)
    valid_dt = init_dt + dt.timedelta(hours=fhr)
    run_tag = f"{ymd}_{cyc}z"
    run_dir = out_root / run_tag

    needed_keys: set[str] | None = (
        required_subgrid_keys_for_slugs([s for s in target_slugs if s != "topography"])
        if target_slugs is not None
        else None
    )

    if ea_sub is None and eu_sub is None and gr_sub is None:
        # Worker process loads only required keys from cache + transient aux file
        ea_cf = cache_dir / f"nh_ukmo_ea_{ymd}_{cyc}z_f{fhr:03d}.npz"
        eu_cf = cache_dir / f"nh_ukmo_eu_{ymd}_{cyc}z_f{fhr:03d}.npz"
        gr_cf = cache_dir / f"nh_ukmo_gr_{ymd}_{cyc}z_f{fhr:03d}.npz"

        def _read_npz_filtered(path: Path) -> dict[str, np.ndarray]:
            with np.load(path, allow_pickle=False) as ld:
                if needed_keys is None:
                    return {k: ld[k] for k in ld.files}
                return {k: ld[k] for k in ld.files if k in needed_keys}

        def _read_v2_npz_filtered(path: Path) -> dict[str, np.ndarray] | None:
            if not path.exists():
                return None
            with np.load(path, allow_pickle=False) as ld:
                if not _is_v2_cache_complete(ld.files, ld):
                    return None
                if needed_keys is None:
                    return {k: ld[k] for k in ld.files}
                return {k: ld[k] for k in ld.files if k in needed_keys}

        ea_raw: dict[str, np.ndarray] | None = None
        if want_ea or want_eu or want_gr:
            ea_raw = _read_v2_npz_filtered(ea_cf)

        if want_ea and ea_raw is not None:
            ea_sub = ea_raw
        if want_eu:
            if ea_raw is not None:
                eu_sub = {k: _slice_ea_to_eu(v) for k, v in ea_raw.items()}
            else:
                eu_sub = _read_v2_npz_filtered(eu_cf)
        if want_gr:
            if ea_raw is not None:
                gr_sub = {k: _slice_ea_to_gr(v) for k, v in ea_raw.items()}
            elif eu_sub is not None:
                gr_sub = {k: _slice_eu_to_gr(v) for k, v in eu_sub.items()}
            elif gr_cf.exists():
                gr_sub = _read_npz_filtered(gr_cf)

        if needed_keys is None or "orog_m" in needed_keys:
            wsess = _get_thread_session()
            if want_ea and ea_sub is not None:
                ea_sub["orog_m"] = fetch_orography_subgrid(wsess, ymd, cyc, "ea", cache_dir)
            if want_eu and eu_sub is not None:
                eu_sub["orog_m"] = fetch_orography_subgrid(wsess, ymd, cyc, "eu", cache_dir)
            if want_gr and gr_sub is not None:
                gr_sub["orog_m"] = fetch_orography_subgrid(wsess, ymd, cyc, "gr", cache_dir)

        if aux_path is not None and aux_path.exists():
            with np.load(aux_path, allow_pickle=False) as ax_ld:
                for sub_tag, sub_dict in (("ea", ea_sub), ("eu", eu_sub), ("gr", gr_sub)):
                    if sub_dict is None:
                        continue
                    prefix = f"{sub_tag}__"
                    for k in ax_ld.files:
                        if k.startswith(prefix):
                            fk = k[len(prefix):]
                            if needed_keys is None or fk in needed_keys:
                                sub_dict[fk] = ax_ld[k]
        ea_raw = None

    ext = image_ext_for_format(img_format)
    fname = f"f{fhr:03d}{ext}"
    slug_list = [s for s in (target_slugs or ALL_SLUGS) if s != "topography"]

    per_view_results: dict[str, list[tuple[str, int | None]]] = {}
    new_pngs = 0
    for vname, enabled, sub in (
        ("europe_zoom", want_eu, eu_sub),
        ("euro_atlantic", want_ea, ea_sub),
        ("greece_zoom", want_gr, gr_sub),
        ("north_greece_zoom", want_gr, gr_sub),
    ):
        if not enabled or sub is None or vname not in projectors:
            continue
        proj = projectors[vname]
        view_dir = run_dir / vname / "ukmo_hd"

        # Fast-path when --skip-existing finds every eligible output already on disk
        pending_slugs: list[str] = []
        skipped_entries: list[tuple[str, int | None]] = []
        for slug in slug_list:
            if not can_render_slug(slug, proj, sub, fhr):
                continue
            out_path = view_dir / slug / fname
            if skip_existing and out_path.exists() and out_path.stat().st_size > 0:
                skipped_entries.append((slug, accum_hours_for_slug(slug, proj, fhr)))
            else:
                pending_slugs.append(slug)

        if not pending_slugs:
            per_view_results[vname] = skipped_entries
        else:
            view_needed = required_subgrid_keys_for_slugs(pending_slugs)
            pf = project_ukmo_fields(proj, sub, needed_keys=view_needed)
            rendered = _render_step_maps(
                proj, logos, pf, init_dt, valid_dt, fhr,
                view_dir,
                img_format=img_format, target_slugs=pending_slugs, skip_existing=False,
            )
            per_view_results[vname] = skipped_entries + [(slug, acc_h) for slug, acc_h, _ in rendered]
            new_pngs += sum(1 for _, _, was_written in rendered if was_written)
            del pf
        if vname == "europe_zoom":
            eu_sub = None
        elif vname == "euro_atlantic":
            ea_sub = None
        elif vname == "north_greece_zoom":
            gr_sub = None
        gc.collect()

    return fhr, per_view_results, new_pngs


def _worker_render_step(args_tuple: tuple[Any, ...]) -> tuple[int, dict[str, list[tuple[str, int | None]]], int]:
    (
        ymd, cyc, fhr, want_ea, want_eu, want_gr,
        aux_path_str, out_root_str, cache_dir_str,
        img_format, target_slugs, skip_existing,
    ) = args_tuple
    assert _WORKER_LOGOS is not None
    return _execute_step_render_job(
        _WORKER_PROJECTORS, _WORKER_LOGOS, ymd, cyc, fhr,
        want_ea, want_eu, want_gr,
        Path(aux_path_str) if aux_path_str else None,
        None, None, None,
        Path(out_root_str), Path(cache_dir_str),
        img_format, target_slugs, skip_existing,
    )


def _render_static_topography_views(
    projectors: dict[str, BaseUkmoProjector],
    logos: MapTemplateCache,
    init_dt: dt.datetime,
    run_tag: str,
    run_dir: Path,
    orog_eu: np.ndarray | None,
    orog_gr: np.ndarray | None,
    views_manifest: dict[str, dict[str, list[dict[str, Any]]]],
    orog_ea: np.ndarray | None = None,
    img_format: str = "png8",
    skip_existing: bool = False,
) -> int:
    ext = image_ext_for_format(img_format)
    rendered = 0
    for vname, raw_orog in (
        ("europe_zoom", orog_eu),
        ("euro_atlantic", orog_ea),
        ("greece_zoom", orog_gr),
        ("north_greece_zoom", orog_gr),
    ):
        if vname not in projectors or raw_orog is None:
            continue
        proj = projectors[vname]
        out_path = run_dir / vname / "ukmo_hd" / "topography" / f"f000{ext}"
        if not (skip_existing and out_path.exists() and out_path.stat().st_size > 0):
            pf = project_ukmo_fields(proj, {"orog_m": raw_orog})
            render_topography(proj, logos, pf, init_dt, init_dt, 0, out_path, img_format=img_format)
            rendered += 1
        views_manifest[vname]["topography"] = [
            {
                "fhr": 0,
                "valid_utc": init_dt.strftime("%Y-%m-%dT%H:%MZ"),
                "static": True,
                "path": f"{run_tag}/{vname}/ukmo_hd/topography/f000{ext}",
            }
        ]
    return rendered


def _write_step_aux_npz(
    aux_path: Path,
    ea_sub: dict[str, np.ndarray] | None,
    eu_sub: dict[str, np.ndarray] | None,
    gr_sub: dict[str, np.ndarray] | None,
) -> None:
    aux_keys = ("precip_mm", "accum_precip_mm", "precip_24h_mm", "gust6h_kmh", "mslp_tend3h_hpa", "dswe_24h_mm")
    payload: dict[str, np.ndarray] = {}
    for sub_tag, sub_dict in (("ea", ea_sub), ("eu", eu_sub), ("gr", gr_sub)):
        if sub_dict is None:
            continue
        for k in aux_keys:
            if k in sub_dict:
                payload[f"{sub_tag}__{k}"] = sub_dict[k]
    _atomic_savez(aux_path, **payload)


def process_ukmo_run(
    projectors: dict[str, BaseUkmoProjector],
    logos: MapTemplateCache,
    ymd: str,
    cyc: str,
    eu_fhrs: list[int],
    gr_fhrs: list[int],
    out_root: Path,
    ea_fhrs: list[int] | None = None,
    workers: int = 1,
    img_format: str = "png8",
    only_slugs: list[str] | None = None,
    skip_existing: bool = False,
    view_arg: str = "all",
    include_prefectures: bool = True,
) -> dict[str, Any]:
    init_dt = dt.datetime.strptime(f"{ymd}{cyc}", "%Y%m%d%H").replace(tzinfo=dt.timezone.utc)
    run_tag = f"{ymd}_{cyc}z"
    run_dir = out_root / run_tag
    cache_dir = out_root / "cache" / run_tag
    ext = image_ext_for_format(img_format)

    enabled_views = set(projectors.keys())
    resolved_ea_fhrs = (eu_fhrs if "euro_atlantic" in enabled_views else []) if ea_fhrs is None else ea_fhrs
    ea_set = set(resolved_ea_fhrs)
    eu_set = set(eu_fhrs)
    gr_set = set(gr_fhrs)
    all_fhrs = sorted(ea_set | eu_set | gr_set)

    sess = _get_thread_session()
    orog_ea = fetch_orography_subgrid(sess, ymd, cyc, "ea", cache_dir) if resolved_ea_fhrs else None
    orog_eu = fetch_orography_subgrid(sess, ymd, cyc, "eu", cache_dir) if eu_fhrs else None
    orog_gr = fetch_orography_gr(sess, ymd, cyc, cache_dir) if gr_fhrs else None

    active_slugs = list(only_slugs) if only_slugs is not None else list(ALL_SLUGS)
    views_manifest: dict[str, dict[str, list[dict[str, Any]]]] = {
        vname: {s: [] for s in active_slugs}
        for vname in ("europe_zoom", "euro_atlantic", "greece_zoom", "north_greece_zoom")
        if vname in enabled_views
    }

    logger.info(
        "Processing UKMO Global HD 10km run %s (europe=%d, euro_atlantic=%d, greece/n_greece=%d, unique=%d, workers=%d, fmt=%s)",
        run_tag, len(eu_fhrs), len(resolved_ea_fhrs), len(gr_fhrs), len(all_fhrs), workers, img_format,
    )

    if "topography" in active_slugs:
        topo_cnt = _render_static_topography_views(
            projectors, logos, init_dt, run_tag, run_dir, orog_eu, orog_gr, views_manifest,
            orog_ea=orog_ea, img_format=img_format, skip_existing=skip_existing,
        )
        logger.info("  [static] UKMO-HD model topography -> %d new maps", topo_cnt)

    if workers > 1:
        # Release parent projector grids/polygons before spawning worker processes that load their own copies
        projectors.clear()
        gc.collect()

    need_precip = any(s in active_slugs for s in ("precip_mslp", "accum_precip", "precip_24h"))
    need_gust = "gust6h_max" in active_slugs
    need_tend3h = "mslp_tend3h" in active_slugs
    need_dswe24 = "dswe_24h" in active_slugs
    precip_acc = (
        PrecipAccumulator(
            ymd, cyc, cache_dir,
            ea_max_fhr=max(resolved_ea_fhrs) if resolved_ea_fhrs else -1,
            eu_max_fhr=max(eu_fhrs) if eu_fhrs else -1,
            gr_max_fhr=max(gr_fhrs) if gr_fhrs else -1,
        )
        if need_precip
        else None
    )

    def _record_step_results(fhr_val: int, per_view: dict[str, list[tuple[str, int | None]]], new_cnt: int, idx_num: int) -> None:
        vdt = init_dt + dt.timedelta(hours=fhr_val)
        fname = f"f{fhr_val:03d}{ext}"
        tot_entries = 0
        for vname, entries in per_view.items():
            for slug, acc_h in entries:
                entry: dict[str, Any] = {
                    "fhr": fhr_val,
                    "valid_utc": vdt.strftime("%Y-%m-%dT%H:%MZ"),
                    "path": f"{run_tag}/{vname}/ukmo_hd/{slug}/{fname}",
                }
                if acc_h is not None:
                    entry["accum_hours"] = acc_h
                views_manifest[vname][slug].append(entry)
                tot_entries += 1
        logger.info(
            "  [%d/%d] UKMO-HD f%03d (%s) -> %d entries (%d rendered)",
            idx_num, len(all_fhrs), fhr_val, vdt.strftime("%Y-%m-%d %HZ"), tot_entries, new_cnt,
        )

    if workers <= 1:
        for idx, fhr in enumerate(all_fhrs, start=1):
            want_ea = ("euro_atlantic" in enabled_views) and (fhr in ea_set)
            want_eu = ("europe_zoom" in enabled_views) and (fhr in eu_set)
            want_gr = any(v in enabled_views for v in ("greece_zoom", "north_greece_zoom")) and (fhr in gr_set)
            ea_sub, eu_sub, gr_sub = fetch_multi_step_subgrids(
                ymd, cyc, fhr, want_ea, want_eu, want_gr, orog_ea, orog_eu, orog_gr, cache_dir,
                precip_acc=precip_acc, need_gust=need_gust, need_tend3h=need_tend3h, need_dswe24=need_dswe24,
            )
            fhr_out, per_view, new_cnt = _execute_step_render_job(
                projectors, logos, ymd, cyc, fhr,
                want_ea, want_eu, want_gr,
                None, ea_sub, eu_sub, gr_sub,
                out_root, cache_dir, img_format, active_slugs, skip_existing,
            )
            ea_sub = eu_sub = gr_sub = None
            gc.collect()
            _record_step_results(fhr_out, per_view, new_cnt, idx)
    else:
        ctx = multiprocessing.get_context("spawn")
        aux_paths: list[Path] = []
        done_count = 0
        max_in_flight = max(2, 2 * workers)
        try:
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=ctx,
                initializer=_init_render_worker,
                initargs=(view_arg, include_prefectures),
            ) as pool:
                fut_to_aux: dict[Any, Path] = {}

                def _drain_completed(done_futs: Any) -> None:
                    nonlocal done_count
                    for dfut in done_futs:
                        aux_p = fut_to_aux.pop(dfut)
                        try:
                            fhr_out, per_view, new_cnt = dfut.result()
                            done_count += 1
                            _record_step_results(fhr_out, per_view, new_cnt, done_count)
                        finally:
                            if aux_p.exists():
                                try:
                                    aux_p.unlink()
                                except OSError:
                                    pass

                for fhr in all_fhrs:
                    while len(fut_to_aux) >= max_in_flight:
                        done_set, _ = wait(fut_to_aux.keys(), return_when=FIRST_COMPLETED)
                        _drain_completed(done_set)
                    want_ea = ("euro_atlantic" in enabled_views) and (fhr in ea_set)
                    want_eu = ("europe_zoom" in enabled_views) and (fhr in eu_set)
                    want_gr = any(v in enabled_views for v in ("greece_zoom", "north_greece_zoom")) and (fhr in gr_set)
                    ea_sub, eu_sub, gr_sub = fetch_multi_step_subgrids(
                        ymd, cyc, fhr, want_ea, want_eu, want_gr, orog_ea, orog_eu, orog_gr, cache_dir,
                        precip_acc=precip_acc, need_gust=need_gust, need_tend3h=need_tend3h, need_dswe24=need_dswe24,
                    )
                    aux_path = cache_dir / f".aux_{os.getpid()}_f{fhr:03d}.npz"
                    _write_step_aux_npz(aux_path, ea_sub, eu_sub, gr_sub)
                    aux_paths.append(aux_path)
                    # Release large RAM arrays before submitting next step
                    ea_sub = eu_sub = gr_sub = None
                    job_args = (
                        ymd, cyc, fhr, want_ea, want_eu, want_gr,
                        str(aux_path), str(out_root), str(cache_dir),
                        img_format, active_slugs, skip_existing,
                    )
                    fut = pool.submit(_worker_render_step, job_args)
                    fut_to_aux[fut] = aux_path

                for fut in as_completed(list(fut_to_aux.keys())):
                    _drain_completed((fut,))
        finally:
            for aux_p in aux_paths:
                if aux_p.exists():
                    try:
                        aux_p.unlink()
                    except OSError:
                        pass

        # Sort manifest entries chronologically per slug after async completion
        for vdata in views_manifest.values():
            for slug_k, items in vdata.items():
                items.sort(key=lambda e: int(e["fhr"]))

    return {
        "model": "ukmo_hd",
        "run_tag": run_tag,
        "init_utc": init_dt.strftime("%Y-%m-%dT%H:%MZ"),
        "europe_max_fhr": max(eu_fhrs) if (eu_fhrs and "europe_zoom" in enabled_views) else 0,
        "euro_atlantic_max_fhr": max(resolved_ea_fhrs) if (resolved_ea_fhrs and "euro_atlantic" in enabled_views) else 0,
        "greece_max_fhr": max(gr_fhrs) if (gr_fhrs and "greece_zoom" in enabled_views) else 0,
        "north_greece_max_fhr": max(gr_fhrs) if (gr_fhrs and "north_greece_zoom" in enabled_views) else 0,
        "views": views_manifest,
    }


def prune_old_runs(out_root: Path, keep_runs: int) -> None:
    """Prune oldest `YYYYMMDD_CCz` run directories under `out_root` and `out_root/cache`, keeping newest `keep_runs`."""
    if keep_runs < 1:
        return
    run_pat = re.compile(r"^\d{8}_(00|12)z$")
    for parent in (out_root, out_root / "cache"):
        if not parent.is_dir():
            continue
        run_dirs = sorted([d for d in parent.iterdir() if d.is_dir() and run_pat.match(d.name)], key=lambda d: d.name)
        if len(run_dirs) > keep_runs:
            for old_dir in run_dirs[:-keep_runs]:
                logger.info("Pruning old UKMO directory: %s", old_dir)
                shutil.rmtree(old_dir, ignore_errors=True)


def _default_worker_count() -> int:
    """Scale default workers safely against MemAvailable minus ~900 MB parent headroom (~1.3 GB per spawn worker)."""
    cpus = os.cpu_count() or 1
    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
        for line in meminfo.splitlines():
            if line.startswith("MemAvailable:"):
                avail_mb = int(line.split()[1]) // 1024
                return max(1, min(4, cpus, (avail_mb - 900) // 1300))
    except Exception:
        pass
    return 1


def _has_complete_local_caches(
    cache_dir: Path,
    ymd: str,
    cyc: str,
    ea_fhrs: list[int],
    eu_fhrs: list[int],
    gr_fhrs: list[int],
) -> bool:
    """Return True if all requested forecast steps and orographies exist locally at current `CACHE_SCHEMA_VERSION`."""
    if not cache_dir.is_dir():
        return False

    orog_ea = (cache_dir / f"orography_ea_{ymd}_{cyc}z.npz").exists()
    orog_eu = orog_ea or (cache_dir / f"orography_eu_{ymd}_{cyc}z.npz").exists()
    orog_gr = orog_eu or (cache_dir / f"orography_gr_{ymd}_{cyc}z.npz").exists()
    if (ea_fhrs and not orog_ea) or (eu_fhrs and not orog_eu) or (gr_fhrs and not orog_gr):
        return False

    checked: dict[Path, bool] = {}

    def _is_ok(path: Path) -> bool:
        if path in checked:
            return checked[path]
        if not path.exists():
            checked[path] = False
            return False
        try:
            with np.load(path, allow_pickle=False) as ld:
                ok = _is_v2_cache_complete(ld.files, ld)
        except Exception:
            ok = False
        checked[path] = ok
        return ok

    for fhr in ea_fhrs:
        if not _is_ok(cache_dir / f"nh_ukmo_ea_{ymd}_{cyc}z_f{fhr:03d}.npz"):
            return False
    for fhr in eu_fhrs:
        if not (
            _is_ok(cache_dir / f"nh_ukmo_ea_{ymd}_{cyc}z_f{fhr:03d}.npz")
            or _is_ok(cache_dir / f"nh_ukmo_eu_{ymd}_{cyc}z_f{fhr:03d}.npz")
        ):
            return False
    for fhr in gr_fhrs:
        if not (
            _is_ok(cache_dir / f"nh_ukmo_ea_{ymd}_{cyc}z_f{fhr:03d}.npz")
            or _is_ok(cache_dir / f"nh_ukmo_eu_{ymd}_{cyc}z_f{fhr:03d}.npz")
            or _is_ok(cache_dir / f"nh_ukmo_gr_{ymd}_{cyc}z_f{fhr:03d}.npz")
        ):
            return False
    return True


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="Generate UKMO Global 10km HD gallery (00Z & 12Z runs, 4 views, 56 parameters)."
    )
    parser.add_argument("--view", choices=["all", "both", "europe_zoom", "euro_atlantic", "greece_zoom", "north_greece_zoom"], default="all")
    parser.add_argument("--date", type=str, default=None, help="Run date YYYYMMDD (UTC)")
    parser.add_argument("--cycle", type=str, default=None, help="Run cycle: ONLY 00 or 12 allowed")
    parser.add_argument("--auto-latest", action="store_true", help="Auto-detect newest available 00Z/12Z run on AWS S3")
    parser.add_argument("--auto-target-cycle", action="store_true", help="Compute expected 00Z/12Z cycle for cron and wait if --wait is set")
    parser.add_argument("--only-fhrs", type=str, default=None, help="Comma-separated fhrs for testing (e.g. 0,2,6,24,78,120)")
    parser.add_argument("--only-slugs", type=str, default=None, help="Comma-separated map slugs to render (subset of ALL_SLUGS)")
    parser.add_argument("--workers", type=int, default=_default_worker_count(), help="Number of worker processes for rendering")
    parser.add_argument("--format", choices=list(SUPPORTED_IMG_FORMATS), default="png8", help="Output image format (default: png8)")
    parser.add_argument("--skip-existing", action="store_true", help="Skip rendering outputs that already exist and are non-empty")
    parser.add_argument("--clean-cache", action="store_true", help="Delete cache/<run_tag> after manifest write succeeds")
    parser.add_argument("--keep-runs", type=int, default=None, help="Keep only the newest N YYYYMMDD_CCz directories in out-root & cache")
    parser.add_argument("--no-update-latest", action="store_true", help="Do not update latest_ukmo_hd.json")
    parser.add_argument("--force-latest", action="store_true", help="Overwrite latest_ukmo_hd.json even when backfilling an older run")
    parser.add_argument("--no-prefectures", action="store_true", help="Disable Greek prefecture borders on greece_zoom & north_greece_zoom")
    parser.add_argument("--wait", action="store_true", help="Poll AWS S3 until run completes up to max check hour")
    parser.add_argument("--poll-seconds", type=int, default=180, help="Seconds between readiness checks when --wait is set")
    parser.add_argument("--wait-timeout-minutes", type=int, default=180, help="Max wait minutes before failing")
    parser.add_argument(
        "--cache-only", action="store_true",
        help="Skip live AWS S3 readiness HEAD check and render strictly from local cache (requires --date and --cycle)",
    )
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    args = parser.parse_args()

    only_slugs: list[str] | None = None
    if args.only_slugs:
        raw_slugs = [s.strip() for s in args.only_slugs.split(",") if s.strip()]
        invalid = [s for s in raw_slugs if s not in ALL_SLUGS]
        if invalid:
            raise ValueError(f"Unknown --only-slugs values: {invalid}. Valid slugs: {ALL_SLUGS}")
        only_slugs = raw_slugs

    norm_view = "all" if args.view == "both" else args.view
    eu_base = default_europe_fhrs() if norm_view in ("all", "europe_zoom") else []
    ea_base = default_europe_fhrs() if norm_view in ("all", "euro_atlantic") else []
    gr_base = default_greece_fhrs() if norm_view in ("all", "greece_zoom", "north_greece_zoom") else []

    if args.only_fhrs:
        only_set = {int(x.strip()) for x in args.only_fhrs.split(",") if x.strip()}
        eu_fhrs = [f for f in eu_base if f in only_set]
        ea_fhrs = [f for f in ea_base if f in only_set]
        gr_fhrs = [f for f in gr_base if f in only_set]
    else:
        eu_fhrs = eu_base
        ea_fhrs = ea_base
        gr_fhrs = gr_base

    if not ea_fhrs and not eu_fhrs and not gr_fhrs:
        raise ValueError("No forecast hours matched the requested --view / --only-fhrs schedule.")

    check_fhr = max(ea_fhrs + eu_fhrs + gr_fhrs)
    sess = _get_thread_session()
    include_prefectures = not args.no_prefectures

    if args.cache_only and not (args.date and args.cycle):
        raise ValueError("--cache-only requires explicit --date YYYYMMDD and --cycle 00|12.")

    logger.info("Initializing UKMO HD projectors (%s) & 50m/10m Natural Earth assets...", args.view)
    projectors = build_projectors(args.view, include_prefectures=include_prefectures)
    logos = MapTemplateCache()

    ymd, cyc = resolve_ukmo_cycle(sess, args.date, args.cycle, check_fhr, auto_target=args.auto_target_cycle)
    run_cache_dir = args.out_root / "cache" / f"{ymd}_{cyc}z"
    explicit_run = bool(args.date and args.cycle)
    if args.cache_only:
        logger.info("Using --cache-only mode for %s_%sz (skipping live S3 HEAD check).", ymd, cyc)
    elif explicit_run and _has_complete_local_caches(run_cache_dir, ymd, cyc, ea_fhrs, eu_fhrs, gr_fhrs):
        logger.info(
            "Using complete local v%d cache for %s_%sz (skipping live S3 HEAD check).",
            CACHE_SCHEMA_VERSION, ymd, cyc,
        )
    elif args.wait:
        wait_for_ukmo_cycle(sess, ymd, cyc, check_fhr, args.poll_seconds, args.wait_timeout_minutes)
    elif not is_ukmo_ready(sess, ymd, cyc, check_fhr):
        raise FileNotFoundError(
            f"UKMO-HD {ymd} {cyc}Z (PT{check_fhr:04d}H00M) is not ready on AWS S3 yet; pass --wait to poll."
        )

    payload = process_ukmo_run(
        projectors, logos, ymd, cyc, eu_fhrs, gr_fhrs, args.out_root,
        ea_fhrs=ea_fhrs,
        workers=max(1, int(args.workers)),
        img_format=args.format,
        only_slugs=only_slugs,
        skip_existing=args.skip_existing,
        view_arg=args.view,
        include_prefectures=include_prefectures,
    )
    write_ukmo_manifest(
        args.out_root, f"{ymd}_{cyc}z", payload,
        update_latest=not args.no_update_latest,
        force_latest=args.force_latest,
    )

    if args.clean_cache:
        run_cache = args.out_root / "cache" / f"{ymd}_{cyc}z"
        if run_cache.exists():
            logger.info("Cleaning run cache: %s", run_cache)
            shutil.rmtree(run_cache, ignore_errors=True)

    if args.keep_runs is not None:
        prune_old_runs(args.out_root, args.keep_runs)


if __name__ == "__main__":
    main()
