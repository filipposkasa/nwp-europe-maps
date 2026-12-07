#!/usr/bin/env python3
"""
Build the compact offline ERA5 1990–2019 6-hourly Northern-Hemisphere Climatology asset
(`assets/era5_clim_1990_2019_nh.npz`) from WeatherBench2's public Zarr dataset:
  `datasets/era5-hourly-climatology/1990-2019_6h_1440x721.zarr` (Copernicus C3S).

Fits K=5 annual harmonics across all 366 calendar days per synoptic hour (00, 06, 12, 18 UTC)
using streaming normal equations (1 variable at a time to stay well within <450 MB RAM):
  - `z500_dam` (500 hPa geopotential, centered anti-aliased 0.5 deg -> 171x720, float32 a0)
  - `t850_c`   (850 hPa temperature, full 0.25 deg -> 341x1440, float32 a0)
  - `t2m_c`    (2 m temperature, full 0.25 deg -> 341x1440, float32 a0)
and validates reconstruction accuracy via leave-2-chunk-out cross-validation.
"""

import argparse
import gc
import os
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import lz4.block
import numpy as np
import requests
from requests.adapters import HTTPAdapter

BASE_URL = "https://storage.googleapis.com/weatherbench2/datasets/era5-hourly-climatology/1990-2019_6h_1440x721.zarr"
OUT_PATH = Path(__file__).resolve().parent / "assets" / "era5_clim_1990_2019_nh.npz"
NH_N_ROWS = 341
N_HARMONICS = 5
HOLDOUT_CHUNK_IDS = (65, 113)  # ~Jul 15 (mid-summer) & ~Dec 6 (early winter)

_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=8, pool_maxsize=8)
        sess.mount("https://", adapter)
        sess.headers.update({"User-Agent": "ERA5-ClimBuilder/1.0"})
        _THREAD_LOCAL.session = sess
    return sess


def decompress_blosc_lz4(buf: bytes) -> bytes:
    """Pure-Python Blosc1 decoder supporting LZ4 + byte-shuffle (`shuffle=1`) without `numcodecs`."""
    version, versionlz, flags, typesize, nbytes, blocksize, cbytes = struct.unpack_from("<BBBBIII", buf, 0)
    if flags & 0x02:  # BLOSC_MEMCPYED
        return buf[16 : 16 + nbytes]
    if flags & 0x04:  # BLOSC_DOBITSHUFFLE
        raise RuntimeError(f"Unsupported bitshuffle flag in Blosc header: flags={flags:#x}")
    nblocks = (nbytes + blocksize - 1) // blocksize
    bstarts = struct.unpack_from(f"<{nblocks}I", buf, 16)
    doshuffle = bool(flags & 0x01)
    base_split = bool(flags & 0x10) or (doshuffle and typesize > 1)
    out = bytearray(nbytes)
    pos = 0
    for j, bstart in enumerate(bstarts):
        b_usize = min(blocksize, nbytes - j * blocksize)
        is_leftover = b_usize != blocksize
        dosplit = base_split and (not is_leftover)
        if dosplit:
            s_usize = b_usize // typesize
            streams = []
            cur = bstart
            for _ in range(typesize):
                (csize,) = struct.unpack_from("<I", buf, cur)
                cur += 4
                if csize == s_usize:
                    raw_s = buf[cur : cur + s_usize]
                elif csize == 0:
                    raw_s = b"\x00" * s_usize
                else:
                    raw_s = lz4.block.decompress(buf[cur : cur + csize], uncompressed_size=s_usize)
                cur += csize
                streams.append(raw_s)
            block_raw = b"".join(streams)
        else:
            (csize,) = struct.unpack_from("<I", buf, bstart)
            cur = bstart + 4
            if csize == b_usize:
                block_raw = buf[cur : cur + b_usize]
            elif csize == 0:
                block_raw = b"\x00" * b_usize
            else:
                block_raw = lz4.block.decompress(buf[cur : cur + csize], uncompressed_size=b_usize)
        if doshuffle:
            block_raw = np.frombuffer(block_raw, dtype=np.uint8).reshape(typesize, -1).T.tobytes()
        out[pos : pos + b_usize] = block_raw
        pos += b_usize
    return bytes(out)


def _fetch_zarr_chunk(rel_path: str, max_retries: int = 4) -> bytes:
    last_exc: Exception | None = None
    url = f"{BASE_URL}/{rel_path}"
    for attempt in range(max_retries + 1):
        try:
            sess = _get_session()
            resp = sess.get(url, timeout=45)
            resp.raise_for_status()
            return decompress_blosc_lz4(resp.content)
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(min(20.0, 1.5 * (2**attempt)))
    assert last_exc is not None
    raise last_exc


def _normalize_nh(arr_2d: np.ndarray, lat_descending: bool, lon_zero_start: bool) -> np.ndarray:
    if lat_descending:
        nh = arr_2d[:NH_N_ROWS, :][::-1, :]
    else:
        nh = arr_2d[-NH_N_ROWS:, :]
    if lon_zero_start:
        nh = np.roll(nh, nh.shape[1] // 2, axis=1)
    return np.ascontiguousarray(nh, dtype=np.float32)


def _downsample_025_to_05(nh_025: np.ndarray) -> np.ndarray:
    """Centered anti-aliased [0.25, 0.5, 0.25] decimation from 0.25 deg (341x1440) to 0.5 deg (171x720)."""
    # Periodic horizontal smoothing centered on every even longitude index
    left = np.roll(nh_025, 1, axis=1)
    right = np.roll(nh_025, -1, axis=1)
    sm_x = 0.25 * left + 0.5 * nh_025 + 0.25 * right
    # Edge-clamped vertical smoothing centered on every even latitude row (rows 0, 2, ..., 340)
    up = np.vstack([sm_x[1:2, :], sm_x[:-1, :]])
    dn = np.vstack([sm_x[1:, :], sm_x[-2:-1, :]])
    sm_xy = 0.25 * up + 0.5 * sm_x + 0.25 * dn
    return np.ascontiguousarray(sm_xy[::2, ::2], dtype=np.float32)


def _basis_vec(doy: int, n_harm: int) -> np.ndarray:
    theta = 2.0 * np.pi * (float(doy) - 1.0) / 366.0
    vec = np.empty(1 + 2 * n_harm, dtype=np.float64)
    vec[0] = 1.0
    for k in range(1, n_harm + 1):
        vec[2 * k - 1] = np.cos(k * theta)
        vec[2 * k] = np.sin(k * theta)
    return vec


def _eval_harmonic(a0: np.ndarray, harm: np.ndarray, h_idx: int, doy: int, n_harm: int) -> np.ndarray:
    theta = 2.0 * np.pi * (float(doy) - 1.0) / 366.0
    out = a0[h_idx].astype(np.float32).copy()
    for k in range(1, n_harm + 1):
        c_idx = 2 * (k - 1)
        out += harm[h_idx, c_idx].astype(np.float32) * float(np.cos(k * theta))
        out += harm[h_idx, c_idx + 1].astype(np.float32) * float(np.sin(k * theta))
    return out


def _download_var_chunk(
    var_key: str,
    hc: int,
    dc: int,
    idx_500: int,
    idx_850: int,
    lat_desc: bool,
    lon_zero: bool,
) -> tuple[int, int, dict[tuple[int, int], np.ndarray]]:
    if var_key == "z500":
        raw = _fetch_zarr_chunk(f"geopotential/{hc}.{dc}.{idx_500}.0.0")
        arr = np.frombuffer(raw, dtype="<f4").reshape(3, 3, 1, 721, 1440)[:, :, 0, :, :] / 98.0665
    elif var_key == "t850":
        raw = _fetch_zarr_chunk(f"temperature/{hc}.{dc}.{idx_850}.0.0")
        arr = np.frombuffer(raw, dtype="<f4").reshape(3, 3, 1, 721, 1440)[:, :, 0, :, :] - 273.15
    else:
        raw = _fetch_zarr_chunk(f"2m_temperature/{hc}.{dc}.0.0")
        arr = np.frombuffer(raw, dtype="<f4").reshape(3, 3, 721, 1440) - 273.15

    h_slots = (0, 1, 2) if hc == 0 else (3,)
    grids: dict[tuple[int, int], np.ndarray] = {}
    for hs in h_slots:
        h_local = hs if hc == 0 else 0
        for off in range(3):
            nh = _normalize_nh(arr[h_local, off], lat_desc, lon_zero)
            if var_key == "z500":
                nh = _downsample_025_to_05(nh)
            grids[(hs, off)] = nh
    return hc, dc, grids


def _fit_variable_streaming(
    var_key: str,
    doy_chunks: list[int],
    doys_all: np.ndarray,
    idx_500: int,
    idx_850: int,
    lat_desc: bool,
    lon_zero: bool,
    ny: int,
    nx: int,
    n_harm: int,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, float]]]:
    """Stream one variable over `doy_chunks` using normal equations with leave-2-chunk-out holdouts."""
    P = 1 + 2 * n_harm
    xtx = np.zeros((P, P), dtype=np.float64)
    xtx_ho = np.zeros((P, P), dtype=np.float64)
    xty = np.zeros((4, P, ny, nx), dtype=np.float64)
    xty_ho_12z = np.zeros((P, ny, nx), dtype=np.float64)
    holdout_set = {c for c in HOLDOUT_CHUNK_IDS if c in doy_chunks}
    ho_snapshots: dict[int, tuple[int, np.ndarray]] = {}

    for dc in doy_chunks:
        d0 = dc * 3
        for off in range(3):
            if d0 + off >= len(doys_all):
                continue
            doy = int(doys_all[d0 + off])
            bv = _basis_vec(doy, n_harm)
            outer_bv = np.outer(bv, bv)
            xtx += outer_bv
            if dc in holdout_set:
                xtx_ho += outer_bv

    jobs = [(hc, dc) for hc in (0, 1) for dc in doy_chunks]
    done = 0
    batch_size = 12
    print(f"[{var_key}] Streaming {len(jobs)} Zarr chunks ({len(doy_chunks) * 3} days, shape={ny}x{nx})...")
    with ThreadPoolExecutor(max_workers=4) as pool:
        for b0 in range(0, len(jobs), batch_size):
            batch = jobs[b0 : b0 + batch_size]
            futs = [
                pool.submit(_download_var_chunk, var_key, hc, dc, idx_500, idx_850, lat_desc, lon_zero)
                for hc, dc in batch
            ]
            for fut in as_completed(futs):
                hc, dc, grids = fut.result()
                d0 = dc * 3
                for (hs, off), nh in grids.items():
                    if d0 + off >= len(doys_all):
                        continue
                    doy = int(doys_all[d0 + off])
                    bv = _basis_vec(doy, n_harm)
                    nh64 = nh.astype(np.float64)
                    for p in range(P):
                        xty[hs, p] += bv[p] * nh64
                    if dc in holdout_set and hs == 2:
                        for p in range(P):
                            xty_ho_12z[p] += bv[p] * nh64
                        if off == 1:
                            ho_snapshots[dc] = (doy, nh.copy())
                del grids
                done += 1
                if done % 32 == 0 or done == len(jobs):
                    print(f"  [{var_key}] accumulated {done}/{len(jobs)} chunks")

    a0 = np.zeros((4, ny, nx), dtype=np.float32)
    harm = np.zeros((4, 2 * n_harm, ny, nx), dtype=np.float16)
    for hs in range(4):
        coeffs = np.linalg.solve(xtx, xty[hs].reshape(P, -1))
        a0[hs] = coeffs[0].reshape(ny, nx).astype(np.float32)
        harm[hs] = coeffs[1:].reshape(2 * n_harm, ny, nx).astype(np.float16)

    ho_metrics: list[tuple[int, float]] = []
    if holdout_set and ho_snapshots:
        coeffs_cv = np.linalg.solve(xtx - xtx_ho, (xty[2] - xty_ho_12z).reshape(P, -1))
        a0_cv = np.zeros((4, ny, nx), dtype=np.float32)
        harm_cv = np.zeros((4, 2 * n_harm, ny, nx), dtype=np.float16)
        a0_cv[2] = coeffs_cv[0].reshape(ny, nx).astype(np.float32)
        harm_cv[2] = coeffs_cv[1:].reshape(2 * n_harm, ny, nx).astype(np.float16)
        for dc in sorted(ho_snapshots.keys()):
            doy_mid, true_nh = ho_snapshots[dc]
            pred_nh = _eval_harmonic(a0_cv, harm_cv, 2, doy_mid, n_harm)
            rms = float(np.sqrt(np.mean((pred_nh - true_nh) ** 2)))
            ho_metrics.append((doy_mid, rms))

    del xty, xty_ho_12z, ho_snapshots
    gc.collect()
    return a0, harm, ho_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Build offline WeatherBench2 ERA5 1990-2019 NH climatology.")
    parser.add_argument(
        "--chunks", type=str, default="all",
        help="Number of evenly spaced 3-day chunks to fit (`all` = all 122 chunks / 366 days, default: all)",
    )
    args = parser.parse_args()

    print("Fetching WeatherBench2 ERA5 1990-2019 coordinate metadata...")
    hours = np.frombuffer(_fetch_zarr_chunk("hour/0"), dtype="<i8")
    doys_all = np.frombuffer(_fetch_zarr_chunk("dayofyear/0"), dtype="<i8")
    levels = np.frombuffer(_fetch_zarr_chunk("level/0"), dtype="<i8").tolist()
    lats = np.frombuffer(_fetch_zarr_chunk("latitude/0"), dtype="<f4")
    lons = np.frombuffer(_fetch_zarr_chunk("longitude/0"), dtype="<f4")

    assert list(hours) == [0, 6, 12, 18], f"Unexpected hours: {hours}"
    assert len(doys_all) == 366 and int(doys_all[0]) == 1 and int(doys_all[-1]) == 366
    idx_500 = levels.index(500)
    idx_850 = levels.index(850)
    lat_desc = bool(lats[0] > 0.0)
    lon_zero = bool(abs(float(lons[0])) < 1.0)
    print(f"Verified coords: hours={list(hours)}, levels_500={idx_500}, levels_850={idx_850}, lat_desc={lat_desc}, lon_zero={lon_zero}")

    if args.chunks.lower() == "all":
        doy_chunks = list(range(122))
    else:
        n_c = max(12, min(122, int(args.chunks)))
        doy_chunks = sorted({int(x) for x in np.linspace(0, 121, n_c, dtype=int).tolist()} | set(HOLDOUT_CHUNK_IDS))
    n_days_fit = sum(min(3, len(doys_all) - dc * 3) for dc in doy_chunks)

    z500_a0, z500_harm, ho_z = _fit_variable_streaming(
        "z500", doy_chunks, doys_all, idx_500, idx_850, lat_desc, lon_zero, 171, 720, N_HARMONICS,
    )
    t850_a0, t850_harm, ho_t8 = _fit_variable_streaming(
        "t850", doy_chunks, doys_all, idx_500, idx_850, lat_desc, lon_zero, NH_N_ROWS, 1440, N_HARMONICS,
    )
    t2m_a0, t2m_harm, ho_t2 = _fit_variable_streaming(
        "t2m", doy_chunks, doys_all, idx_500, idx_850, lat_desc, lon_zero, NH_N_ROWS, 1440, N_HARMONICS,
    )

    print("Leave-2-chunk-out CV holdout RMS summary:")
    for (doy_m, rms_z), (_, rms_t8), (_, rms_t2) in zip(ho_z, ho_t8, ho_t2):
        print(f"  Holdout doy={doy_m:3d} 12Z | Z500 RMS={rms_z:.3f} dam | T850 RMS={rms_t8:.3f} C | T2M RMS={rms_t2:.3f} C")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = OUT_PATH.with_name(f".{OUT_PATH.stem}.tmp.{os.getpid()}.npz")
    try:
        np.savez_compressed(
            tmp_path,
            period=np.array("1990-2019"),
            source=np.array("WeatherBench2 ERA5 1990-2019 6h 1440x721 climatology (Copernicus C3S)"),
            calendar=np.array("366_aligned"),
            n_harmonics=np.int32(N_HARMONICS),
            n_days_fit=np.int32(n_days_fit),
            hours=np.array([0, 6, 12, 18], dtype=np.int32),
            z500_a0=z500_a0,
            z500_harm=z500_harm,
            t850_a0=t850_a0,
            t850_harm=t850_harm,
            t2m_a0=t2m_a0,
            t2m_harm=t2m_harm,
        )
        os.replace(tmp_path, OUT_PATH)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    sz_mb = OUT_PATH.stat().st_size / (1024 * 1024)
    print(f"Saved full 366-day 1990-2019 climatology asset: {OUT_PATH} ({sz_mb:.2f} MB)")


if __name__ == "__main__":
    main()
