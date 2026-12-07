#!/usr/bin/env python3
"""
Offline ERA5 1990–2019 6-Hourly Climatology Loader for ECMWF AIFS Anomaly Maps.
"""

import calendar
import datetime as dt
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from .grid import ASSETS_DIR, NH_N_ROWS

CLIM_PERIOD = "1990-2019"
CLIM_PERIOD_LABEL = "1990–2019"
CLIM_FOOTER_ATTR = "Clim: ERA5 1990–2019 (Copernicus C3S)"
CLIM_PATH = ASSETS_DIR / "era5_clim_1990_2019_nh.npz"

_UPSAMPLE_RR, _UPSAMPLE_CC = np.meshgrid(
    np.arange(NH_N_ROWS, dtype=np.float32) * 0.5,
    np.arange(1440, dtype=np.float32) * 0.5,
    indexing="ij",
)

_CLIM_CACHE: dict[Path, "Era5Climatology"] = {}


def effective_doy_366(utc_dt: dt.datetime) -> int:
    """
    Map calendar date onto WeatherBench2's 366-day axis so Mar 1..Dec 31
    retain identical harmonic phase across leap and non-leap years (Mar 1 = day 61).
    """
    yday = utc_dt.timetuple().tm_yday
    if calendar.isleap(utc_dt.year) or utc_dt.month < 3:
        return yday
    return yday + 1


def _upsample_05_to_025(arr_05: np.ndarray) -> np.ndarray:
    padded = np.concatenate([arr_05[:, -2:], arr_05, arr_05[:, :2]], axis=1)
    out = map_coordinates(padded, [_UPSAMPLE_RR, _UPSAMPLE_CC + 2.0], order=1, mode="nearest")
    return np.ascontiguousarray(out, dtype=np.float32)


class Era5Climatology:
    """Evaluates harmonic-fitted ERA5 1990–2019 6-hourly climatology on the (341, 1440) NH 0.25° grid."""

    def __init__(self, path: Path = CLIM_PATH) -> None:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing ERA5 1990-2019 climatology asset: {path}. Run build_era5_1990_2019_clim.py to generate it."
            )
        with np.load(path, allow_pickle=False) as ld:
            period = str(ld["period"])
            if period != CLIM_PERIOD:
                raise ValueError(f"Expected climatology period {CLIM_PERIOD!r}, got {period!r} in {path}")
            self.period = period
            self.source = str(ld["source"])
            self.n_harmonics = int(ld["n_harmonics"])
            self.z500_a0 = np.array(ld["z500_a0"], dtype=np.float32)
            self.z500_harm = np.array(ld["z500_harm"], dtype=np.float32)
            self.t850_a0 = np.array(ld["t850_a0"], dtype=np.float32)
            self.t850_harm = np.array(ld["t850_harm"], dtype=np.float32)
            self.t2m_a0 = np.array(ld["t2m_a0"], dtype=np.float32)
            self.t2m_harm = np.array(ld["t2m_harm"], dtype=np.float32)

    def _eval_hour(self, var: str, h_idx: int, doy: int) -> np.ndarray:
        if var == "z500_dam":
            a0, harm = self.z500_a0, self.z500_harm
        elif var == "t850_c":
            a0, harm = self.t850_a0, self.t850_harm
        elif var == "t2m_c":
            a0, harm = self.t2m_a0, self.t2m_harm
        else:
            raise ValueError(f"Unsupported climatology variable: {var!r}")

        theta = 2.0 * math.pi * (float(doy) - 1.0) / 366.0
        out = a0[h_idx].copy()
        for k in range(1, self.n_harmonics + 1):
            c_idx = 2 * (k - 1)
            out += harm[h_idx, c_idx] * math.cos(k * theta)
            out += harm[h_idx, c_idx + 1] * math.sin(k * theta)
        return out

    def get_clim_nh(self, var: str, valid_dt: dt.datetime) -> np.ndarray:
        """Return (341, 1440) float32 NH climatology for `var` at `valid_dt` (UTC)."""
        utc_dt = valid_dt.astimezone(dt.timezone.utc) if valid_dt.tzinfo else valid_dt
        doy0 = effective_doy_366(utc_dt)
        hr_f = (utc_dt.hour + utc_dt.minute / 60.0) / 6.0
        h0 = int(math.floor(hr_f)) % 4
        frac = hr_f - math.floor(hr_f)

        arr = self._eval_hour(var, h0, doy0)
        if frac > 1e-4:
            h1 = (h0 + 1) % 4
            next_slot_dt = utc_dt.replace(minute=0, second=0, microsecond=0) + dt.timedelta(hours=6 - (utc_dt.hour % 6))
            doy1 = effective_doy_366(next_slot_dt)
            arr1 = self._eval_hour(var, h1, doy1)
            arr = (1.0 - frac) * arr + frac * arr1

        if arr.shape[0] != NH_N_ROWS:
            return _upsample_05_to_025(arr)
        return np.ascontiguousarray(arr, dtype=np.float32)


def get_era5_climatology(path: Path = CLIM_PATH) -> Era5Climatology:
    resolved = path.resolve()
    cached = _CLIM_CACHE.get(resolved)
    if cached is None:
        cached = Era5Climatology(resolved)
        _CLIM_CACHE[resolved] = cached
    return cached
