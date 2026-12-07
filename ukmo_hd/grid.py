#!/usr/bin/env python3
"""
UKMO Global 10 km Grid Constants, Map Projectors, Schedule Helpers & Reprojection
for the UKMO Global 10 km HD Gallery (`00Z` & `12Z`).
"""

import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

# ---------------------------------------------------------------------------
# Paths & UKMO Global 10 km Grid Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BASE_DIR / "assets"

EU_COASTLINE_PATH = ASSETS_DIR / "ne_50m_coastline.geojson"
EU_BORDERS_PATH = ASSETS_DIR / "ne_50m_borders.geojson"
EU_LAND_PATH = ASSETS_DIR / "ne_50m_land.geojson"

GR_COASTLINE_PATH = ASSETS_DIR / "ne_10m_balkan_coastline.geojson"
GR_BORDERS_PATH = ASSETS_DIR / "ne_10m_balkan_borders.geojson"
GR_LAND_PATH = ASSETS_DIR / "ne_10m_balkan_land.geojson"
GR_LAKES_PATH = ASSETS_DIR / "ne_10m_balkan_lakes.geojson"
GR_RIVERS_PATH = ASSETS_DIR / "ne_10m_balkan_rivers.geojson"
GR_PREFECTURES_PATH = ASSETS_DIR / "greece_prefectures.geojson"

LOGO_PATH = ASSETS_DIR / "logo.png"
SQLOGO_PATH = ASSETS_DIR / "sqlogo.png"

DEFAULT_OUT_ROOT = BASE_DIR / "ukmo_gallery"

# Global UKMO grid: (1920, 2560), chunk (128, 128)
UKMO_DLAT = 0.09375
UKMO_DLON = 0.140625
UKMO_GLOBAL_LAT0 = -89.953125
UKMO_GLOBAL_LON0 = -179.9296875
UKMO_CHUNK = 128

# Euro-Atlantic Polar Stereographic chunk window: cy in [9..14] -> rows 1152..1920 (768), cx in [5..15] -> cols 640..2048 (1408)
EA_CY_START, EA_CY_END = 9, 15
EA_CX_START, EA_CX_END = 5, 16
EA_ROW_START, EA_ROW_END = EA_CY_START * UKMO_CHUNK, EA_CY_END * UKMO_CHUNK
EA_COL_START, EA_COL_END = EA_CX_START * UKMO_CHUNK, EA_CX_END * UKMO_CHUNK
EA_NY, EA_NX = EA_ROW_END - EA_ROW_START, EA_COL_END - EA_COL_START  # 768 x 1408
EA_LAT0 = UKMO_GLOBAL_LAT0 + EA_ROW_START * UKMO_DLAT   # +18.046875
EA_LON0 = UKMO_GLOBAL_LON0 + EA_COL_START * UKMO_DLON   # -89.9296875

# Europe chunk window: cy in [9..13] -> rows 1152..1792 (640), cx in [7..13] -> cols 896..1792 (896)
EU_CY_START, EU_CY_END = 9, 14
EU_CX_START, EU_CX_END = 7, 14
EU_ROW_START, EU_ROW_END = EU_CY_START * UKMO_CHUNK, EU_CY_END * UKMO_CHUNK
EU_COL_START, EU_COL_END = EU_CX_START * UKMO_CHUNK, EU_CX_END * UKMO_CHUNK
EU_NY, EU_NX = EU_ROW_END - EU_ROW_START, EU_COL_END - EU_COL_START  # 640 x 896
EU_LAT0 = UKMO_GLOBAL_LAT0 + EU_ROW_START * UKMO_DLAT   # +18.046875
EU_LON0 = UKMO_GLOBAL_LON0 + EU_COL_START * UKMO_DLON   # -53.9296875

# Greece + Northern Greece shared chunk window: cy in [10..11] -> rows 1280..1536 (256), cx in [10..11] -> cols 1280..1536 (256)
GR_CY_START, GR_CY_END = 10, 12
GR_CX_START, GR_CX_END = 10, 12
GR_ROW_START, GR_ROW_END = GR_CY_START * UKMO_CHUNK, GR_CY_END * UKMO_CHUNK
GR_COL_START, GR_COL_END = GR_CX_START * UKMO_CHUNK, GR_CX_END * UKMO_CHUNK
GR_NY, GR_NX = GR_ROW_END - GR_ROW_START, GR_COL_END - GR_COL_START  # 256 x 256
GR_LAT0 = UKMO_GLOBAL_LAT0 + GR_ROW_START * UKMO_DLAT   # +30.046875
GR_LON0 = UKMO_GLOBAL_LON0 + GR_COL_START * UKMO_DLON   # +0.0703125

EU_IN_EA_R0 = EU_ROW_START - EA_ROW_START  # 0
EU_IN_EA_R1 = EU_ROW_END - EA_ROW_START    # 640
EU_IN_EA_C0 = EU_COL_START - EA_COL_START  # 256
EU_IN_EA_C1 = EU_COL_END - EA_COL_START    # 1152

GR_IN_EA_R0 = GR_ROW_START - EA_ROW_START  # 128
GR_IN_EA_R1 = GR_ROW_END - EA_ROW_START    # 384
GR_IN_EA_C0 = GR_COL_START - EA_COL_START  # 640
GR_IN_EA_C1 = GR_COL_END - EA_COL_START    # 896

GR_IN_EU_R0 = GR_ROW_START - EU_ROW_START  # 128
GR_IN_EU_R1 = GR_ROW_END - EU_ROW_START    # 384
GR_IN_EU_C0 = GR_COL_START - EU_COL_START  # 384
GR_IN_EU_C1 = GR_COL_END - EU_COL_START    # 640

EARTH_R_KM = 6371.0
FIG_W_IN = 8.00
FIG_H_IN = 7.25
FIG_DPI = 200  # 1600 x 1450 px (LCC views); euro_atlantic -> 1600 x 1180 px

# Verbatim North Polar Stereographic template parameters (`euro_atlantic`, 1600x1180 px)
PS_MAP_W = 768.0
PS_Y_BOTTOM = 6.0
PS_Y_TOP = 470.0
PS_LON0_DEG = 6.0
PS_X0 = 368.0
PS_Y0 = -15.0
PS_SCX = 872.0
PS_SCY = 872.0
PS_GRID_NX = 900
PS_GRID_NY = 560
PS_FIG_W_IN = 8.00
PS_FIG_H_IN = 5.90


# ---------------------------------------------------------------------------
# Schedule & Unit Helpers
# ---------------------------------------------------------------------------
def default_europe_fhrs() -> list[int]:
    """Every 3h 0..72h, every 6h 78..144h (37 steps)."""
    return list(range(0, 73, 3)) + list(range(78, 145, 6))


def default_greece_fhrs() -> list[int]:
    """Every 1h 0..48h, every 3h 51..96h, every 6h 102..120h (69 steps)."""
    return list(range(0, 49, 1)) + list(range(51, 97, 3)) + list(range(102, 121, 6))


def precip_period_for_view(view_name: str, fhr: int) -> int | None:
    if fhr <= 0:
        return None
    if view_name in ("greece_zoom", "north_greece_zoom"):
        if fhr <= 48:
            return 1
        if fhr <= 96:
            return 3
        return 6
    if fhr <= 72:
        return 3
    return 6


def kmh_to_beaufort(kmh: float) -> int:
    thresholds = [1, 6, 12, 20, 29, 39, 50, 62, 75, 89, 103, 118]
    for bf, thr in enumerate(thresholds):
        if kmh < thr:
            return bf
    return 12


# ---------------------------------------------------------------------------
# Projectors (`europe_zoom`, `euro_atlantic`, `greece_zoom`, `north_greece_zoom`)
# ---------------------------------------------------------------------------
class BaseUkmoProjector:
    view_name: str
    domain_badge: str
    subgrid_name: str  # "ea", "eu", or "gr"
    sub_lat0: float
    sub_lon0: float
    sub_ny: int
    sub_nx: int
    fig_w_in: float = FIG_W_IN
    fig_h_in: float = FIG_H_IN
    lon0_deg: float = 0.0
    lat0_deg: float = 0.0
    lat1_deg: float = 0.0
    lat2_deg: float = 0.0
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    grid_nx: int
    grid_ny: int
    dx_km: float
    dy_km: float
    dx_map_m: float
    dy_map_m: float
    map_scale_2d: np.ndarray
    mslp_major_step: int
    mslp_minor_step: int
    mslp_adaptive_1hpa: bool = False
    hl_nbr: int
    hl_min_sep: float
    hl_prominence: float
    hl_h_min: float
    hl_l_max: float
    hl_margin_x: int
    hl_margin_y: int
    hl_dy_letter: float
    hl_dy_val: float
    x_1d: np.ndarray
    y_1d: np.ndarray
    xx: np.ndarray
    yy: np.ndarray
    lon_2d: np.ndarray
    lat_2d: np.ndarray
    row_sub: np.ndarray
    col_sub: np.ndarray
    rot_angle_rad: np.ndarray
    land_polys: list[np.ndarray]
    lake_polys: list[np.ndarray]
    river_segs: list[np.ndarray]
    prefecture_segs: list[np.ndarray]
    coast_segs: list[np.ndarray]
    border_segs: list[np.ndarray]
    graticule_segs: list[np.ndarray]

    def _init_lcc(
        self,
        coast_path: Path,
        border_path: Path,
        land_path: Path,
        lake_path: Path | None,
        river_path: Path | None,
        prefecture_path: Path | None,
        lon_range: tuple[float, float],
        lat_range: tuple[float, float],
        grat_lat_step: int,
        grat_lon_step: int,
        pad: float,
        jump_thresh: float,
    ) -> None:
        phi0 = math.radians(self.lat0_deg)
        phi1 = math.radians(self.lat1_deg)
        phi2 = math.radians(self.lat2_deg)
        self.lon0 = math.radians(self.lon0_deg)

        self.n = math.log(math.cos(phi1) / math.cos(phi2)) / math.log(
            math.tan(math.pi / 4.0 + phi2 / 2.0) / math.tan(math.pi / 4.0 + phi1 / 2.0)
        )
        self.F = math.cos(phi1) * (math.tan(math.pi / 4.0 + phi1 / 2.0) ** self.n) / self.n
        self.rho0 = EARTH_R_KM * self.F / (math.tan(math.pi / 4.0 + phi0 / 2.0) ** self.n)

        self.x_1d = np.linspace(self.x_min, self.x_max, self.grid_nx)
        self.y_1d = np.linspace(self.y_min, self.y_max, self.grid_ny)
        self.xx, self.yy = np.meshgrid(self.x_1d, self.y_1d)
        self.dx_km = (self.x_max - self.x_min) / float(self.grid_nx - 1)
        self.dy_km = (self.y_max - self.y_min) / float(self.grid_ny - 1)

        lon_deg, lat_deg = self.inverse(self.xx, self.yy)
        self.lon_2d = lon_deg
        self.lat_2d = lat_deg

        phi_2d = np.radians(lat_deg)
        rho_2d = EARTH_R_KM * self.F / np.power(np.tan(math.pi / 4.0 + phi_2d / 2.0), self.n)
        self.map_scale_2d = ((self.n * rho_2d) / (EARTH_R_KM * np.cos(phi_2d))).astype(np.float64)
        self.dx_map_m = self.dx_km * 1000.0
        self.dy_map_m = self.dy_km * 1000.0

        self.row_sub = np.clip((lat_deg - self.sub_lat0) / UKMO_DLAT, 0.0, float(self.sub_ny - 1))
        self.col_sub = np.clip((lon_deg - self.sub_lon0) / UKMO_DLON, 0.0, float(self.sub_nx - 1))

        dlon_rad = (np.radians(lon_deg) - self.lon0 + math.pi) % (2.0 * math.pi) - math.pi
        self.rot_angle_rad = self.n * dlon_rad

        self.land_polys, land_holes = self._load_polygons_with_holes(land_path, pad, jump_thresh, lon_range, lat_range)
        self.lake_polys = self._load_polygons(lake_path, pad, jump_thresh, lon_range, lat_range) if lake_path else []
        if land_holes:
            self.lake_polys.extend(land_holes)
        self.river_segs = self._load_lines(river_path, pad, jump_thresh, lon_range, lat_range) if river_path else []
        self.prefecture_segs = (
            self._load_polygon_outlines(prefecture_path, pad, jump_thresh, lon_range, lat_range)
            if (prefecture_path is not None and prefecture_path.exists())
            else []
        )
        self.coast_segs = self._load_lines(coast_path, pad, jump_thresh, lon_range, lat_range)
        self.border_segs = self._load_lines(border_path, pad, jump_thresh, lon_range, lat_range)
        self.graticule_segs = self._build_graticules(pad, jump_thresh, grat_lat_step, grat_lon_step)

    def smooth_for_contours(self, field: np.ndarray, smooth_km: float) -> np.ndarray:
        """Apply physical-scale Gaussian smoothing strictly for contour-line curves (~1.0-1.4x UKMO dx)."""
        sigma_y = max(0.75, smooth_km / self.dy_km)
        sigma_x = max(0.75, smooth_km / self.dx_km)
        return gaussian_filter(field, sigma=(sigma_y, sigma_x))

    def smooth_masked_for_contours(
        self, field: np.ndarray, invalid_mask: np.ndarray, smooth_km: float,
    ) -> np.ndarray:
        """Nearest-neighbor fill masked (underground) cells before Gaussian smoothing to prevent bleed into valleys."""
        bad = invalid_mask | ~np.isfinite(field)
        if np.any(bad) and not np.all(bad):
            _, idxs = distance_transform_edt(bad, return_distances=True, return_indices=True)
            filled = np.asarray(field[idxs[0], idxs[1]], dtype=np.float32)
            return self.smooth_for_contours(filled, smooth_km=smooth_km)
        return self.smooth_for_contours(np.nan_to_num(field, nan=0.0), smooth_km=smooth_km)

    def conformal_vorticity_1e5(
        self, u_map: np.ndarray, v_map: np.ndarray, smooth_km: float | None = None,
    ) -> np.ndarray:
        """Exact relative vorticity (10^-5 s^-1) on this conformal projection grid (free of polar singularities)."""
        u64 = np.asarray(u_map, dtype=np.float64)
        v64 = np.asarray(v_map, dtype=np.float64)
        if smooth_km is not None and smooth_km > 0.0:
            sig = (max(0.75, smooth_km / self.dy_km), max(0.75, smooth_km / self.dx_km))
            u64 = gaussian_filter(u64, sigma=sig)
            v64 = gaussian_filter(v64, sigma=sig)
        m = self.map_scale_2d
        dv_dx = np.gradient(v64 / m, self.dx_map_m, axis=1)
        du_dy = np.gradient(u64 / m, self.dy_map_m, axis=0)
        zeta = (m * m) * (dv_dx - du_dy)
        return (zeta * 1e5).astype(np.float32)

    def conformal_abs_vort_advection_1e9(
        self, u_map: np.ndarray, v_map: np.ndarray, smooth_km: float,
    ) -> np.ndarray:
        """Exact QG horizontal advection of absolute vorticity `-V · grad(zeta + f)` (10^-9 s^-2) on conformal grid."""
        sig = (max(0.75, smooth_km / self.dy_km), max(0.75, smooth_km / self.dx_km))
        us = gaussian_filter(np.asarray(u_map, dtype=np.float64), sigma=sig)
        vs = gaussian_filter(np.asarray(v_map, dtype=np.float64), sigma=sig)
        m = self.map_scale_2d
        zeta = (m * m) * (
            np.gradient(vs / m, self.dx_map_m, axis=1) - np.gradient(us / m, self.dy_map_m, axis=0)
        )
        f_cor = 2.0 * 7.2921159e-5 * np.sin(np.radians(self.lat_2d))
        eta = zeta + f_cor
        adv = -m * (
            us * np.gradient(eta, self.dx_map_m, axis=1)
            + vs * np.gradient(eta, self.dy_map_m, axis=0)
        )
        return (adv * 1e9).astype(np.float32)

    def conformal_scalar_advection(
        self,
        u_map: np.ndarray,
        v_map: np.ndarray,
        scalar: np.ndarray,
        smooth_km: float | None = None,
    ) -> np.ndarray:
        """Exact horizontal advection `-V · grad(scalar)` (units/s) on this conformal grid (free of polar singularities)."""
        u64 = np.asarray(u_map, dtype=np.float64)
        v64 = np.asarray(v_map, dtype=np.float64)
        s64 = np.asarray(scalar, dtype=np.float64)
        if smooth_km is not None and smooth_km > 0.0:
            sig = (max(0.75, smooth_km / self.dy_km), max(0.75, smooth_km / self.dx_km))
            u64 = gaussian_filter(u64, sigma=sig)
            v64 = gaussian_filter(v64, sigma=sig)
            s64 = gaussian_filter(s64, sigma=sig)
        m = self.map_scale_2d
        adv = -m * (
            u64 * np.gradient(s64, self.dx_map_m, axis=1)
            + v64 * np.gradient(s64, self.dy_map_m, axis=0)
        )
        return adv.astype(np.float32)

    def forward(self, lon_deg: np.ndarray, lat_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lat_clip = np.clip(lat_deg, -85.0, 89.5)
        phi = np.radians(lat_clip)
        lam = np.radians(lon_deg)
        dlon = (lam - self.lon0 + math.pi) % (2.0 * math.pi) - math.pi
        rho = EARTH_R_KM * self.F / np.power(np.tan(math.pi / 4.0 + phi / 2.0), self.n)
        theta = self.n * dlon
        return rho * np.sin(theta), self.rho0 - rho * np.cos(theta)

    def inverse(self, x_km: np.ndarray, y_km: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rho = np.sign(self.n) * np.hypot(x_km, self.rho0 - y_km)
        theta = np.arctan2(x_km, self.rho0 - y_km)
        phi = 2.0 * np.arctan(np.power((EARTH_R_KM * self.F) / np.maximum(rho, 1e-6), 1.0 / self.n)) - (math.pi / 2.0)
        lam = self.lon0 + theta / self.n
        return (np.degrees(lam) + 180.0) % 360.0 - 180.0, np.degrees(phi)

    def reproject(self, sub_arr: np.ndarray, order: int = 3, non_negative: bool = False) -> np.ndarray:
        out = map_coordinates(sub_arr, [self.row_sub, self.col_sub], order=order, mode="nearest")
        if non_negative:
            out = np.maximum(out, 0.0)
        return out.astype(np.float32)

    def rotate_vectors(self, u_field: np.ndarray, v_field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cos_t = np.cos(self.rot_angle_rad)
        sin_t = np.sin(self.rot_angle_rad)
        u_map = u_field * cos_t - v_field * sin_t
        v_map = u_field * sin_t + v_field * cos_t
        return u_map.astype(np.float32), v_map.astype(np.float32)

    def _split_projected_coords(
        self, arr: np.ndarray, pad: float, jump_thresh: float, lon_range: tuple[float, float], lat_range: tuple[float, float],
    ) -> list[np.ndarray]:
        if arr.ndim != 2 or len(arr) < 2:
            return []
        if arr[:, 1].max() < lat_range[0] or arr[:, 1].min() > lat_range[1]:
            return []
        if arr[:, 0].max() < lon_range[0] or arr[:, 0].min() > lon_range[1]:
            return []
        x, y = self.forward(arr[:, 0], arr[:, 1])
        in_box = (x >= self.x_min - pad) & (x <= self.x_max + pad) & (y >= self.y_min - pad) & (y <= self.y_max + pad)
        if not np.any(in_box):
            return []
        jumps = np.hypot(np.diff(x), np.diff(y)) > jump_thresh
        if np.any(jumps):
            idxs = np.where(jumps)[0] + 1
            return [np.column_stack([sx, sy]) for sx, sy in zip(np.split(x, idxs), np.split(y, idxs)) if len(sx) >= 2]
        return [np.column_stack([x, y])]

    def _build_graticules(self, pad: float, jump_thresh: float, lat_step: int, lon_step: int) -> list[np.ndarray]:
        segs: list[np.ndarray] = []

        def _clip_split(x: np.ndarray, y: np.ndarray) -> None:
            in_box = (
                (x >= self.x_min - pad) & (x <= self.x_max + pad)
                & (y >= self.y_min - pad) & (y <= self.y_max + pad)
            )
            if not np.any(in_box):
                return
            jumps = np.hypot(np.diff(x), np.diff(y)) > jump_thresh
            if np.any(jumps):
                idxs = np.where(jumps)[0] + 1
                for sx, sy in zip(np.split(x, idxs), np.split(y, idxs)):
                    if len(sx) >= 2:
                        segs.append(np.column_stack([sx, sy]))
            else:
                segs.append(np.column_stack([x, y]))

        lon_samples = np.arange(-60.0, 80.5, 0.5)
        for lat_val in range(20, 82, lat_step):
            x, y = self.forward(lon_samples, np.full_like(lon_samples, float(lat_val)))
            _clip_split(x, y)

        lat_samples = np.arange(18.0, 82.5, 0.5)
        for lon_val in range(-60, 82, lon_step):
            x, y = self.forward(np.full_like(lat_samples, float(lon_val)), lat_samples)
            _clip_split(x, y)
        return segs

    def _load_lines(
        self, path: Path, pad: float, jump_thresh: float, lon_range: tuple[float, float], lat_range: tuple[float, float],
    ) -> list[np.ndarray]:
        gj = json.loads(path.read_text(encoding="utf-8"))
        segs: list[np.ndarray] = []
        for feat in gj["features"]:
            geom = feat.get("geometry")
            if not geom:
                continue
            gt = geom["type"]
            lines = [geom["coordinates"]] if gt == "LineString" else (geom["coordinates"] if gt == "MultiLineString" else [])
            for coords in lines:
                arr = np.asarray(coords, dtype=np.float64)
                segs.extend(self._split_projected_coords(arr, pad, jump_thresh, lon_range, lat_range))
        return segs

    def _load_polygon_outlines(
        self, path: Path, pad: float, jump_thresh: float, lon_range: tuple[float, float], lat_range: tuple[float, float],
    ) -> list[np.ndarray]:
        gj = json.loads(path.read_text(encoding="utf-8"))
        segs: list[np.ndarray] = []
        for feat in gj.get("features", []):
            geom = feat.get("geometry")
            if not geom:
                continue
            gt = geom["type"]
            rings = (
                [geom["coordinates"][0]]
                if gt == "Polygon"
                else ([p[0] for p in geom["coordinates"]] if gt == "MultiPolygon" else [])
            )
            for ring in rings:
                arr = np.asarray(ring, dtype=np.float64)
                segs.extend(self._split_projected_coords(arr, pad, jump_thresh, lon_range, lat_range))
        return segs

    def _project_polygon_ring(
        self, ring: list, pad: float, jump_thresh: float, lon_range: tuple[float, float], lat_range: tuple[float, float],
    ) -> np.ndarray | None:
        arr = np.asarray(ring, dtype=np.float64)
        if arr.ndim != 2 or len(arr) < 3:
            return None
        if arr[:, 1].max() < lat_range[0] or arr[:, 1].min() > lat_range[1]:
            return None
        if arr[:, 0].max() < lon_range[0] or arr[:, 0].min() > lon_range[1]:
            return None
        x, y = self.forward(arr[:, 0], arr[:, 1])
        in_box = (x >= self.x_min - pad) & (x <= self.x_max + pad) & (y >= self.y_min - pad) & (y <= self.y_max + pad)
        if np.any(in_box) and np.hypot(np.diff(x), np.diff(y)).max() < jump_thresh:
            return np.column_stack([x, y])
        return None

    def _load_polygons_with_holes(
        self, path: Path, pad: float, jump_thresh: float, lon_range: tuple[float, float], lat_range: tuple[float, float],
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Load exterior polygon rings and interior holes (e.g. Caspian Sea in Natural Earth land)."""
        gj = json.loads(path.read_text(encoding="utf-8"))
        polys: list[np.ndarray] = []
        holes: list[np.ndarray] = []
        for feat in gj["features"]:
            geom = feat.get("geometry")
            if not geom:
                continue
            gt = geom["type"]
            poly_list = (
                [geom["coordinates"]] if gt == "Polygon"
                else (geom["coordinates"] if gt == "MultiPolygon" else [])
            )
            for poly in poly_list:
                if not poly:
                    continue
                ext_p = self._project_polygon_ring(poly[0], pad, jump_thresh, lon_range, lat_range)
                if ext_p is not None:
                    polys.append(ext_p)
                for hole_ring in poly[1:]:
                    hole_p = self._project_polygon_ring(hole_ring, pad, jump_thresh, lon_range, lat_range)
                    if hole_p is not None:
                        holes.append(hole_p)
        return polys, holes

    def _load_polygons(
        self, path: Path, pad: float, jump_thresh: float, lon_range: tuple[float, float], lat_range: tuple[float, float],
    ) -> list[np.ndarray]:
        polys, _ = self._load_polygons_with_holes(path, pad, jump_thresh, lon_range, lat_range)
        return polys


class EuropeLCCProjector(BaseUkmoProjector):
    """Europe Zoom LCC (`europe_zoom`, 1600x1450 px, 2 hPa MSLP)."""

    view_name = "europe_zoom"
    domain_badge = "EUROPE ZOOM"
    subgrid_name = "eu"
    sub_lat0, sub_lon0 = EU_LAT0, EU_LON0
    sub_ny, sub_nx = EU_NY, EU_NX
    lon0_deg, lat0_deg, lat1_deg, lat2_deg = 15.0, 48.0, 35.0, 60.0
    x_min, x_max = -2650.0, 2550.0
    y_min, y_max = -1950.0, 1950.0
    grid_nx, grid_ny = 960, 720
    mslp_major_step = 4
    mslp_minor_step = 2
    mslp_adaptive_1hpa = False
    hl_nbr = 109
    hl_min_sep = 130.0
    hl_prominence = 1.5
    hl_h_min = 1018.0
    hl_l_max = 1012.0
    hl_margin_x = 36
    hl_margin_y = 28
    hl_dy_letter = 42.0
    hl_dy_val = -82.0

    def __init__(self, include_prefectures: bool = True) -> None:
        self._init_lcc(
            EU_COASTLINE_PATH, EU_BORDERS_PATH, EU_LAND_PATH, None, None, None,
            lon_range=(-95.0, 95.0), lat_range=(12.0, 82.0),
            grat_lat_step=10, grat_lon_step=20, pad=260.0, jump_thresh=1200.0,
        )


class GreeceLCCProjector(BaseUkmoProjector):
    """Greece High-Res Zoom LCC (`greece_zoom`, 1600x1450 px, 1 hPa MSLP, 1:10m vectors)."""

    view_name = "greece_zoom"
    domain_badge = "GREECE HD"
    subgrid_name = "gr"
    sub_lat0, sub_lon0 = GR_LAT0, GR_LON0
    sub_ny, sub_nx = GR_NY, GR_NX
    lon0_deg, lat0_deg, lat1_deg, lat2_deg = 23.7, 38.4, 35.0, 41.5
    x_min, x_max = -680.0, 680.0
    y_min, y_max = -525.0, 525.0
    grid_nx, grid_ny = 680, 525
    mslp_major_step = 2
    mslp_minor_step = 1
    mslp_adaptive_1hpa = False
    hl_nbr = 95
    hl_min_sep = 115.0
    hl_prominence = 0.8
    hl_h_min = 1015.0
    hl_l_max = 1014.0
    hl_margin_x = 30
    hl_margin_y = 24
    hl_dy_letter = 12.0
    hl_dy_val = -22.0

    def __init__(self, include_prefectures: bool = True) -> None:
        self._init_lcc(
            GR_COASTLINE_PATH, GR_BORDERS_PATH, GR_LAND_PATH, GR_LAKES_PATH, GR_RIVERS_PATH,
            GR_PREFECTURES_PATH if include_prefectures else None,
            lon_range=(12.0, 35.0), lat_range=(31.0, 46.0),
            grat_lat_step=2, grat_lon_step=2, pad=90.0, jump_thresh=400.0,
        )


class NorthGreeceLCCProjector(BaseUkmoProjector):
    """Northern Greece Kavala-Drama HD LCC (`north_greece_zoom`, 1600x1450 px, 1 hPa MSLP, 1:10m vectors)."""

    view_name = "north_greece_zoom"
    domain_badge = "N. GREECE · KAVALA-DRAMA"
    subgrid_name = "gr"
    sub_lat0, sub_lon0 = GR_LAT0, GR_LON0
    sub_ny, sub_nx = GR_NY, GR_NX
    lon0_deg, lat0_deg, lat1_deg, lat2_deg = 24.15, 40.95, 39.8, 42.0
    x_min, x_max = -264.0, 264.0
    y_min, y_max = -198.0, 198.0
    grid_nx, grid_ny = 560, 420
    mslp_major_step = 2
    mslp_minor_step = 1
    mslp_adaptive_1hpa = True
    hl_nbr = 95
    hl_min_sep = 110.0
    hl_prominence = 0.5
    hl_h_min = 1014.0
    hl_l_max = 1015.0
    hl_margin_x = 30
    hl_margin_y = 24
    hl_dy_letter = 9.0
    hl_dy_val = -14.0

    def __init__(self, include_prefectures: bool = True) -> None:
        self._init_lcc(
            GR_COASTLINE_PATH, GR_BORDERS_PATH, GR_LAND_PATH, GR_LAKES_PATH, GR_RIVERS_PATH,
            GR_PREFECTURES_PATH if include_prefectures else None,
            lon_range=(18.5, 29.0), lat_range=(37.5, 44.5),
            grat_lat_step=1, grat_lon_step=1, pad=55.0, jump_thresh=200.0,
        )


class EuroAtlanticPSProjector(BaseUkmoProjector):
    """Wide North Polar Stereographic centered at 6E (`euro_atlantic`, 1600x1180 px, 5 hPa MSLP) — verbatim template."""

    view_name = "euro_atlantic"
    domain_badge = "EURO-ATLANTIC"
    subgrid_name = "ea"
    sub_lat0, sub_lon0 = EA_LAT0, EA_LON0
    sub_ny, sub_nx = EA_NY, EA_NX
    fig_w_in, fig_h_in = PS_FIG_W_IN, PS_FIG_H_IN
    x_min, x_max = 0.0, PS_MAP_W
    y_min, y_max = PS_Y_BOTTOM, PS_Y_TOP
    grid_nx, grid_ny = PS_GRID_NX, PS_GRID_NY
    mslp_major_step = 5
    mslp_minor_step = 5
    mslp_adaptive_1hpa = False
    hl_nbr = 85
    hl_min_sep = 105.0
    hl_prominence = 2.0
    hl_h_min = 1018.0
    hl_l_max = 1010.0
    hl_margin_x = 28
    hl_margin_y = 36
    hl_dy_letter = 8.5
    hl_dy_val = -13.5

    def __init__(self, include_prefectures: bool = True) -> None:
        self.lon0 = math.radians(PS_LON0_DEG)
        self.x_1d = np.linspace(self.x_min, self.x_max, self.grid_nx)
        self.y_1d = np.linspace(self.y_min, self.y_max, self.grid_ny)
        self.xx, self.yy = np.meshgrid(self.x_1d, self.y_1d)
        # Physical km spacing per grid cell (~10.9 km at mid-latitudes) so contour smoothing matches `gaussian_filter(sigma~1.35)`
        self.dx_km = 10.9
        self.dy_km = 10.7

        lon_deg, lat_deg = self.inverse(self.xx, self.yy)
        self.lon_2d = lon_deg
        self.lat_2d = lat_deg

        phi_2d = np.radians(lat_deg)
        self.map_scale_2d = (2.0 / np.maximum(1.0 + np.sin(phi_2d), 1e-6)).astype(np.float64)
        self.dx_map_m = float(self.x_1d[1] - self.x_1d[0]) * (2.0 * EARTH_R_KM * 1000.0 / PS_SCX)
        self.dy_map_m = float(self.y_1d[1] - self.y_1d[0]) * (2.0 * EARTH_R_KM * 1000.0 / PS_SCY)

        self.row_sub = np.clip((lat_deg - self.sub_lat0) / UKMO_DLAT, 0.0, float(self.sub_ny - 1))
        self.col_sub = np.clip((lon_deg - self.sub_lon0) / UKMO_DLON, 0.0, float(self.sub_nx - 1))

        self.rot_angle_rad = (np.radians(lon_deg) - self.lon0 + math.pi) % (2.0 * math.pi) - math.pi

        self.land_polys, self.lake_polys = self._load_polygons_with_holes(
            EU_LAND_PATH, pad=45.0, jump_thresh=180.0, lon_range=(-180.0, 180.0), lat_range=(8.0, 90.0),
        )
        self.river_segs = []
        self.prefecture_segs = []
        self.coast_segs = self._load_lines(EU_COASTLINE_PATH, pad=35.0, jump_thresh=120.0, lon_range=(-180.0, 180.0), lat_range=(8.0, 90.0))
        self.border_segs = self._load_lines(EU_BORDERS_PATH, pad=35.0, jump_thresh=120.0, lon_range=(-180.0, 180.0), lat_range=(8.0, 90.0))
        self.graticule_segs = self._build_ea_graticules(pad=25.0, jump_thresh=120.0)

    def _build_ea_graticules(self, pad: float, jump_thresh: float) -> list[np.ndarray]:
        segs: list[np.ndarray] = []

        def _clip_split(x: np.ndarray, y: np.ndarray) -> None:
            in_box = (
                (x >= self.x_min - pad) & (x <= self.x_max + pad)
                & (y >= self.y_min - pad) & (y <= self.y_max + pad)
            )
            if not np.any(in_box):
                return
            jumps = np.hypot(np.diff(x), np.diff(y)) > jump_thresh
            if np.any(jumps):
                idxs = np.where(jumps)[0] + 1
                for sx, sy in zip(np.split(x, idxs), np.split(y, idxs)):
                    if len(sx) >= 2:
                        segs.append(np.column_stack([sx, sy]))
            else:
                segs.append(np.column_stack([x, y]))

        lon_samples = np.arange(-180.0, 180.5, 0.5)
        for lat_val in range(20, 85, 10):
            x, y = self.forward(lon_samples, np.full_like(lon_samples, float(lat_val)))
            _clip_split(x, y)

        lat_samples = np.arange(15.0, 88.5, 0.5)
        for lon_val in range(-160, 185, 20):
            x, y = self.forward(np.full_like(lat_samples, float(lon_val)), lat_samples)
            _clip_split(x, y)
        return segs

    def forward(self, lon_deg: np.ndarray, lat_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dlon = (np.radians(lon_deg) - self.lon0 + math.pi) % (2.0 * math.pi) - math.pi
        phi = np.radians(np.clip(lat_deg, 5.0, 89.95))
        r = np.cos(phi) / np.maximum(1.0 + np.sin(phi), 1e-6)
        x_ps = r * np.sin(dlon)
        y_ps = -r * np.cos(dlon)
        x_map = PS_X0 + PS_SCX * x_ps
        v_top = PS_Y0 - PS_SCY * y_ps
        return x_map, PS_Y_TOP - v_top

    def inverse(self, x_map: np.ndarray, y_map: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v_top = PS_Y_TOP - y_map
        x_ps = (x_map - PS_X0) / PS_SCX
        y_ps = (PS_Y0 - v_top) / PS_SCY
        r = np.hypot(x_ps, y_ps)
        phi = (math.pi / 2.0) - 2.0 * np.arctan(r)
        lam = self.lon0 + np.arctan2(x_ps, -y_ps)
        return (np.degrees(lam) + 180.0) % 360.0 - 180.0, np.degrees(phi)


def build_projectors(view_arg: str, include_prefectures: bool = True) -> dict[str, BaseUkmoProjector]:
    normalized = "all" if view_arg == "both" else view_arg
    projectors: dict[str, BaseUkmoProjector] = {}
    if normalized in ("all", "europe_zoom"):
        projectors["europe_zoom"] = EuropeLCCProjector(include_prefectures=include_prefectures)
    if normalized in ("all", "euro_atlantic"):
        projectors["euro_atlantic"] = EuroAtlanticPSProjector(include_prefectures=include_prefectures)
    if normalized in ("all", "greece_zoom"):
        projectors["greece_zoom"] = GreeceLCCProjector(include_prefectures=include_prefectures)
    if normalized in ("all", "north_greece_zoom"):
        projectors["north_greece_zoom"] = NorthGreeceLCCProjector(include_prefectures=include_prefectures)
    if not projectors:
        raise ValueError(f"Unsupported view argument: {view_arg}")
    return projectors


# ---------------------------------------------------------------------------
# Subgrid Field Reprojection
# ---------------------------------------------------------------------------
def _reproject_masked(
    proj: BaseUkmoProjector,
    sub_arr: np.ndarray,
    order: int = 1,
    non_negative: bool = False,
    clip_min: float | None = None,
    clip_max: float | None = None,
) -> np.ndarray:
    """Reproject a field containing NaNs using nearest-neighbor extrapolation prior to spline/bilinear sampling."""
    nan_m = ~np.isfinite(sub_arr)
    if np.all(nan_m):
        return np.full((proj.grid_ny, proj.grid_nx), np.nan, dtype=np.float32)

    if np.any(nan_m):
        _, idxs = distance_transform_edt(nan_m, return_distances=True, return_indices=True)
        filled = np.asarray(sub_arr[idxs[0], idxs[1]], dtype=np.float32)
        out = proj.reproject(filled, order=order, non_negative=non_negative)
        mask_p = proj.reproject(nan_m.astype(np.float32), order=0)
        is_inv = mask_p > 0.5
        if clip_min is not None or clip_max is not None:
            out = np.clip(out, clip_min if clip_min is not None else -np.inf, clip_max if clip_max is not None else np.inf)
        return np.where(is_inv, np.nan, out).astype(np.float32)

    out = proj.reproject(sub_arr, order=order, non_negative=non_negative)
    if clip_min is not None or clip_max is not None:
        out = np.clip(out, clip_min if clip_min is not None else -np.inf, clip_max if clip_max is not None else np.inf)
    return out.astype(np.float32)


def _build_native_fill_indices(mask: np.ndarray) -> np.ndarray | None:
    """Return nearest-valid index map (`distance_transform_edt`) for a native subgrid mask, or None if trivial."""
    if not np.any(mask) or np.all(mask):
        return None
    _, idxs = distance_transform_edt(mask, return_distances=True, return_indices=True)
    return idxs


def _apply_native_fill(arr: np.ndarray, idxs: np.ndarray | None) -> np.ndarray:
    if idxs is None:
        return arr
    return np.asarray(arr[idxs[0], idxs[1]], dtype=np.float32)


def project_ukmo_fields(
    proj: BaseUkmoProjector,
    sub_fields: dict[str, np.ndarray],
    needed_keys: set[str] | frozenset[str] | None = None,
) -> dict[str, np.ndarray]:
    """Reproject requested native UKMO subgrid arrays (or all available when `needed_keys is None`)."""
    def _want(k: str) -> bool:
        return (k in sub_fields) and (needed_keys is None or k in needed_keys)

    # Pre-compute native below-ground fill indices ONCE so subterranean UKMO extrapolations
    # (especially frozen subsurface RH inflating theta_e850/RH and underground gradient spikes)
    # never leak across mountain rims during cubic-spline/bilinear reprojection.
    ug850_idxs: np.ndarray | None = None
    has_ug850 = _want("orog_m") and _want("z850_dam")
    if has_ug850:
        ug850_nat = sub_fields["orog_m"] > (sub_fields["z850_dam"] * np.float32(10.0))
        ug850_idxs = _build_native_fill_indices(ug850_nat)

    ug700_idxs: np.ndarray | None = None
    ug700_nat: np.ndarray | None = None
    has_ug700 = _want("vv700_cms")
    if has_ug700:
        ug700_nat = ~np.isfinite(sub_fields["vv700_cms"])
        ug700_idxs = _build_native_fill_indices(ug700_nat)

    fields: dict[str, np.ndarray] = {}
    if has_ug850:
        diff850 = (sub_fields["orog_m"].astype(np.float32) - sub_fields["z850_dam"].astype(np.float32) * np.float32(10.0))
        fields["below_850_m"] = proj.reproject(diff850, order=1)
    if ug700_nat is not None:
        fields["below_700_frac"] = proj.reproject(ug700_nat.astype(np.float32), order=1)

    for key in (
        "z500_dam", "z850_dam", "z925_dam",
        "thick_850_1000_m", "thick_925_1000_m",
        "mslp_hpa", "t850_c", "t925_c", "t2m_c", "tw2m_c", "td2m_c",
        "theta_e850_c", "vort850_1e5", "vort700_1e5", "vort500_1e5",
        "lapse_700_500_ckm", "lapse_850_500_ckm",
        "tadv850_kh", "pva500_1e9", "mslp_tend3h_hpa",
    ):
        if _want(key):
            src = sub_fields[key]
            if key in ("theta_e850_c", "lapse_850_500_ckm", "vort850_1e5", "tadv850_kh") and ug850_idxs is not None:
                src = _apply_native_fill(src, ug850_idxs)
            elif key in ("lapse_700_500_ckm", "vort700_1e5") and ug700_idxs is not None:
                src = _apply_native_fill(src, ug700_idxs)
            fields[key] = proj.reproject(src, order=3)

    # Separate pre-filled free-atmosphere T850 for conformal `tadv_850`, keeping classic `t850_c` continuous
    if has_ug850 and _want("t850_c"):
        fields["t850_free_c"] = (
            proj.reproject(_apply_native_fill(sub_fields["t850_c"], ug850_idxs), order=3)
            if ug850_idxs is not None
            else fields["t850_c"]
        )

    if "tw2m_c" in fields and "t2m_c" in fields:
        fields["tw2m_c"] = np.minimum(fields["tw2m_c"], fields["t2m_c"]).astype(np.float32)
    if "td2m_c" in fields:
        if "tw2m_c" in fields:
            fields["td2m_c"] = np.minimum(fields["td2m_c"], fields["tw2m_c"]).astype(np.float32)
        elif "t2m_c" in fields:
            fields["td2m_c"] = np.minimum(fields["td2m_c"], fields["t2m_c"]).astype(np.float32)

    for key in ("precip_mm", "gust6h_kmh", "zfreeze_m", "zwbz_m", "mlcape_jkg"):
        if _want(key):
            fields[key] = proj.reproject(sub_fields[key], order=1, non_negative=True)

    if "zwbz_m" in fields and "zfreeze_m" in fields:
        fields["zwbz_m"] = np.minimum(fields["zwbz_m"], fields["zfreeze_m"]).astype(np.float32)

    if _want("orog_m"):
        fields["orog_m"] = proj.reproject(sub_fields["orog_m"], order=0, non_negative=True)

    for key in ("rh850_pct", "rh700_pct", "rh500_pct", "rh_850_500_pct"):
        if _want(key):
            src = sub_fields[key]
            if key == "rh850_pct" and ug850_idxs is not None:
                src = _apply_native_fill(src, ug850_idxs)
            elif key == "rh700_pct" and ug700_idxs is not None:
                src = _apply_native_fill(src, ug700_idxs)
            fields[key] = np.clip(proj.reproject(src, order=3), 0.0, 100.0).astype(np.float32)

    for key in (
        "rh2m_pct", "cloud_total_pct", "cloud_low_pct", "cloud_mid_pct",
        "cloud_high_pct", "cloud_conv_pct", "fog_pct",
    ):
        if _want(key):
            fields[key] = np.clip(proj.reproject(sub_fields[key], order=1, non_negative=True), 0.0, 100.0).astype(np.float32)

    if _want("cloud_below1000ft_pct"):
        fields["cloud_below1000ft_pct"] = _reproject_masked(
            proj, sub_fields["cloud_below1000ft_pct"], order=1, non_negative=True, clip_min=0.0, clip_max=100.0,
        )

    for key in ("vis_km", "swe_mm", "solar_wm2", "accum_precip_mm", "precip_24h_mm"):
        if _want(key):
            fields[key] = proj.reproject(sub_fields[key], order=1, non_negative=True)

    if _want("dswe_24h_mm"):
        fields["dswe_24h_mm"] = proj.reproject(sub_fields["dswe_24h_mm"], order=1, non_negative=False)

    if _want("mlcin_jkg"):
        raw_cin = sub_fields["mlcin_jkg"]
        no_lfc = ~np.isfinite(raw_cin)
        if "mlcape_jkg" in sub_fields:
            no_lfc = no_lfc | (np.isclose(raw_cin, -1000.0, atol=0.5) & (sub_fields["mlcape_jkg"] <= 0.0))
        else:
            no_lfc = no_lfc | (raw_cin <= -999.5)
        clean_cin = np.where(no_lfc, np.nan, np.minimum(raw_cin, 0.0)).astype(np.float32)
        fields["mlcin_jkg"] = _reproject_masked(proj, clean_cin, order=1, clip_max=0.0)

    for key in ("vv850_cms", "vv700_cms", "vv500_cms"):
        if _want(key):
            fields[key] = _reproject_masked(proj, sub_fields[key], order=1)

    vector_specs = (
        ("u10", "v10", "u10_map", "v10_map", "wspd10_kmh", 3.6),
        ("u300", "v300", "u300_map", "v300_map", "wspd300_kmh", 3.6),
        ("u500", "v500", "u500_map", "v500_map", "wspd500_kmh", 3.6),
        ("u700", "v700", "u700_map", "v700_map", "wspd700_kmh", 3.6),
        ("u850", "v850", "u850_map", "v850_map", "wspd850_kmh", 3.6),
        ("u_mean_850_500", "v_mean_850_500", "umean_850_500_map", "vmean_850_500_map", "wspd_mean_850_500_kmh", 3.6),
        ("shear01_u", "shear01_v", "ushear01_map", "vshear01_map", "shear01_ms", 1.0),
        ("shear03_u", "shear03_v", "ushear03_map", "vshear03_map", "shear03_ms", 1.0),
        ("shear06_u", "shear06_v", "ushear06_map", "vshear06_map", "shear06_ms", 1.0),
    )
    for uk, vk, umk, vmk, spk, scale in vector_specs:
        if _want(uk) and _want(vk):
            u_src, v_src = sub_fields[uk], sub_fields[vk]
            if uk == "u850" and ug850_idxs is not None:
                u_src = _apply_native_fill(u_src, ug850_idxs)
                v_src = _apply_native_fill(v_src, ug850_idxs)
            elif uk == "u700" and ug700_idxs is not None:
                u_src = _apply_native_fill(u_src, ug700_idxs)
                v_src = _apply_native_fill(v_src, ug700_idxs)
            up = proj.reproject(u_src, order=3)
            vp = proj.reproject(v_src, order=3)
            ur, vr = proj.rotate_vectors(up, vp)
            fields[umk] = ur
            fields[vmk] = vr
            fields[spk] = (np.hypot(ur, vr).astype(np.float32) * scale).astype(np.float32)

    return fields
